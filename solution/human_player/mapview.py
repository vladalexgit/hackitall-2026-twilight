"""Live map of the Spice Basin: tribes as circles, outposts as markers.

Drag to pan, scroll to zoom, double-click to fit, click an outpost to select it.
"""

import math
import time

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

import theme

M_PER_DEG_LNG = 111320.0
M_PER_DEG_LAT = 110540.0


def world(lng, lat):
    """Map coordinates in metres, y pointing down (the basin sits near the equator)."""
    return QPointF(lng * M_PER_DEG_LNG, -lat * M_PER_DEG_LAT)


class MapView(QWidget):
    storeClicked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 300)
        self.setMouseTracking(True)
        self.zones = []          # [{name, population, color, center: QPointF, radius}]
        self.stores = []         # [{name, pos: QPointF, capacity, zones}]
        self.region = None       # QPainterPath
        self.scenery = []        # [(QPen, QPainterPath)]
        self.live = {}           # store name -> live info dict (see App.map_live)
        self.selected = None
        self.message = "Loading the map..."
        self.scale = 0.01        # pixels per metre
        self.center = QPointF(0, 0)
        self._fitted = False
        self._cache = None       # (key, QPixmap) of the static background
        self._press = None
        self._dragged = False
        self._hits = []          # [(QPointF screen, radius, name)] from the last paint
        self._zone_rects = []    # tribe label rectangles, so outpost labels avoid them

    # ---------------------------------------------------------------- data

    def set_geometry(self, data, fallback_zones=None):
        """Load {outline, zones, stores}; with no data, lay out `fallback_zones` schematically."""
        self.zones, self.stores, self.scenery, self.region = [], [], [], None
        if data:
            self._load_geometry(data)
        elif fallback_zones:
            self._layout_fallback(fallback_zones)
        self.message = "" if self.stores else "No map data yet"
        self._cache = None
        if self.stores:
            self.fit()
        self.update()

    def _load_geometry(self, data):
        for z in data.get("zones") or []:
            center = z.get("center") or [0, 0]
            self.zones.append({
                "name": z.get("name"), "population": z.get("population"),
                "color": QColor(z.get("c") or "#c9a063"),
                "center": world(center[0], center[1]), "radius": float(z.get("radiusMeters") or 5000),
            })
        for s in data.get("stores") or []:
            self.stores.append({
                "name": s.get("name"), "pos": world(s.get("lng", 0), s.get("lat", 0)),
                "capacity": s.get("shelfCapacity") or 0, "zones": list(s.get("zones") or []),
            })
        outline = data.get("outline") or {}
        rings = (outline.get("region") or {}).get("coordinates") or []
        if rings and rings[0]:
            self.region = QPainterPath()
            self.region.addPolygon(QPolygonF([world(p[0], p[1]) for p in rings[0]]))
            self.region.closeSubpath()
        groups = {}
        for item in outline.get("scenery") or []:
            key = (item.get("stroke") or "#d1a364", round(float(item.get("strokeWidth") or 1), 1),
                   round(min(1.0, float(item.get("opacity") or 0.4)), 1))
            path = groups.setdefault(key, QPainterPath())
            if item.get("kind") == "circle" and item.get("center"):
                r = max(float(item.get("radiusMeters") or 20), 20)
                path.addEllipse(world(*item["center"][:2]), r, r)
            elif item.get("points"):
                path.addPolygon(QPolygonF([world(p[0], p[1]) for p in item["points"]]))
        for (stroke, width, opacity), path in groups.items():
            color = QColor(stroke)
            color.setAlphaF(max(0.08, opacity * 0.55))
            pen = QPen(color, width)
            pen.setCosmetic(True)
            self.scenery.append((pen, path))

    def _layout_fallback(self, zones):
        """No geometry available: put tribes on a ring and their outposts around them."""
        count = max(1, len(zones))
        ring = 9000 * count / math.pi if count > 2 else 9000
        centers, members = {}, {}
        for i, z in enumerate(zones):
            angle = 2 * math.pi * i / count - math.pi / 2
            center = QPointF(ring * math.cos(angle), ring * math.sin(angle))
            centers[z.get("zoneName")] = center
            self.zones.append({"name": z.get("zoneName"), "population": z.get("population"),
                               "color": QColor(theme.ZONE_COLORS[i % len(theme.ZONE_COLORS)]),
                               "center": center, "radius": 6500.0})
            for s in z.get("stores") or []:
                members.setdefault(s.get("storeName"), []).append(z.get("zoneName"))
        per_zone = {}
        for name, zone_names in members.items():
            cx = sum(centers[z].x() for z in zone_names) / len(zone_names)
            cy = sum(centers[z].y() for z in zone_names) / len(zone_names)
            slot = per_zone.setdefault(tuple(zone_names), [])
            angle = 2.4 * len(slot)
            radius = 0 if len(zone_names) > 1 and not slot else 3200
            slot.append(name)
            self.stores.append({"name": name, "pos": QPointF(cx + radius * math.cos(angle), cy + radius * math.sin(angle)),
                                "capacity": 0, "zones": zone_names})

    def set_live(self, live, selected):
        self.live = live
        self.selected = selected
        self.update()

    def store_capacities(self):
        return {s["name"]: s["capacity"] for s in self.stores if s["capacity"]}

    def store_zones(self):
        return {s["name"]: s["zones"] for s in self.stores}

    # ---------------------------------------------------------------- view

    def fit(self):
        if not self.stores or self.width() < 10:
            return
        xs, ys = [], []
        for z in self.zones:
            xs += [z["center"].x() - z["radius"], z["center"].x() + z["radius"]]
            ys += [z["center"].y() - z["radius"], z["center"].y() + z["radius"]]
        for s in self.stores:
            xs.append(s["pos"].x())
            ys.append(s["pos"].y())
        span_x, span_y = max(xs) - min(xs) or 1, max(ys) - min(ys) or 1
        self.scale = min((self.width() - 36) / span_x, (self.height() - 44) / span_y)
        self.center = QPointF((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        self._fitted = True
        self._cache = None
        self.update()

    def to_screen(self, p):
        return QPointF((p.x() - self.center.x()) * self.scale + self.width() / 2,
                       (p.y() - self.center.y()) * self.scale + self.height() / 2)

    def resizeEvent(self, event):
        self._cache = None
        if self.stores and not self._dragged:
            self.fit()

    def wheelEvent(self, event):
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        cursor = event.position()
        before = QPointF((cursor.x() - self.width() / 2) / self.scale + self.center.x(),
                         (cursor.y() - self.height() / 2) / self.scale + self.center.y())
        self.scale = max(0.002, min(0.6, self.scale * factor))
        self.center = QPointF(before.x() - (cursor.x() - self.width() / 2) / self.scale,
                              before.y() - (cursor.y() - self.height() / 2) / self.scale)
        self._dragged = True
        self._cache = None
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._press = (event.position(), QPointF(self.center))
            self._moved = False

    def mouseMoveEvent(self, event):
        if self._press and event.buttons() & Qt.LeftButton:
            start, center = self._press
            delta = event.position() - start
            if abs(delta.x()) + abs(delta.y()) > 4:
                self._moved = True
                self._dragged = True
                self.center = QPointF(center.x() - delta.x() / self.scale, center.y() - delta.y() / self.scale)
                self._cache = None
                self.update()
            return
        name = self._hit(event.position())
        self.setCursor(Qt.PointingHandCursor if name else Qt.ArrowCursor)
        if name:
            QToolTip.showText(event.globalPosition().toPoint(), self._tooltip(name), self)
        else:
            QToolTip.hideText()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._press:
            if not self._moved:
                name = self._hit(event.position())
                if name:
                    self.storeClicked.emit(name)
            self._press = None

    def mouseDoubleClickEvent(self, event):
        self._dragged = False
        self.fit()

    def _hit(self, pos):
        best, best_d = None, 1e9
        for point, radius, name in self._hits:
            d = math.hypot(point.x() - pos.x(), point.y() - pos.y())
            if d <= radius + 5 and d < best_d:
                best, best_d = name, d
        return best

    def _tooltip(self, name):
        info = self.live.get(name) or {}
        store = next((s for s in self.stores if s["name"] == name), {})
        lines = [f"<b>{name}</b>", "Serves: " + (", ".join(store.get("zones") or []) or "?")]
        capacity = info.get("capacity") or store.get("capacity")
        if capacity:
            lines.append(f"Shelf: {capacity:,}")
        if info.get("rating") is not None:
            lines.append(f"Rating: {info['rating']:.2f}")
        lines.append("Owner: " + (info.get("owner_label") or "nobody"))
        if info.get("price") is not None:
            lines.append(f"Price: {info['price']}")
        if info.get("stock") is not None:
            lines.append(f"Stock: {info['stock']:,}")
        auction = info.get("auction")
        if auction:
            lines.append(f"<b>On auction</b> - high bid {auction['bid']:,}" if auction["bid"] else "<b>On auction</b> - no bids yet")
        return "<br>".join(lines)

    # --------------------------------------------------------------- paint

    def _background(self):
        key = (self.width(), self.height(), round(self.scale, 7), round(self.center.x(), 1), round(self.center.y(), 1))
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        ratio = self.devicePixelRatioF()
        pix = QPixmap(int(self.width() * ratio), int(self.height() * ratio))
        pix.setDevicePixelRatio(ratio)
        pix.fill(QColor(theme.MAP_BG))
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        p.save()
        p.translate(self.width() / 2, self.height() / 2)
        p.scale(self.scale, self.scale)
        p.translate(-self.center.x(), -self.center.y())
        if self.region is not None:
            p.fillPath(self.region, QColor(theme.MAP_LAND))
        p.setBrush(Qt.NoBrush)
        for pen, path in self.scenery:
            p.setPen(pen)
            p.drawPath(path)
        for z in self.zones:
            fill = QColor(z["color"])
            fill.setAlpha(34)
            edge = QColor(z["color"])
            edge.setAlpha(170)
            pen = QPen(edge, 1.4)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.setBrush(fill)
            p.drawEllipse(z["center"], z["radius"], z["radius"])
        p.restore()
        font = QFont(self.font())
        font.setPointSizeF(9.5)
        font.setBold(True)
        p.setFont(font)
        metrics = QFontMetricsF(font)
        self._zone_rects = []
        markers = [self.to_screen(s["pos"]) for s in self.stores]
        for z in self.zones:
            c = self.to_screen(z["center"])
            r = z["radius"] * self.scale
            text = z["name"] or ""
            if z.get("population"):
                text += f"  {z['population']:,}"
            width = metrics.horizontalAdvance(text) + 12
            # Try spots around the rim; take the first clear of outposts and other tribe labels.
            # Try spots around the rim and keep the one that covers the least.
            rect, best_cost = None, None
            for angle in (-90, -60, -120, 90, 60, 120, -30, -150, 30, 150):
                x = c.x() + r * math.cos(math.radians(angle))
                y = c.y() + r * math.sin(math.radians(angle))
                candidate = QRectF(x - width / 2, y - 9, width, 18)
                inside = (candidate.left() > 2 and candidate.right() < self.width() - 2
                          and candidate.top() > 2 and candidate.bottom() < self.height() - 2)
                cost = (sum(10 for o in self._zone_rects if candidate.adjusted(-4, -3, 4, 3).intersects(o))
                        + sum(1 for m in markers if candidate.adjusted(-13, -13, 13, 24).contains(m))
                        + (0 if inside else 20))
                if best_cost is None or cost < best_cost:
                    rect, best_cost = candidate, cost
                if cost == 0:
                    break
            self._zone_rects.append(rect)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(20, 15, 11, 215))
            p.drawRoundedRect(rect, 9, 9)
            p.setPen(QColor(z["color"]).lighter(135))
            p.drawText(rect, Qt.AlignCenter, text)
        p.end()
        self._cache = (key, pix)
        return pix

    def paintEvent(self, event):
        if self.stores and not self._fitted:
            self.fit()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.drawPixmap(0, 0, self._background())
        placed = list(self._zone_rects)
        if self.message:
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
        pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 5)
        font = QFont(self.font())
        font.setPointSizeF(8.5)
        metrics = QFontMetricsF(font)
        small = QFont(font)
        small.setPointSizeF(7.5)
        self._hits = []
        labels = []
        max_cap = max((s["capacity"] or 0) for s in self.stores) if self.stores else 0
        for s in self.stores:
            info = self.live.get(s["name"]) or {}
            point = self.to_screen(s["pos"])
            capacity = info.get("capacity") or s["capacity"]
            radius = 7.0 + (4.0 * capacity / max_cap if max_cap else 0)
            self._hits.append((point, radius, s["name"]))
            owner_color = info.get("color")
            auction = info.get("auction")
            selected = s["name"] == self.selected
            if auction:
                ring = QColor(theme.GOOD if auction.get("leading") else (theme.BAD if auction.get("bid") else theme.ACCENT))
                ring.setAlphaF(0.35 + 0.5 * pulse)
                p.setPen(QPen(ring, 3))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(point, radius + 5 + 4 * pulse, radius + 5 + 4 * pulse)
            if selected:
                p.setPen(QPen(QColor("#ffffff"), 1.5, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(point, radius + 5, radius + 5)
            if owner_color:
                p.setBrush(QColor(owner_color))
                p.setPen(QPen(QColor("#ffffff") if info.get("mine") else QColor(15, 10, 6), 2.4 if info.get("mine") else 1.2))
            else:
                p.setBrush(QColor(theme.MAP_BG))
                p.setPen(QPen(QColor(theme.MUTED), 1.5))
            p.drawEllipse(point, radius, radius)
            if info.get("mine") and info.get("stock_frac") is not None:
                # shelf fill gauge under my outposts
                bar = QRectF(point.x() - 14, point.y() + radius + 3, 28, 4)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(0, 0, 0, 170))
                p.drawRoundedRect(bar, 2, 2)
                p.setBrush(QColor(theme.GOOD if info["stock_frac"] > 0.05 else theme.BAD))
                p.drawRoundedRect(QRectF(bar.x(), bar.y(), max(2.0, bar.width() * min(1.0, info["stock_frac"])), 4), 2, 2)
            sub = ""
            if auction:
                left = max(0, auction.get("left", 0))
                sub = (f"{auction['bid']:,}" if auction.get("bid") else "no bids") + f" - {left:.0f}s"
            elif owner_color and info.get("rating") is not None:
                sub = f"{info['rating']:.2f}"
                if info.get("price") is not None:
                    sub += f"  @{info['price']}"
            priority = 0 if (auction or selected) else (1 if info.get("mine") else (2 if owner_color else 3))
            labels.append((priority, point, radius, s["name"], sub, info, bool(auction)))

        for priority, point, radius, name, sub, info, on_auction in sorted(labels, key=lambda l: l[0]):
            width = max(metrics.horizontalAdvance(name), QFontMetricsF(small).horizontalAdvance(sub) if sub else 0) + 10
            height = 15 + (12 if sub else 0)
            top = point.y() + radius + (9 if info.get("mine") else 4)
            rect = QRectF(point.x() - width / 2, top, width, height)
            if priority >= 2 and any(rect.intersects(other) for other in placed):
                continue
            placed.append(rect)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(20, 15, 11, 200 if priority < 3 else 150))
            p.drawRoundedRect(rect, 4, 4)
            p.setFont(font)
            p.setPen(QColor(theme.TEXT if priority < 3 else theme.MUTED))
            p.drawText(QRectF(rect.x(), rect.y(), rect.width(), 15), Qt.AlignCenter, name)
            if sub:
                p.setFont(small)
                p.setPen(QColor(theme.ACCENT if on_auction else theme.MUTED))
                p.drawText(QRectF(rect.x(), rect.y() + 13, rect.width(), 12), Qt.AlignCenter, sub)
        p.end()
