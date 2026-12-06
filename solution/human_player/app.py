#!/usr/bin/env python3
"""Spice Rush - human player console.

Play a house by hand: watch the live map, bid in the auction, set prices,
sign and cancel drill contracts, and follow the leaderboard.

    pip install -r requirements.txt
    python app.py --server http://HOST:8080 --api-key YOUR_HOUSE_KEY
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLineEdit, QMainWindow,
                               QMessageBox, QPlainTextEdit, QPushButton, QSplitter, QTabWidget, QVBoxLayout,
                               QWidget)

import theme
from api import ApiError, EventStream, GameClient
from mapview import MapView
from organizer import OrganizerDialog
from widgets import Bridge, Table, card, label, restyle

CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".spice_rush_human.json")
POLL_MS = 2000


def fmt(n):
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return "-"


def load_config():
    try:
        with open(CONFIG_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_config(cfg):
    try:
        # The admin secret is deliberately never written to disk.
        with open(CONFIG_PATH, "w") as f:
            json.dump({k: v for k, v in cfg.items() if k != "admin_secret"}, f, indent=2)
    except OSError:
        pass


class ConnectDialog(QDialog):
    def __init__(self, parent, server, api_key):
        super().__init__(parent)
        self.setWindowTitle("Connect to a Spice Rush server")
        self.setMinimumWidth(480)
        form = QFormLayout(self)
        self.e_server = QLineEdit(server)
        self.e_key = QLineEdit(api_key)
        self.e_server.setPlaceholderText("http://192.168.1.20:8080")
        form.addRow("Server URL", self.e_server)
        form.addRow("Your house API key", self.e_key)
        form.addRow(label("Each player needs a different key. The organizer hands them out.", "hint"))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Connect")
        buttons.button(QDialogButtonBox.Ok).setObjectName("primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        (self.e_key if server else self.e_server).setFocus()

    def values(self):
        server = self.e_server.text().strip()
        if server and not server.startswith(("http://", "https://")):
            server = "http://" + server
        return server, self.e_key.text().strip()


class App(QMainWindow):
    def __init__(self, server=None, api_key=None):
        super().__init__()
        self.cfg = load_config()
        self.bridge = Bridge()
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.client = None
        self.stream = None
        self.session = 0  # bumped on every (re)connect so stale callbacks are dropped
        self.organizer = None
        self._reset_state()
        self._build_ui()

        self.poll_timer = QTimer(self, interval=POLL_MS, timeout=self.poll)
        self.poll_timer.start()
        self.clock_timer = QTimer(self, interval=200, timeout=self._clock)
        self.clock_timer.start()

        server = server or self.cfg.get("server") or "http://localhost:8080"
        api_key = api_key or self.cfg.get("api_key") or ""
        if api_key:
            self.connect_to(server, api_key)
        else:
            QTimer.singleShot(150, lambda: self.ask_connect(server, api_key))

    # ------------------------------------------------------------------ state

    def _reset_state(self):
        self.team = None
        self.display_names = {}
        self.phase = "?"
        self.tick = 0
        self.last_tick_event = None
        self.balance = None
        self.rounds = {}          # roundId -> auction event
        self.market = {}          # storeId -> market store state (my stores)
        self.stores = {}          # storeId -> store from /game/state (all stores)
        self.store_zones = {}     # store name -> [zone names]
        self.store_caps = {}      # store name -> shelf capacity
        self.suppliers = []
        self.contracts = {}       # contractId -> contract (QUEUED/ACTIVE)
        self.zones = []           # latest zone-stats
        self.leaderboard = []
        self.settings = {}
        self.renewed = set()      # contract ids already auto-renewed
        self.announced = set()    # contract ids whose activation was logged
        self.polling = False
        self.finished_shown = False
        self.game_name = ""
        self.selected_round = None
        self.selected_store = None   # store NAME selected on the map / in tables
        self.map_id = "unset"
        self.map_has_geometry = False

    def name_of(self, team, you=True):
        if not team:
            return ""
        shown = self.display_names.get(team, team)
        return f"{shown} (you)" if you and team == self.team else shown

    def team_color(self, team):
        names = sorted(set(self.display_names) | {e.get("teamName") for e in self.leaderboard if e.get("teamName")})
        if team in names:
            return theme.TEAM_COLORS[names.index(team) % len(theme.TEAM_COLORS)]
        return theme.MUTED

    def my_store_ids(self):
        ids = {sid for sid, s in self.stores.items() if self.team and s.get("owner") == self.team}
        ids.update(self.market.keys())
        return sorted(ids)

    def store_name(self, sid):
        if sid in self.stores:
            return self.stores[sid].get("name", f"#{sid}")
        if sid in self.market:
            return self.market[sid].get("storeName", f"#{sid}")
        return f"#{sid}"

    def store_id(self, name):
        for sid, s in self.stores.items():
            if s.get("name") == name:
                return sid
        return None

    def store_price(self, sid):
        for p in (self.stores.get(sid) or {}).get("pricing") or []:
            if p.get("productCategory") == "PRODUCE":
                return p.get("price")
        return None

    def reservation_price(self):
        """Price at which tribes stop buying, assuming the default elasticity (k=3)."""
        prices = [s["pricePerUnit"] for s in self.suppliers if "pricePerUnit" in s]
        return 3 * sum(prices) / len(prices) if prices else None

    def open_rounds(self):
        return sorted((r for r in self.rounds.values() if r.get("status") == "OPEN"), key=lambda r: r.get("roundId"))

    def server_now(self):
        return self.client.server_now() if self.client else time.time()

    # --------------------------------------------------------------------- ui

    def _build_ui(self):
        self.setWindowTitle("Spice Rush - human player")
        self.resize(1500, 960)
        self.setMinimumSize(1120, 700)

        menu = self.menuBar().addMenu("Game")
        for text, slot in (("Connect...", lambda: self.ask_connect()), ("Set display name...", self.ask_display_name),
                           ("Fit map to window", lambda: self.map.mouseDoubleClickEvent(None))):
            action = QAction(text, self)
            action.triggered.connect(slot)
            menu.addAction(action)
        menu.addSeparator()
        action = QAction("Quit", self)
        action.triggered.connect(self.close)
        menu.addAction(action)
        action = QAction("Set up / start a game...", self)
        action.triggered.connect(self.open_organizer)
        self.menuBar().addMenu("Organizer").addAction(action)

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(12, 8, 12, 12)
        outer.setSpacing(8)

        # header
        head = QFrame()
        head.setObjectName("header")
        row = QHBoxLayout(head)
        row.setContentsMargins(16, 10, 16, 10)
        row.setSpacing(26)
        self.l_dot = label("●")
        self.l_house = label("Not connected", "house")
        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        name_row.addWidget(self.l_dot)
        name_row.addWidget(self.l_house)
        row.addLayout(name_row)
        self.l_phase = label("OFFLINE", "phase")
        row.addWidget(self.l_phase)
        self.stats = {}
        for key, caption in (("tick", "TICK"), ("cash", "CASH"), ("worth", "NET WORTH"), ("rank", "RANK"), ("outposts", "OUTPOSTS")):
            box = QVBoxLayout()
            box.setSpacing(0)
            box.addWidget(label(caption, "statLabel"))
            value = label("-", "stat")
            box.addWidget(value)
            self.stats[key] = value
            row.addLayout(box)
        row.addStretch(1)
        self.l_conn = label("○ offline")
        row.addWidget(self.l_conn)
        outer.addWidget(head)

        self.l_banner = label("", "banner")
        outer.addWidget(self.l_banner)

        split = QSplitter(Qt.Horizontal)
        outer.addWidget(split, 1)
        left = QSplitter(Qt.Vertical)
        split.addWidget(left)

        map_card, map_layout = card()
        map_layout.setContentsMargins(4, 4, 4, 4)
        self.map = MapView()
        self.map.storeClicked.connect(self.select_store)
        map_layout.addWidget(self.map)
        left.addWidget(map_card)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_auction(), "AUCTION")
        self.tabs.addTab(self._build_trading(), "TRADING")
        left.addWidget(self.tabs)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 2)
        left.setSizes([500, 370])

        split.addWidget(self._build_side())
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([1090, 410])

    def _build_auction(self):
        tab = QWidget()
        row = QHBoxLayout(tab)
        row.setContentsMargins(12, 12, 12, 12)
        row.setSpacing(14)

        panel = QVBoxLayout()
        panel.setSpacing(8)
        top = QHBoxLayout()
        names = QVBoxLayout()
        names.setSpacing(2)
        self.l_round_title = label("The auction has not started yet", "big", wrap=True)
        self.l_round_info = label("", "hint", wrap=True)
        names.addWidget(self.l_round_title)
        names.addWidget(self.l_round_info)
        top.addLayout(names, 1)
        self.l_countdown = label("", "countdown")
        top.addWidget(self.l_countdown, 0, Qt.AlignTop | Qt.AlignRight)
        panel.addLayout(top)

        bid_row = QHBoxLayout()
        self.e_bid = QLineEdit()
        self.e_bid.setPlaceholderText("Your bid")
        self.e_bid.returnPressed.connect(self.place_bid)
        self.b_bid = QPushButton("Place bid")
        self.b_bid.setObjectName("primary")
        self.b_bid.clicked.connect(lambda: self.place_bid())
        bid_row.addWidget(self.e_bid, 1)
        bid_row.addWidget(self.b_bid)
        panel.addLayout(bid_row)
        quick = QHBoxLayout()
        quick.addWidget(label("Outbid by", "hint"))
        self.quick_buttons = []
        for step in (100, 500, 1000, 5000):
            button = QPushButton(f"+{step:,}")
            button.setObjectName("quick")
            button.clicked.connect(lambda _=False, s=step: self.place_bid(raise_by=s))
            quick.addWidget(button)
            self.quick_buttons.append(button)
        panel.addLayout(quick)
        self.l_auction_me = label("", "hint", wrap=True)
        panel.addWidget(self.l_auction_me)
        panel.addStretch(1)
        holder = QWidget()
        holder.setLayout(panel)
        holder.setFixedWidth(330)
        row.addWidget(holder)

        self.t_rounds = Table([("OUTPOST", "l", None), ("SHELF", "r", 52), ("TRIBES SERVED", "l", None),
                               ("HIGH BID", "r", 76), ("LEADER / WINNER", "l", 140), ("LEFT", "r", 46), ("STATUS", "l", 66)])
        self.t_rounds.picked.connect(self._round_picked)
        row.addWidget(self.t_rounds, 1)
        return tab

    def _build_trading(self):
        tab = QWidget()
        row = QHBoxLayout(tab)
        row.setContentsMargins(12, 12, 12, 12)
        row.setSpacing(14)

        a = QVBoxLayout()
        a.setSpacing(6)
        a.addWidget(label("MY OUTPOSTS", "title"))
        self.t_stores = Table([("OUTPOST", "l", None), ("RATING", "r", 60), ("STOCK / SHELF", "r", 100), ("PRICE", "r", 58),
                               ("IN/TICK", "r", 62), ("REVENUE", "r", 72)], rows_visible=3)
        self.t_stores.picked.connect(self._my_store_picked)
        a.addWidget(self.t_stores, 2)
        price_row = QHBoxLayout()
        self.l_price_for = label("Select an outpost to set its price", "hint")
        self.e_price = QLineEdit()
        self.e_price.setFixedWidth(80)
        self.e_price.setPlaceholderText("Price")
        self.e_price.returnPressed.connect(self.set_price)
        self.b_price = QPushButton("Set price")
        self.b_price.setObjectName("primary")
        self.b_price.clicked.connect(self.set_price)
        price_row.addWidget(self.l_price_for, 1)
        price_row.addWidget(self.e_price)
        price_row.addWidget(self.b_price)
        a.addLayout(price_row)
        self.l_price_hint = label("", "hint", wrap=True)
        a.addWidget(self.l_price_hint)
        a.addWidget(label("MY CONTRACTS", "title"))
        self.t_contracts = Table([("#", "r", 44), ("DRILL", "l", None), ("OUTPOST", "l", None), ("UNITS", "r", 54),
                                  ("PRICE", "r", 50), ("STATUS", "l", 66), ("LEFT", "r", 44), ("REFUND", "r", 66)],
                                 rows_visible=3)
        a.addWidget(self.t_contracts, 3)
        buttons = QHBoxLayout()
        again = QPushButton("Sign again")
        again.setToolTip("Sign a new contract with the same terms as the selected one")
        again.clicked.connect(self.renew_selected)
        cancel = QPushButton("Cancel contract")
        cancel.setObjectName("danger")
        cancel.clicked.connect(self.cancel_selected)
        self.c_autorenew = QCheckBox("Auto-renew before they end")
        self.c_autorenew.setToolTip("One tick before an active contract ends, sign the same contract again\n"
                                    "so deliveries continue without a gap.")
        buttons.addWidget(again)
        buttons.addWidget(cancel)
        buttons.addWidget(self.c_autorenew)
        buttons.addStretch(1)
        a.addLayout(buttons)
        row.addLayout(a, 5)

        b = QVBoxLayout()
        b.setSpacing(6)
        b.addWidget(label("DRILLS (SUPPLIERS)", "title"))
        self.t_suppliers = Table([("DRILL", "l", None), ("PRICE", "r", 50), ("CAPACITY", "r", 72), ("FREE", "r", 52),
                                  ("BUYERS", "l", 96)], rows_visible=4)
        self.t_suppliers.picked.connect(self._supplier_picked)
        b.addWidget(self.t_suppliers, 3)
        b.addWidget(label("NEW CONTRACT", "title"))
        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(3)
        self.c_store = QComboBox()
        self.c_supplier = QComboBox()
        self.e_qty, self.e_offer, self.e_dur = QLineEdit(), QLineEdit(), QLineEdit()
        for col, (text, widget) in enumerate((("Outpost", self.c_store), ("Drill", self.c_supplier))):
            form.addWidget(label(text, "hint"), 0, col * 2, 1, 2)
            form.addWidget(widget, 1, col * 2, 1, 2)
        for col, (text, widget) in enumerate((("Units / tick", self.e_qty), ("Offer price", self.e_offer), ("Ticks", self.e_dur))):
            form.addWidget(label(text, "hint"), 2, col)
            form.addWidget(widget, 3, col)
            widget.textChanged.connect(self._update_cost)
            widget.returnPressed.connect(self.sign_contract)
        self.b_sign = QPushButton("Sign contract")
        self.b_sign.setObjectName("primary")
        self.b_sign.clicked.connect(self.sign_contract)
        form.addWidget(self.b_sign, 3, 3)
        self.c_supplier.activated.connect(self._supplier_combo_changed)
        self.c_store.activated.connect(self._update_cost)
        b.addLayout(form)
        self.l_cost = label("", "hint", wrap=True)
        self.l_cost.setMinimumHeight(34)
        b.addWidget(self.l_cost)
        row.addLayout(b, 4)
        self.store_choices, self.supplier_choices = [], []
        return tab

    def _build_side(self):
        side = QWidget()
        side.setMinimumWidth(380)
        col = QVBoxLayout(side)
        col.setContentsMargins(8, 0, 0, 0)
        col.setSpacing(8)

        frame, layout = card("SELECTED OUTPOST")
        self.l_detail = label("Click an outpost on the map.", wrap=True)
        self.l_detail.setTextFormat(Qt.RichText)
        self.l_detail.setMinimumHeight(118)
        self.l_detail.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        layout.addWidget(self.l_detail)
        col.addWidget(frame)

        frame, layout = card("LEADERBOARD")
        self.t_board = Table([("", "l", 26), ("HOUSE", "l", None), ("NET WORTH", "r", 82), ("CASH", "r", 72), ("OUTP.", "r", 46)],
                             rows_visible=6)
        layout.addWidget(self.t_board)
        col.addWidget(frame, 3)

        frame, layout = card("LOG")
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        layout.addWidget(self.log_view)
        col.addWidget(frame, 4)
        return side

    def log(self, text, kind=None):
        color = {"good": theme.GOOD, "bad": theme.BAD}.get(kind, theme.TEXT)
        stamp = time.strftime("%H:%M:%S")
        safe = text.replace("&", "&amp;").replace("<", "&lt;")
        self.log_view.appendHtml(f'<span style="color:{theme.MUTED}">{stamp}</span> <span style="color:{color}">{safe}</span>')
        bar = self.log_view.verticalScrollBar()
        bar.setValue(bar.maximum())

    # ------------------------------------------------------------- threading

    def call(self, fn, ok=None, err=None, what=None):
        """Run fn() off the UI thread; deliver the result back on it."""
        session = self.session

        def deliver(callback):
            def run():
                if session == self.session:
                    try:
                        callback()
                    except Exception as e:
                        self.log(f"internal error: {e!r}", "bad")
            self.bridge.fire.emit(run)

        def work():
            try:
                result = fn()
            except ApiError as e:
                # Bind e now: Python clears the name when the except block ends.
                deliver(lambda e=e: self._call_failed(e, err, what))
            except Exception as e:  # keep the UI alive on unexpected errors
                deliver(lambda e=e: self.log(f"{what or 'request'} failed: {e!r}", "bad"))
            else:
                if ok:
                    deliver(lambda: ok(result))

        self.pool.submit(work)

    def _call_failed(self, e, err, what):
        if err:
            err(e)
        elif what:
            self.log(f"{what} rejected - {e.message}", "bad")

    # ------------------------------------------------------------ connection

    def ask_connect(self, server=None, api_key=None):
        current = self.client
        dialog = ConnectDialog(
            self,
            server or (current.base_url if current else self.cfg.get("server", "http://localhost:8080")),
            api_key if api_key is not None else (current.api_key if current else self.cfg.get("api_key", "")))
        if dialog.exec() == QDialog.Accepted:
            server, key = dialog.values()
            if server and key:
                self.connect_to(server, key)

    def connect_to(self, server, api_key):
        if self.stream:
            self.stream.stop()
        self.session += 1
        self._reset_state()
        self.client = GameClient(server, api_key, admin_secret=self.cfg.get("admin_secret"))
        self.l_house.setText("Connecting...")
        self._set_conn("connecting", False)
        self.log(f"Connecting to {server}")
        self.call(self.client.me, ok=self._identified, err=self._connect_failed)

    def _connect_failed(self, e):
        self.l_house.setText("Not connected")
        self._set_conn("offline", False)
        self.log(f"Could not connect - {e.message}", "bad")
        if e.status == 401:
            hint = "The server did not accept that API key."
        elif e.status == 0:
            hint = "The server could not be reached. Check the URL and that the server is running."
        else:
            hint = str(e)
        QMessageBox.warning(self, "Could not connect", hint)
        self.ask_connect()

    def _identified(self, me):
        self.team = me.get("teamName")
        self.display_names[self.team] = me.get("displayName") or self.team
        self.balance = me.get("balance")
        self.cfg.update(server=self.client.base_url, api_key=self.client.api_key)
        save_config(self.cfg)
        self.log(f"Identified as {self.name_of(self.team, you=False)}", "good")
        session, bridge = self.session, self.bridge

        def forward(fn):
            def run():
                if session == self.session:
                    fn()
            bridge.fire.emit(run)

        self.stream = EventStream(
            self.client,
            on_event=lambda name, data: forward(lambda: self.on_event(name, data)),
            on_status=lambda text, ok: forward(lambda: self._set_conn(text, ok)),
        )
        self.stream.start()
        self.poll()
        self.render_all()

    def _set_conn(self, text, ok):
        self.l_conn.setText(("● " if ok else "○ ") + text)
        self.l_conn.setStyleSheet(f"color: {theme.GOOD if ok else theme.BAD};")

    def ask_display_name(self):
        if not self.client or not self.team:
            return
        name, accepted = QInputDialog.getText(self, "Display name", "Name shown to other players (lobby only):",
                                              text=self.display_names.get(self.team, ""))
        name = name.strip()
        if accepted and name:
            def done(_):
                self.display_names[self.team] = name
                self.log(f"Display name set to {name}", "good")
                self.render_all()
            self.call(lambda: self.client.set_display_name(name), ok=done, what="Display name")

    def open_organizer(self):
        if not self.client:
            QMessageBox.information(self, "Organizer", "Connect to a server first.")
            return
        if self.organizer is None:
            self.organizer = OrganizerDialog(self)
            self.organizer.finished.connect(lambda _: setattr(self, "organizer", None))
        self.organizer.show()
        self.organizer.raise_()

    def closeEvent(self, event):
        self.session += 1
        if self.stream:
            self.stream.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
        event.accept()

    # --------------------------------------------------------------- polling

    def poll(self):
        """Refresh the REST-only data (phase, owners, prices, balance, drills)."""
        if not self.client or not self.team or self.polling:
            return
        self.polling = True
        client = self.client

        def fetch():
            # /teams/me also keeps us marked as identified when a new lobby opens.
            return client.me(), client.game_state(), client.suppliers()

        def done(result):
            self.polling = False
            me, state, suppliers = result
            self.balance = me.get("balance", self.balance)
            if me.get("displayName"):
                self.display_names[self.team] = me["displayName"]
            self._apply_state(state)
            self.suppliers = suppliers or []
            self.render_all()

        def failed(e):
            self.polling = False

        self.call(fetch, ok=done, err=failed)

    def _apply_state(self, state):
        self.display_names.update(state.get("teamDisplayNames") or {})
        self.settings = state.get("auctionSettings") or {}
        self.game_name = state.get("gameName") or ""
        self.stores = {s["id"]: s for s in state.get("stores") or []}
        self._set_phase(state.get("phase") or "?", state.get("tick") or 0)
        if state.get("mapId") != self.map_id:
            self.map_id = state.get("mapId")
            self._load_map()

    def _load_map(self):
        def done(data):
            self.map_has_geometry = bool(data)
            self.map.set_geometry(data, fallback_zones=self.zones)
            self.store_zones.update(self.map.store_zones())
            for name, capacity in self.map.store_capacities().items():
                self.store_caps.setdefault(name, capacity)
            self._fetch_missing_capacities()
            self.render_all()
        self.call(self.client.map_geometry, ok=done, err=lambda e: done(None))

    def _fetch_missing_capacities(self):
        """Shelf sizes otherwise only arrive when an outpost is auctioned or owned by us.

        Ask the server for any the map geometry did not provide (maps without
        geometry, or a client started after the auction).
        """
        missing = [(sid, s.get("name")) for sid, s in self.stores.items() if not self.store_caps.get(s.get("name"))]
        if not missing:
            return
        client = self.client

        def fetch():
            found = {}
            for sid, name in missing:
                try:
                    capacity = (client.store(sid) or {}).get("shelfCapacity")
                except ApiError:
                    continue
                if capacity:
                    found[name] = capacity
            return found

        def done(found):
            for name, capacity in found.items():
                self.store_caps.setdefault(name, capacity)
            self.render_all()

        self.call(fetch, ok=done)

    def _set_phase(self, phase, tick):
        self.tick = tick
        if phase == self.phase:
            return
        previous, self.phase = self.phase, phase
        if phase == "LOBBY" or (phase == "AUCTION" and previous in ("FINISHED", "PLAYING")):
            # A fresh lobby means a new game. If the lobby was too short for us
            # to see it, the jump straight to AUCTION means the same.
            self._new_game()
        if previous != "?":
            self.log(f"Phase is now {phase}", "good")
        if phase in ("LOBBY", "AUCTION"):
            self.tabs.setCurrentIndex(0)
        elif phase == "PLAYING":
            self.tabs.setCurrentIndex(1)
        elif phase == "FINISHED" and previous in ("PLAYING", "AUCTION") and not self.finished_shown:
            self.finished_shown = True
            QTimer.singleShot(700, self._show_final)

    def _new_game(self):
        """Forget everything that belonged to the previous game."""
        # Rounds still OPEN already belong to the new game's auction.
        self.rounds = {rid: r for rid, r in self.rounds.items() if r.get("status") == "OPEN"}
        self.contracts.clear()
        self.market.clear()
        self.renewed.clear()
        self.announced.clear()
        self.leaderboard = []
        # The last zone-stats still names the old owners and ratings; drop them
        # but keep the tribe/outpost layout for the schematic map.
        for zone in self.zones:
            for store in zone.get("stores") or []:
                store.pop("ownerTeam", None)
                store.pop("rating", None)
        self.finished_shown = False
        self.last_tick_event = None
        if self.selected_round not in self.rounds:
            self.selected_round = None

    def _show_final(self):
        if not self.leaderboard:
            return
        lines = [f"{i}. {self.name_of(e['teamName'])} - {fmt(e['score'])}" for i, e in enumerate(self.leaderboard, 1)]
        QMessageBox.information(self, "Game finished", "Final net worth:\n\n" + "\n".join(lines))

    # ---------------------------------------------------------------- events

    def on_event(self, name, data):
        if name == "tick":
            self.leaderboard = data.get("leaderboard") or []
            for entry in self.leaderboard:
                if entry.get("teamName") == self.team:
                    self.balance = entry.get("balance", self.balance)
            new_tick = data.get("tick", self.tick)
            # Compare with the last tick EVENT: the poll may already have moved self.tick.
            advanced = new_tick != self.last_tick_event
            self.last_tick_event = new_tick
            self._set_phase(data.get("phase") or self.phase, new_tick)
            if advanced and self.phase == "PLAYING":
                self._auto_renew()
                self.poll()
            self.render_all()
        elif name == "auction":
            self._on_auction(data)
        elif name == "market":
            self.market = {s["storeId"]: s for s in data.get("stores") or []}
            for s in self.market.values():
                self.store_caps[s.get("storeName")] = s.get("shelfCapacity")
            self.render_all()
        elif name == "contracts":
            self._on_contracts(data)
        elif name == "zone-stats":
            first = not self.zones
            self.zones = data.get("zones") or []
            for z in self.zones:
                for s in z.get("stores") or []:
                    zones = self.store_zones.setdefault(s.get("storeName"), [])
                    if z.get("zoneName") not in zones:
                        zones.append(z.get("zoneName"))
            if first and not self.map_has_geometry and self.map_id != "unset":
                self.map.set_geometry(None, fallback_zones=self.zones)
            self.render_map()

    def _on_auction(self, ev):
        rid = ev.get("roundId")
        if self.phase == "FINISHED" and ev.get("status") == "OPEN":
            # A round opening after a finished game is the next game's auction.
            self._set_phase("AUCTION", 0)
        old = self.rounds.get(rid)
        self.rounds[rid] = ev
        name = ev.get("storeName")
        self.store_caps[name] = ev.get("shelfCapacity")
        if ev.get("zoneNames"):
            self.store_zones[name] = list(ev["zoneNames"])
        if self.phase in ("LOBBY", "?"):
            self._set_phase("AUCTION", self.tick)
        if ev.get("status") == "OPEN":
            if old is None:
                self.log(f"Auction opened: {name} (shelf {ev.get('shelfCapacity')})")
            elif old.get("currentLeader") != ev.get("currentLeader") or old.get("currentHighBid") != ev.get("currentHighBid"):
                leader = ev.get("currentLeader")
                if leader and leader != self.team and old.get("currentLeader") == self.team:
                    self.log(f"You were outbid on {name}: {self.name_of(leader)} bid {fmt(ev.get('currentHighBid'))}", "bad")
                    QApplication.beep()
        elif old is None or old.get("status") != "CLOSED":
            leader, outcome = ev.get("currentLeader"), ev.get("winOutcome")
            if outcome in ("NO_BIDS", "NO_WINNER") or not leader:
                self.log(f"Auction closed: {name} stays unowned")
            elif outcome == "FALLBACK":
                self.log(f"Auction closed: {name} went to a lower bidder (the top bidder could not pay or hit the outpost cap)")
            elif leader == self.team:
                self.log(f"You won {name} for {fmt(ev.get('currentHighBid'))}", "good")
            else:
                self.log(f"Auction closed: {name} to {self.name_of(leader)} for {fmt(ev.get('currentHighBid'))}")
            self.poll()
        self.render_auction()
        self.render_map()

    def _on_contracts(self, data):
        current = {c["contractId"]: c for c in data.get("contracts") or []}
        for cid, c in current.items():
            if c.get("status") == "ACTIVE" and cid not in self.announced:
                self.announced.add(cid)
                self.log(f"Contract #{cid} is active: {c.get('quantityPerTick')}/tick to {self.store_name(c.get('storeId'))}", "good")
        for cid in data.get("expired") or []:
            if cid in self.contracts:
                self.log(f"Contract #{cid} ended")
        self.contracts = current
        self.render_trading()

    # ------------------------------------------------------------- selection

    def select_store(self, name):
        """An outpost was picked on the map or in a table: sync everything to it."""
        self.selected_store = name
        open_round = next((r for r in self.open_rounds() if r.get("storeName") == name), None)
        if open_round:
            self.selected_round = open_round["roundId"]
            self.t_rounds.select_key(self.selected_round)
            if self.phase == "AUCTION":
                self.tabs.setCurrentIndex(0)
                self.e_bid.setFocus()
        sid = self.store_id(name)
        if sid in self.my_store_ids():
            self.t_stores.select_key(sid)
            self._my_store_picked(sid, from_map=True)
        self.render_auction()
        self.render_map()
        self.render_detail()

    def _round_picked(self, rid):
        self.selected_round = rid
        self.selected_store = (self.rounds.get(rid) or {}).get("storeName")
        self.render_auction()
        self.render_map()
        self.render_detail()

    def _my_store_picked(self, sid, from_map=False):
        self.l_price_for.setText(f"Price at {self.store_name(sid)}")
        if not self.e_price.hasFocus():
            price = self.store_price(sid)
            self.e_price.setText("" if price is None else str(price))
        if sid in self.store_choices:
            self.c_store.setCurrentIndex(self.store_choices.index(sid))
            self._update_cost()
        if not from_map:
            self.selected_store = self.store_name(sid)
            self.render_map()
            self.render_detail()

    def _supplier_picked(self, supplier_id):
        if supplier_id in self.supplier_choices:
            self.c_supplier.setCurrentIndex(self.supplier_choices.index(supplier_id))
            self._supplier_combo_changed()

    def _supplier_combo_changed(self, *_):
        index = self.c_supplier.currentIndex()
        if 0 <= index < len(self.suppliers):
            self.e_offer.setText(str(self.suppliers[index].get("pricePerUnit", "")))
        self._update_cost()

    # --------------------------------------------------------------- actions

    def place_bid(self, raise_by=None):
        if not self.client:
            return
        rnd = self.rounds.get(self.selected_round)
        if not rnd or rnd.get("status") != "OPEN":
            self.log("No open auction round is selected", "bad")
            return
        if raise_by is not None:
            amount = int(rnd.get("currentHighBid") or 0) + raise_by
        else:
            try:
                amount = int(self.e_bid.text().replace(",", "").replace(" ", ""))
            except ValueError:
                self.log("Enter your bid as a whole number", "bad")
                return
        rid, name = rnd["roundId"], rnd.get("storeName")

        def done(_):
            self.log(f"Bid {fmt(amount)} on {name} accepted", "good")
            self.e_bid.clear()

        self.call(lambda: self.client.bid(rid, amount), ok=done, what=f"Bid {fmt(amount)} on {name}")

    def set_price(self):
        sid = self.t_stores.selected_key()
        if sid is None:
            self.log("Select one of your outposts first", "bad")
            return
        try:
            price = int(self.e_price.text().strip())
        except ValueError:
            self.log("Enter the price as a whole number", "bad")
            return
        name = self.store_name(sid)

        def done(_):
            self.log(f"Price at {name} set to {price}", "good")
            store = self.stores.get(sid)
            if store is not None:
                store["pricing"] = [{"productCategory": "PRODUCE", "qualityTier": "STANDARD", "price": price}]
            self.render_all()

        self.call(lambda: self.client.set_price(sid, price), ok=done, what=f"Price {price} at {name}")

    def _form_values(self):
        si, pi = self.c_store.currentIndex(), self.c_supplier.currentIndex()
        if si < 0 or pi < 0:
            return None
        try:
            return (self.supplier_choices[pi], self.store_choices[si],
                    int(self.e_qty.text()), int(self.e_offer.text()), int(self.e_dur.text()))
        except (ValueError, IndexError):
            return None

    def sign_contract(self):
        values = self._form_values()
        if values is None:
            self.log("Pick an outpost and a drill, then enter units, price and ticks as whole numbers", "bad")
            return
        self._submit_contract(*values)

    def _submit_contract(self, supplier_id, store_id, qty, price, duration, note=""):
        cost = qty * price * duration
        text = f"Contract {qty}/tick at {price} for {duration} ticks to {self.store_name(store_id)}"

        def done(_):
            self.log(f"{text} signed{note}, paid {fmt(cost)}", "good")
            self.poll()

        self.call(lambda: self.client.sign_contract(supplier_id, store_id, qty, price, duration),
                  ok=done, what=text + note)

    def renew_selected(self):
        c = self.contracts.get(self.t_contracts.selected_key())
        if not c:
            self.log("Select a contract first", "bad")
            return
        self._submit_contract(c["supplierId"], c["storeId"], c["quantityPerTick"], c["offeredPrice"], c["durationTicks"])

    def cancel_selected(self):
        c = self.contracts.get(self.t_contracts.selected_key())
        if not c:
            self.log("Select a contract first", "bad")
            return
        cid = c["contractId"]
        answer = QMessageBox.question(
            self, "Cancel contract",
            f"Cancel contract #{cid}?\n\nEstimated refund: {fmt(self.refund_value(c))} (20% penalty by default).")
        if answer != QMessageBox.Yes:
            return

        def done(_):
            self.log(f"Contract #{cid} cancelled", "good")
            self.poll()

        self.call(lambda: self.client.cancel_contract(cid), ok=done, what=f"Cancel contract #{cid}")

    def refund_value(self, c):
        """Refund estimate using the default 20% cancellation penalty."""
        duration = c.get("durationTicks") or 0
        if c.get("status") == "ACTIVE" and c.get("startTick") is not None:
            remaining = max(0, duration - (self.tick - c["startTick"]))
        else:
            remaining = duration if self.tick < (c.get("endTick") or 0) else 0
        cost = (c.get("offeredPrice") or 0) * (c.get("quantityPerTick") or 0) * remaining
        return cost - cost * 20 // 100

    def _auto_renew(self):
        if not self.c_autorenew.isChecked():
            return
        for cid, c in list(self.contracts.items()):
            # Signed now, the copy activates on the old one's last tick and
            # delivers from the tick after, so supply does not skip a beat.
            if c.get("status") == "ACTIVE" and c.get("endTick", 0) - self.tick <= 1 and cid not in self.renewed:
                self.renewed.add(cid)
                self._submit_contract(c["supplierId"], c["storeId"], c["quantityPerTick"],
                                      c["offeredPrice"], c["durationTicks"], note=f" (auto-renew of #{cid})")

    # ------------------------------------------------------------- rendering

    def render_all(self):
        self.render_header()
        self.render_auction()
        self.render_trading()
        self.render_board()
        self.render_map()
        self.render_detail()

    def render_header(self):
        if not self.team:
            return
        self.l_house.setText(self.name_of(self.team, you=False))
        self.l_dot.setStyleSheet(f"color: {self.team_color(self.team)}; font-size: 16pt;")
        self.l_phase.setText(self.phase)
        self.stats["tick"].setText(str(self.tick) if self.phase in ("PLAYING", "FINISHED") else "-")
        self.stats["cash"].setText(fmt(self.balance))
        worth, rank = "-", "-"
        for position, entry in enumerate(self.leaderboard, 1):
            if entry.get("teamName") == self.team:
                worth, rank = fmt(entry.get("score")), f"{position} / {len(self.leaderboard)}"
        self.stats["worth"].setText(worth)
        self.stats["rank"].setText(rank)
        cap = self.settings.get("maxStoresPerTeam")
        self.stats["outposts"].setText(f"{len(self.my_store_ids())}" + (f" / {cap}" if cap else ""))
        text, warn = self._banner()
        self.l_banner.setText(text)
        restyle(self.l_banner, "bannerWarn" if warn else "banner")

    def _banner(self):
        mine = self.my_store_ids()
        game = f"{self.game_name}:  " if self.game_name else ""
        if self.phase == "LOBBY":
            return game + "Waiting in the lobby. The organizer starts the auction once everyone is connected.", False
        if self.phase == "AUCTION":
            return game + "Auction - each outpost is sold once. Keep cash back: you need it to buy spice afterwards.", False
        if self.phase == "PLAYING":
            if not mine:
                return game + "You own no outposts this game, so there is nothing to trade. You can still watch.", False
            unpriced = [self.store_name(s) for s in mine if self.store_price(s) is None]
            if unpriced:
                return "Set a price at " + ", ".join(unpriced) + " - spice with no price is given away for free!", True
            unsupplied = [self.store_name(s) for s in mine
                          if not any(c.get("storeId") == s for c in self.contracts.values())]
            if unsupplied:
                return "No contract is supplying " + ", ".join(unsupplied) + " - empty shelves lower the rating.", True
            return game + "Trading. Keep shelves stocked and prices competitive.", False
        if self.phase == "FINISHED":
            return game + "Game finished. Wait for the organizer to open the next lobby.", False
        return "", False

    def render_auction(self):
        now = self.server_now()
        ordered = sorted(self.rounds.values(), key=lambda r: (r.get("status") != "OPEN",
                         r.get("roundId", 0) if r.get("status") == "OPEN" else -r.get("roundId", 0)))
        rows = []
        for r in ordered:
            is_open, leader = r.get("status") == "OPEN", r.get("currentLeader")
            if is_open:
                left = f"{max(0.0, r.get('endsAtEpochMs', 0) / 1000 - now):.0f}s"
                status = ("OPEN", theme.ACCENT)
            else:
                left = ""
                status = {"NO_BIDS": "no bids", "NO_WINNER": "no winner", "FALLBACK": "sold*"}.get(r.get("winOutcome"), "sold")
            color = theme.GOOD if leader and leader == self.team else (None if is_open else theme.MUTED)
            rows.append((r["roundId"], [
                r.get("storeName"), r.get("shelfCapacity"), ", ".join(r.get("zoneNames") or []),
                fmt(r.get("currentHighBid")) if r.get("currentHighBid") else "-",
                self.name_of(leader) or "-", left, status], color))
        self.t_rounds.set_rows(rows)

        opens = self.open_rounds()
        current = self.rounds.get(self.selected_round)
        if (not current or current.get("status") != "OPEN") and opens:
            current = opens[0]
            self.selected_round = current["roundId"]
            self.selected_store = current.get("storeName")
        if current and current.get("status") == "OPEN":
            self.t_rounds.select_key(self.selected_round)
            left = max(0.0, current.get("endsAtEpochMs", 0) / 1000 - now)
            self.l_round_title.setText(f"{current.get('storeName')}")
            high, leader = current.get("currentHighBid") or 0, current.get("currentLeader")
            lead = "No bids yet" if not leader else f"High bid {fmt(high)} by {self.name_of(leader)}"
            zones = ", ".join(current.get("zoneNames") or []) or "?"
            self.l_round_info.setText(f"Shelf {current.get('shelfCapacity')}  -  serves {zones}\n{lead}")
            self.l_countdown.setText(f"{left:.0f}s")
            leading = leader == self.team
            self.b_bid.setText("You lead" if leading else "Place bid")
        else:
            self.l_round_title.setText({"AUCTION": "Waiting for the next outpost...",
                                        "LOBBY": "The auction has not started yet"}.get(self.phase, "The auction is over"))
            self.l_round_info.setText("")
            self.l_countdown.setText("")
            leading = False
            self.b_bid.setText("Place bid")
        can_bid = bool(current and current.get("status") == "OPEN" and not leading)
        for button in [self.b_bid] + self.quick_buttons:
            button.setEnabled(can_bid)
        cap = self.settings.get("maxStoresPerTeam")
        parts = [f"You own {len(self.my_store_ids())}" + (f" of at most {cap} outposts" if cap else " outposts")]
        if self.settings.get("roundDurationSeconds"):
            parts.append(f"{self.settings['roundDurationSeconds']} s per round")
        parts.append("a bid must beat the high bid, and you cannot raise your own leading bid")
        if len(opens) > 1:
            parts.append(f"{len(opens)} outposts are open at once - click one on the map or in the table")
        self.l_auction_me.setText("  -  ".join(parts))

    def render_trading(self):
        ids = self.my_store_ids()
        rows = []
        for sid in ids:
            store, market = self.stores.get(sid) or {}, self.market.get(sid) or {}
            name = self.store_name(sid)
            cap = market.get("shelfCapacity") or self.store_caps.get(name)
            used = market.get("usedShelfSpace")
            rating = market.get("rating", store.get("rating"))
            price = self.store_price(sid)
            incoming = sum(c.get("quantityPerTick", 0) for c in self.contracts.values()
                           if c.get("storeId") == sid and c.get("status") == "ACTIVE")
            fin = store.get("financials") or {}
            empty = used == 0 and self.phase == "PLAYING"
            rows.append((sid, [
                name, f"{rating:.2f}" if rating is not None else "-",
                (f"{fmt(used) if used is not None else '-'} / {fmt(cap) if cap else '?'}", theme.BAD if empty else None),
                (price, None) if price is not None else ("NOT SET", theme.BAD),
                (fmt(incoming), None if incoming or self.phase != "PLAYING" else theme.BAD),
                fmt(fin.get("recentRevenue")) if fin else "-"], None))
        self.t_stores.set_rows(rows)
        if ids and self.t_stores.selected_key() is None:
            self.t_stores.select_key(ids[0])
            self._my_store_picked(ids[0], from_map=True)

        rows = []
        for s in self.suppliers:
            capacity, used = s.get("capacityPerTick", 0), s.get("usedCapacity", 0)
            buyers = ", ".join(self.name_of(t, you=False) for t in s.get("activeTeams") or [])
            rows.append((s["id"], [s.get("name"), s.get("pricePerUnit"), fmt(capacity),
                                   (fmt(capacity - used), theme.BAD if capacity - used <= 0 else None), buyers], None))
        self.t_suppliers.set_rows(rows)

        if ids != self.store_choices:
            current = self.store_choices[self.c_store.currentIndex()] if 0 <= self.c_store.currentIndex() < len(self.store_choices) else None
            self.store_choices = ids
            self.c_store.clear()
            self.c_store.addItems([self.store_name(s) for s in ids])
            if current in ids:
                self.c_store.setCurrentIndex(ids.index(current))
        supplier_ids = [s["id"] for s in self.suppliers]
        if supplier_ids != self.supplier_choices:
            self.supplier_choices = supplier_ids
            self.c_supplier.clear()
            self.c_supplier.addItems([f"{s.get('name')}  ({s.get('pricePerUnit')})" for s in self.suppliers])
            self.c_supplier.setCurrentIndex(-1)

        rows = []
        for cid in sorted(self.contracts):
            c = self.contracts[cid]
            active = c.get("status") == "ACTIVE"
            left = max(0, (c.get("endTick") or 0) - self.tick)
            rows.append((cid, [
                cid, c.get("supplierName"), self.store_name(c.get("storeId")), fmt(c.get("quantityPerTick")),
                c.get("offeredPrice"), (c.get("status"), theme.GOOD if active else theme.ACCENT),
                (left, theme.BAD if left <= 1 else None), fmt(self.refund_value(c))], None))
        self.t_contracts.set_rows(rows)

        reservation = self.reservation_price()
        if reservation:
            self.l_price_hint.setText(f"Tribes stop buying near {reservation:.0f}; revenue peaks near "
                                      f"{reservation / 2:.0f} (with default demand settings).")
        trading = self.phase == "PLAYING" and bool(ids)
        self.b_sign.setEnabled(trading)
        self.b_price.setEnabled(bool(ids) and self.phase in ("AUCTION", "PLAYING"))
        self._update_cost()

    def _update_cost(self, *_):
        values = self._form_values()
        if values is None:
            self.l_cost.setText("The full cost (units x price x ticks) is paid up front. "
                                "Deliveries start two ticks after signing; a contract of N ticks delivers N-1 times.")
            return
        supplier_id, store_id, qty, price, duration = values
        cost = qty * price * duration
        notes = [f"Total cost {fmt(cost)}, paid now"]
        if self.balance is not None and cost > self.balance:
            notes.append("MORE THAN YOUR CASH")
        name = self.store_name(store_id)
        cap = (self.market.get(store_id) or {}).get("shelfCapacity") or self.store_caps.get(name)
        if cap and qty > cap:
            notes.append(f"more than the shelf holds ({cap}) - overflow is thrown away")
        supplier = next((s for s in self.suppliers if s["id"] == supplier_id), None)
        if supplier:
            free = supplier.get("capacityPerTick", 0) - supplier.get("usedCapacity", 0)
            if price < supplier.get("pricePerUnit", 0):
                notes.append(f"below the list price ({supplier['pricePerUnit']}) - will be rejected")
            if qty > free:
                notes.append(f"only {free} free at this drill - the contract will wait in the queue")
        if duration == 1:
            notes.append("a 1-tick contract never delivers")
        self.l_cost.setText("  -  ".join(notes))

    def render_board(self):
        owned = {}
        for s in self.stores.values():
            if s.get("owner"):
                owned[s["owner"]] = owned.get(s["owner"], 0) + 1
        entries = self.leaderboard or [{"teamName": t} for t in sorted(self.display_names)]
        rows = []
        for entry in entries:
            team = entry.get("teamName")
            text = self.name_of(team)
            if entry.get("classificationStatus"):
                text += f" [{entry['classificationStatus']}]"
            rows.append((team, [("●", self.team_color(team)), text, fmt(entry.get("score")), fmt(entry.get("balance")),
                                owned.get(team, 0)], theme.ACCENT if team == self.team else None))
        self.t_board.set_rows(rows)

    def map_live(self):
        """Per-outpost live info for the map, keyed by outpost name."""
        now = self.server_now()
        live = {}
        for sid, s in self.stores.items():
            name, owner = s.get("name"), s.get("owner")
            market = self.market.get(sid) or {}
            mine = bool(owner) and owner == self.team
            capacity = market.get("shelfCapacity") or self.store_caps.get(name)
            stock = market.get("usedShelfSpace")
            live[name] = {
                "owner": owner, "owner_label": self.name_of(owner), "mine": mine,
                "color": self.team_color(owner) if owner else None,
                "rating": market.get("rating", s.get("rating")), "capacity": capacity,
                "price": self.store_price(sid), "stock": stock,
                "stock_frac": (stock / capacity) if mine and capacity and stock is not None and self.phase == "PLAYING" else None,
            }
        for z in self.zones:  # zone-stats ratings are fresher than the polled state
            for s in z.get("stores") or []:
                info = live.setdefault(s.get("storeName"), {})
                if s.get("rating") is not None:
                    info["rating"] = s["rating"]
                if s.get("ownerTeam") and not info.get("owner"):
                    info.update(owner=s["ownerTeam"], owner_label=self.name_of(s["ownerTeam"]),
                                color=self.team_color(s["ownerTeam"]), mine=s["ownerTeam"] == self.team)
        for r in self.open_rounds():
            info = live.setdefault(r.get("storeName"), {})
            info["auction"] = {"bid": r.get("currentHighBid") or 0, "leading": r.get("currentLeader") == self.team,
                               "left": r.get("endsAtEpochMs", 0) / 1000 - now}
            info.setdefault("capacity", r.get("shelfCapacity"))
        return live

    def render_map(self):
        self.map.set_live(self.map_live(), self.selected_store)

    def render_detail(self):
        name = self.selected_store
        if not name:
            self.l_detail.setText(f'<span style="color:{theme.MUTED}">Click an outpost on the map.<br><br>'
                                  "Drag to pan, scroll to zoom, double-click to fit.</span>")
            return
        info = self.map.live.get(name) or {}
        zones = ", ".join(self.store_zones.get(name) or []) or "?"
        capacity = info.get("capacity")
        muted = f'style="color:{theme.MUTED}"'
        lines = [f'<span style="font-size:13pt;font-weight:700">{name}</span>',
                 f"<span {muted}>Serves</span> {zones}",
                 f"<span {muted}>Shelf</span> {fmt(capacity) if capacity else '?'}"
                 + (f" &nbsp; <span {muted}>Rating</span> {info['rating']:.2f}" if info.get("rating") is not None else "")]
        if info.get("owner"):
            lines.append(f'<span {muted}>Owner</span> <span style="color:{info.get("color")}">●</span> {info.get("owner_label")}')
        else:
            lines.append(f"<span {muted}>Owner</span> nobody")
        if info.get("mine"):
            price = info.get("price")
            lines.append(f"<span {muted}>Stock</span> {fmt(info.get('stock')) if info.get('stock') is not None else '-'}"
                         f" &nbsp; <span {muted}>Price</span> " + (str(price) if price is not None else f'<span style="color:{theme.BAD}">not set</span>'))
        auction = info.get("auction")
        if auction:
            state = "you lead" if auction["leading"] else (f"high bid {fmt(auction['bid'])}" if auction["bid"] else "no bids yet")
            lines.append(f'<span style="color:{theme.ACCENT};font-weight:700">On auction</span> - {state}, {max(0, auction["left"]):.0f}s left')
        self.l_detail.setText("<br>".join(lines))

    def _clock(self):
        """Keep auction countdowns and the pulsing markers moving between server events."""
        if self.phase == "AUCTION" and self.open_rounds():
            self.render_auction()
            self.render_map()
            self.render_detail()


def main():
    parser = argparse.ArgumentParser(description="Spice Rush human player console")
    parser.add_argument("--server", help="game server URL, e.g. http://192.168.1.20:8080")
    parser.add_argument("--api-key", help="your house API key")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(theme.STYLESHEET)
    window = App(args.server, args.api_key)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
