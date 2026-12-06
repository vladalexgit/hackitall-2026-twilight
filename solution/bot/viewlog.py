#!/usr/bin/env python3
"""Turn the bot's per-tick logs into one HTML page of charts.

    python bot.py ... --log-dir logs            # or arena.py, or ../sim/harness.py --log-dir logs
    python viewlog.py logs                      # writes logs/report.html
    python viewlog.py logs/Arena_01*.jsonl -o one-house.html

One section per house and game: what it won and paid, its final score, and for
each outpost the price, rating, stock and sales, and discount level over the
game. Standard library only; the page has no scripts and opens offline.
"""

import argparse
import glob
import html
import json
import os

COLOURS = ["#2563eb", "#d97706", "#059669", "#dc2626"]


def games(path):
    """Split one log file into games: a game ends at its 'finished' record or when the tick goes back."""
    current, last_tick = [], 0
    for line in open(path):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if current and row.get("tick", 0) < last_tick - 1:
            yield current
            current = []
        current.append(row)
        last_tick = row.get("tick", 0)
        if row.get("kind") == "finished":
            yield current
            current, last_tick = [], 0
    if current:
        yield current


def chart(title, series, width=420, height=150, top=None):
    """series: [(label, [(tick, value)])]. Returns an SVG line chart."""
    points = [(x, y) for _, data in series for x, y in data if y is not None]
    if not points:
        return ""
    x0, x1 = min(x for x, _ in points), max(x for x, _ in points)
    low = min(0.0, min(y for _, y in points))
    high = max(y for _, y in points)
    if top is not None:
        high = min(high, top)
    high = high if high > low else low + 1
    left, right, up, down = 44, 8, 22, 18

    def place(x, y):
        px = left + (x - x0) / max(1, x1 - x0) * (width - left - right)
        py = up + (1 - (min(y, high) - low) / (high - low)) * (height - up - down)
        return f"{px:.1f},{py:.1f}"

    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
             f'<text x="{left}" y="13" class="t">{html.escape(title)}</text>']
    for share in (0, 0.5, 1):
        value = low + share * (high - low)
        y = up + (1 - share) * (height - up - down)
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" class="g"/>'
                     f'<text x="{left - 4}" y="{y + 3:.1f}" class="a" text-anchor="end">{value:,.4g}</text>')
    parts.append(f'<text x="{left}" y="{height - 4}" class="a">tick {x0}</text>'
                 f'<text x="{width - right}" y="{height - 4}" class="a" text-anchor="end">{x1}</text>')
    legend = left + 150
    for index, (label, data) in enumerate(series):
        data = [(x, y) for x, y in data if y is not None]
        if not data:
            continue
        colour = COLOURS[index % len(COLOURS)]
        parts.append(f'<polyline fill="none" stroke="{colour}" stroke-width="1.3" '
                     f'points="{" ".join(place(x, y) for x, y in data)}"/>')
        parts.append(f'<text x="{legend}" y="13" class="a" fill="{colour}">{html.escape(label)}</text>')
        legend += 7 * len(label) + 12
    parts.append("</svg>")
    return "".join(parts)


def section(name, number, rows):
    stores, won, contracts, cancels, finished, slowest = {}, [], [], 0, None, 0
    for row in rows:
        kind = row.get("kind")
        if kind == "store":
            stores.setdefault(row["store"], []).append(row)
        elif kind == "won":
            won.append(row)
        elif kind == "contract":
            contracts.append(row)
        elif kind == "cancel":
            cancels += 1
        elif kind == "finished":
            finished = row
        elif kind == "step":
            slowest = max(slowest, row.get("ms", 0))
    out = [f"<h2>{html.escape(name)} &middot; game {number}</h2><p>"]
    if finished:
        out.append(f"<b>score {finished.get('score'):,}</b>, place {finished.get('place')} of {finished.get('teams')}. ")
    else:
        out.append("<b>game not finished in this log.</b> ")
    out.append("Won: " + (", ".join(f"{html.escape(w['store'])} for {w.get('paid') or 0:,}" for w in won) or "nothing")
               + ". ")
    if contracts:
        ticks = sum(c["ticks"] for c in contracts) / len(contracts)
        out.append(f"{len(contracts)} contracts (average {ticks:.1f} ticks, {sum(c['cost'] for c in contracts):,} paid), "
                   f"{cancels} cancelled. ")
    if slowest:
        out.append(f"Slowest trading step {slowest} ms.")
    out.append("</p>")
    cash = [(r["tick"], r.get("cash")) for r in next(iter(stores.values()), [])]
    if cash:
        out.append(chart("cash", [("cash", cash)]))
    for store, data in stores.items():
        def col(key):
            return [(r["tick"], r.get(key)) for r in data]
        targets = [r.get("target") or 0 for r in data]
        out.append(f"<h3>{html.escape(store)}</h3><div>")
        out.append(chart("price", [("charged", col("price")), ("target", col("target"))], top=1.5 * max(targets)))
        out.append(chart("rating", [("rating", col("rating"))], top=5))
        out.append(chart("units per tick", [("sold", col("sold")), ("wanted", col("want")),
                                            ("stock", col("inventory")), ("contracted", col("committed"))]))
        out.append(chart("discount level (1 = profit-maximising price)", [("level", col("bias"))]))
        out.append("</div>")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description="Charts from the bot's --log-dir files")
    ap.add_argument("paths", nargs="+", help="log directories or .jsonl files")
    ap.add_argument("-o", "--out", help="HTML file to write (default: report.html next to the first log)")
    ap.add_argument("--house", help="only houses whose name contains this")
    args = ap.parse_args()
    files = []
    for path in args.paths:
        files += sorted(glob.glob(os.path.join(path, "*.jsonl"))) if os.path.isdir(path) else [path]
    if not files:
        raise SystemExit("no .jsonl logs found")
    sections = []
    for path in files:
        name = os.path.basename(path).rsplit("-", 1)[0].replace("_", " ")
        if args.house and args.house.lower() not in name.lower():
            continue
        for number, rows in enumerate(games(path), 1):
            sections.append((name, number, rows))

    def score(item):
        return next((r.get("score") or 0 for r in item[2] if r.get("kind") == "finished"), -1)
    sections.sort(key=lambda item: (item[1], -score(item)))
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(files[0])), "report.html")
    with open(out, "w") as f:
        f.write("<!doctype html><meta charset='utf-8'><title>Spice Rush bot logs</title><style>"
                "body{font:14px system-ui,sans-serif;margin:24px;color:#1f2937}h2{margin:28px 0 4px;"
                "border-top:1px solid #d1d5db;padding-top:14px}h3{margin:12px 0 2px;font-size:14px}"
                "svg{margin:2px 8px 2px 0}.t{font:600 12px system-ui}.a{font:10px system-ui;fill:#6b7280}"
                ".g{stroke:#e5e7eb}</style><h1>Spice Rush bot logs</h1>"
                f"<p>{len(sections)} house-games from {len(files)} log file(s), best score first.</p>")
        for name, number, rows in sections:
            f.write(section(name, number, rows))
    print(f"wrote {out} ({len(sections)} house-games)")


if __name__ == "__main__":
    main()
