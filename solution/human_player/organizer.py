"""Organizer window: create a game paced for hand play, watch the lobby, start the auction.

Only one player needs this, and it needs the server's admin secret.
"""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QGridLayout, QHBoxLayout, QLineEdit,
                               QListWidget, QMessageBox, QPushButton, QVBoxLayout)

import theme
from widgets import Table, card, label

# Slow enough to play by hand. The server's own defaults (2 s ticks, 10 s
# auction rounds) are bot speed. The auction is always SEQUENTIAL (one outpost
# at a time, at most 2 per house by default), as in the competition.
FIELDS = [
    ("name", "Game name", "Hand-played match"),
    ("tick_seconds", "Seconds per tick", 20),
    ("ticks", "Ticks of trading", 45),
    ("round_seconds", "Seconds per auction round", 20),
    ("max_stores", "Max outposts per house", 2),
    ("cash", "Starting cash", 100000),
    ("contract_percent", "Longest contract (% of game)", 20),
]
LIVE = ("CREATED", "AUCTION", "PLAYING")


class OrganizerDialog(QDialog):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.client = app.client
        self.setWindowTitle("Organizer - set up a game")
        self.resize(820, 760)
        self.teams = []   # player teams from /admin/teams
        self.maps = []    # maps from /admin/maps
        self.game = None  # the live game, if any
        self._build()
        self.timer = QTimer(self, interval=2000, timeout=self.refresh)
        self.timer.start()
        self.refresh()

    # ------------------------------------------------------------------ ui

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(10)
        row = QHBoxLayout()
        row.addWidget(label("Admin secret"))
        self.e_secret = QLineEdit(self.client.admin_secret or "changeme-local")
        self.e_secret.setEchoMode(QLineEdit.Password)
        self.e_secret.setFixedWidth(260)
        self.e_secret.editingFinished.connect(self.refresh)
        row.addWidget(self.e_secret)
        self.l_status = label("", "hint")
        row.addWidget(self.l_status, 1)
        outer.addLayout(row)

        frame, layout = card("1.  NEW GAME")
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        grid.addWidget(label("Houses that play (click to toggle)", "hint"), 0, 0)
        self.l_teams = QListWidget()
        self.l_teams.setSelectionMode(QAbstractItemView.MultiSelection)
        self.l_teams.setFixedWidth(250)
        grid.addWidget(self.l_teams, 1, 0, len(FIELDS) + 1, 1)
        self.inputs = {}
        for i, (key, text, default) in enumerate(FIELDS):
            grid.addWidget(label(text), i + 1, 1)
            edit = QLineEdit(str(default))
            edit.setFixedWidth(220 if key == "name" else 110)
            edit.textChanged.connect(self._estimate)
            grid.addWidget(edit, i + 1, 2, Qt.AlignLeft)
            self.inputs[key] = edit
        grid.addWidget(label("Map"), len(FIELDS) + 1, 1)
        self.c_map = QComboBox()
        self.c_map.setMinimumWidth(330)
        self.c_map.currentIndexChanged.connect(self._estimate)
        grid.addWidget(self.c_map, len(FIELDS) + 1, 2, Qt.AlignLeft)
        grid.setColumnStretch(3, 1)
        layout.addLayout(grid)
        self.l_estimate = label("", "hint", wrap=True)
        layout.addWidget(self.l_estimate)
        create = QPushButton("Create game and open the lobby")
        create.setObjectName("primary")
        create.clicked.connect(self.create_game)
        layout.addWidget(create, 0, Qt.AlignLeft)
        outer.addWidget(frame)

        frame, layout = card("2.  LOBBY - START WHEN EVERYONE IS CONNECTED")
        self.l_game = label("No game is open", "big")
        layout.addWidget(self.l_game)
        self.t_lobby = Table([("HOUSE", "l", 220), ("STATUS", "l", 220), ("OUTPOSTS", "l", None)], rows_visible=5)
        layout.addWidget(self.t_lobby)
        row = QHBoxLayout()
        self.b_start = QPushButton("Start the auction")
        self.b_start.setObjectName("primary")
        self.b_start.clicked.connect(self.start_auction)
        self.b_cancel = QPushButton("Cancel this game")
        self.b_cancel.setObjectName("danger")
        self.b_cancel.clicked.connect(self.cancel_game)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(self.b_start)
        row.addWidget(self.b_cancel)
        row.addStretch(1)
        row.addWidget(close)
        layout.addLayout(row)
        outer.addWidget(frame, 1)
        self._estimate()

    # ------------------------------------------------------------- helpers

    def _secret(self):
        self.client.admin_secret = self.e_secret.text().strip()
        self.app.cfg["admin_secret"] = self.client.admin_secret

    def _int(self, key):
        return int(self.inputs[key].text().replace(",", "").strip())

    def _estimate(self, *_):
        try:
            seconds = self._int("tick_seconds")
            minutes = self._int("ticks") * seconds / 60
            contract = max(1, self._int("ticks") * self._int("contract_percent") // 100)
            text = (f"Trading lasts about {minutes:.3g} min. A contract can run up to {contract} ticks "
                    f"({contract * seconds / 60:.2g} min) before it must be signed again. ")
            chosen = self._map()
            outposts = chosen.get("storeCount") if chosen else 24
            text += (f"Auction: one outpost at a time, each in its own {self._int('round_seconds')} s round "
                     f"({outposts} outposts on this map = up to {outposts * self._int('round_seconds') / 60:.3g} min).")
        except ValueError:
            text = "Enter whole numbers."
        self.l_estimate.setText(text)

    def _map(self):
        index = self.c_map.currentIndex()
        return self.maps[index] if 0 <= index < len(self.maps) else None

    def done(self, result):
        self.timer.stop()
        super().done(result)

    def _error(self, title):
        def show(e):
            if self.isVisible():
                QMessageBox.warning(self, title, e.message)
        return show

    # -------------------------------------------------------------- server

    def refresh(self):
        self._secret()
        client = self.client

        def fetch():
            return client.admin_teams(), client.admin_games(), client.admin_lobby(), client.admin_maps()

        def failed(e):
            self.l_status.setText("wrong admin secret" if e.status in (401, 403) else e.message)
            self.l_status.setStyleSheet(f"color: {theme.BAD};")

        self.app.call(fetch, ok=self._refreshed, err=failed)

    def _refreshed(self, result):
        teams, games, lobby, maps = result
        maps = sorted(maps or [], key=lambda m: (m.get("name") != "Default", m.get("id", 0)))
        if [m.get("id") for m in maps] != [m.get("id") for m in self.maps]:
            keep = (self._map() or {}).get("id")
            self.maps = maps
            self.c_map.blockSignals(True)
            self.c_map.clear()
            self.c_map.addItems([f"{m.get('name')}  -  {m.get('storeCount')} outposts, {m.get('zoneCount')} tribes, "
                                 f"{m.get('supplierCount')} drills" for m in maps])
            ids = [m.get("id") for m in maps]
            self.c_map.setCurrentIndex(ids.index(keep) if keep in ids else 0)
            self.c_map.blockSignals(False)
            self._estimate()
        self.l_status.setText("connected as organizer")
        self.l_status.setStyleSheet(f"color: {theme.GOOD};")
        players = [t for t in teams if not t.get("spectator")]
        if [t["id"] for t in players] != [t["id"] for t in self.teams]:
            self.teams = players
            self.l_teams.clear()
            self.l_teams.addItems([t.get("displayName") or t.get("name") for t in players])
        self.game = next((g for g in games if g.get("status") in LIVE), None)
        roster = None
        if self.game:
            g = self.game
            self.l_game.setText(f"{g.get('gameName')}  -  {g.get('status')}  -  {g.get('playingTicks')} ticks "
                                f"of {g.get('tickIntervalMs', 0) / 1000:g} s")
            roster = {t.get("teamId") for t in g.get("participatingTeams") or []}
        else:
            self.l_game.setText("No game is open - create one above")
        self.b_start.setEnabled(bool(self.game) and self.game.get("status") == "CREATED")
        self.b_cancel.setEnabled(bool(self.game))

        rows = []
        for t in (lobby or {}).get("teams") or []:
            if roster is not None and t.get("id") not in roster:
                continue
            if t.get("connected") and t.get("active"):
                status = ("connected and ready", theme.GOOD)
            elif t.get("active"):
                status = ("identified, stream not open", theme.ACCENT)
            else:
                status = ("not connected", theme.BAD)
            stores = ", ".join(s.get("name", "") for s in t.get("stores") or [])
            rows.append((t.get("id"), [t.get("displayName") or t.get("name"), status, stores], None))
        self.t_lobby.set_rows(rows if self.game else [])

    def create_game(self):
        chosen = [self.teams[i.row()]["id"] for i in self.l_teams.selectedIndexes()]
        if not chosen:
            QMessageBox.information(self, "New game", "Select the houses that will play (click each one).")
            return
        try:
            settings = {
                "name": self.inputs["name"].text().strip() or "Hand-played match",
                "tickIntervalMs": self._int("tick_seconds") * 1000,
                "playingTicks": self._int("ticks"),
                "auctionRoundDurationSeconds": self._int("round_seconds"),
                "startingBalance": self._int("cash"),
                "participatingTeamIds": sorted(chosen),
                "mapId": (self._map() or {}).get("id"),
                "auctionMaxStoresPerTeam": self._int("max_stores"),
                "maxContractDurationFraction": self._int("contract_percent") / 100,
                "auctionStrategy": "SEQUENTIAL",
            }
        except ValueError:
            QMessageBox.information(self, "New game", "The settings must be whole numbers.")
            return
        if self.game and QMessageBox.question(
                self, "New game",
                f"'{self.game.get('gameName')}' is still open. Cancel it and create the new game?") != QMessageBox.Yes:
            return
        self._secret()
        client, old = self.client, self.game

        def work():
            if old:
                client.admin_cancel(old["gameId"])
            game_id = client.admin_init_game(settings)["gameId"]
            client.admin_publish(game_id)
            return game_id

        def created(game_id):
            self.app.log(f"Organizer: game #{game_id} created, lobby open", "good")
            self.refresh()

        self.app.call(work, ok=created, err=self._error("Could not create the game"))

    def start_auction(self):
        if not self.game:
            return
        game_id = self.game["gameId"]
        self._secret()

        def started(_):
            self.app.log("Organizer: auction started", "good")
            self.refresh()

        self.app.call(lambda: self.client.admin_start_auction(game_id), ok=started,
                      err=self._error("Could not start the auction"))

    def cancel_game(self):
        if not self.game:
            return
        if QMessageBox.question(self, "Cancel game",
                                f"Cancel '{self.game.get('gameName')}' for everyone?") != QMessageBox.Yes:
            return
        game_id = self.game["gameId"]
        self._secret()

        def cancelled(_):
            self.app.log("Organizer: game cancelled", "good")
            self.refresh()

        self.app.call(lambda: self.client.admin_cancel(game_id), ok=cancelled,
                      err=self._error("Could not cancel the game"))
