# Spice Rush - human player console

A desktop client for playing a house by hand: live map of the basin, auction
bidding, pricing, drill contracts, leaderboard. Python + Qt (PySide6).

## Run it

Needs Python 3.9 or newer.

```sh
cd solution/human_player
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
.venv/bin/python app.py                          # Windows: .venv\Scripts\python app.py
```

A dialog asks for the server URL and your house API key. They are remembered in
`~/.spice_rush_human.json`. You can also pass them on the command line:

```sh
.venv/bin/python app.py --server http://192.168.1.20:8080 --api-key alpha-key-0000000100000000000000
```

Every player needs a **different** key. The local server's demo keys are listed
in `SpiceRush/README.md` (Team Alpha, Beta, Gamma, ...).

## Playing

- **Map** - tribes are the coloured circles (name and population), outposts are
  the dots. A filled dot is owned (colour = house, white ring = yours), a pulsing
  ring means it is on auction. Click an outpost to select it; drag to pan, scroll
  to zoom, double-click to fit.
- **Auction tab** - pick an open outpost (map or table), type a bid or use the
  `+100 ... +5,000` buttons to outbid the current high bid.
- **Trading tab** - select one of your outposts to set its price; pick a drill and
  fill in units per tick, offer price and ticks to sign a contract. The line under
  the form shows the total cost and warns about queueing, overflow and so on.
  *Auto-renew* re-signs each active contract one tick before it ends.
- The red banner at the top tells you when an outpost has no price or no supply.

Rules are in `SpiceRush/docs/GAME_MANUAL.md`.

## Organizing a match (one player does this)

Menu **Organizer > Set up / start a game...** (needs the server's admin secret;
`changeme-local` on a local server).

1. Select the houses that will play and adjust the timings. The defaults are
   paced for humans: 20 s ticks, 45 ticks (15 min of trading), 20 s auction
   rounds with one outpost on offer at a time (8 min on the Default map), at
   most 2 outposts per house, contracts up to 9 ticks.
2. **Create game and open the lobby**, then wait until every house shows
   "connected and ready".
3. **Start the auction**. Trading begins automatically when the auction ends.

Bots can join too: give them the keys of other selected houses.

## Sharing one server between players

The game server's `local` profile only listens on `127.0.0.1`. To let other
machines connect, start it listening on all interfaces and give the others
`http://<your-ip>:8080` as the server URL:

```sh
cd SpiceRush/game-server
mvn spring-boot:run -Dspring-boot.run.profiles=local "-Dspring-boot.run.arguments=--server.address=0.0.0.0"
```

Anyone who can reach that port and knows the admin secret can control the game,
so set `ADMIN_SECRET=<something>` in the environment first if the network is not
just your team. Restarting the server wipes all games.

## Files

| File | What it is |
|---|---|
| `app.py` | main window and game logic |
| `mapview.py` | the live map widget |
| `organizer.py` | game setup / lobby dialog |
| `api.py` | REST + event-stream client (standard library only) |
| `widgets.py`, `theme.py` | shared widgets, colours and stylesheet |
