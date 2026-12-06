# Synthetic maps

146 generated maps for testing on worlds we have not seen: baselines, 40-outpost
variants, edge cases, three competition-style round designs, and a 100-map
sweep in which every knob moves at once.

```sh
python maps.py build      # writes out/ (46 maps) and evaluation-set/ (100 sweep maps), each with a manifest.json
python maps.py upload     # uploads them to http://localhost:8080 (skips ones already there)
python maps.py upload --server http://HOST:8080 --secret changeme-local
python maps.py upload --group sweep   # only the 100 sweep maps
python maps.py coverage               # how the sweep maps combine the knobs
```

The built maps are committed in `out/` and `evaluation-set/`, so `upload` works straight after a
pull; `build` is only needed after changing `maps.py` (it is deterministic:
same code, same maps). A local server forgets
uploaded maps on restart, so run `upload` again after restarting it. On the
server every map name starts with `T `. To play one, pick it in the human
client's **Organizer** dialog (Map), or pass its `mapId` to `/admin/game/init`.

`out/manifest.json` lists each map's numbers (population, outposts per tribe,
shelf range, drill prices, supply ratio) for use in automated tests.

## Where the recipe comes from

The server ships the settings the organizers' generator used for the Default
map (`game-server/src/main/resources/config/generation.json`). The generator
here follows the same knobs:

| Knob | Default map's value |
|---|---|
| Outposts | houses x outposts per house (8 x 3 = 24) |
| Population | 335 per house, tribes vary +-37% |
| Outposts per tribe | about 4; no single-outpost tribes |
| Tribes per outpost | 79% serve one tribe, 21% serve two |
| Drills | 7, priced 22 +-20%, capacities vary +-20% |
| Total drill capacity | 1.13 x population x 1.66 |
| Shelf | roughly the population of the outpost's largest tribe |

What is **not** known: the organizers' exact algorithm, and which knobs they
will change for the competition. The shelf rule in particular is fitted by eye
to the Default map. Treat these maps as stress tests, not predictions.

One thing worth knowing: that file sets `demandPerCustomer` to 1.66, while a
game created without settings uses 1.5. The competition value may differ from
both, so a bot must not assume it.

## The maps

"Supply" is total drill capacity divided by peak demand (population x 1.66).

### Baselines and 40 outposts
| File | Shape | Why |
|---|---|---|
| `baseline-8x3` | 24 outposts, 7 tribes | Same recipe as Default. Control case. |
| `forty-20x2` | 40 outposts, 20 houses x 2 | Most likely shape of a 40-outpost map. |
| `forty-13x3` | 40 outposts, 13 houses x 3 | Fewer houses, so less population per outpost. |
| `forty-8` | 40 outposts, sized for 8 houses | Most outposts stay unowned; many tribes uncontested. |

40 outposts is the size we expect in the competition, so it gets the most
coverage: 15 further maps (`forty-*`) take the standard 20 houses x 2 recipe
and either redraw it (`forty-std-b` to `-e`) or move one knob at a time: house
count (16, 25), outposts per tribe (3, 6), supply (0.9, 1.6), drill count (4,
10), wider drill prices, more two-tribe outposts, more uneven tribes. Most of
the edge-case maps below are 40 outposts too. `python maps.py build` prints the
numbers for every map.

### Supply
| File | Supply | Why |
|---|---|---|
| `supply-starved` | 0.45 | Contracts queue; offered price decides who gets spice. |
| `supply-flood` | 3.0 | Supply never binds; only pricing and ratings matter. |
| `one-drill` | 0.9, one drill | A single shared queue. |
| `price-ladder` | prices 8 to 60 | Cheap drills are tiny; reservation price is high. |
| `cheap-giant` | 0.9, one big cheap drill | Everyone wants the same capacity. |

### Structure
| File | Shape | Why |
|---|---|---|
| `monopolies` | 31 tribes, 22 with one outpost | No price competition in most tribes. |
| `crowded` | 5 tribes, 9-10 outposts each | Rating share is everything. |
| `overlap-heavy` | 34 of 40 outposts serve 2-3 tribes | One shelf split across tribes with different rivals. |
| `one-tribe` | 1 tribe, 20 outposts | One average price for the whole map. |
| `mega-tribe` | one tribe has nearly half of all customers | One prize, many scraps. |
| `steep` | tribe sizes fall off steeply | Outposts range from prizes to near-worthless. |

### Shelves and size
| File | Shape | Why |
|---|---|---|
| `tiny-shelves` | shelves 100-200 | Stockouts by default; small frequent orders. |
| `huge-shelves` | shelves 1,800-3,240 | No overflow; inventory is a large part of net worth. |
| `mixed-shelves` | shelves 150-1,210 | Shelf size unrelated to tribe size. |
| `scarce-outposts` | 12 outposts for 20 houses | Some houses must end with none (DNQ). |
| `tiny` | 6 outposts, 2 tribes, 2 drills | Smallest sensible world. |
| `huge` | 90 outposts, 26 tribes | Long auction; tests speed and bookkeeping. |

### Not enough outposts
| File | Shape | Why |
|---|---|---|
| `scarce-outposts` | 12 outposts for 20 houses | (listed above) At least 8 houses short of two. |
| `scarce-half` | 20 outposts for 20 houses | With a cap of 2, half the houses can end with none. |
| `scarce-quarter` | 5 outposts for 20 houses | At least 15 houses end with no outpost. |
| `scarce-one` | 1 outpost for 20 houses | One winner; everyone else has nothing to trade. |
| `exact-fit` | 40 outposts for 20 houses, cap 2 | No slack: every unsold outpost leaves a house short. |

A house that wins nothing keeps its starting cash as its score, cannot trade,
and is classified DNQ, which ranks below every unclassified house whatever the
score. A bot must keep running in that state (no outposts, no market data)
without crashing. How scarce a map is also depends on the game's outpost cap
and the number of houses, which are game settings, not part of the map.

### Outposts serving many tribes
The organizers' settings file has slots for outposts serving up to 5 tribes
(set to 0% for the Default map).

| File | Shape | Why |
|---|---|---|
| `overlap-heavy` | up to 3 tribes | (listed above) 34 of 40 outposts overlap. |
| `overlap-4` | 4 outposts serve 4 tribes, 7 serve 3 | One shelf split four ways, four sets of rivals. |
| `overlap-5` | 7 outposts serve 5 tribes, 8 serve 4, 15 serve 3 | Most outposts overlap heavily. |
| `hub-all` | all 24 outposts serve all 6 tribes | The extreme: every outpost competes everywhere. |

On these maps the tribe circles are drawn larger so that each outpost sits
inside every tribe it serves.

## Three competition rounds, as I would design them

This is a guess at what a sensible organizer would do with three scored rounds,
not information about the real competition. The idea is that each round should
reward a different skill, so the overall winner is the bot that is good at all
of them rather than tuned to one map. All three are 40 outposts for 20 houses.

| Round | File | Design | Skill it rewards |
|---|---|---|---|
| 1 - Open Basin | `round-1-open-basin` | The standard recipe with comfortable supply (1.25). | Basics: win outposts, set a price, keep shelves stocked. A bot that works beats a clever bot that stalls. |
| 2 - The Squeeze | `round-2-the-squeeze` | Supply at 0.7 of peak demand, drill prices from 14 to 34, 4-5 outposts per tribe. | Contracts: securing cheap capacity early, paying to jump the queue only when it pays, not over-ordering. |
| 3 - The Frontier | `round-3-the-frontier` | Steep tribe sizes (70 to 1,140), 15 outposts serving 2-3 tribes, only 3 outposts per tribe, shelves from 50 to 1,600. | Valuation: telling a prize from a trap in the auction, and pricing per tribe. |

Why this order: round 1 separates working bots from broken ones on a familiar
world; round 2 changes the economy while keeping the geography ordinary; round
3 changes the geography, so anything hardcoded from Default fails.

## The sweep (100 maps, all 40 outposts)

`sweep-001` to `sweep-100`, in `evaluation-set/`, always have 40 outposts and change every knob at
once. Each knob has a few levels, each level is used equally often, and the
knobs are combined at random; 99.4% of all pairs of levels occur together in
at least one map (`python maps.py coverage`).

| Knob | Levels |
|---|---|
| Houses (outposts per house = 40 / houses) | 10, 13, 16, 20, 25, 40 |
| Auction cap | just enough slots for all 40, or one spare per house |
| Customers per house | 100, 200, 335, 500, 900 |
| Demand per customer | 0.7, 1.2, 1.66, 2.5, 4.0 |
| Base spice price | 2, 6, 22, 80, 300, or random (2 to 400) |
| Drill prices | all equal, +-20%, +-45%, ladder (0.35x to 2.7x), one cheap giant, each random (0.2x to 5x) |
| Drills | 1, 3, 7, 10, 15 |
| Supply / peak demand | 0.45, 0.8, 1.13, 1.6, 3.0 |
| Outposts per tribe | 1.3, 2, 4, 6, 10, one tribe for all |
| Tribes per outpost | only 1, standard, 40% two, mostly 2-3, up to 4, up to 5 |
| Tribe sizes | even, one mega tribe, steep; each +-0, 37 or 70% |
| Shelves | 0.25x, 0.5x, 1x, 2x, 4x; each +-0, 45 or 80% |

Each map's description (and `why` in the manifest) spells out its combination.
**Demand per customer is a game setting, not part of the map**: the map only
sizes its drills for it. Create the game with the `demandPerCustomer`, house
count and auction cap given under `suggestedGame` in
`evaluation-set/manifest.json`,
otherwise the supply ratio is not the one the map was built for.

## Adding a map

Add a `Spec(...)` line to `SPECS` in `maps.py` and rebuild. The fields are
documented on the `Spec` class.
