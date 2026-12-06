#!/usr/bin/env python3
"""Synthetic Spice Rush maps for testing a bot (or playing by hand) on unseen worlds.

    python maps.py build                      # write out/ (46 maps) and evaluation-set/ (100 sweep maps)
    python maps.py upload                     # upload every zip to a running server
    python maps.py upload --server http://HOST:8080 --secret changeme-local
    python maps.py upload --group sweep       # only the 100 all-knobs-at-once maps
    python maps.py coverage                   # how the sweep maps combine the knobs

The recipe mirrors the knobs found in the organizers' own generator settings
(game-server/src/main/resources/config/generation.json), which produced the
Default map: players x stores-per-player outposts, ~335 population per player,
~4 outposts per tribe, 79% of outposts serving one tribe and 21% two, 7 drills
priced around 22 (+-20%) with total capacity 1.13 x population x 1.66.

Standard library only. Deterministic: the same code always builds the same maps.
"""

import argparse
import colorsys
import io
import json
import math
import os
import random
import sys
import urllib.error
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
EVALUATION = os.path.join(HERE, "evaluation-set")   # the 100 sweep maps live here, with their own manifest
OUTLINE = os.path.join(HERE, "..", "..", "SpiceRush", "player-console", "assets", "outline.json")
M_PER_DEG = 111000.0


@dataclass
class Spec:
    key: str
    title: str
    why: str                                   # what this map is meant to stress
    players: int = 8                           # houses the map is sized for
    stores_per_player: float = 3
    population_per_player: int = 335
    target_stores_per_zone: float = 4
    zones_per_store: dict = field(default_factory=lambda: {1: 79, 2: 21})
    population_variation: int = 37             # +- percent around the mean tribe size
    population_shape: str = "even"             # even | mega (one huge tribe) | steep (few rich, many poor)
    supplier_count: int = 7
    supplier_capacity_multiplier: float = 1.13 # total drill capacity / (population x demand per customer)
    supplier_variation: int = 20               # +- percent on drill price and capacity
    supplier_prices: list = None               # explicit prices instead of base +- variation
    supplier_shares: list = None               # explicit capacity shares (same length as prices)
    base_price: int = 22
    demand_per_customer: float = 1.66
    shelf_factor: float = 1.0                  # shelf = factor x population of the outpost's largest tribe
    shelf_variation: int = 0                   # +- percent per outpost
    max_stores_per_team: int = 2               # suggested auction cap for a game on this map
    zone_radius: float = 0.6                   # tribe circle radius as a fraction of the grid spacing
    group: str = "edge"                        # baseline | forty | edge | round | scarcity | overlap | sweep


SPECS = [
    # ---- baselines -----------------------------------------------------------
    Spec("baseline-8x3", "Baseline 24", "Same recipe as the Default map (8 houses x 3 outposts). Control case.",
         group="baseline", max_stores_per_team=3),
    Spec("forty-20x2", "Forty A", "40 outposts as 20 houses x 2 - the most likely shape of a 40-outpost competition map.",
         players=20, stores_per_player=2, group="forty"),
    Spec("forty-13x3", "Forty B", "40 outposts as 13 houses x 3 (39 + 1): more population per outpost than Forty A.",
         players=13, stores_per_player=40 / 13, group="forty", max_stores_per_team=3),
    Spec("forty-8", "Forty C", "40 outposts but sized for only 8 houses: most outposts stay unowned, many tribes end up uncontested.",
         players=8, stores_per_player=5, group="forty"),

    # ---- supply edge cases ---------------------------------------------------
    Spec("supply-starved", "Dry Wells", "Drill capacity is 45% of peak demand: contracts queue, offered price decides who gets spice.",
         players=20, stores_per_player=2, supplier_capacity_multiplier=0.45),
    Spec("supply-flood", "Open Taps", "Drill capacity is 3x demand: supply is never the constraint, only pricing and ratings matter.",
         players=20, stores_per_player=2, supplier_capacity_multiplier=3.0),
    Spec("one-drill", "Single Source", "One drill supplies everyone: a single shared queue.",
         players=12, stores_per_player=2, supplier_count=1, supplier_capacity_multiplier=0.9),
    Spec("price-ladder", "Price Ladder", "Drills from 8 to 60: the cheap ones are tiny, the reservation price (3 x average) is high.",
         players=20, stores_per_player=2, supplier_prices=[8, 12, 18, 25, 35, 48, 60],
         supplier_shares=[4, 6, 10, 15, 20, 22, 23]),
    Spec("cheap-giant", "Cheap Giant", "One huge cheap drill and several small expensive ones: everyone wants the same capacity.",
         players=20, stores_per_player=2, supplier_prices=[15, 26, 27, 28, 30], supplier_shares=[40, 15, 15, 15, 15],
         supplier_capacity_multiplier=0.9),

    # ---- structure edge cases ------------------------------------------------
    Spec("monopolies", "Lonely Wells", "About 1.3 outposts per tribe: many tribes have a single outpost, so no price competition at all.",
         players=20, stores_per_player=2, target_stores_per_zone=1.3, zones_per_store={1: 100}),
    Spec("crowded", "Bazaar", "Ten outposts per tribe: every tribe is a brawl, rating share is everything.",
         players=20, stores_per_player=2, target_stores_per_zone=10),
    Spec("overlap-heavy", "Crossroads", "Most outposts serve 2-3 tribes: one shelf split across tribes, rivals differ per tribe.",
         players=20, stores_per_player=2, zones_per_store={1: 25, 2: 50, 3: 25}),
    Spec("one-tribe", "One Oasis", "A single tribe served by every outpost: pure rating share, one average price.",
         players=10, stores_per_player=2, target_stores_per_zone=1000, zones_per_store={1: 100}),
    Spec("mega-tribe", "The Capital", "One tribe holds about 40% of all customers; the rest are small.",
         players=20, stores_per_player=2, population_shape="mega"),
    Spec("steep", "Rich and Poor", "Tribe sizes fall off steeply: a few rich prizes, many poor outposts barely worth owning.",
         players=20, stores_per_player=2, population_shape="steep"),

    # ---- shelf edge cases ----------------------------------------------------
    Spec("tiny-shelves", "Thin Shelves", "Shelves hold about a quarter of the usual: stockouts are the default, small frequent orders.",
         players=20, stores_per_player=2, shelf_factor=0.25),
    Spec("huge-shelves", "Deep Vaults", "Shelves 4x the usual: stock never overflows, inventory is a big part of net worth.",
         players=20, stores_per_player=2, shelf_factor=4.0),
    Spec("mixed-shelves", "Odd Lots", "Shelf sizes vary +-80% between outposts, unrelated to tribe size.",
         players=20, stores_per_player=2, shelf_variation=80),

    # ---- size edge cases -----------------------------------------------------
    Spec("scarce-outposts", "Too Few", "12 outposts for 20 houses: some houses must end with none (DNQ pressure in the auction).",
         players=20, stores_per_player=0.6, population_per_player=335),
    Spec("tiny", "Hamlet", "6 outposts, 2 tribes, 2 drills: the smallest sensible world.",
         players=3, stores_per_player=2, supplier_count=2, max_stores_per_team=2),
    Spec("huge", "The Expanse", "90 outposts for 30 houses: long auction, many tribes, tests speed and bookkeeping.",
         players=30, stores_per_player=3, max_stores_per_team=3),

    # ---- how I would design three competition rounds (my guess, not the organizers') ----
    Spec("round-1-open-basin", "Round 1 - Open Basin",
         "Fair opener: the standard recipe at 40 outposts with comfortable supply. Rewards a bot that simply works: "
         "wins outposts, sets prices, keeps shelves stocked.",
         players=20, stores_per_player=2, supplier_capacity_multiplier=1.25, group="round"),
    Spec("round-2-the-squeeze", "Round 2 - The Squeeze",
         "Supply is short (70% of peak demand) with a wide price spread, and tribes are more crowded. Rewards contract "
         "strategy: who secures cheap capacity early, who pays to jump the queue, who avoids overflow.",
         players=20, stores_per_player=2, supplier_capacity_multiplier=0.7, supplier_prices=[14, 18, 21, 24, 28, 34],
         supplier_shares=[10, 14, 18, 20, 20, 18], target_stores_per_zone=5, group="round"),
    Spec("round-3-the-frontier", "Round 3 - The Frontier",
         "Unequal world: steep tribe sizes, more overlap, uneven shelves, fewer outposts per tribe. Rewards valuation: "
         "telling a prize outpost from a trap in the auction, and adapting price per tribe.",
         players=20, stores_per_player=2, population_shape="steep", zones_per_store={1: 60, 2: 32, 3: 8},
         target_stores_per_zone=3, shelf_variation=45, supplier_capacity_multiplier=1.0, group="round"),

    # ---- added later (kept at the end so earlier maps keep their names) --------
    # Not enough outposts to go round.
    Spec("scarce-half", "Half Rations", "20 outposts for 20 houses: with a cap of 2, half the houses can end with none.",
         players=20, stores_per_player=1, group="scarcity"),
    Spec("scarce-quarter", "Short Straws", "5 outposts for 20 houses: at least 15 houses end with no outpost at all.",
         players=20, stores_per_player=0.25, group="scarcity"),
    Spec("scarce-one", "Last Well", "A single outpost for 20 houses: one winner, everyone else has nothing to trade.",
         players=20, stores_per_player=0.05, zones_per_store={1: 100}, group="scarcity"),
    Spec("exact-fit", "No Slack", "40 outposts for 20 houses with a cap of 2: every outpost left unsold leaves a house short.",
         players=20, stores_per_player=2, zones_per_store={1: 100}, group="scarcity"),
    # Outposts serving many tribes (the organizers' settings file allows up to 5).
    Spec("overlap-4", "Four Corners", "Some outposts serve 4 tribes: one shelf split four ways, four sets of rivals.",
         players=20, stores_per_player=2, zones_per_store={1: 40, 2: 25, 3: 15, 4: 20}, zone_radius=1.1, group="overlap"),
    Spec("overlap-5", "Five Ways", "Outposts serve up to 5 tribes, and most serve at least 3.",
         players=20, stores_per_player=2, zones_per_store={1: 10, 2: 20, 3: 25, 4: 25, 5: 20}, zone_radius=1.1,
         group="overlap"),
    Spec("hub-all", "The Hub", "Every outpost serves every one of 6 tribes: the most extreme overlap possible.",
         players=12, stores_per_player=2, zones_per_store={6: 100}, target_stores_per_zone=24, zone_radius=1.1,
         group="overlap"),

    # 40 outposts is the expected competition size: more draws of the standard recipe, and the
    # recipe's own knobs moved one at a time, so a bot sees many plausible 40-outpost worlds.
    Spec("forty-std-b", "Forty Std B", "Standard recipe, 20 houses x 2, a second random draw.", players=20, stores_per_player=2, group="forty"),
    Spec("forty-std-c", "Forty Std C", "Standard recipe, 20 houses x 2, a third random draw.", players=20, stores_per_player=2, group="forty"),
    Spec("forty-std-d", "Forty Std D", "Standard recipe, 20 houses x 2, a fourth random draw.", players=20, stores_per_player=2, group="forty"),
    Spec("forty-std-e", "Forty Std E", "Standard recipe, 20 houses x 2, a fifth random draw.", players=20, stores_per_player=2, group="forty"),
    Spec("forty-16", "Forty for 16", "40 outposts sized for 16 houses (2.5 each): less population, 8 outposts spare at a cap of 2.",
         players=16, stores_per_player=2.5, group="forty"),
    Spec("forty-25", "Forty for 25", "40 outposts sized for 25 houses: more population per outpost, and 10 house slots too few at a cap of 2.",
         players=25, stores_per_player=1.6, group="forty"),
    Spec("forty-3-per-tribe", "Forty Sparse", "40 outposts, 3 per tribe: more tribes, fewer rivals in each.",
         players=20, stores_per_player=2, target_stores_per_zone=3, group="forty"),
    Spec("forty-6-per-tribe", "Forty Dense", "40 outposts, 6 per tribe: fewer tribes, more rivals in each.",
         players=20, stores_per_player=2, target_stores_per_zone=6, group="forty"),
    Spec("forty-tight-supply", "Forty Tight", "40 outposts with drill capacity just under peak demand (0.9).",
         players=20, stores_per_player=2, supplier_capacity_multiplier=0.9, group="forty"),
    Spec("forty-loose-supply", "Forty Loose", "40 outposts with drill capacity 1.6x peak demand.",
         players=20, stores_per_player=2, supplier_capacity_multiplier=1.6, group="forty"),
    Spec("forty-wide-prices", "Forty Spread", "40 outposts, drill prices and capacities vary +-45% instead of +-20%.",
         players=20, stores_per_player=2, supplier_variation=45, group="forty"),
    Spec("forty-more-overlap", "Forty Shared", "40 outposts, 40% serve two tribes instead of 21%.",
         players=20, stores_per_player=2, zones_per_store={1: 60, 2: 40}, group="forty"),
    Spec("forty-uneven-tribes", "Forty Uneven", "40 outposts, tribe sizes vary +-70% instead of +-37%.",
         players=20, stores_per_player=2, population_variation=70, group="forty"),
    Spec("forty-ten-drills", "Forty Ten Drills", "40 outposts, 10 smaller drills instead of 7.",
         players=20, stores_per_player=2, supplier_count=10, group="forty"),
    Spec("forty-four-drills", "Forty Four Drills", "40 outposts, 4 large drills instead of 7.",
         players=20, stores_per_player=2, supplier_count=4, group="forty"),
]

# ------------------------------------------------------------------- sweep
# 100 maps of exactly 40 outposts in which every knob moves at once. Each knob has a short list
# of levels; every level is used equally often (a Latin-hypercube style design), and the columns
# are shuffled independently so the knobs are combined at random. SWEEP_SEED was picked among
# 400 seeds as the one covering the most pairs of levels (see `python maps.py coverage`).

SWEEP_COUNT = 100
SWEEP_OUTPOSTS = 40
SWEEP_SEED = 20
SWEEP_LEVELS = {
    "players": [10, 13, 16, 20, 25, 40],                   # houses; outposts per house = 40 / houses
    "cap": ["fit", "loose"],                               # auction cap: just enough slots, or one spare each
    "population_per_player": [100, 200, 335, 500, 900],
    "demand_per_customer": [0.7, 1.2, 1.66, 2.5, 4.0],
    "base_price": [2, 6, 22, 80, 300, "random"],           # very cheap ... very expensive spice
    "prices": ["flat", 20, 45, "ladder", "giant", "random"],  # how drill prices differ from one another
    "supplier_count": [1, 3, 7, 10, 15],
    "supplier_capacity_multiplier": [0.45, 0.8, 1.13, 1.6, 3.0],
    "target_stores_per_zone": [1.3, 2, 4, 6, 10, 40],      # outpost density; 40 = a single tribe
    "overlap": ["none", "standard", "shared", "heavy", "four", "five"],
    "population_shape": ["even", "even", "mega", "steep"],
    "population_variation": [0, 37, 70],
    "shelf_factor": [0.25, 0.5, 1.0, 2.0, 4.0],
    "shelf_variation": [0, 45, 80],
}
SWEEP_OVERLAP = {
    "none": {1: 100},
    "standard": {1: 79, 2: 21},
    "shared": {1: 60, 2: 40},
    "heavy": {1: 25, 2: 50, 3: 25},
    "four": {1: 40, 2: 25, 3: 15, 4: 20},
    "five": {1: 10, 2: 20, 3: 25, 4: 25, 5: 20},
}


def sweep_rows(seed=SWEEP_SEED, count=SWEEP_COUNT):
    """`count` dicts {knob: level}: each knob's levels are used equally often, in an independent random order."""
    rng = random.Random(f"spice-sweep-{seed}")
    columns = {}
    for knob, levels in SWEEP_LEVELS.items():
        column = (levels * (count // len(levels) + 1))[:count]
        rng.shuffle(column)
        columns[knob] = column
    return [{knob: columns[knob][i] for knob in SWEEP_LEVELS} for i in range(count)]


def sweep_coverage(rows):
    """(pairs of levels seen together, pairs possible) over every two knobs."""
    knobs = list(SWEEP_LEVELS)
    seen = total = 0
    for i, a in enumerate(knobs):
        for b in knobs[i + 1:]:
            seen += len({(str(row[a]), str(row[b])) for row in rows})
            total += len(set(map(str, SWEEP_LEVELS[a]))) * len(set(map(str, SWEEP_LEVELS[b])))
    return seen, total


def sweep_specs():
    specs = []
    for index, row in enumerate(sweep_rows(), start=1):
        rng = random.Random(f"spice-sweep-map-{index}")
        players, count = row["players"], row["supplier_count"]
        fit = math.ceil(SWEEP_OUTPOSTS / players)

        base = row["base_price"]
        base_text = str(base)
        if base == "random":
            base = round(math.exp(rng.uniform(math.log(2), math.log(400))))   # anywhere from 2 to 400
            base_text = f"{base} (random)"

        prices = shares = None
        variation = 20
        if row["prices"] == "flat":
            variation, price_text = 0, "all drills the same price"
        elif row["prices"] in (20, 45):
            variation, price_text = row["prices"], f"drill prices +-{row['prices']}%"
        elif row["prices"] == "ladder":      # 0.35x to 2.7x the base price; the cheap drills are the small ones
            prices = [max(1, round(base * 0.35 * (2.7 / 0.35) ** (i / max(1, count - 1)))) for i in range(count)]
            shares = [i + 1 for i in range(count)]
            price_text = f"drill price ladder {prices[0]}-{prices[-1]}"
        elif row["prices"] == "giant":       # one big cheap drill holding 40% of capacity, the rest dearer
            prices = [max(1, round(base * 0.65))] + [max(1, round(base * (1.15 + 0.05 * i))) for i in range(count - 1)]
            shares = [40] + [60 / max(1, count - 1)] * (count - 1)
            price_text = "one cheap giant drill"
        else:                                # every drill priced on its own, 0.2x to 5x the base price
            prices = [max(1, round(base * math.exp(rng.uniform(math.log(0.2), math.log(5))))) for _ in range(count)]
            price_text = f"random drill prices {min(prices)}-{max(prices)}"

        zones_per_store = SWEEP_OVERLAP[row["overlap"]]
        density = row["target_stores_per_zone"]
        why = (f"{players} houses x {SWEEP_OUTPOSTS / players:g} outposts, {row['population_per_player']} customers per house, "
               f"demand {row['demand_per_customer']} per customer; base price {base_text}, {price_text}, "
               f"{count} drill{'s' if count > 1 else ''} at {row['supplier_capacity_multiplier']}x peak demand; "
               + ("one tribe for all outposts" if density >= SWEEP_OUTPOSTS else f"{density} outposts per tribe")
               + f", overlap {row['overlap']}, tribe sizes {row['population_shape']} +-{row['population_variation']}%; "
               f"shelves {row['shelf_factor']}x +-{row['shelf_variation']}%.")
        specs.append(Spec(
            f"sweep-{index:03d}", f"Sweep {index:03d}", why, group="sweep",
            players=players, stores_per_player=SWEEP_OUTPOSTS / players,
            max_stores_per_team=fit + (1 if row["cap"] == "loose" else 0),
            population_per_player=row["population_per_player"], demand_per_customer=row["demand_per_customer"],
            base_price=base, supplier_variation=variation, supplier_prices=prices, supplier_shares=shares,
            supplier_count=count, supplier_capacity_multiplier=row["supplier_capacity_multiplier"],
            target_stores_per_zone=density, zones_per_store=zones_per_store,
            zone_radius=1.1 if max(zones_per_store) > 3 else 0.6,
            population_shape=row["population_shape"], population_variation=row["population_variation"],
            shelf_factor=row["shelf_factor"], shelf_variation=row["shelf_variation"]))
    return specs


SPECS += sweep_specs()   # at the end, so the earlier maps keep their names

# ---------------------------------------------------------------- name pools

ZONE_A = ["Ember", "Saffron", "Ochre", "Sunwake", "Saltglass", "Dustveil", "Amber", "Cinder", "Mirage", "Flint", "Basalt",
          "Juniper", "Gazelle", "Addax", "Hoopoe", "Aloe", "Mesquite", "Creosote", "Lantern", "Kestrel", "Jackal", "Oryx",
          "Tamarisk", "Quartz", "Obsidian", "Copper", "Indigo", "Russet", "Pale", "Thorn", "Whisper", "Hollow", "Glass",
          "Iron", "Salt", "Storm", "Dawn", "Dusk", "Moon", "Star"]
ZONE_B = ["Basin", "Ridge", "Hollow", "Cistern", "Plateau", "Reach", "Pass", "Refuge", "Flats", "Wash", "Mesa", "Dunes",
          "Sink", "Terrace", "Gap", "Steps"]
STORE_A = ["Goldsand", "Dustveil", "Sandfire", "Malachite", "Ginger", "Cinder", "Sunstone", "Badlands", "Mirage", "Basalt",
           "Mesquite", "Mesa", "Juniper", "Gazelle", "Addax", "Aloe", "Duneshade", "Creosote", "Ashfall", "Sandgrouse",
           "Heat Haze", "White Cliff", "Redrock", "Lizard", "Scorpion", "Falcon", "Vulture", "Camel", "Fennec", "Ibex",
           "Agave", "Yucca", "Sage", "Thistle", "Cactus", "Palm", "Fig", "Date", "Myrrh", "Cedar", "Nomad", "Pilgrim",
           "Drover", "Tinker", "Smuggler", "Wayfarer", "Lamplight", "Longshadow", "Stillwater", "Drywell", "Windscar",
           "Sunbleach", "Greystone", "Blackglass", "Brasswork", "Ironwood", "Farwatch", "Lowmarch", "Highdune", "Eastgate"]
STORE_B = ["Trading Post", "Trade Depot", "Exchange", "Salt Shop", "Night Market", "Caravan Market", "Spice Vault",
           "Outfitter", "Market Hall", "Water Market", "Dry Goods", "Waystation", "Supply Counter", "Provision House",
           "Bazaar", "Storehouse"]
DRILL_A = ["Amber", "Sandfire", "Lantern", "Mirage", "Saltglass", "Redrock", "Deepwell", "Sunspar", "Ironvein", "Glasswind",
           "Dunecrest", "Stonewake", "Ashline", "Brightwater", "Hollowreach", "Farstrike", "Coldspring", "Emberlode",
           "Kestrel", "Longhaul"]
DRILL_B = ["Supply Cooperative", "Spice Company", "Carriers", "Caravan", "Drilling Guild", "Extraction Works", "Haulers",
           "Spice Combine"]


def roman(number):
    text = ""
    for value, digit in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while number >= value:
            text, number = text + digit, number - value
    return text


class Names:
    """Hands out names that are unique across the whole map set, so uploads never get renamed."""

    def __init__(self, seed):
        rng = random.Random(seed)
        self.pools = {}
        for kind, a, b in (("zone", ZONE_A, ZONE_B), ("store", STORE_A, STORE_B), ("drill", DRILL_A, DRILL_B)):
            pool = [f"{x} {y}" for x in a for y in b]
            rng.shuffle(pool)
            self.pools[kind] = pool
        self.round = {"zone": 1, "store": 1, "drill": 1}
        self.index = {"zone": 0, "store": 0, "drill": 0}

    def take(self, kind):
        pool = self.pools[kind]
        if self.index[kind] >= len(pool):
            self.index[kind] = 0
            self.round[kind] += 1
        name = pool[self.index[kind]]
        self.index[kind] += 1
        return name if self.round[kind] == 1 else f"{name} {roman(self.round[kind])}"


# ------------------------------------------------------------------ geometry

def load_outline():
    with open(OUTLINE) as f:
        return json.load(f)


def inside(point, polygon):
    x, y = point
    hit = False
    for i in range(len(polygon)):
        x1, y1 = polygon[i][0], polygon[i][1]
        x2, y2 = polygon[i - 1][0], polygon[i - 1][1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def zone_sites(count, polygon):
    """`count` tribe centres on a hex grid inside the basin, packed around its middle; returns (points, spacing)."""
    cx = sum(p[0] for p in polygon) / len(polygon)
    cy = sum(p[1] for p in polygon) / len(polygon)
    spacing = 0.085
    while True:
        points = []
        rows = int(0.6 / (spacing * 0.866)) + 2
        cols = int(0.7 / spacing) + 2
        for r in range(-rows, rows + 1):
            for c in range(-cols, cols + 1):
                x = cx + (c + (0.5 if r % 2 else 0)) * spacing
                y = cy + r * spacing * 0.866
                margin = spacing * 0.45
                if all(inside((x + dx, y + dy), polygon) for dx, dy in ((margin, 0), (-margin, 0), (0, margin), (0, -margin))):
                    points.append((x, y))
        if len(points) >= count:
            points.sort(key=lambda p: (p[0] - cx) ** 2 * 0.6 + (p[1] - cy) ** 2)
            return points[:count], spacing
        spacing *= 0.92


# ----------------------------------------------------------------- generator

def round10(value, minimum=10):
    return max(minimum, int(round(value / 10.0)) * 10)


def build_map(spec, names, outline):
    rng = random.Random("spice-" + spec.key)
    polygon = outline["region"]["coordinates"][0]
    n_stores = max(1, round(spec.players * spec.stores_per_player))
    kinds, weights = zip(*sorted(spec.zones_per_store.items()))
    memberships = [rng.choices(kinds, weights)[0] for _ in range(n_stores)]
    n_zones = max(1, round(sum(memberships) / spec.target_stores_per_zone))
    memberships = [min(k, n_zones) for k in memberships]

    sites, spacing = zone_sites(n_zones, polygon)
    near = {i: [j for j in range(n_zones) if j != i and math.dist(sites[i], sites[j]) < spacing * 1.2]
            for i in range(n_zones)}

    # Assign outposts to tribes: multi-tribe outposts go to neighbouring tribes, always the emptiest first.
    load = [0] * n_zones
    store_zones = []
    for k in sorted(memberships, reverse=True):
        if k > 3:
            # A hub tribe plus its neighbours: only a hub can touch 4 or more tribes on the grid.
            first = min(range(n_zones), key=lambda z: (len(near[z]) < k - 1, load[z], rng.random()))
        else:
            first = min(range(n_zones), key=lambda z: (load[z], rng.random()))
        chosen = [first]
        while len(chosen) < k:
            if k > 3:
                options = [z for z in near[first] if z not in chosen]
            else:
                options = [z for z in range(n_zones) if z not in chosen and all(z in near[c] for c in chosen)]
            if not options:
                options = [z for z in range(n_zones) if z not in chosen and any(z in near[c] for c in chosen)]
            if not options:
                break
            chosen.append(min(options, key=lambda z: (load[z], rng.random())))
        for z in chosen:
            load[z] += 1
        store_zones.append(chosen if k > 3 else sorted(chosen))  # for 4+ tribes chosen[0] is the hub
    rng.shuffle(store_zones)

    # Tribe populations.
    total_population = spec.players * spec.population_per_player
    mean = total_population / n_zones
    if spec.population_shape == "mega" and n_zones > 1:
        raw = [0.4 * total_population] + [0.6 * total_population / (n_zones - 1)] * (n_zones - 1)
    elif spec.population_shape == "steep":
        weights = [1.0 / (i + 1) ** 0.9 for i in range(n_zones)]
        raw = [total_population * w / sum(weights) for w in weights]
    else:
        raw = [mean] * n_zones
    populations = [round10(p * (1 + rng.uniform(-spec.population_variation, spec.population_variation) / 100)) for p in raw]
    if spec.population_shape != "even":
        order = list(range(n_zones))
        rng.shuffle(order)
        populations = [populations[order.index(i)] for i in range(n_zones)]

    zone_names = [names.take("zone") for _ in range(n_zones)]
    store_names = [names.take("store") for _ in range(n_stores)]

    # Shelves follow the Default map's pattern: about the population of the largest tribe served.
    shelves = []
    for zones in store_zones:
        base = spec.shelf_factor * max(populations[z] for z in zones)
        shelves.append(round10(base * (1 + rng.uniform(-spec.shelf_variation, spec.shelf_variation) / 100), minimum=20))

    # Drills.
    total_capacity = sum(populations) * spec.demand_per_customer * spec.supplier_capacity_multiplier
    if spec.supplier_prices:
        prices = list(spec.supplier_prices)
        shares = list(spec.supplier_shares or [1] * len(prices))
    else:
        v = spec.supplier_variation / 100
        prices = [max(1, round(spec.base_price * (1 + rng.uniform(-v, v)))) for _ in range(spec.supplier_count)]
        shares = [1 + rng.uniform(-v, v) for _ in range(spec.supplier_count)]
    suppliers = [{"name": names.take("drill"), "pricePerUnit": price,
                  "capacityPerTick": max(1, round(total_capacity * share / sum(shares)))}
                 for price, share in zip(prices, shares)]

    # Geometry for the map view.
    radius_deg = spacing * spec.zone_radius
    positions = []
    for zones in store_zones:
        cx = sum(sites[z][0] for z in zones) / len(zones)
        cy = sum(sites[z][1] for z in zones) / len(zones)
        if len(zones) > 3:
            # Near the hub's centre, nudged toward the other tribes, so it sits inside every circle.
            cx = sites[zones[0]][0] * 0.8 + cx * 0.2
            cy = sites[zones[0]][1] * 0.8 + cy * 0.2
        best, best_score = (cx, cy), -1
        for _ in range(60):
            if len(zones) == 1:
                angle, reach = rng.uniform(0, 2 * math.pi), radius_deg * rng.uniform(0.1, 0.72)
            elif len(zones) > 3:
                angle, reach = rng.uniform(0, 2 * math.pi), radius_deg * rng.uniform(0, 0.07)
            else:
                angle, reach = rng.uniform(0, 2 * math.pi), radius_deg * rng.uniform(0, 0.16)
            p = (cx + reach * math.cos(angle), cy + reach * math.sin(angle))
            if not all(math.dist(p, sites[z]) < radius_deg * 0.95 for z in zones):
                continue
            # Stay clear of tribes this outpost does not serve, and of other outposts.
            foreign = min([math.dist(p, sites[z]) - radius_deg for z in range(n_zones) if z not in zones] or [1])
            crowd = min([math.dist(p, q) for q in positions] or [1])
            score = min(crowd, 0.5 * radius_deg) + (0.3 * radius_deg if foreign > 0 else foreign)
            if score > best_score:
                best, best_score = p, score
        positions.append(best)

    zones_geo, zones_yaml = [], []
    for i in range(n_zones):
        r, g, b = colorsys.hls_to_rgb((i * 0.618034) % 1, 0.6, 0.55)
        members = [store_names[s] for s, zs in enumerate(store_zones) if i in zs]
        zones_yaml.append({"name": zone_names[i], "population": populations[i], "stores": members})
        zones_geo.append({"name": zone_names[i], "population": populations[i],
                          "c": "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255)),
                          "center": [round(sites[i][0], 5), round(sites[i][1], 5)],
                          "radiusMeters": round(radius_deg * M_PER_DEG)})
    stores_yaml = [{"name": n, "shelfCapacity": c} for n, c in zip(store_names, shelves)]
    stores_geo = [{"name": store_names[s], "shelfCapacity": shelves[s], "lng": round(positions[s][0], 5),
                   "lat": round(positions[s][1], 5), "zones": [zone_names[z] for z in store_zones[s]]}
                  for s in range(n_stores)]

    misplaced = sum(1 for s, zs in enumerate(store_zones)
                    if any(math.dist(positions[s], sites[z]) > radius_deg for z in zs))
    peak_demand = sum(populations) * spec.demand_per_customer
    stats = {
        "outposts": n_stores, "tribes": n_zones, "drills": len(suppliers),
        "population": sum(populations),
        "populationMinMax": [min(populations), max(populations)],
        "outpostsPerTribeMinMax": [min(load), max(load)],
        "singleOutpostTribes": sum(1 for x in load if x == 1),
        "multiTribeOutposts": sum(1 for z in store_zones if len(z) > 1),
        "maxTribesPerOutpost": max(len(z) for z in store_zones),
        "outpostsByTribeCount": {str(k): sum(1 for z in store_zones if len(z) == k)
                                 for k in sorted({len(z) for z in store_zones})},
        "shelfMinMax": [min(shelves), max(shelves)],
        "drillPriceMinMax": [min(prices), max(prices)],
        "reservationPrice": round(3 * sum(prices) / len(prices), 1),
        "drillCapacity": sum(s["capacityPerTick"] for s in suppliers),
        "outpostsDrawnOutsideATribe": misplaced,
        "supplyToPeakDemand": round(sum(s["capacityPerTick"] for s in suppliers) / peak_demand, 2),
    }
    return {"zones": zones_yaml, "stores": stores_yaml, "suppliers": suppliers,
            "zones_geo": zones_geo, "stores_geo": stores_geo, "stats": stats}


def yaml_text(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def to_zip(spec, world, outline):
    stores = "stores:\n" + "".join(
        f"  - name: {yaml_text(s['name'])}\n    shelfCapacity: {s['shelfCapacity']}\n" for s in world["stores"])
    zones = "zones:\n" + "".join(
        f"  - name: {yaml_text(z['name'])}\n    population: {z['population']}\n    stores:\n"
        + "".join(f"      - {yaml_text(n)}\n" for n in z["stores"]) for z in world["zones"])
    suppliers = "suppliers:\n" + "".join(
        f"  - name: {yaml_text(s['name'])}\n    productCategory: PRODUCE\n    qualityTier: STANDARD\n"
        f"    pricePerUnit: {s['pricePerUnit']}\n    capacityPerTick: {s['capacityPerTick']}\n" for s in world["suppliers"])
    meta = f"name: {yaml_text(map_name(spec))}\ndescription: {yaml_text(spec.why)}\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in (("map.yaml", meta), ("stores.yaml", stores), ("zones.yaml", zones), ("suppliers.yaml", suppliers),
                           ("outline.json", json.dumps(outline)), ("stores-geo.json", json.dumps(world["stores_geo"])),
                           ("zones-geo.json", json.dumps(world["zones_geo"]))):
            # A fixed timestamp keeps the zips byte-identical between builds.
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, text)
    return buffer.getvalue()


def map_name(spec):
    return f"T {spec.title}"


def build_all():
    outline = load_outline()
    names = Names("spice-rush-names")
    built = []
    for spec in SPECS:
        world = build_map(spec, names, outline)
        built.append((spec, world, to_zip(spec, world, outline)))
    return built


# ------------------------------------------------------------------ commands

def cmd_build(args):
    manifests = {OUT: [], EVALUATION: []}
    print(f"{'file':26} {'outp':>4} {'tribes':>6} {'pop':>6} {'per tribe':>9} {'1-outp':>6} {'multi':>5} "
          f"{'shelf':>9} {'price':>7} {'supply':>6}")
    for spec, world, data in build_all():
        folder = EVALUATION if spec.group == "sweep" else OUT
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, spec.key + ".zip"), "wb") as f:
            f.write(data)
        s = world["stats"]
        manifests[folder].append({
            "file": spec.key + ".zip", "mapName": map_name(spec), "group": spec.group, "why": spec.why,
            "suggestedGame": {"houses": spec.players, "auctionMaxStoresPerTeam": spec.max_stores_per_team,
                              "demandPerCustomer": spec.demand_per_customer},
            "stats": s,
        })
        print(f"{spec.key + '.zip':26} {s['outposts']:>4} {s['tribes']:>6} {s['population']:>6} "
              f"{s['outpostsPerTribeMinMax'][0]:>4}-{s['outpostsPerTribeMinMax'][1]:<4} {s['singleOutpostTribes']:>6} "
              f"{s['multiTribeOutposts']:>5} {s['shelfMinMax'][0]:>4}-{s['shelfMinMax'][1]:<4} "
              f"{s['drillPriceMinMax'][0]:>3}-{s['drillPriceMinMax'][1]:<3} {s['supplyToPeakDemand']:>6}")
    print()
    for folder, manifest in manifests.items():
        with open(os.path.join(folder, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"{len(manifest)} maps written to {folder}")


def cmd_upload(args):
    def request(method, path, body=None, content_type=None):
        req = urllib.request.Request(args.server.rstrip("/") + path, data=body, method=method,
                                     headers={"X-Admin-Secret": args.secret})
        if content_type:
            req.add_header("Content-Type", content_type)
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read() or b"null")

    try:
        existing = {m["name"] for m in request("GET", "/admin/maps")}
    except (urllib.error.URLError, OSError) as e:
        sys.exit(f"Cannot reach {args.server}: {e}")
    groups = set(args.group.split(",")) if args.group else None
    for spec, world, data in build_all():
        if groups and spec.group not in groups:
            continue
        name = map_name(spec)
        if name in existing:
            print(f"skip   {name} (already on the server)")
            continue
        boundary = uuid.uuid4().hex
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{spec.key}.zip"\r\n'
                "Content-Type: application/zip\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
        try:
            result = request("POST", "/admin/map/upload", body, f"multipart/form-data; boundary={boundary}")
            print(f"upload {name} -> map id {result.get('mapId')}")
        except urllib.error.HTTPError as e:
            print(f"FAILED {name}: HTTP {e.code} {e.read().decode(errors='replace')[:200]}")


def cmd_coverage(args):
    rows = sweep_rows()
    seen, total = sweep_coverage(rows)
    print(f"{len(rows)} sweep maps, {seen} of {total} level pairs seen together ({100 * seen / total:.1f}%)\n")
    for knob, levels in SWEEP_LEVELS.items():
        counts = ", ".join(f"{level}: {sum(1 for row in rows if row[knob] == level)}" for level in dict.fromkeys(levels))
        print(f"{knob:30} {counts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="write the map zips and manifest to out/").set_defaults(run=cmd_build)
    upload = sub.add_parser("upload", help="upload every map to a running server (skips ones already there)")
    upload.add_argument("--server", default="http://localhost:8080")
    upload.add_argument("--secret", default="changeme-local")
    upload.add_argument("--group", help="only maps of these groups, comma separated (e.g. sweep)")
    upload.set_defaults(run=cmd_upload)
    sub.add_parser("coverage", help="show how well the sweep maps combine the knobs").set_defaults(run=cmd_coverage)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
