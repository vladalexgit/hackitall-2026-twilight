"""SpiceRush player. Requires Python 3.10+ and the standard library only."""
import argparse
import json
import logging
import math
import os
import queue
import threading
import time
import urllib.error
import urllib.request


def game_round(value):
    """Match Java/Go rounding for nonnegative customer and demand values."""
    return math.floor(value + 0.5)


def offer(zone, reservation, cost, stock):
    if reservation <= 1 or stock <= 0 or not sum(zone):
        return 1, 0, 0.0
    limit = min(1_000_000, math.ceil(reservation) - 1)
    if limit <= 1000:
        candidates = range(1, limit + 1)
    else:
        centers = ((reservation + cost) / 2,
                   reservation * (1 - stock / sum(zone)), limit)
        candidates = [int(center) + offset for center in centers
                      for offset in range(-5, 6)]
        candidates += [limit * i // 200 for i in range(1, 201)]
    best = (1, 0, 0.0)
    for price in candidates:
        if not 1 <= price <= limit:
            continue
        units = min(stock, sum(game_round(d * (1 - price / reservation))
                               for d in zone))
        profit = (price - cost) * units
        if profit > best[2]:
            best = price, units, profit
    return best


def stream_events(lines):
    """Decode complete SSE frames, including multiline data and comments."""
    name, data = "", []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield name, json.loads("\n".join(data))
            name, data = "", []
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)


class Bot:
    def __init__(self, server, key, ticks=50, fraction=.1, elasticity=3, demand=1.5):
        self.server = server.rstrip("/")
        self.key = key
        self.ticks = ticks
        self.duration = max(1, math.floor(ticks * fraction))
        self.elasticity, self.demand = elasticity, demand
        self.world, self.team = {}, {}
        self.suppliers = []
        self.rounds, self.prices = {}, {}
        self.closed = set()
        self.shelves = None
        self.tick, self.last_trade = 0, -1
        self.next_bid = self.backoff = 0.0
        self.reservation = 0.0

    def request(self, method, path, body=None):
        if time.monotonic() < self.backoff:
            raise RuntimeError("waiting for rate limit")
        payload = None if body is None else json.dumps(body).encode()
        headers = {"X-Api-Key": self.key}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self.server + path, payload, headers,
                                         method=method)
        try:
            with urllib.request.urlopen(request, timeout=4) as response:
                data = response.read()
                return json.loads(data) if data else None
        except urllib.error.HTTPError as error:
            message = error.read(2048).decode("utf-8", errors="replace")
            if error.code == 429:
                try:
                    detail = json.loads(message)
                except ValueError:
                    detail = {}
                try:
                    seconds = float(error.headers.get("Retry-After", 0))
                except ValueError:
                    seconds = 0
                self.backoff = time.monotonic() + max(
                    1, seconds, detail.get("retryAfterMs", 0) / 1000)
            raise RuntimeError(f"{method} {path}: {error.code} {message}") from error

    def refresh(self):
        self.world = self.request("GET", "/game/state")
        self.team = self.request("GET", "/teams/me")
        self.suppliers = sorted(self.request("GET", "/suppliers"),
                                key=lambda supplier: supplier["pricePerUnit"])
        self.reservation = self.elasticity * sum(
            s["pricePerUnit"] for s in self.suppliers) / max(1, len(self.suppliers))

    def market(self, store_id, auction=False):
        stores = {s["id"]: s for s in self.world["stores"]}
        result = []
        for zone in self.world["zones"]:
            if store_id not in zone["storeIds"]:
                continue
            total = sum(stores[sid]["rating"] * (
                1 if stores[sid].get("owner") or sid == store_id
                else .45 if auction else 0) for sid in zone["storeIds"])
            if total > 0:
                customers = game_round(zone["population"] * stores[store_id]["rating"] / total)
                result.append(game_round(customers * self.demand))
        return result

    def bid(self):
        now = time.monotonic()
        if not self.rounds or now < max(self.next_bid, self.backoff) or not self.suppliers:
            return
        rules = self.world["auctionSettings"]
        slots, cash = rules["maxStoresPerTeam"], self.team["balance"]
        for store in self.world["stores"]:
            if store.get("owner") == self.team["teamName"]:
                slots -= 1
        for auction in self.rounds.values():
            if auction.get("currentLeader") == self.team["teamName"]:
                cash -= auction["currentHighBid"]
                slots -= 1
        if slots <= 0:
            return
        best, chosen, amount = -1, None, 0
        wholesale = self.suppliers[0]["pricePerUnit"]
        cost = wholesale * self.duration / max(1, self.duration - 1)
        for auction in self.rounds.values():
            if (auction.get("currentLeader") == self.team["teamName"]
                    or time.time() * 1000 + 40 >= auction["endsAtEpochMs"]):
                continue
            store = next((s for s in self.world["stores"]
                          if s["name"] == auction["storeName"]), None)
            if store is None:
                continue
            capacity = auction["shelfCapacity"]
            _, quantity, gain = offer(self.market(store["id"], True),
                                      self.reservation, cost, capacity)
            better = sum(
                offer(self.market(s["id"], True), self.reservation, cost, capacity)[2]
                > gain * 1.12 for s in self.world["stores"]
                if s["id"] != store["id"] and not s.get("owner")
                and s["name"] not in self.closed)
            if slots < rules["maxStoresPerTeam"] and better >= 3:
                continue
            reserve = max(cash // 4, min(cash // 2, quantity * wholesale * min(self.duration, 6)))
            ceiling = min(rules["maxBid"], cash - reserve)
            if slots < rules["maxStoresPerTeam"]:
                ceiling = min(ceiling, int(gain * self.ticks * .65))
            bid = max(rules["minBid"], auction["currentHighBid"] + 1)
            if better >= 3 and bid > cash // 8:
                continue
            value = gain * self.ticks - bid
            if slots == rules["maxStoresPerTeam"]:
                value = max(0, value)
            if bid <= ceiling and value > best:
                chosen, amount, best = auction, bid, value
        if chosen is None:
            return
        self.next_bid = now + (rules["bidCooldownMs"] + 15) / 1000
        try:
            self.request("POST", "/auction/bid",
                         {"roundId": chosen["roundId"], "amount": amount})
        except (RuntimeError, OSError) as error:
            logging.warning("%s", error)
            return
        chosen.update(currentLeader=self.team["teamName"], currentHighBid=amount)
        logging.info("bid %d on %s", amount, chosen["storeName"])

    def trade(self, contracts):
        if not self.shelves:
            return
        self.refresh()
        if self.world["phase"] != "PLAYING" or self.world["tick"] != self.tick:
            return
        cash = self.team["balance"]
        wholesale = self.suppliers[0]["pricePerUnit"]
        for shelf in self.shelves:
            store_id, capacity = shelf["storeId"], shelf["shelfCapacity"]
            zone = self.market(store_id)
            incoming, future = shelf["usedShelfSpace"], 0
            for contract in contracts:
                if contract["storeId"] != store_id:
                    continue
                if contract["status"] == "ACTIVE" and contract["endTick"] >= self.tick + 1:
                    incoming += contract["quantityPerTick"]
                if contract["endTick"] >= self.tick + 2:
                    future += contract["quantityPerTick"]
            duration = min(self.duration, self.ticks - self.tick)
            if duration > 5:
                _, scale, _ = offer(zone, self.reservation, wholesale, capacity)
                affordable = cash // max(1, scale * wholesale * len(self.shelves))
                duration = min(duration, max(5, affordable))
            economic_duration = max(2, duration)
            cost = wholesale * economic_duration / (economic_duration - 1)
            price, _, _ = offer(zone, self.reservation, cost, capacity)
            if incoming > 0:
                shadow = wholesale if self.tick + 1 >= self.ticks else cost
                price, _, _ = offer(zone, self.reservation, shadow, min(incoming, capacity))
            if price != self.prices.get(store_id):
                self.request("PUT", f"/stores/{store_id}/pricing",
                             {"productCategory": "PRODUCE", "qualityTier": "STANDARD", "price": price})
                self.prices[store_id] = price
            if duration < 2:
                continue
            demand = sum(game_round(d * max(0, 1 - price / self.reservation)) for d in zone)
            carry = max(0, min(capacity, incoming) - demand)
            for supplier in self.suppliers:
                unit_cost = supplier["pricePerUnit"] * duration / (duration - 1)
                _, target, _ = offer(zone, self.reservation, unit_cost, capacity)
                quantity = min(target - future - carry // (duration - 1),
                               supplier["capacityPerTick"] - supplier["usedCapacity"],
                               cash // duration // supplier["pricePerUnit"])
                if quantity <= 0:
                    continue
                self.request("POST", "/contracts",
                             {"supplierId": supplier["id"], "storeId": store_id,
                              "quantityPerTick": quantity, "offeredPrice": supplier["pricePerUnit"],
                              "durationTicks": duration})
                supplier["usedCapacity"] += quantity
                cash -= quantity * duration * supplier["pricePerUnit"]
                future += quantity

    def handle(self, name, data):
        if name == "auction":
            if self.world.get("phase") != "AUCTION" or data["status"] == "CLOSED":
                self.refresh()
            if data["status"] == "CLOSED":
                self.rounds.pop(data["roundId"], None)
                self.closed.add(data["storeName"])
            else:
                self.rounds[data["roundId"]] = data
        elif name == "tick":
            if data["phase"] != "FINISHED":
                self.live = True
            elif not getattr(self, "live", False):
                # On connecting, the server repeats the last tick of the previous game.
                # That is not our game ending: keep waiting for the next one to start.
                return False
            if data["phase"] == "FINISHED":
                for rank, entry in enumerate(data["leaderboard"], 1):
                    if entry["teamName"] == self.team["teamName"]:
                        logging.info("finished rank=%d score=%d classification=%s",
                                     rank, entry["score"], entry.get("classificationStatus", ""))
                return True
            if self.world.get("phase") != data["phase"]:
                self.refresh()
            self.tick, self.shelves = data["tick"], None
            if data["phase"] == "PLAYING":
                self.rounds.clear()
        elif name == "market":
            self.shelves = data["stores"]
        elif (name == "contracts" and self.world.get("phase") == "PLAYING"
              and self.shelves is not None and self.last_trade != self.tick):
            self.last_trade = self.tick
            if self.suppliers:
                try:
                    self.trade(data["contracts"])
                except (RuntimeError, OSError) as error:
                    logging.warning("%s", error)
        return False

    def session(self):
        self.refresh()
        self.rounds.clear()
        self.prices.clear()
        self.shelves = None
        events = queue.Queue(maxsize=64)
        stopped = threading.Event()
        request = urllib.request.Request(self.server + "/stream",
                                         headers={"X-Api-Key": self.key, "Accept": "text/event-stream"})

        def receive():
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    for event in stream_events(response):
                        while not stopped.is_set():
                            try:
                                events.put(event, timeout=.1)
                                break
                            except queue.Full:
                                pass
                        if stopped.is_set():
                            return
                events.put((None, EOFError("stream closed")))
            except Exception as error:
                if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                    try:
                        self.backoff = time.monotonic() + max(1, float(error.headers.get("Retry-After", 1)))
                    except ValueError:
                        self.backoff = time.monotonic() + 1
                if not stopped.is_set():
                    events.put((None, error))

        reader = threading.Thread(target=receive, daemon=True)
        reader.start()
        last_event = time.monotonic()
        try:
            while True:
                self.bid()
                try:
                    name, data = events.get(timeout=.05)
                except queue.Empty:
                    if time.monotonic() - last_event > 45:
                        raise TimeoutError("stream idle")
                    continue
                last_event = time.monotonic()
                if name is None:
                    raise data
                if self.handle(name, data):
                    return
        finally:
            stopped.set()

    def run(self):
        delay = 1
        while True:
            started = time.monotonic()
            try:
                self.session()
                return
            except (OSError, RuntimeError, ValueError, EOFError) as error:
                logging.warning("%s", error)
            if time.monotonic() - started > 30:
                delay = 1
            time.sleep(max(delay, self.backoff - time.monotonic()))
            delay = min(15, delay * 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://localhost:8080")
    parser.add_argument("--ticks", type=int, default=int(os.environ.get("SPICERUSH_TICKS") or 500))
    parser.add_argument("--contract-fraction", type=float, default=.1)
    parser.add_argument("--elasticity", type=float, default=3)
    parser.add_argument("--demand", type=float, default=1.5)
    args = parser.parse_args()
    key = os.environ.get("SPICERUSH_API_KEY")
    if not key:
        parser.error("set SPICERUSH_API_KEY")
    if (not 1 <= args.ticks <= 100_000 or not 0 < args.contract_fraction <= 1
            or not math.isfinite(args.demand) or args.demand <= 0
            or not math.isfinite(args.elasticity) or args.elasticity <= 0):
        parser.error("invalid game settings")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        Bot(args.server, key, args.ticks, args.contract_fraction,
            args.elasticity, args.demand).run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
