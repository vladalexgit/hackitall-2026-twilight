"""Spice Rush server client: REST calls and the SSE event stream.

Standard library only. Copied from solution/human_player/api.py so the bot folder stands alone.
"""

import email.utils
import http.client
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


class ApiError(Exception):
    """An HTTP error from the game server, with its JSON error body unpacked."""

    def __init__(self, status, message, code=None):
        self.status = status
        self.code = code
        self.message = message
        label = f"HTTP {status}"
        if code:
            label += f" {code}"
        super().__init__(f"{label}: {message}")


class GameClient:
    def __init__(self, base_url, api_key, admin_secret=None, timeout=8):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.admin_secret = admin_secret
        self.timeout = timeout
        parts = urllib.parse.urlsplit(self.base_url)
        self._https = parts.scheme == "https"
        self._netloc = parts.netloc
        self._prefix = parts.path.rstrip("/")
        self._conn = None
        self._lock = threading.Lock()
        # Server clock minus local clock, in seconds (from HTTP Date headers).
        # Auction deadlines are absolute server times, so countdowns need it.
        self.clock_offset = 0.0
        self.last_date = None  # the last HTTP Date header, as a timestamp

    def server_now(self):
        return time.time() + self.clock_offset

    def _note_date(self, headers):
        try:
            stamp = email.utils.parsedate_to_datetime(headers.get("Date")).timestamp()
        except (TypeError, ValueError):
            return
        self.last_date = stamp
        # Date has 1 s resolution; ignore differences that small.
        offset = stamp + 0.5 - time.time()
        self.clock_offset = offset if abs(offset) > 1.5 else 0.0

    # ---- plumbing -------------------------------------------------------

    def _open_conn(self):
        cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        self._conn = cls(self._netloc, timeout=self.timeout)
        return self._conn

    def _close_conn(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _send(self, method, path, data, headers):
        with self._lock:
            for attempt in range(2):
                reused = self._conn is not None
                conn = self._conn if reused else self._open_conn()
                try:
                    conn.request(method, self._prefix + path, body=data, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.will_close:
                        self._close_conn()
                    return resp.status, resp.reason, resp.headers, raw
                except (
                    http.client.RemoteDisconnected,
                    http.client.CannotSendRequest,
                    http.client.BadStatusLine,
                    ConnectionResetError,
                    BrokenPipeError,
                ) as e:
                    self._close_conn()
                    if not reused or attempt == 1:
                        raise ApiError(0, f"cannot reach {self.base_url} ({e})") from None
                except (http.client.HTTPException, OSError) as e:
                    self._close_conn()
                    raise ApiError(0, f"cannot reach {self.base_url} ({e})") from None

    def _request(self, method, path, body=None, admin=False):
        headers = {"Accept": "application/json", "Connection": "keep-alive"}
        if admin:
            headers["X-Admin-Secret"] = self.admin_secret or ""
        else:
            headers["X-Api-Key"] = self.api_key
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        status, reason, resp_headers, raw = self._send(method, path, data, headers)
        self._note_date(resp_headers)
        if status >= 400:
            message, code = raw.decode(errors="replace")[:300], None
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    message = parsed.get("error") or parsed.get("message") or message
                    code = parsed.get("code")
            except ValueError:
                pass
            raise ApiError(status, message or reason, code)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return raw.decode(errors="replace")

    # ---- player reads ---------------------------------------------------

    def me(self):
        return self._request("GET", "/teams/me")

    def game_state(self):
        return self._request("GET", "/game/state")

    def suppliers(self):
        return self._request("GET", "/suppliers")

    def store(self, store_id):
        return self._request("GET", f"/stores/{store_id}")

    def leaderboard(self):
        return self._request("GET", "/leaderboard")

    def map_geometry(self, default_assets=False):
        """Renderer geometry {outline, zones, stores} for the selected map, or None.

        Uploaded maps carry their geometry in /game/map; the built-in Default
        map's geometry is served with the server's own web console. Pass
        default_assets=False in the bot so a non-Default map without geometry
        never inherits the Default map's shelves or tribes.
        """
        try:
            data = (self._request("GET", "/game/map") or {}).get("data")
        except ApiError:
            data = None
        if isinstance(data, dict) and data.get("stores"):
            return {
                "outline": data.get("outline") or {},
                "zones": data.get("zones") or data.get("zones-geo") or [],
                "stores": data.get("stores") or data.get("stores-geo") or [],
            }
        if not default_assets:
            return None
        try:
            return {
                "outline": self._request("GET", "/player/assets/outline.json"),
                "zones": self._request("GET", "/player/assets/zones-geo.json"),
                "stores": self._request("GET", "/player/assets/stores-geo.json"),
            }
        except ApiError:
            return None

    # ---- player actions -------------------------------------------------

    def set_display_name(self, name):
        return self._request("PUT", "/teams/me", {"displayName": name})

    def bid(self, round_id, amount):
        return self._request("POST", "/auction/bid", {"roundId": int(round_id), "amount": int(amount)})

    def set_price(self, store_id, price):
        return self._request(
            "PUT",
            f"/stores/{int(store_id)}/pricing",
            {"productCategory": "PRODUCE", "qualityTier": "STANDARD", "price": int(price)},
        )

    def sign_contract(self, supplier_id, store_id, quantity, price, duration):
        return self._request(
            "POST",
            "/contracts",
            {
                "supplierId": int(supplier_id),
                "storeId": int(store_id),
                "quantityPerTick": int(quantity),
                "offeredPrice": int(price),
                "durationTicks": int(duration),
            },
        )

    def cancel_contract(self, contract_id):
        return self._request("DELETE", f"/contracts/{int(contract_id)}")

    # ---- organizer (needs the admin secret) -----------------------------

    def admin_games(self):
        return self._request("GET", "/admin/games", admin=True)

    def admin_teams(self):
        return self._request("GET", "/admin/teams", admin=True)

    def admin_maps(self):
        return self._request("GET", "/admin/maps", admin=True)

    def admin_lobby(self):
        return self._request("GET", "/admin/lobby", admin=True)

    def admin_init_game(self, settings):
        return self._request("POST", "/admin/game/init", settings, admin=True)

    def admin_publish(self, game_id):
        return self._request("POST", f"/admin/game/{game_id}/publish", admin=True)

    def admin_start_auction(self, game_id):
        return self._request("POST", f"/admin/game/{game_id}/start-auction", admin=True)

    def admin_cancel(self, game_id):
        return self._request("POST", f"/admin/game/{game_id}/cancel", admin=True)


class EventStream(threading.Thread):
    """Reads GET /stream and hands each event to `on_event(name, data)`.

    Reconnects with backoff. `on_status(text, ok)` reports connection changes.
    Callbacks run on this thread; the GUI forwards them through a queue.
    """

    def __init__(self, client, on_event, on_status):
        super().__init__(daemon=True)
        self.client = client
        self.on_event = on_event
        self.on_status = on_status
        self._stop_flag = threading.Event()
        self._resp = None

    def stop(self):
        self._stop_flag.set()
        resp = self._resp
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass

    def run(self):
        backoff = 1.0
        while not self._stop_flag.is_set():
            started = time.monotonic()
            try:
                self._read_once()
                reason = "stream closed"
            except urllib.error.HTTPError as e:
                reason = f"stream HTTP {e.code}"
                if e.code in (401, 403):
                    # A wrong key, but also a house that is not in the game now running: the
                    # server refuses its stream until the next lobby. So keep trying.
                    self.on_status(f"{reason} - check the API key (or not in the running game); retrying", False)
                    self._stop_flag.wait(5.0)
                    continue
            except Exception as e:  # network errors, timeouts, closed socket
                reason = f"stream error: {e}"
            if self._stop_flag.is_set():
                return
            # A stream that lived a while was healthy: retry quickly.
            if time.monotonic() - started > 20:
                backoff = 1.0
            self.on_status(f"{reason}; reconnecting in {backoff:.0f}s", False)
            self._stop_flag.wait(backoff)
            # The server allows about one reconnect per 5 s once the burst is spent.
            backoff = min(backoff * 2, 10.0)

    def _read_once(self):
        req = urllib.request.Request(
            self.client.base_url + "/stream",
            # Some hosts (a proxy in front of the game server) refuse urllib's default client name.
            headers={"Accept": "text/event-stream", "X-Api-Key": self.client.api_key,
                     "User-Agent": "spicerush-bot/1.0"},
        )
        # Heartbeats arrive every 15 s, so a 45 s read timeout means a dead link.
        with urllib.request.urlopen(req, timeout=45) as resp:
            self._resp = resp
            self.on_status("live", True)
            name, data_lines = None, []
            for raw in resp:
                if self._stop_flag.is_set():
                    return
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        try:
                            payload = json.loads("\n".join(data_lines))
                        except ValueError:
                            payload = None
                        if payload is not None:
                            self.on_event(name or "message", payload)
                    name, data_lines = None, []
                elif line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
        self._resp = None
