"""HTTP + SSE transport for the Spice Rush game server (stdlib only).

- Api: thread-safe JSON client with keep-alive connections (one per thread),
  retry on transport errors and structured results (never raises on HTTP errors).
- SseStream: background reader for GET /stream with automatic reconnect/backoff.
- ClockSync: estimates the (server - local) clock offset from HTTP Date headers so
  auction deadlines (absolute server epoch ms) can be used safely on a laptop whose
  clock is not perfectly synchronised.
"""
from __future__ import annotations

import email.utils
import http.client
import json
import logging
import queue
import socket
import ssl
import threading
import time
import urllib.parse

log = logging.getLogger("spice.api")


class Result:
    """Outcome of one HTTP call. status == 0 means a transport failure."""

    __slots__ = ("status", "data", "headers", "elapsed", "t_send", "t_recv")

    def __init__(self, status, data, headers, elapsed, t_send, t_recv):
        self.status = status
        self.data = data
        self.headers = headers
        self.elapsed = elapsed
        self.t_send = t_send
        self.t_recv = t_recv

    @property
    def ok(self):
        return 200 <= self.status < 300

    @property
    def code(self):
        return self.data.get("code") if isinstance(self.data, dict) else None

    @property
    def error(self):
        if isinstance(self.data, dict):
            if "error" in self.data:
                return str(self.data.get("error"))
            if "errors" in self.data:
                return json.dumps(self.data.get("errors"))
        return "" if self.ok else "HTTP %s" % self.status

    def __repr__(self):
        return "Result(%s, %s)" % (self.status, str(self.data)[:200])


class Api:
    def __init__(self, base_url, api_key, timeout=6.0):
        u = urllib.parse.urlsplit(base_url.rstrip("/"))
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError("server URL must look like http(s)://host[:port]")
        self.scheme = u.scheme
        self.host = u.hostname
        self.port = u.port or (443 if u.scheme == "https" else 80)
        self.prefix = u.path.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._local = threading.local()
        self._ssl = ssl.create_default_context() if self.scheme == "https" else None
        self.rtt = 0.05  # smoothed round-trip time in seconds
        self._rtt_lock = threading.Lock()

    # -- connections -------------------------------------------------------
    def new_connection(self, timeout=None):
        t = self.timeout if timeout is None else timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=t, context=self._ssl)
        return http.client.HTTPConnection(self.host, self.port, timeout=t)

    def _conn(self, timeout):
        c = getattr(self._local, "conn", None)
        if c is None:
            c = self.new_connection(timeout)
            self._local.conn = c
        c.timeout = timeout
        if c.sock is not None:
            try:
                c.sock.settimeout(timeout)
            except OSError:
                pass
        return c

    def _drop(self):
        c = getattr(self._local, "conn", None)
        if c is not None:
            try:
                c.close()
            except Exception:
                pass
        self._local.conn = None

    def headers(self):
        return {"X-Api-Key": self.api_key, "Accept": "application/json", "User-Agent": "spicebot/1.0"}

    # -- requests ----------------------------------------------------------
    def request(self, method, path, body=None, timeout=None, retries=None):
        """Perform a request. GETs are retried on transport errors (idempotent);
        writes are retried only when the request provably never left this machine."""
        timeout = self.timeout if timeout is None else timeout
        if retries is None:
            retries = 2 if method == "GET" else 1
        payload = None
        hdrs = self.headers()
        if body is not None:
            payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        attempt = 0
        t0 = time.monotonic()
        while True:
            attempt += 1
            sent = False
            t_send = time.monotonic()
            try:
                conn = self._conn(timeout)
                conn.request(method, self.prefix + path, body=payload, headers=hdrs)
                sent = True
                resp = conn.getresponse()
                raw = resp.read()
                t_recv = time.monotonic()
                rh = {k.lower(): v for k, v in resp.getheaders()}
                if rh.get("connection", "").lower() == "close":
                    self._drop()
                data = None
                if raw:
                    try:
                        data = json.loads(raw.decode("utf-8", "replace"))
                    except ValueError:
                        data = {"error": raw[:200].decode("utf-8", "replace")}
                with self._rtt_lock:
                    self.rtt = 0.8 * self.rtt + 0.2 * (t_recv - t_send)
                return Result(resp.status, data, rh, t_recv - t0, t_send, t_recv)
            except (OSError, http.client.HTTPException) as e:
                self._drop()
                # A stale keep-alive socket fails immediately on send/first read; a write
                # whose response was lost may have been applied, so do not blindly repeat it.
                stale = isinstance(e, (http.client.RemoteDisconnected, ConnectionResetError,
                                       BrokenPipeError, http.client.CannotSendRequest))
                can_retry = attempt <= retries and (method == "GET" or not sent or stale)
                if can_retry:
                    continue
                log.debug("%s %s failed: %r", method, path, e)
                return Result(0, {"error": repr(e)}, {}, time.monotonic() - t0, t_send, time.monotonic())

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, body, **kw):
        return self.request("POST", path, body=body, **kw)

    def put(self, path, body, **kw):
        return self.request("PUT", path, body=body, **kw)

    def delete(self, path, **kw):
        return self.request("DELETE", path, **kw)


class ClockSync:
    """Bounds on offset = server_time - local_time, from HTTP Date headers.

    The Date header has 1 s resolution: the true server time when the response was
    produced lies in [date, date + 1). Since the response was produced between our
    send and receive instants, each sample gives
        date - t_recv  <  offset  <  date + 1 - t_send
    Intersecting many samples taken at different sub-second phases narrows the
    interval to roughly one round trip.
    """

    def __init__(self):
        self.lo = -float("inf")
        self.hi = float("inf")
        self.samples = 0
        self.lock = threading.Lock()

    def add(self, res):
        d = res.headers.get("date") if res and res.headers else None
        if not d:
            return
        try:
            ts = email.utils.parsedate_to_datetime(d).timestamp()
        except Exception:
            return
        lo = ts - res.t_recv
        hi = ts + 1.0 - res.t_send
        with self.lock:
            nlo, nhi = max(self.lo, lo), min(self.hi, hi)
            if nlo > nhi + 0.05:
                # inconsistent (clock stepped / different proxy clock): restart from this sample
                self.lo, self.hi, self.samples = lo, hi, 1
            else:
                self.lo, self.hi = nlo, nhi
                self.samples += 1

    @property
    def valid(self):
        return self.samples >= 3 and self.hi - self.lo < 1.5

    def calibrate(self, api, n=14, path="/teams/me"):
        for i in range(n):
            self.add(api.get(path, timeout=3.0))
            time.sleep(0.071 + 0.013 * (i % 5))
        log.info("clock sync: offset in [%.3f, %.3f] s (%d samples, rtt %.0f ms)",
                 self.lo, self.hi, self.samples, api.rtt * 1000)

    def local_deadline(self, server_epoch_ms):
        """Earliest plausible local time for a server-side instant (conservative)."""
        with self.lock:
            if self.samples < 3 or self.hi - self.lo >= 1.5:
                return None
            return server_epoch_ms / 1000.0 - self.hi


class SseStream(threading.Thread):
    """Reads GET /stream forever and pushes (event_name, data_dict) onto a queue.
    Also pushes ("_connected", {}) after each successful (re)connect and
    ("_disconnected", {}) when the stream drops."""

    def __init__(self, api, out_queue):
        super().__init__(name="sse", daemon=True)
        self.api = api
        self.q = out_queue
        self.stop_flag = threading.Event()
        self.connected = False
        self.last_data = 0.0
        self._conn = None
        self._attempts = []  # timestamps of recent connects (server allows 12/min)

    def stop(self):
        self.stop_flag.set()
        self.kick()

    def kick(self):
        """Force a reconnect (used when the stream looks stalled)."""
        c = self._conn
        if c is not None:
            try:
                if c.sock is not None:
                    c.sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass

    def _throttle(self):
        now = time.monotonic()
        self._attempts = [t for t in self._attempts if now - t < 60.0]
        # stay safely under the per-team reconnect budget (12/min, refill 1 per 5 s)
        if len(self._attempts) >= 9:
            wait = 60.0 - (now - self._attempts[0]) + 0.2
            if wait > 0:
                log.warning("SSE reconnect budget nearly exhausted; waiting %.1fs", wait)
                self.stop_flag.wait(wait)
        self._attempts.append(time.monotonic())

    def run(self):
        backoff = 0.3
        while not self.stop_flag.is_set():
            self._throttle()
            try:
                conn = self.api.new_connection(timeout=10.0)
                self._conn = conn
                h = self.api.headers()
                h["Accept"] = "text/event-stream"
                h["Cache-Control"] = "no-cache"
                conn.request("GET", self.api.prefix + "/stream", headers=h)
                resp = conn.getresponse()
                if resp.status != 200:
                    body = resp.read(300)
                    retry_after = resp.getheader("Retry-After")
                    log.warning("SSE connect failed: HTTP %s %s", resp.status, body[:200])
                    conn.close()
                    wait = backoff
                    if retry_after:
                        try:
                            wait = max(wait, float(retry_after))
                        except ValueError:
                            pass
                    if resp.status in (401, 403):
                        wait = max(wait, 5.0)
                    self.stop_flag.wait(wait)
                    backoff = min(backoff * 2, 8.0)
                    continue
                # heartbeats arrive every 15 s; 40 s of silence means the stream is dead
                conn.sock.settimeout(40.0)
                self.connected = True
                self.last_data = time.monotonic()
                backoff = 0.3
                self.q.put(("_connected", {}))
                self._read(resp)
            except Exception as e:  # any failure (incl. http.client internals) -> reconnect
                if not self.stop_flag.is_set():
                    log.info("SSE stream dropped: %r", e)
            finally:
                was = self.connected
                self.connected = False
                try:
                    if self._conn is not None:
                        self._conn.close()
                except Exception:
                    pass
                if was:
                    self.q.put(("_disconnected", {}))
            if not self.stop_flag.is_set():
                self.stop_flag.wait(backoff)
                backoff = min(backoff * 2, 8.0)

    def _read(self, resp):
        event, data = None, []
        while not self.stop_flag.is_set():
            line = resp.readline()
            if not line:
                raise OSError("stream closed by server")
            self.last_data = time.monotonic()
            line = line.rstrip(b"\r\n")
            if not line:
                if data:
                    raw = b"\n".join(data).decode("utf-8", "replace")
                    try:
                        payload = json.loads(raw)
                    except ValueError:
                        payload = None
                    if payload is not None:
                        self.q.put((event or "message", payload))
                event, data = None, []
                continue
            if line.startswith(b":"):
                continue
            field, _, value = line.partition(b":")
            if value.startswith(b" "):
                value = value[1:]
            if field == b"event":
                event = value.decode("utf-8", "replace")
            elif field == b"data":
                data.append(value)
