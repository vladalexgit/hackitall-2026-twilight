from __future__ import annotations

import json
import logging
import queue
import random
import threading
import time

from .client import GameClient
from .models import (
    AuctionEvent,
    ContractsEvent,
    MarketEvent,
    SSEEvent,
    TickEvent,
    ZoneStatsEvent,
)

log = logging.getLogger("spicerush.sse")


def start_sse_stream(
    client: GameClient,
    stop_event: threading.Event,
) -> tuple[queue.Queue[SSEEvent], threading.Thread]:
    """
    Open GET /stream in a background daemon thread using unbuffered socket readline(),
    reconnect automatically with jittered backoff (respecting the 12/min allowance),
    and push decoded SSEEvent objects into the returned Queue.
    """
    out_q: queue.Queue[SSEEvent] = queue.Queue()

    def _worker() -> None:
        attempt = 0
        active_conn_lock = threading.Lock()
        active_conn = [None]

        # Watcher to close active socket promptly when stop_event is set.
        def _closer() -> None:
            stop_event.wait()
            with active_conn_lock:
                conn = active_conn[0]
                if conn is not None:
                    try:
                        if conn.sock is not None:
                            conn.sock.close()
                    except Exception:
                        pass
                    try:
                        conn.close()
                    except Exception:
                        pass

        threading.Thread(target=_closer, name="sse-closer", daemon=True).start()

        while not stop_event.is_set():
            conn_start = time.monotonic()
            retry_wait = 0.0
            conn = None
            try:
                conn = client.open_raw_sse_connection()
                with active_conn_lock:
                    active_conn[0] = conn

                conn.request(
                    "GET",
                    client.full_request_path("/stream"),
                    headers={
                        "Accept": "text/event-stream",
                        "Cache-Control": "no-cache",
                        "X-Api-Key": client.api_key,
                    },
                )
                resp = conn.getresponse()
                if resp.status != 200:
                    raw = resp.read(65536).decode("utf-8", errors="replace").strip()
                    ra = resp.getheader("Retry-After", "")
                    if ra and ra.strip().isdigit():
                        retry_wait = int(ra.strip()) + 0.5
                    elif resp.status == 429:
                        retry_wait = 5.5
                    raise RuntimeError(f"SSE HTTP {resp.status}: {raw}")

                log.info("SSE stream connected")
                out_q.put(SSEEvent(connected=True))

                event_name = ""
                data_lines: list[str] = []

                while not stop_event.is_set():
                    raw_line = resp.readline(4 * 1024 * 1024)
                    if not raw_line:
                        break  # EOF

                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if line == "":
                        if event_name and data_lines:
                            payload = "\n".join(data_lines)
                            ev = _decode_sse_event(event_name, payload)
                            if ev is not None:
                                out_q.put(ev)
                        event_name = ""
                        data_lines.clear()
                        continue

                    if line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].strip())

                if event_name and data_lines and not stop_event.is_set():
                    ev = _decode_sse_event(event_name, "\n".join(data_lines))
                    if ev is not None:
                        out_q.put(ev)

            except Exception as exc:
                if stop_event.is_set():
                    break
                log.warning("SSE stream disconnected: %s", exc)
            finally:
                with active_conn_lock:
                    active_conn[0] = None
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

            if stop_event.is_set():
                break

            if time.monotonic() - conn_start > 10.0:
                attempt = 0
            else:
                attempt += 1

            wait_s = retry_wait
            if wait_s <= 0:
                if attempt <= 1:
                    wait_s = 0.5
                elif attempt == 2:
                    wait_s = 1.5
                elif attempt == 3:
                    wait_s = 3.0
                else:
                    wait_s = 5.5
                wait_s += random.uniform(0.0, 0.25)

            stop_event.wait(wait_s)

    thread = threading.Thread(target=_worker, name="sse-reader", daemon=True)
    thread.start()
    return out_q, thread


def _decode_sse_event(name: str, payload: str) -> SSEEvent | None:
    try:
        if name == "heartbeat":
            return SSEEvent(heartbeat=True)
        parsed = json.loads(payload)
        if name == "tick":
            return SSEEvent(tick=TickEvent.from_dict(parsed))
        if name == "auction":
            return SSEEvent(auction=AuctionEvent.from_dict(parsed))
        if name == "market":
            return SSEEvent(market=MarketEvent.from_dict(parsed))
        if name == "contracts":
            return SSEEvent(contracts=ContractsEvent.from_dict(parsed))
        if name == "zone-stats":
            return SSEEvent(zone_stats=ZoneStatsEvent.from_dict(parsed))
    except Exception as exc:
        log.debug("Failed to parse SSE event %r: %s", name, exc)
    return None
