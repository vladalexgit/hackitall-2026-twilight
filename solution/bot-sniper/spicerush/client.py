from __future__ import annotations

import http.client
import json
import re
import ssl
import threading
import time
import urllib.parse
from typing import Any

from .models import (
    PRODUCT_CATEGORY,
    QUALITY_TIER,
    ContractRequest,
    GameStateResponse,
    LeaderboardEntry,
    StoreDetailResponse,
    Supplier,
    TeamInfo,
    strict_int,
)

_RE_CONTRACT_DUR_LIMIT = re.compile(r"Contract duration must not exceed the limit of (\d+) ticks")
_RE_HIGH_BID = re.compile(r"Bid must exceed current high bid of (\d+)")
_RE_INSUFFICIENT_BAL = re.compile(r"Insufficient balance: have (\d+)")


class APIError(Exception):
    """Structured HTTP / game-rule error returned by the Spice Rush server."""

    def __init__(
        self,
        method: str,
        path: str,
        status_code: int,
        code: str = "",
        message: str = "",
        field_errors: dict[str, str] | None = None,
        retry_after_ms: int = 0,
    ) -> None:
        self.method = method
        self.path = path
        self.status_code = status_code
        self.code = code
        self.message = message
        self.field_errors = field_errors or {}
        self.retry_after_ms = retry_after_ms
        super().__init__(self._format())

    def _format(self) -> str:
        if self.code:
            return f"{self.method} {self.path}: HTTP {self.status_code} [{self.code}] {self.message}"
        if self.message:
            return f"{self.method} {self.path}: HTTP {self.status_code} {self.message}"
        return f"{self.method} {self.path}: HTTP {self.status_code}"


def parse_max_duration_limit(err: BaseException) -> int | None:
    if not isinstance(err, APIError):
        return None
    m = _RE_CONTRACT_DUR_LIMIT.search(err.message)
    if m:
        val = int(m.group(1))
        return val if val > 0 else None
    return None


def parse_high_bid_hint(err: BaseException) -> int | None:
    if not isinstance(err, APIError):
        return None
    m = _RE_HIGH_BID.search(err.message)
    return int(m.group(1)) if m else None


def parse_balance_hint(err: BaseException) -> int | None:
    if not isinstance(err, APIError):
        return None
    m = _RE_INSUFFICIENT_BAL.search(err.message)
    return int(m.group(1)) if m else None


def is_error_code(err: BaseException, code: str) -> bool:
    return isinstance(err, APIError) and err.code == code


class _KeepAlivePool:
    """Thread-safe pool of stdlib HTTPConnection/HTTPSConnection sockets for sub-ms REST calls."""

    def __init__(self, scheme: str, host: str, port: int, base_path: str, timeout: float = 5.0) -> None:
        self.scheme = scheme
        self.host = host
        self.port = port
        self.base_path = base_path
        self.timeout = timeout
        self._ssl_ctx = ssl.create_default_context() if scheme == "https" else None
        self._lock = threading.Lock()
        self._idle: list[tuple[http.client.HTTPConnection, float]] = []

    def make_connection(self, timeout: float | None = None) -> http.client.HTTPConnection:
        eff_timeout = self.timeout if timeout is None else timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=eff_timeout, context=self._ssl_ctx
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=eff_timeout)

    def acquire(self) -> http.client.HTTPConnection:
        now = time.monotonic()
        with self._lock:
            while self._idle:
                conn, last_used = self._idle.pop()
                # Proactively discard sockets idle > 25s so writes never hit a server-closed keep-alive.
                if now - last_used <= 25.0:
                    return conn
                try:
                    conn.close()
                except Exception:
                    pass
        return self.make_connection()

    def release(self, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            if len(self._idle) < 12:
                self._idle.append((conn, time.monotonic()))
                return
        try:
            conn.close()
        except Exception:
            pass

    def close_all(self) -> None:
        with self._lock:
            conns = list(self._idle)
            self._idle.clear()
        for conn, _ in conns:
            try:
                conn.close()
            except Exception:
                pass


class GameClient:
    """Resilient REST & SSE client with strict integer validation, local bid cooldown & 429 handling."""

    def __init__(self, base_url: str, api_key: str) -> None:
        cleaned = base_url.strip().rstrip("/")
        parsed = urllib.parse.urlsplit(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid server URL: {base_url!r}")
        scheme = parsed.scheme
        host = parsed.hostname
        port = parsed.port or (443 if scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")

        self.base_url = cleaned
        self.api_key = api_key.strip()
        self._pool = _KeepAlivePool(scheme=scheme, host=host, port=port, base_path=base_path, timeout=5.0)

        self._lock = threading.Lock()
        self._rate_limited_until = 0.0
        self._next_bid_allowed_at = 0.0

    def close(self) -> None:
        self._pool.close_all()

    def open_raw_sse_connection(self) -> http.client.HTTPConnection:
        """Open a dedicated streaming connection for GET /stream (60s socket read timeout > 15s heartbeat)."""
        return self._pool.make_connection(timeout=60.0)

    def full_request_path(self, path: str) -> str:
        return f"{self._pool.base_path}{path}"

    def can_bid_now(self) -> bool:
        now = time.monotonic()
        with self._lock:
            allowed_at = max(self._next_bid_allowed_at, self._rate_limited_until)
        return now >= allowed_at

    def get_me(self) -> TeamInfo:
        return TeamInfo.from_dict(self._do_json("GET", "/teams/me"))

    def set_display_name(self, display_name: str) -> None:
        self._do_json("PUT", "/teams/me", {"displayName": str(display_name)})

    def get_game_state(self) -> GameStateResponse:
        return GameStateResponse.from_dict(self._do_json("GET", "/game/state"))

    def get_store_detail(self, store_id: int) -> StoreDetailResponse:
        return StoreDetailResponse.from_dict(self._do_json("GET", f"/stores/{strict_int(store_id, 'storeId')}"))

    def get_suppliers(self) -> list[Supplier]:
        raw = self._do_json("GET", "/suppliers")
        return [Supplier.from_dict(item) for item in (raw or ())]

    def get_leaderboard(self) -> list[LeaderboardEntry]:
        raw = self._do_json("GET", "/leaderboard")
        return [LeaderboardEntry.from_dict(item) for item in (raw or ())]

    def place_bid(self, round_id: int, amount: int, cooldown_ms: int = 500) -> None:
        rid = strict_int(round_id, "roundId")
        amt = strict_int(amount, "amount")
        cd_sec = max(50, int(cooldown_ms)) / 1000.0

        now = time.monotonic()
        with self._lock:
            if now < self._next_bid_allowed_at:
                rem_ms = int((self._next_bid_allowed_at - now) * 1000)
                raise APIError(
                    method="POST",
                    path="/auction/bid",
                    status_code=429,
                    code="LOCAL_BID_COOLDOWN",
                    message=f"local cooldown {rem_ms}ms remaining",
                    retry_after_ms=rem_ms,
                )
            # Reserve cooldown immediately (+20ms safety buffer) so concurrent callers never double-fire.
            self._next_bid_allowed_at = now + cd_sec + 0.020

        try:
            self._do_json("POST", "/auction/bid", {"roundId": rid, "amount": amt})
        except APIError as err:
            if err.status_code == 429 and err.retry_after_ms > 0:
                server_allow = time.monotonic() + (err.retry_after_ms + 15) / 1000.0
                with self._lock:
                    if server_allow > self._next_bid_allowed_at:
                        self._next_bid_allowed_at = server_allow
            raise

    def submit_contract(self, req: ContractRequest) -> None:
        self._do_json("POST", "/contracts", req.to_payload())

    def cancel_contract(self, contract_id: int) -> None:
        cid = strict_int(contract_id, "contractId")
        self._do_json("DELETE", f"/contracts/{cid}")

    def set_pricing(self, store_id: int, price: int) -> None:
        sid = strict_int(store_id, "storeId")
        p = strict_int(price, "price")
        self._do_json(
            "PUT",
            f"/stores/{sid}/pricing",
            {
                "productCategory": PRODUCT_CATEGORY,
                "qualityTier": QUALITY_TIER,
                "price": p,
            },
        )

    def _wait_rate_limit(self) -> None:
        with self._lock:
            until = self._rate_limited_until
        wait = until - time.monotonic()
        if wait > 0:
            time.sleep(wait)

    def _do_json(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        self._wait_rate_limit()

        payload_bytes: bytes | None = None
        headers = {
            "X-Api-Key": self.api_key,
            "Connection": "keep-alive",
            "Accept": "application/json",
        }
        if body is not None:
            payload_bytes = json.dumps(body, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"

        full_path = self.full_request_path(path)
        attempts = 2 if method == "GET" else 1
        last_exc: Exception | None = None

        for attempt in range(attempts):
            conn = self._pool.acquire() if attempt == 0 else self._pool.make_connection()
            try:
                conn.request(method, full_path, body=payload_bytes, headers=headers)
                resp = conn.getresponse()
                raw = resp.read(2 * 1024 * 1024)
                status = resp.status
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                conn_hdr = resp_headers.get("connection", "").lower()
                if "close" in conn_hdr:
                    conn.close()
                else:
                    self._pool.release(conn)
                break
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError) as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                last_exc = exc
                if attempt + 1 >= attempts:
                    raise
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                raise
        else:
            assert last_exc is not None
            raise last_exc

        if status >= 400:
            api_err = self._parse_error(method, path, status, resp_headers, raw)
            if status == 429 and api_err.code != "BID_RATE_LIMITED":
                wait_ms = api_err.retry_after_ms if api_err.retry_after_ms > 0 else 1000
                until = time.monotonic() + (wait_ms / 1000.0)
                with self._lock:
                    if until > self._rate_limited_until:
                        self._rate_limited_until = until
            raise api_err

        if not raw:
            return None
        return json.loads(raw.decode("utf-8"))

    @staticmethod
    def _parse_error(
        method: str, path: str, status: int, headers: dict[str, str], raw: bytes
    ) -> APIError:
        retry_after_ms = 0
        ra = headers.get("retry-after", "").strip()
        if ra.isdigit() and int(ra) > 0:
            retry_after_ms = int(ra) * 1000

        code = ""
        message = ""
        field_errors: dict[str, str] = {}

        if raw:
            text = raw.decode("utf-8", errors="replace").strip()
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    code = str(parsed.get("code") or "")
                    message = str(parsed.get("error") or "")
                    if isinstance(parsed.get("errors"), dict):
                        field_errors = {str(k): str(v) for k, v in parsed["errors"].items()}
                    ra_body = parsed.get("retryAfterMs")
                    if isinstance(ra_body, (int, float)) and int(ra_body) > 0:
                        retry_after_ms = int(ra_body)
                    if not message and field_errors:
                        message = "; ".join(f"{k}: {v}" for k, v in field_errors.items())
                else:
                    message = text
            except json.JSONDecodeError:
                message = text

        return APIError(
            method=method,
            path=path,
            status_code=status,
            code=code,
            message=message,
            field_errors=field_errors,
            retry_after_ms=retry_after_ms,
        )
