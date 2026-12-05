"""Instructor API client. The bearer token only ever lives in the request header."""
import httpx


class MarketClient:
    def __init__(self, base_url, token, transport=None):
        self.http = httpx.Client(base_url=base_url, timeout=8.0, transport=transport,
                                 headers={"Authorization": f"Bearer {token}"})

    def session(self):
        r = self.http.get("/v1/session")
        r.raise_for_status()
        return r.json()

    def bars(self, limit):
        r = self.http.get("/v1/bars", params={"limit": limit})
        r.raise_for_status()
        return r.json()

    def post(self, path, payload):
        """Return (status|None, body|None, error|None, retry_after|None)."""
        try:
            r = self.http.post(path, json=payload)
        except httpx.HTTPError as exc:
            return None, None, f"{type(exc).__name__}", None
        try:
            body = r.json()
        except ValueError:
            body = None
        retry = r.headers.get("Retry-After")
        retry = float(retry) if retry and retry.replace(".", "", 1).isdigit() else None
        error = None if r.status_code in (200, 201) else str(
            (body or {}).get("message", f"HTTP {r.status_code}"))[:300]
        return r.status_code, body, error, retry
