"""Read-only, resource-bounded public portfolio demo safeguards."""
import asyncio
from collections import OrderedDict, deque
from time import monotonic
from starlette.responses import JSONResponse

DEMO_WORKSPACE = "0" * 64
DEMO_FILES = ("rag-field-guide.md", "data-privacy-guide.md", "machine-learning-guide.md")
MAX_BODY = 8192


class DemoGuard:
    """Small single-process guard; not a substitute for edge-level DDoS protection."""
    def __init__(self, app):
        self.app = app
        self.global_times = deque()
        self.clients = OrderedDict()
        self.active = 0

    def allow(self, client):
        now = monotonic()
        cutoff = now - 60
        while self.global_times and self.global_times[0] <= cutoff:
            self.global_times.popleft()
        if len(self.global_times) >= 60 or self.active >= 4:
            return False
        times = self.clients.pop(client, deque())
        while times and times[0] <= cutoff:
            times.popleft()
        self.clients[client] = times
        while len(self.clients) > 1024:
            self.clients.popitem(last=False)
        if len(times) >= 12:
            return False
        times.append(now)
        self.global_times.append(now)
        self.active += 1
        return True

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def secure_send(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers += [
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"x-frame-options", b"DENY"),
                    (b"content-security-policy", b"default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"),
                    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
                ]
                if scope["path"].startswith("/api/"):
                    headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        async def reject(code, detail, headers=None):
            await JSONResponse({"detail": detail}, status_code=code, headers=headers or {})(scope, receive, secure_send)

        method, path = scope["method"], scope["path"]
        if method in {"GET", "HEAD"}:
            await self.app(scope, receive, secure_send)
            return
        if method != "POST" or path != "/api/chat":
            await reject(403, "This public portfolio demo has a read-only sample knowledge base. Use the local version to upload or delete files.")
            return
        headers = dict(scope.get("headers", []))
        if headers.get(b"content-type", b"").split(b";")[0].strip().lower() != b"application/json":
            await reject(415, "Send a JSON question.")
            return
        try:
            size = int(headers.get(b"content-length", b"0"))
            if size < 0 or size > MAX_BODY:
                raise ValueError()
        except ValueError:
            await reject(413, "Question payload is too large.")
            return

        # Use only the peer provided by ASGI; never trust arbitrary user-supplied IP headers.
        peer = scope.get("client")
        client = peer[0] if peer else "unknown"
        if not self.allow(client):
            await reject(429, "The public demo is busy. Please try again shortly.", {"Retry-After": "60"})
            return
        try:
            async def read_body():
                body = bytearray()
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return None
                    if message["type"] != "http.request":
                        continue
                    part = message.get("body", b"")
                    if len(body) + len(part) > MAX_BODY:
                        raise ValueError()
                    body.extend(part)
                    if not message.get("more_body", False):
                        return bytes(body)

            try:
                body = await asyncio.wait_for(read_body(), timeout=5)
            except ValueError:
                await reject(413, "Question payload is too large.")
                return
            except TimeoutError:
                await reject(408, "Request timed out.")
                return
            if body is None:
                return
            delivered = False

            async def replay():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay, secure_send)
        finally:
            self.active -= 1
