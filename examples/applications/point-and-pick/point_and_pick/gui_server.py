"""Async HTTP/SSE/MJPEG server for the Point and Pick GUI (stdlib only)."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast
from urllib.parse import unquote, urlsplit

from point_and_pick.gui_runtime import GuiController, ModeKind

STATIC_DIR = Path(__file__).resolve().parent / "gui_static"
MAX_HEADER_BYTES = 16_384
MAX_BODY_BYTES = 262_144
MJPEG_BOUNDARY = b"pointandpickframe"
SSE_KEEPALIVE_S = 15.0


@dataclass(frozen=True)
class HttpRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes


class GuiServer:
    """Lightweight asyncio HTTP server bridging the browser UI and GuiController."""

    def __init__(
        self, controller: GuiController, *, host: str = "127.0.0.1", port: int = 8795
    ) -> None:
        self.controller = controller
        self.host = host
        self.port = port
        self._server: asyncio.Server | None = None
        self._launch_task: asyncio.Task[None] | None = None
        self._active_streams: set[asyncio.StreamWriter] = set()

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_client, self.host, self.port
        )
        sockets = self._server.sockets
        if sockets:
            self.port = int(sockets[0].getsockname()[1])

    async def close(self) -> None:
        if self._launch_task is not None and not self._launch_task.done():
            self._launch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._launch_task
        for writer in list(self._active_streams):
            with contextlib.suppress(Exception):
                writer.close()
        self._active_streams.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req = await _read_request(reader)
            if req is None:
                return
            await self._dispatch(req, writer)
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        except Exception as error:
            with contextlib.suppress(Exception):
                await _send_json(writer, 500, {"ok": False, "error": str(error)})
        finally:
            self._active_streams.discard(writer)
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    async def _dispatch(self, req: HttpRequest, writer: asyncio.StreamWriter) -> None:
        path = urlsplit(req.path).path
        if req.method == "GET":
            await self._handle_get(path, writer)
            return
        if req.method == "POST":
            await self._handle_post(path, req.body, writer)
            return
        await _send_json(writer, 405, {"ok": False, "error": "Method not allowed"})

    async def _handle_get(self, path: str, writer: asyncio.StreamWriter) -> None:
        if path in ("/", "/index.html"):
            html = (STATIC_DIR / "index.html").read_bytes()
            await _send_bytes(writer, 200, "text/html; charset=utf-8", html)
            return
        if path == "/api/state":
            await _send_json(
                writer,
                200,
                {
                    "state": self.controller.snapshot(),
                    "logs": self.controller.recent_logs(),
                },
            )
            return
        if path == "/api/events":
            await self._stream_sse(writer)
            return
        if path.startswith("/api/camera/") and path.endswith(".mjpeg"):
            camera = unquote(path[len("/api/camera/") : -len(".mjpeg")])
            await self._stream_mjpeg(writer, camera)
            return
        if path.startswith("/api/camera/") and path.endswith(".jpg"):
            camera = unquote(path[len("/api/camera/") : -len(".jpg")])
            jpeg = self.controller.latest_jpeg(camera)
            if jpeg is None:
                await _send_json(writer, 404, {"ok": False, "error": "No frame yet"})
                return
            await _send_bytes(writer, 200, "image/jpeg", jpeg)
            return
        await _send_json(writer, 404, {"ok": False, "error": "Not found"})

    async def _handle_post(
        self, path: str, body: bytes, writer: asyncio.StreamWriter
    ) -> None:
        payload = _parse_json(body)
        if path == "/api/stop":
            result = await self.controller.emergency_stop()
            await _send_json(writer, 200, result)
            return
        if path == "/api/connect":
            url = payload.get("station_url")
            await self.controller.connect(str(url) if url else None)
            await _send_json(
                writer, 200, {"ok": True, "state": self.controller.snapshot()}
            )
            return
        if path == "/api/launch":
            mode = payload.get("mode")
            if mode not in ("sim", "real"):
                await _send_json(
                    writer, 400, {"ok": False, "error": "mode must be 'sim' or 'real'"}
                )
                return
            headless = bool(payload.get("headless", False))
            phone = bool(payload.get("phone", False))
            self._start_launch(cast(ModeKind, mode), headless=headless, phone=phone)
            await _send_json(writer, 202, {"ok": True, "mode": mode})
            return
        if path == "/api/disconnect":
            stop_managed = bool(payload.get("stop_managed", True))
            await self.controller.disconnect(stop_managed=stop_managed)
            await _send_json(
                writer, 200, {"ok": True, "state": self.controller.snapshot()}
            )
            return
        if path == "/api/request":
            text = str(payload.get("text", ""))
            raw_target = str(payload.get("target", "wrist"))
            target: Literal["wrist", "scene"] = (
                "scene" if raw_target == "scene" else "wrist"
            )
            start_observe = bool(payload.get("start_observe", True))
            result = self.controller.submit_request(
                text, target=target, start_observe=start_observe
            )
            status = 200 if result.get("ok") else 409
            await _send_json(writer, status, result)
            return
        if path == "/api/action":
            action = str(payload.get("action", ""))
            result = await self.controller.run_action(action, payload)
            status = 200 if result.get("ok") else 400
            await _send_json(writer, status, result)
            return
        await _send_json(writer, 404, {"ok": False, "error": "Not found"})

    def _start_launch(self, mode: ModeKind, *, headless: bool, phone: bool) -> None:
        if self._launch_task is not None and not self._launch_task.done():
            self._launch_task.cancel()

        async def _runner() -> None:
            with contextlib.suppress(Exception):
                await self.controller.launch_and_connect(
                    mode, headless=headless, phone=phone
                )

        self._launch_task = asyncio.create_task(_runner())

    async def _stream_sse(self, writer: asyncio.StreamWriter) -> None:
        self._active_streams.add(writer)
        header = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: keep-alive\r\n\r\n"
        )
        writer.write(header.encode("ascii"))
        init_event = {
            "type": "init",
            "state": self.controller.snapshot(),
            "logs": self.controller.recent_logs(),
        }
        writer.write(_sse_chunk(init_event))
        await writer.drain()

        queue = self.controller.subscribe()
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_S)
                    writer.write(_sse_chunk(event))
                except TimeoutError:
                    writer.write(b": keepalive\n\n")
                await writer.drain()
        finally:
            self.controller.unsubscribe(queue)

    async def _stream_mjpeg(self, writer: asyncio.StreamWriter, camera: str) -> None:
        self._active_streams.add(writer)
        self.controller.add_stream_viewer(camera)
        try:
            header = (
                "HTTP/1.1 200 OK\r\n"
                f"Content-Type: multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY.decode()}\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n"
                f"--{MJPEG_BOUNDARY.decode()}\r\n"
            )
            writer.write(header.encode("ascii"))
            await writer.drain()
            last_sent: bytes | None = None
            while True:
                jpeg = self.controller.latest_jpeg(camera)
                if jpeg is None or jpeg is last_sent:
                    jpeg = await self.controller.wait_next_frame(camera, timeout=1.0)
                if jpeg is None:
                    continue
                last_sent = jpeg
                # WHY: Browsers buffer a multipart frame until the closing boundary arrives.
                part = (
                    b"Content-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode("ascii")
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n--"
                    + MJPEG_BOUNDARY
                    + b"\r\n"
                )
                writer.write(part)
                await writer.drain()
                await asyncio.sleep(0.03)
        finally:
            self.controller.remove_stream_viewer(camera)


async def _read_request(reader: asyncio.StreamReader) -> HttpRequest | None:
    raw = await reader.readuntil(b"\r\n\r\n")
    if len(raw) > MAX_HEADER_BYTES:
        raise ValueError("HTTP headers too large")
    head_lines = raw[:-4].decode("latin-1").split("\r\n")
    if not head_lines or not head_lines[0]:
        return None
    parts = head_lines[0].split(" ")
    if len(parts) < 2:
        return None
    method, path = parts[0].upper(), parts[1]
    headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    length = int(headers.get("content-length", "0") or "0")
    if length > MAX_BODY_BYTES:
        raise ValueError("Request body too large")
    body = await reader.readexactly(length) if length > 0 else b""
    return HttpRequest(method=method, path=path, headers=headers, body=body)


def _parse_json(body: bytes) -> dict[str, object]:
    if not body:
        return {}
    parsed = json.loads(body.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("JSON body must be an object")
    return parsed


def _sse_chunk(payload: Mapping[str, object]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


async def _send_bytes(
    writer: asyncio.StreamWriter, status: int, content_type: str, data: bytes
) -> None:
    reason = {
        200: "OK",
        202: "Accepted",
        400: "Bad Request",
        404: "Not Found",
        405: "Method Not Allowed",
        409: "Conflict",
        500: "Internal Server Error",
    }.get(status, "OK")
    header = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(data)}\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n\r\n"
    )
    writer.write(header.encode("ascii"))
    writer.write(data)
    await writer.drain()


async def _send_json(
    writer: asyncio.StreamWriter, status: int, payload: Mapping[str, object]
) -> None:
    data = json.dumps(payload).encode("utf-8")
    await _send_bytes(writer, status, "application/json; charset=utf-8", data)
