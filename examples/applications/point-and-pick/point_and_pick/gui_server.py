"""Async HTTP/SSE/MJPEG server for the Point and Pick GUI (stdlib only)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast
from urllib.parse import parse_qs, unquote, urlsplit

from point_and_pick.gui_runtime import GuiController, ModeKind
from point_and_pick.peer_link import post_json
from point_and_pick.peer_setup import (
    diagnose_peer,
    generate_token,
    is_loopback,
    local_addresses,
    make_pairing_code,
    parse_pairing_code,
    route_ip_to,
)

STATIC_DIR = Path(__file__).resolve().parent / "gui_static"
MAX_HEADER_BYTES = 16_384
MAX_BODY_BYTES = 262_144


@dataclass(frozen=True)
class HttpRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes


class GuiServer:
    """Lightweight asyncio HTTP server bridging the browser UI and GuiController."""

    def __init__(
        self,
        controller: GuiController,
        *,
        host: str = "127.0.0.1",
        port: int = 8795,
        allow_remote_ui: bool = False,
    ) -> None:
        self.controller = controller
        self.hosts: list[str] = [host]
        self.port = port
        # WHY: binding beyond localhost exposes the operator controls (requests,
        # motion actions) to the network. Other computers may only use the
        # token-checked /api/peer/* endpoints unless this is explicitly set.
        self.allow_remote_ui = allow_remote_ui
        self._server: asyncio.Server | None = None
        self._launch_task: asyncio.Task[None] | None = None
        self._active_streams: set[asyncio.StreamWriter] = set()

    @property
    def host(self) -> str:
        return self.hosts[0]

    @property
    def url(self) -> str:
        shown = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{shown}:{self.port}/"

    @property
    def network_mode(self) -> str:
        """`local` (this computer only), `all` (0.0.0.0) or `ip` (one address)."""
        if any(h in ("0.0.0.0", "::") for h in self.hosts):
            return "all"
        if all(is_loopback(h) for h in self.hosts):
            return "local"
        return "ip"

    @property
    def network_ip(self) -> str | None:
        return next(
            (
                h
                for h in self.hosts
                if not is_loopback(h) and h not in ("0.0.0.0", "::")
            ),
            None,
        )

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_client,
            self.hosts if len(self.hosts) > 1 else self.hosts[0],
            self.port,
        )
        sockets = self._server.sockets
        if sockets:
            self.port = int(sockets[0].getsockname()[1])

    async def set_network(self, mode: str, ip: str | None = None) -> None:
        """Re-listen on this computer only, all networks, or localhost + one IP."""
        if mode == "local":
            hosts = ["127.0.0.1"]
        elif mode == "all":
            hosts = ["0.0.0.0"]
        elif mode == "ip" and ip:
            hosts = ["127.0.0.1", ip]
        else:
            raise ValueError("Unknown network mode.")
        if hosts == self.hosts:
            return
        if mode != "local" and not self.controller.peer_token:
            self.controller.set_peer_token(generate_token())
        old_hosts = self.hosts
        if self._server is not None:
            # Stop listening only: don't wait for open connections (this very
            # request is one of them).
            self._server.close()
            self._server = None
        self.hosts = hosts
        try:
            await self.start()
        except OSError:
            self.hosts = old_hosts
            await self.start()
            raise
        where = {
            "local": "this computer only",
            "all": "all networks",
            "ip": f"localhost and {ip}",
        }[mode]
        self.controller.log(
            "system", f"GUI now listening on {where} (port {self.port})."
        )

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
            peername = writer.get_extra_info("peername")
            client_ip = str(peername[0]) if peername else ""
            await self._dispatch(req, writer, local=is_loopback(client_ip))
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

    async def _dispatch(
        self, req: HttpRequest, writer: asyncio.StreamWriter, *, local: bool = True
    ) -> None:
        split = urlsplit(req.path)
        is_peer_api = split.path.startswith("/api/peer/")
        if not local and not is_peer_api and not self.allow_remote_ui:
            await _send_json(
                writer,
                403,
                {
                    "ok": False,
                    "error": "This robot's controls are only available on its own "
                    "computer (start gui.py with --allow-remote-ui to change that).",
                },
            )
            return
        if is_peer_api and not self._authorized_peer(req):
            await _send_json(writer, 401, {"ok": False, "error": "Unauthorized peer"})
            return
        if req.method == "GET":
            await self._handle_get(split.path, split.query, writer)
            return
        if req.method == "POST":
            await self._handle_post(split.path, req.body, writer)
            return
        await _send_json(writer, 405, {"ok": False, "error": "Method not allowed"})

    def _authorized_peer(self, req: HttpRequest) -> bool:
        expected = getattr(self.controller, "peer_token", None)
        if not expected:
            return True
        auth = req.headers.get("authorization", "")
        return auth == f"Bearer {expected}"

    async def _handle_get(
        self, path: str, query: str, writer: asyncio.StreamWriter
    ) -> None:
        if path in ("/", "/index.html"):
            html = (STATIC_DIR / "index.html").read_bytes()
            await _send_bytes(writer, 200, "text/html; charset=utf-8", html)
            return
        if path == "/api/setup":
            await _send_json(writer, 200, self.setup_info())
            return
        if path in ("/api/state", "/api/poll"):
            params = parse_qs(query)
            after_raw = params.get("after", ["0"])[0]
            after_id = int(after_raw) if after_raw.isdigit() else 0
            await _send_json(
                writer,
                200,
                {
                    "state": self.controller.snapshot(),
                    "logs": self.controller.recent_logs(after_id),
                },
            )
            return
        if path == "/api/events":
            await self._stream_sse(writer)
            return
        if path == "/api/peer/info":
            await _send_json(writer, 200, self.controller.peer_info())
            return
        if path.startswith("/api/peer/camera/") and path.endswith(".jpg"):
            role = unquote(path[len("/api/peer/camera/") : -len(".jpg")])
            params = parse_qs(query)
            raw = params.get("raw", ["0"])[0] in ("1", "true", "yes")
            jpeg = self.controller.latest_jpeg_by_role(role, raw=raw)
            if jpeg is None:
                await _send_json(writer, 404, {"ok": False, "error": "No frame yet"})
                return
            await _send_bytes(writer, 200, "image/jpeg", jpeg)
            return
        if path.startswith("/api/peers/") and path.endswith(".jpg"):
            # /api/peers/<peer_name>/camera/<role>.jpg
            rest = path[len("/api/peers/") : -len(".jpg")]
            parts = rest.split("/camera/", 1)
            if len(parts) == 2:
                peer_name = unquote(parts[0])
                role = unquote(parts[1])
                jpeg = await self.controller.peer_camera_jpeg(peer_name, role)
                if jpeg is None:
                    await _send_json(
                        writer, 404, {"ok": False, "error": "No peer frame yet"}
                    )
                    return
                await _send_bytes(writer, 200, "image/jpeg", jpeg)
                return
        if path.startswith("/api/camera/") and (
            path.endswith(".jpg") or path.endswith(".mjpeg")
        ):
            suffix = ".mjpeg" if path.endswith(".mjpeg") else ".jpg"
            camera = unquote(path[len("/api/camera/") : -len(suffix)])
            found = self.controller.latest_jpeg_with_seq(camera)
            if found is None:
                await _send_json(writer, 404, {"ok": False, "error": "No frame yet"})
                return
            jpeg, seq = found
            params = parse_qs(query)
            after_raw = params.get("after", [""])[0]
            if after_raw.isdigit() and seq > 0 and int(after_raw) == seq:
                await _send_bytes(
                    writer,
                    204,
                    "image/jpeg",
                    b"",
                    extra_headers={"X-Frame-Seq": str(seq)},
                )
                return
            await _send_bytes(
                writer,
                200,
                "image/jpeg",
                jpeg,
                extra_headers={"X-Frame-Seq": str(seq)},
            )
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
        if path == "/api/peer/stop":
            from_peer = str(payload.get("from_peer", "peer"))
            result = await self.controller.emergency_stop(source=f"peer:{from_peer}")
            await _send_json(writer, 200, result)
            return
        if path == "/api/peers/stop_all":
            result = await self.controller.emergency_stop_all()
            await _send_json(writer, 200, result)
            return
        if path == "/api/peer/command":
            from_peer = str(payload.get("from_peer", "peer"))
            request_text = str(payload.get("request", ""))
            wait = bool(payload.get("wait", True))
            start_observe = bool(payload.get("start_observe", True))
            raw_timeout = payload.get("timeout_s", 120.0)
            timeout_s = (
                float(raw_timeout)
                if isinstance(raw_timeout, (int, float, str))
                else 120.0
            )
            result = await self.controller.handle_peer_command(
                from_peer=from_peer,
                request=request_text,
                wait=wait,
                start_observe=start_observe,
                timeout_s=timeout_s,
            )
            raw_status = result.get("status_code")
            status = (
                200
                if result.get("ok")
                else raw_status
                if isinstance(raw_status, int) and raw_status >= 400
                else 409
            )
            await _send_json(writer, status, result)
            return
        if await self._handle_setup_post(path, payload, writer):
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
            phone = bool(payload.get("phone", True))
            self._start_launch(cast(ModeKind, mode), headless=headless, phone=phone)
            await _send_json(writer, 202, {"ok": True, "mode": mode})
            return
        if path == "/api/phone-invite":
            label = str(payload.get("label") or "scene")
            result = await self.controller.create_phone_invite(label)
            status = (
                200 if result.get("ok") else (409 if result.get("local_only") else 400)
            )
            await _send_json(writer, status, result)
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

    async def _handle_setup_post(
        self, path: str, payload: dict[str, object], writer: asyncio.StreamWriter
    ) -> bool:
        """Pairing, peer-list and Setup-tab routes; False when `path` is not one of them."""
        if path == "/api/peers":
            action = str(payload.get("action", "add"))
            if action == "add":
                spec = str(payload.get("peer", "")).strip()
                token_raw = payload.get("token")
                token = str(token_raw).strip() if token_raw else None
                result = await self.controller.add_peer(spec, token=token)
                status = 200 if result.get("ok") else 400
                await _send_json(writer, status, result)
                return True
            if action == "remove":
                target = str(payload.get("peer", "")).strip()
                result = self.controller.remove_peer(target)
                status = 200 if result.get("ok") else 404
                await _send_json(writer, status, result)
                return True
            await _send_json(writer, 400, {"ok": False, "error": "Invalid peer action"})
            return True
        if path == "/api/peer/pair":
            # A peer pasted our pairing code: add it back so both directions work.
            url = str(payload.get("url", "")).strip()
            token_raw = payload.get("token")
            token = str(token_raw).strip() if token_raw else None
            result = await self.controller.add_peer(url, token=token)
            if result.get("ok"):
                result["robot_name"] = self.controller.robot_name
            await _send_json(writer, 200 if result.get("ok") else 400, result)
            return True
        if path == "/api/setup":
            result = await self.run_setup_action(payload)
            await _send_json(writer, 200 if result.get("ok") else 400, result)
            return True
        return False

    def setup_info(self) -> dict[str, object]:
        """Everything the Setup tab shows (served to this computer only)."""
        ctrl = self.controller
        addresses = local_addresses()
        if self.network_mode == "ip" and self.network_ip:
            share_ip: str | None = self.network_ip
        elif self.network_mode == "all" and addresses:
            share_ip = addresses[0].ip
        else:
            share_ip = None
        return {
            "ok": True,
            "robot_name": ctrl.robot_name,
            "can_rename": ctrl.phase == "disconnected",
            "phase": ctrl.phase,
            "port": self.port,
            "network": {
                "mode": self.network_mode,
                "ip": self.network_ip,
                "hosts": list(self.hosts),
            },
            "addresses": [a.to_dict() for a in addresses],
            "token": ctrl.peer_token,
            "pairing_code": (
                make_pairing_code(share_ip, self.port, ctrl.peer_token)
                if share_ip
                else None
            ),
            "allow_remote_ui": self.allow_remote_ui,
            "gemini_key_set": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        }

    async def run_setup_action(self, payload: dict[str, object]) -> dict[str, object]:
        action = str(payload.get("action", ""))
        ctrl = self.controller
        if action == "set_name":
            return ctrl.set_robot_name(str(payload.get("name", "")))
        if action == "set_network":
            mode = str(payload.get("mode", "local"))
            ip_raw = payload.get("ip")
            try:
                await self.set_network(mode, str(ip_raw) if ip_raw else None)
            except (OSError, ValueError) as error:
                return {"ok": False, "error": f"Could not change network: {error}"}
            return {"ok": True, "setup": self.setup_info()}
        if action == "new_token":
            ctrl.set_peer_token(generate_token())
            ctrl.log(
                "system",
                "New peer token: paired robots must re-pair with the new code.",
            )
            return {"ok": True, "setup": self.setup_info()}
        if action == "test_peer":
            try:
                url, token = parse_pairing_code(str(payload.get("code", "")))
            except ValueError as error:
                return {"ok": False, "error": str(error)}
            endpoint = ctrl.peers.resolve_endpoint(url)
            fallback = endpoint.token if endpoint is not None else ctrl.peer_token
            return await diagnose_peer(url, token or fallback)
        if action == "pair":
            return await self._pair(str(payload.get("code", "")))
        return {"ok": False, "error": f"Unknown setup action {action!r}."}

    async def _pair(self, code: str) -> dict[str, object]:
        """Connect both directions from one pasted pairing code."""
        ctrl = self.controller
        steps: list[str] = []
        try:
            url, token = parse_pairing_code(code)
        except ValueError as error:
            return {"ok": False, "error": str(error), "steps": steps}
        their_token = token or ctrl.peer_token
        diag = await diagnose_peer(url, their_token)
        if not diag.get("ok"):
            return {**diag, "steps": steps}
        peer_name = str(diag.get("robot_name") or "")
        if peer_name.lower() == ctrl.robot_name.lower():
            return {
                "ok": False,
                "error": f"Both robots are named {peer_name!r}. That is this "
                "robot's own code, or you need to rename one robot first.",
                "steps": steps,
            }
        steps.append(f"Reached {peer_name} at {url}.")
        if token and not ctrl.peer_token:
            ctrl.set_peer_token(token)
            steps.append("Using the same token on this robot.")

        host = urlsplit(url).hostname or ""
        my_ip = route_ip_to(host)
        if my_ip is None:
            return {
                "ok": False,
                "error": f"This computer has no network route to {host}.",
                "steps": steps,
            }
        if not is_loopback(my_ip) and self.network_mode == "local":
            await self.set_network("ip", my_ip)
            steps.append(
                f"Turned on network access on {my_ip} so {peer_name} can reply."
            )
        my_url = f"http://{my_ip}:{self.port}"

        added = await ctrl.add_peer(url, token=their_token)
        if not added.get("ok"):
            return {**added, "steps": steps}
        steps.append(f"Added {peer_name} as a peer here.")
        try:
            back = await post_json(
                f"{url}/api/peer/pair",
                {"url": my_url, "token": ctrl.peer_token},
                token=their_token,
                timeout_s=10.0,
            )
        except Exception as error:
            back = {"ok": False, "error": str(error)}
        if not back.get("ok"):
            return {
                "ok": False,
                "error": f"{peer_name} was added here, but it could not add this "
                f"robot back ({back.get('error')}). Paste this robot's pairing "
                f"code into {peer_name}'s Setup tab instead.",
                "steps": steps,
            }
        steps.append(f"{peer_name} added this robot ({ctrl.robot_name}) back.")
        return {
            "ok": True,
            "peer": peer_name,
            "message": f"Paired with {peer_name} in both directions.",
            "steps": steps,
        }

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
        # WHY: Browsers cap HTTP/1.1 to 6 connections per origin. Returning one
        # init frame and closing immediately prevents stale background tabs from
        # holding persistent sockets and starving camera/stop requests.
        init_body = _sse_chunk(
            {
                "type": "init",
                "state": self.controller.snapshot(),
                "logs": self.controller.recent_logs(),
            }
        )
        header = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            f"Content-Length: {len(init_body)}\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n"
        )
        writer.write(header.encode("ascii"))
        writer.write(init_body)
        await writer.drain()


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
    writer: asyncio.StreamWriter,
    status: int,
    content_type: str,
    data: bytes,
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> None:
    reason = {
        200: "OK",
        202: "Accepted",
        204: "No Content",
        400: "Bad Request",
        401: "Unauthorized",
        403: "Forbidden",
        404: "Not Found",
        405: "Method Not Allowed",
        409: "Conflict",
        500: "Internal Server Error",
        504: "Gateway Timeout",
    }.get(status, "OK")
    extra_block = ""
    if extra_headers:
        extra_block = "".join(f"{k}: {v}\r\n" for k, v in extra_headers.items())
    header = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(data)}\r\n"
        f"{extra_block}"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n\r\n"
    )
    writer.write(header.encode("ascii"))
    if data:
        writer.write(data)
    await writer.drain()


async def _send_json(
    writer: asyncio.StreamWriter, status: int, payload: Mapping[str, object]
) -> None:
    data = json.dumps(payload).encode("utf-8")
    await _send_bytes(writer, status, "application/json; charset=utf-8", data)
