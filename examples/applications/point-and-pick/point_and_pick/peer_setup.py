"""Helpers for the GUI Setup tab: local addresses, pairing codes, peer diagnosis.

A pairing code is just the GUI's peer URL with its token as a query parameter,
e.g. ``http://192.168.1.10:8795?token=3f9c...``. Pasting it on the other
computer is enough to connect both robots (see `GuiServer._pair`).
"""

from __future__ import annotations

import asyncio
import ipaddress
import platform
import secrets
import socket
import subprocess
from dataclasses import dataclass
from urllib.parse import parse_qs, urlsplit

import requests

from point_and_pick.peer_link import normalize_peer_spec

DIAGNOSE_TIMEOUT_S = 3.0


@dataclass(frozen=True)
class LocalAddress:
    ip: str
    kind: str  # "tailscale" | "lan" | "other"
    interface: str | None = None

    @property
    def label(self) -> str:
        names = {"tailscale": "Tailscale", "lan": "LAN", "other": "Network"}
        suffix = f", {self.interface}" if self.interface else ""
        return f"{names[self.kind]}{suffix}"

    def to_dict(self) -> dict[str, object]:
        return {
            "ip": self.ip,
            "kind": self.kind,
            "interface": self.interface,
            "label": self.label,
        }


_TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")


def classify_ip(ip: str) -> str:
    addr = ipaddress.ip_address(ip)
    if addr in _TAILSCALE_NET:
        return "tailscale"
    if addr.is_private:
        return "lan"
    return "other"


def is_loopback(ip: str) -> bool:
    candidate = ip.removeprefix("::ffff:")
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return candidate == "localhost"


def local_addresses() -> list[LocalAddress]:
    """Non-loopback IPv4 addresses of this computer, Tailscale first."""
    found: dict[str, str | None] = {}
    for ip, iface in _interface_ips():
        found.setdefault(ip, iface)
    default_ip = route_ip_to("8.8.8.8")  # no packet is sent: UDP connect only
    if default_ip and not is_loopback(default_ip):
        found.setdefault(default_ip, None)
    order = {"tailscale": 0, "lan": 1, "other": 2}
    addresses = [
        LocalAddress(ip, classify_ip(ip), iface)
        for ip, iface in found.items()
        if not is_loopback(ip) and not ip.startswith("169.254.")
    ]
    return sorted(addresses, key=lambda a: (order[a.kind], a.ip))


def _interface_ips() -> list[tuple[str, str | None]]:
    try:
        if platform.system() == "Linux":
            out = subprocess.run(
                ["ip", "-4", "-o", "addr", "show"],
                capture_output=True,
                text=True,
                timeout=2,
            ).stdout
            pairs: list[tuple[str, str | None]] = []
            for line in out.splitlines():
                parts = line.split()
                if "inet" in parts:
                    ip = parts[parts.index("inet") + 1].split("/")[0]
                    pairs.append((ip, parts[1]))
            return pairs
        out = subprocess.run(
            ["ifconfig"], capture_output=True, text=True, timeout=2
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    pairs = []
    iface: str | None = None
    for line in out.splitlines():
        if line and not line[0].isspace():
            iface = line.split(":", 1)[0]
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "inet":
            pairs.append((parts[1], iface))
    return pairs


def route_ip_to(host: str) -> str | None:
    """This computer's IP on the route towards `host` (how the peer sees us)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((host, 9))
            return str(probe.getsockname()[0])
    except OSError:
        return None


def generate_token() -> str:
    return secrets.token_hex(12)


def make_pairing_code(ip: str, port: int, token: str | None) -> str:
    base = f"http://{ip}:{port}"
    return f"{base}?token={token}" if token else base


def parse_pairing_code(code: str) -> tuple[str, str | None]:
    """``http://host:port?token=x`` (or a bare URL / host:port) -> (url, token)."""
    cleaned = code.strip()
    if not cleaned:
        raise ValueError("Paste the other robot's pairing code or URL.")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    split = urlsplit(cleaned)
    token_values = parse_qs(split.query).get("token") or parse_qs(split.fragment).get(
        "token"
    )
    token = token_values[0].strip() if token_values else None
    _, url = normalize_peer_spec(f"{split.scheme}://{split.netloc}{split.path}")
    return url, token or None


async def diagnose_peer(url: str, token: str | None) -> dict[str, object]:
    """Try `/api/peer/info` and explain any failure in operator terms."""
    return await asyncio.to_thread(_diagnose_sync, url, token)


def _diagnose_sync(url: str, token: str | None) -> dict[str, object]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    host = urlsplit(url).hostname or url
    try:
        resp = requests.get(
            f"{url}/api/peer/info", headers=headers, timeout=DIAGNOSE_TIMEOUT_S
        )
    except requests.exceptions.ConnectionError as error:
        if "refused" in str(error).lower():
            return _fail(
                "refused",
                f"Nothing is accepting connections at {url}. Check that the "
                "GUI is running there, and that network access is turned on in "
                "its Setup tab (by default it only listens to its own computer).",
            )
        if "timed out" in str(error).lower():
            return _timeout(host)
        return _fail("unreachable", f"Could not reach {host}: {error}")
    except requests.exceptions.Timeout:
        return _timeout(host)
    if resp.status_code == 401:
        return _fail(
            "token",
            "Reached the other GUI, but it rejected the token. Copy the pairing "
            "code again from its Setup tab (it includes the token).",
        )
    if resp.status_code == 403:
        return _fail("forbidden", "The other GUI refused this request.")
    try:
        info = resp.json()
    except ValueError:
        info = None
    if resp.status_code != 200 or not isinstance(info, dict):
        return _fail(
            "not_peer",
            f"Something answered at {url} (HTTP {resp.status_code}), but it is "
            "not a Point & Pick GUI with peer support. Check the port, and that "
            "both computers run the same branch.",
        )
    return {
        "ok": True,
        "code": "ok",
        "robot_name": info.get("robot_name"),
        "phase": info.get("phase"),
        "mode": info.get("mode"),
        "message": (
            f"Connected to {info.get('robot_name')} "
            f"({info.get('mode') or 'no arm'}, {info.get('phase')})."
        ),
    }


def _timeout(host: str) -> dict[str, object]:
    return _fail(
        "timeout",
        f"No answer from {host}. Check both computers are on the same network "
        "(or both on Tailscale), the IP is right, and the other computer's "
        "firewall allows incoming connections for Python.",
    )


def _fail(code: str, message: str) -> dict[str, object]:
    return {"ok": False, "code": code, "error": message}
