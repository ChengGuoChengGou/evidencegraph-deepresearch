from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit


Resolver = Callable[..., list[tuple[Any, ...]]]


def validate_public_http_url(
    url: str,
    *,
    resolver: Resolver = socket.getaddrinfo,
) -> None:
    parts = urlsplit(url.strip())
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        raise ValueError("Unsafe URL: only public http/https targets are allowed")

    hostname = parts.hostname.lower().rstrip(".")
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise ValueError("Unsafe URL: localhost is not allowed")

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        address = None

    if address is not None:
        _require_public_address(address)
        return

    port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
    try:
        resolved = resolver(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Unsafe URL: hostname could not be validated: {hostname}") from exc

    addresses = {
        ipaddress.ip_address(item[4][0])
        for item in resolved
        if len(item) > 4 and item[4]
    }
    if not addresses:
        raise ValueError(f"Unsafe URL: hostname did not resolve: {hostname}")
    for resolved_address in addresses:
        _require_public_address(resolved_address)


def _require_public_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    if (
        not address.is_global
        or address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_unspecified
        or address.is_reserved
    ):
        raise ValueError(f"Unsafe URL: non-public address is not allowed: {address}")
