"""Local loopback, origin, and API-key authentication helpers for Ziggart HTTP routes."""

from __future__ import annotations

import hmac
import ipaddress
import os
import re
from typing import Any
from urllib.parse import urlparse

try:
    from aiohttp import web
except Exception:  # pragma: no cover - allows import in minimal test envs
    web = None  # type: ignore[assignment]


_LOCAL_ORIGIN_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_FORWARDED_FOR_RE = re.compile(r'^for\s*=\s*("?)([^;,"\s]+)\1$', re.IGNORECASE)


def _get_header(request: Any, name: str) -> str:
    headers = getattr(request, "headers", None)
    if headers is None:
        return ""
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val).strip()
        target = name.lower()
        if hasattr(headers, "items"):
            try:
                for k, v in headers.items():
                    if str(k).lower() == target and v is not None:
                        return str(v).strip()
            except Exception:
                pass
    return ""


def _get_all_headers(request: Any, name: str) -> list[str]:
    headers = getattr(request, "headers", None)
    if headers is None:
        return []
    target = name.lower()
    if hasattr(headers, "getall"):
        try:
            return [str(v).strip() for v in headers.getall(name, []) if str(v).strip()]
        except Exception:
            pass
    if hasattr(headers, "items"):
        try:
            return [
                str(v).strip()
                for k, v in headers.items()
                if str(k).lower() == target and v is not None and str(v).strip()
            ]
        except Exception:
            pass
    single = _get_header(request, name)
    return [single] if single else []


def _strip_ip_port(raw: str) -> str:
    cleaned = (raw or "").strip().strip('"').strip("'")
    if not cleaned:
        return ""
    if cleaned.startswith("["):
        end_bracket = cleaned.find("]")
        if end_bracket != -1:
            return cleaned[1:end_bracket]
        return cleaned.strip("[]")
    # Handle IPv4 with port (e.g. 127.0.0.1:8188) without breaking IPv6 (e.g. ::1)
    if cleaned.count(":") == 1 and "." in cleaned:
        host, _port = cleaned.split(":", 1)
        return host
    return cleaned


def _is_loopback_ip(raw: str) -> bool:
    candidate = _strip_ip_port(raw)
    if not candidate:
        return False
    # Strip IPv6 zone index if present (loopback should not need one, but safe)
    if "%" in candidate:
        candidate = candidate.split("%", 1)[0]
    try:
        ip_obj = ipaddress.ip_address(candidate)
    except ValueError:
        return False
    if ip_obj.is_loopback:
        return True
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    return bool(mapped is not None and mapped.is_loopback)


def _extract_peer_ips(request: Any) -> list[str]:
    ips: list[str] = []
    remote_raw = getattr(request, "remote", None)
    if isinstance(remote_raw, (str, ipaddress.IPv4Address, ipaddress.IPv6Address)):
        remote_str = str(remote_raw).strip()
        if remote_str:
            ips.append(remote_str)

    transport = getattr(request, "transport", None)
    if transport is not None and hasattr(transport, "get_extra_info"):
        try:
            peer = transport.get_extra_info("peername")
            if isinstance(peer, (tuple, list)) and peer:
                peer_host = peer[0]
                if isinstance(peer_host, (str, ipaddress.IPv4Address, ipaddress.IPv6Address)):
                    peer_str = str(peer_host).strip()
                    if peer_str:
                        ips.append(peer_str)
        except Exception:
            pass
    return ips


def is_loopback_request(request: Any) -> bool:
    """
    Return True if the request originates from a loopback peer IP and any
    forwarded proxy headers (`X-Forwarded-For`, `X-Real-IP`, `Forwarded`)
    only list loopback addresses.
    """
    if request is None:
        return False

    peer_ips = _extract_peer_ips(request)
    if not peer_ips:
        return False
    if not all(_is_loopback_ip(ip) for ip in peer_ips):
        return False

    for xff in _get_all_headers(request, "X-Forwarded-For"):
        for hop in xff.split(","):
            hop_clean = hop.strip()
            if hop_clean and not _is_loopback_ip(hop_clean):
                return False

    for x_real in _get_all_headers(request, "X-Real-IP"):
        for hop in x_real.split(","):
            hop_clean = hop.strip()
            if hop_clean and not _is_loopback_ip(hop_clean):
                return False

    for fwd in _get_all_headers(request, "Forwarded"):
        if not _is_valid_forwarded_header(fwd):
            return False

    return True


def _is_valid_forwarded_header(raw_forwarded: str) -> bool:
    """
    Validate an RFC 7239 `Forwarded` header by requiring every comma-separated
    element to contain at least one valid `for=` directive resolving to a loopback IP.
    """
    elements = [elem.strip() for elem in raw_forwarded.split(",")]
    if not elements or any(not elem for elem in elements):
        return False
    for elem in elements:
        for_count = 0
        for param in elem.split(";"):
            part = param.strip()
            if not part:
                continue
            key, eq, _ = part.partition("=")
            if eq and key.strip().lower() == "for":
                match = _FORWARDED_FOR_RE.match(part)
                if not match or not _is_loopback_ip(match.group(2).strip()):
                    return False
                for_count += 1
        if for_count == 0:
            return False
    return True


def _is_local_url_host(raw_url: str) -> bool:
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return True
    if cleaned.lower() == "null":
        return False
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").strip().lower()
    if not host and "://" not in cleaned and not cleaned.startswith("/"):
        parsed = urlparse(f"http://{cleaned}")
        host = (parsed.hostname or "").strip().lower()
    return host in _LOCAL_ORIGIN_HOSTS or _is_loopback_ip(host)


def _is_local_host_header(raw_host: str) -> bool:
    cleaned = (raw_host or "").strip()
    if not cleaned or "://" in cleaned or "@" in cleaned or "/" in cleaned:
        return False
    if cleaned.lower() in _LOCAL_ORIGIN_HOSTS:
        return True
    parsed = urlparse(f"http://{cleaned}")
    if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
        return False
    try:
        _ = parsed.port
    except ValueError:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    return host in _LOCAL_ORIGIN_HOSTS or _is_loopback_ip(host)


def is_valid_local_origin(request: Any) -> bool:
    """
    Validate `Host` (when present, against local loopback hosts to block DNS rebinding)
    and `Origin` (or `Referer` when `Origin` is absent on mutating calls), while allowing
    empty/missing headers for programmatic local HTTP clients.
    """
    if request is None:
        return False

    host_headers = _get_all_headers(request, "Host")
    if len(host_headers) > 1:
        return False
    if host_headers and not _is_local_host_header(host_headers[0]):
        return False

    origin = _get_header(request, "Origin")
    if origin:
        return _is_local_url_host(origin)

    method = str(getattr(request, "method", "GET") or "GET").upper()
    if method in _MUTATING_METHODS:
        referer = _get_header(request, "Referer")
        if referer:
            return _is_local_url_host(referer)

    return True


def _extract_request_api_key(request: Any) -> str:
    auth_header = _get_header(request, "Authorization")
    if auth_header:
        parts = auth_header.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    return _get_header(request, "X-Ziggart-Api-Key")


def verify_local_or_token(request: Any) -> tuple[bool, str]:
    """
    Authorize a request via `ZIGGART_API_KEY` (Bearer or `X-Ziggart-Api-Key`)
    or via loopback + valid local origin check.
    """
    configured_key = (os.environ.get("ZIGGART_API_KEY") or "").strip()
    if configured_key:
        supplied_key = _extract_request_api_key(request)
        if supplied_key and hmac.compare_digest(supplied_key, configured_key):
            return (True, "api_key")

    if is_loopback_request(request):
        if not is_valid_local_origin(request):
            return (False, "Cross-origin request rejected")
        return (True, "loopback")

    return (False, "Remote access denied; loopback or ZIGGART_API_KEY required")


def require_local_or_token(request: Any) -> Any:
    """
    Return `None` when the request is authorized, or a 403 `web.json_response`
    when denied.
    """
    ok, reason = verify_local_or_token(request)
    if ok:
        return None
    if web is not None:
        return web.json_response({"ok": False, "error": reason}, status=403)
    return {"ok": False, "error": reason, "status": 403}
