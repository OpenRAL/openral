"""How OpenRAL talks OTLP: which transport, and past which proxy.

One place for the questions ``configure_observability`` and ``openral compliance ship`` must
answer the same way:

* ``otlp_protocol``: gRPC or HTTP, from ``OTEL_EXPORTER_OTLP_PROTOCOL``.
* ``exporter_kwargs``: the endpoint URL of one signal, and no proxy for a loopback collector
  (a robot behind a company proxy still reaches its own dashboard). ``open_url`` is the same
  rule for a plain HTTP GET.

Example:
    >>> is_loopback_url("http://127.0.0.1:4318/healthz"), is_loopback_url("https://otlp.example")
    (True, False)
"""

from __future__ import annotations

import ipaddress
import os
import urllib.request
from collections.abc import Mapping
from http.client import HTTPResponse
from typing import Any, Literal, cast
from urllib.parse import urlsplit

from openral_core.exceptions import ROSConfigError
from opentelemetry.sdk._logs.export import LogRecordExporter

__all__ = [
    "exporter_kwargs",
    "is_loopback_url",
    "log_exporter",
    "open_url",
    "otlp_protocol",
]

_PROTOCOL_ENV = "OTEL_EXPORTER_OTLP_PROTOCOL"

_HTTP_ALIASES = frozenset({"http/protobuf", "http-protobuf", "http"})


def otlp_protocol() -> Literal["grpc", "http/protobuf"]:
    """The transport ``$OTEL_EXPORTER_OTLP_PROTOCOL`` asks for; unset means gRPC.

    Case and surrounding blanks do not matter; ``http`` and ``http-protobuf`` mean
    ``http/protobuf``.

    Raises:
        ROSConfigError: A protocol OpenRAL cannot speak, such as ``http/json``.
    """
    raw = os.environ.get(_PROTOCOL_ENV, "")
    value = raw.lower().strip()
    if value in ("", "grpc"):
        return "grpc"
    if value in _HTTP_ALIASES:
        return "http/protobuf"
    raise ROSConfigError(f"{_PROTOCOL_ENV}={raw!r} is not supported: use grpc or http/protobuf")


def is_loopback_url(url: str) -> bool:
    """Whether ``url`` (or a bare ``host:port``) names this machine."""
    host = urlsplit(url if "//" in url else f"//{url}").hostname or ""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def open_url(request: str | urllib.request.Request, *, timeout: float) -> HTTPResponse:
    """``urllib.request.urlopen``, except that a loopback URL never goes through a proxy.

    Raises:
        urllib.error.URLError: The server cannot be reached (``HTTPError``: it said no).
    """
    url = request if isinstance(request, str) else request.full_url
    direct = [urllib.request.ProxyHandler({})] if is_loopback_url(url) else []
    return cast(HTTPResponse, urllib.request.build_opener(*direct).open(request, timeout=timeout))


def exporter_kwargs(
    endpoint: str,
    signal: Literal["traces", "metrics", "logs"],
    protocol: Literal["grpc", "http/protobuf"],
) -> dict[str, Any]:  # reason: keyword arguments of the OTel exporter classes
    """The constructor arguments that point an OTLP exporter of ``signal`` at ``endpoint``.

    Example:
        >>> exporter_kwargs("https://otlp.example/", "logs", "http/protobuf")
        {'endpoint': 'https://otlp.example/v1/logs'}
    """
    local = is_loopback_url(endpoint)
    if protocol == "grpc":
        no_proxy = {"channel_options": (("grpc.enable_http_proxy", 0),)}
        return {"endpoint": endpoint, **(no_proxy if local else {})}
    kwargs: dict[str, Any] = {"endpoint": f"{endpoint.rstrip('/')}/v1/{signal}"}
    if local:
        kwargs["session"] = _direct_session()
    return kwargs


def _direct_session() -> object:
    """A ``requests`` session that ignores the proxy variables, and only those.

    ``trust_env = False`` would also drop ``REQUESTS_CA_BUNDLE`` and ``.netrc``.
    """
    import requests  # type: ignore[import-untyped,unused-ignore]  # reason: typed since 2.34 only

    class _Direct(requests.Session):  # type: ignore[misc,unused-ignore]  # reason: as above
        def merge_environment_settings(
            self,
            url: str,
            proxies: Mapping[str, str] | None,
            *rest: Any,  # reason: stream, verify and cert pass through untouched
        ) -> Any:  # reason: requests' own settings dict
            return super().merge_environment_settings(
                url, {**(proxies or {}), "no_proxy": "*"}, *rest
            )

    return _Direct()


def log_exporter(endpoint: str) -> LogRecordExporter:
    """An OTLP log exporter for ``endpoint``, over the transport ``otlp_protocol`` names.

    Raises:
        ROSConfigError: ``$OTEL_EXPORTER_OTLP_PROTOCOL`` names an unsupported protocol, or
            ``endpoint`` is no URL HTTP can use.
    """
    protocol = otlp_protocol()
    if protocol != "grpc" and urlsplit(endpoint).scheme not in ("http", "https"):
        raise ROSConfigError(f"{endpoint!r} is not an http:// or https:// URL")
    exporter: type[LogRecordExporter]
    if protocol == "grpc":
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import (
            OTLPLogExporter as _GrpcLog,
        )

        exporter = _GrpcLog
    else:
        from opentelemetry.exporter.otlp.proto.http._log_exporter import (
            OTLPLogExporter as _HttpLog,
        )

        exporter = _HttpLog
    return exporter(**exporter_kwargs(endpoint, "logs", protocol))
