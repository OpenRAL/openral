"""How OpenRAL talks OTLP: which transport, past which proxy, and what counts as accepted.

One place for the three questions ``configure_observability`` and ``openral compliance ship``
must answer the same way:

* ``otlp_protocol``: gRPC or HTTP, from ``OTEL_EXPORTER_OTLP_PROTOCOL``.
* ``exporter_kwargs``: the endpoint URL of one signal, and no proxy for a collector on the
  deployer's own network (a robot behind a company proxy still reaches its own dashboard).
  ``open_url`` is the same rule for a plain HTTP GET.
* ``on_own_network``: whether a collector is the deployer's own, or needs their consent.
* ``build_exporter``: no token goes in clear text to a collector that may be somebody else's.
* ``watch_answers``: what the collector answered to each export. The OpenTelemetry exporters
  look at the status alone, so a rejected record, a login page or a redirect would pass as
  delivered.

Example:
    >>> is_loopback_url("http://127.0.0.1:4318/healthz"), is_loopback_url("https://otlp.example")
    (True, False)
"""

from __future__ import annotations

import base64
import contextlib
import functools
import ipaddress
import json
import logging
import os
import re
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from http.client import HTTPResponse
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast
from urllib.parse import urlsplit

from openral_core.exceptions import ROSConfigError
from opentelemetry.sdk._logs.export import LogRecordExporter

if TYPE_CHECKING:
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceResponse

__all__ = [
    "Answer",
    "build_exporter",
    "clear_text_to_others",
    "credential_variables",
    "exporter_kwargs",
    "is_insecure",
    "is_loopback_url",
    "log_exporter",
    "on_own_network",
    "open_url",
    "otlp_protocol",
    "watch_answers",
    "without_password",
    "without_user",
]

_Signal = Literal["traces", "metrics", "logs"]
_Transport = Literal["grpc", "http/protobuf"]
_LOG = logging.getLogger(__name__)
_URL = re.compile(r"((?:[a-zA-Z][\w+.-]*:)?//)?([^/?#]*)(.*)", re.DOTALL)
"""The scheme, ``user:password@host:port``, and the rest: where the exporters split a URL."""
_HIDDEN = "<hidden: it may hold a password>"
_SOCKET = re.compile(r"unix(-abstract)?:(?!//[^/?#])")
"""A Unix socket. With a host after ``//``, the exporters connect to that host."""
_OWN_NETWORKS = [
    ipaddress.ip_network(block)
    for block in (
        *("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16"),
        *("::1/128", "fc00::/7", "fe80::/10"),
        *("0.0.0.0/32", "::/128"),  # as an address to connect to: this machine
    )
]
"""Not ``is_private``: that is also true for 6to4 and Teredo, which lead to a public address."""

_PROTOCOL_ENV = "OTEL_EXPORTER_OTLP_PROTOCOL"

_HTTP_ALIASES = frozenset({"http/protobuf", "http-protobuf", "http"})
_HTTP_OK = range(200, 300)
_HTTP_REDIRECT = range(300, 400)
_HTTP_TRY_LATER = frozenset({408, 429, 502, 503, 504})
"""Not a verdict on the record: OTLP/HTTP's retryable statuses, and a request timeout."""
_GRPC_TRY_LATER = frozenset({"UNAVAILABLE", "DEADLINE_EXCEEDED", "CANCELLED", "ABORTED"})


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


def without_password(endpoint: str) -> str:
    """The scheme, host and port of ``endpoint``, for a log line.

    Not the path and query, which may hold an API key. An ``@`` there may also belong to a
    password with an unescaped ``/``, ``?`` or ``#``: all of the endpoint is hidden then.

    Example:
        >>> without_password("http://robot:s3cret@otlp.example:4318/v1?key=s3cret")
        'http://otlp.example:4318'
        >>> without_password("http://robot:s3/cret@otlp.example:4318")
        '<hidden: it may hold a password>'
    """
    scheme, host, rest = cast("re.Match[str]", _URL.fullmatch(endpoint)).groups(default="")
    if "@" in rest:
        return _HIDDEN
    # ``dns:///otlp.example:4317`` has its host where a URL has its path.
    shown = host.rpartition("@")[2] or re.split("[?#]", rest)[0]
    return f"{scheme}{shown}"


def without_user(endpoint: str) -> str:
    """``endpoint`` without the ``user:password@`` that an exporter would send.

    For a collector that must not get the password; a log line takes ``without_password``.

    Example:
        >>> without_user("http://robot:s3cret@otlp.example:4318/v1")
        'http://otlp.example:4318/v1'
    """
    scheme, host, rest = cast("re.Match[str]", _URL.fullmatch(endpoint)).groups(default="")
    return f"{scheme}{host.rpartition('@')[2]}{rest}"


def on_own_network(endpoint: str) -> bool:
    """Whether ``endpoint`` is certainly on this machine or the deployer's own network.

    That is a loopback, private or link-local address, a host name without a dot (a compose
    service, a LAN machine) or a Unix socket. Everything else is not, also what cannot be read:
    gRPC has target names of its own (``dns:///otlp.example.com:4317``, ``ipv4:8.8.8.8:4317``).

    Example:
        >>> on_own_network("http://otelcol:4317"), on_own_network("dns:///otelcol:4317")
        (True, False)
    """
    try:
        url = urlsplit(endpoint if "//" in endpoint else f"//{endpoint}")
        if _SOCKET.match(endpoint):
            return True
        _ = url.port  # a ValueError for `ipv4:8.8.8.8:4317` and `dns:otlp`
    except ValueError:
        return False
    # Any other scheme (``grpc://``) is dropped by the exporters, which connect to the host.
    if url.scheme in ("dns", "ipv4", "ipv6", "unix", "xds"):
        return False
    host = url.hostname or ""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # A number is an address too: 134744072 and 0x8080808 are 8.8.8.8.
        return re.fullmatch(r"(?!(\d+|0x[\da-f]*)$)[\w-]+", host) is not None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return any(address in network for network in _OWN_NETWORKS)


def credential_variables(env: Mapping[str, str] | None = None) -> list[str]:
    """The variables that hold a collector's token, or name its provider.

    Of ``env``, or of this process's environment.

    They belong to the collector of ``OTEL_EXPORTER_OTLP_ENDPOINT``: whoever points a process
    at another one takes them out.
    """
    return [
        name
        for name, value in (os.environ if env is None else env).items()
        if value
        and name.startswith("OTEL_")
        and "_OTLP_" in name
        and name.endswith(("_HEADERS", "_CREDENTIAL_PROVIDER"))
    ]


def _asked_insecure(signal: _Signal) -> bool | None:
    """What ``OTEL_EXPORTER_OTLP_INSECURE`` or the signal's own variable says, if it does."""
    for name in (f"OTEL_EXPORTER_OTLP_{signal.upper()}_INSECURE", "OTEL_EXPORTER_OTLP_INSECURE"):
        said = os.environ.get(name, "").strip().lower()
        if said in ("true", "1", "false", "0"):
            return said in ("true", "1")
    return None


def _may_be_plain(endpoint: str) -> bool:
    """Whether a token may go there without TLS. ``*.localhost`` is this machine too."""
    return on_own_network(endpoint) or is_loopback_url(endpoint)


def is_insecure(endpoint: str, signal: _Signal) -> bool:
    """Whether gRPC goes to ``endpoint`` without TLS.

    ``https://`` is always TLS. Then ``OTEL_EXPORTER_OTLP_INSECURE`` decides (or the signal's
    own, ``OTEL_EXPORTER_OTLP_TRACES_INSECURE``). Without it, ``http://`` and a collector on
    the deployer's own network are not encrypted, and any other address is.
    """
    scheme = urlsplit(endpoint).scheme
    asked = _asked_insecure(signal)
    if scheme == "https":
        return False
    return asked if asked is not None else scheme == "http" or _may_be_plain(endpoint)


def clear_text_to_others(endpoint: str, signal: _Signal, protocol: _Transport) -> bool:
    """Whether what goes to ``endpoint`` is not encrypted, and may reach somebody else.

    An endpoint that cannot be read counts as such.

    Example:
        >>> clear_text_to_others("http://otlp.example.com:4318", "traces", "http/protobuf")
        True
        >>> clear_text_to_others("HTTPS://otlp.example.com:4318", "traces", "http/protobuf")
        False
    """
    try:
        if protocol == "grpc":
            encrypted = not is_insecure(endpoint, signal)
        else:
            encrypted = urlsplit(endpoint).scheme == "https"
        return not encrypted and not _may_be_plain(endpoint)
    except ValueError:
        return True


def _token_variables(signal: _Signal, protocol: _Transport) -> list[str]:
    """The ``credential_variables`` that an exporter of ``signal`` reads."""
    # A provider's HTTP session may hold a token. gRPC asks its provider only with TLS.
    kinds = ("_HEADERS",) if protocol == "grpc" else ("_HEADERS", "_CREDENTIAL_PROVIDER")
    others = [f"_{name}_" for name in ("TRACES", "METRICS", "LOGS") if name != signal.upper()]
    return [
        name
        for name in credential_variables()
        if name.endswith(kinds) and not any(other in name for other in (*others, "_GRPC_"))
    ]


def _shows_credentials(endpoint: str, signal: _Signal, protocol: _Transport) -> bool:
    """Whether an exporter would send a token or password in clear text to somebody else."""
    held = (
        without_user(endpoint) != endpoint
        or _token_variables(signal, protocol)
        or (protocol != "grpc" and _in_netrc(endpoint))
    )
    return bool(held) and clear_text_to_others(endpoint, signal, protocol)


def _for_another(endpoint: str, signal: _Signal, protocol: _Transport) -> str:
    """The variable that names another collector for ``signal``, if its token may be for that one.

    OpenRAL sends every signal to one collector, so it does not send there.
    """
    name = f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT"
    here = exporter_kwargs(endpoint, signal, protocol)["endpoint"]
    named = os.environ.get(name, "")
    if named in ("", here) or not _token_variables(signal, protocol):
        return ""
    return "" if protocol != "grpc" and _as_sent(named) == _as_sent(here) else name


def _in_netrc(endpoint: str) -> bool:
    """Whether ``requests`` would add a password from ``~/.netrc`` by itself."""
    import requests  # type: ignore[import-untyped,unused-ignore]  # reason: typed since 2.34 only

    return requests.utils.get_netrc_auth(endpoint) is not None


def _address(endpoint: str, protocol: _Transport) -> str:
    """``endpoint`` as the exporters can use it, so that none of their errors shows a password.

    gRPC would take a user and password for a part of the host's name: they are left out.

    Raises:
        ROSConfigError: It is no URL HTTP can use, or its password cannot be told apart.
    """
    shown = without_password(endpoint)
    if protocol == "grpc" and _SOCKET.match(endpoint):
        return endpoint
    if shown == _HIDDEN:
        raise ROSConfigError(
            "the OTLP endpoint has an '@' after its host, so its password cannot be told apart: "
            "write / as %2F, ? as %3F, # as %23 and @ as %40"
        )
    if protocol == "grpc":
        if without_user(endpoint) != endpoint:
            _warn_of_user(endpoint)
        return without_user(endpoint)
    import requests  # type: ignore[import-untyped,unused-ignore]  # reason: typed since 2.34 only

    try:
        if urlsplit(endpoint).scheme in ("http", "https"):
            requests.Request("POST", endpoint).prepare()
            return endpoint
    except ValueError:  # it quotes the password
        pass
    raise ROSConfigError(f"{shown!r} is not an http:// or https:// URL")


def build_exporter(
    cls: Callable[..., Any], endpoint: str, signal: _Signal, protocol: _Transport
) -> Any:  # reason: six exporter types without a common base
    """An OTLP exporter ``cls`` for ``endpoint``: with TLS where ``is_insecure`` does not say no.

    It gets no token or password that it would send in clear text outside the deployer's own
    network, and no token that may be for another collector. The log says so once.

    Raises:
        ROSConfigError: The exporter cannot use ``endpoint``.
    """
    endpoint = _address(endpoint, protocol)
    options = exporter_kwargs(endpoint, signal, protocol)
    if protocol == "grpc":
        options["insecure"] = is_insecure(endpoint, signal)
        if not options["insecure"] and _asked_insecure(signal) is None:
            _warn_of_tls(endpoint)
    shows = _shows_credentials(endpoint, signal, protocol)
    another = _for_another(endpoint, signal, protocol)
    if shows:
        _warn_of_withheld(endpoint)
        options["endpoint"] = without_user(options["endpoint"])
    elif another:
        _warn_of_another(endpoint, another)
    # The exporters read the variables themselves, and an argument does not replace them in
    # every OpenTelemetry version.
    withheld = credential_variables() if shows or another else []
    held = {name: os.environ.pop(name) for name in withheld}
    try:
        return _exporter(cls, options, signal, protocol)
    finally:
        os.environ.update(held)


# On stderr, unlike structlog: a command's JSON is on stdout.
@functools.lru_cache(maxsize=16)
def _warn_of_withheld(endpoint: str) -> None:
    _LOG.warning(
        "telemetry.headers_withheld: %s is not known to be on your own network, and the "
        "connection is not encrypted: no OTLP header or password is sent. Use https://.",
        without_password(endpoint),
    )


@functools.lru_cache(maxsize=16)
def _warn_of_another(endpoint: str, variable: str) -> None:
    _LOG.warning(
        "telemetry.headers_withheld: %s names another collector than %s, where OpenRAL sends "
        "every signal: that one gets no OTLP header.",
        variable,
        without_password(endpoint),
    )


@functools.lru_cache(maxsize=16)
def _warn_of_user(endpoint: str) -> None:
    _LOG.warning(
        "telemetry.user_ignored: the user and password in the endpoint for %s are not sent: gRPC "
        "takes credentials only from OTEL_EXPORTER_OTLP_HEADERS.",
        without_password(endpoint),
    )


@functools.lru_cache(maxsize=16)
def _warn_of_tls(endpoint: str) -> None:
    if urlsplit(endpoint).scheme != "https":
        _LOG.warning(
            "telemetry.tls_assumed: %s is not known to be on your own network, so gRPC uses TLS. "
            "Write https:// or, for a collector without TLS, http://.",
            without_password(endpoint),
        )


def open_url(request: str | urllib.request.Request, *, timeout: float) -> HTTPResponse:
    """``urllib.request.urlopen``, but no proxy for a server on one's own network, and no redirect.

    Raises:
        urllib.error.URLError: The server cannot be reached (``HTTPError``: it said no).
    """
    url = request if isinstance(request, str) else request.full_url
    direct = [urllib.request.ProxyHandler({})] if _may_be_plain(url) else []
    opener = urllib.request.build_opener(_NoRedirect, *direct)
    return cast(HTTPResponse, opener.open(request, timeout=timeout))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """The proxy was chosen for the first address; the next one may be somebody else's."""

    def redirect_request(self, *_: object, **__: object) -> None:
        return None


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
    if protocol == "grpc":
        no_proxy = {"channel_options": (("grpc.enable_http_proxy", 0),)}
        return {"endpoint": endpoint, **(no_proxy if _may_be_plain(endpoint) else {})}
    return {"endpoint": f"{endpoint.rstrip('/')}/v1/{signal}"}


def _session_of(exporter: object) -> Any:  # reason: requests ships no types before 2.34
    """The ``requests`` session of an HTTP exporter, or ``None``."""
    # OTel 1.41 keeps it on the exporter, 1.45 inside its transport.
    transport = getattr(getattr(exporter, "_client", None), "_transport", exporter)
    return getattr(transport, "_session", None)


def _exporter(
    cls: Callable[..., Any], options: dict[str, Any], signal: _Signal, protocol: _Transport
) -> Any:  # reason: six exporter types without a common base
    """An exporter that sends telemetry and passwords over HTTP only where they belong.

    It follows no redirect: an export that gets one fails and says so. It uses no proxy for a
    collector on the deployer's own network, and adds no password from ``~/.netrc`` to clear
    text for others. A credential provider's session keeps its own ways for every other URL,
    such as the one that renews its token.
    """
    if protocol == "grpc":
        return cls(**options)
    import requests  # type: ignore[import-untyped,unused-ignore]  # reason: typed since 2.34 only

    if not any(name.endswith("_PROVIDER") for name in _token_variables(signal, protocol)):
        options["session"] = requests.Session()  # OTel 1.45 has another transport without one
    exporter = cls(**options)
    session, url = _session_of(exporter), options["endpoint"]
    _on_answer(exporter, _refuse_redirect)
    if clear_text_to_others(url, signal, protocol):
        session.auth = lambda request: request  # with one set, requests does not look for others
    if _may_be_plain(url):
        # ``trust_env = False`` would also drop ``REQUESTS_CA_BUNDLE`` and ``.netrc``.
        merge = session.merge_environment_settings
        here = _as_sent(exporter._endpoint)

        def without_proxy(to: str, *rest: Any) -> Any:  # reason: requests' own settings dict
            settings = merge(to, *rest)
            # Neither one of the environment nor one that a provider gave its session.
            return {**settings, "proxies": {}} if to.startswith(here) else settings

        session.merge_environment_settings = without_proxy
    return exporter


def _as_sent(url: str) -> str:
    """``url`` as ``requests`` writes it, or as it is where ``requests`` cannot use it."""
    import requests  # type: ignore[import-untyped,unused-ignore]  # reason: typed since 2.34 only

    try:
        return str(requests.Request("POST", url).prepare().url)
    except ValueError:
        return url


def _on_answer(exporter: Any, hook: Callable[[_Response], None]) -> None:
    """Call ``hook`` with each answer of the collector, before the hooks that are there."""
    session, here = _session_of(exporter), _as_sent(exporter._endpoint)
    before = session.hooks.get("response") or []

    def only_here(resp: Any, *_: object, **__: object) -> None:  # reason: untyped, see _Response
        if resp.request.url.startswith(here):
            hook(resp)

    session.hooks["response"] = [only_here, *([before] if callable(before) else before)]


def _refuse_redirect(resp: _Response) -> None:
    """The exporters would send the telemetry on, or take the redirect for a success."""
    if resp.status_code in _HTTP_REDIRECT:
        import requests  # type: ignore[import-untyped,unused-ignore]  # reason: typed since 2.34 only

        raise requests.TooManyRedirects(_http_answer(resp).why)


def log_exporter(endpoint: str) -> LogRecordExporter:
    """An OTLP log exporter for ``endpoint``, over the transport ``otlp_protocol`` names.

    Raises:
        ROSConfigError: ``$OTEL_EXPORTER_OTLP_PROTOCOL`` names an unsupported protocol, or
            ``endpoint`` is no URL HTTP can use, or a token would go there in clear text,
            or may be for another collector.
    """
    protocol = otlp_protocol()
    endpoint = _address(endpoint, protocol)
    if _shows_credentials(endpoint, "logs", protocol):  # not without it: a record is sent once
        raise ROSConfigError(
            f"{without_password(endpoint)!r} is not known to be on your own network, and the OTLP "
            "headers, or a password, would go there in clear text: use https://, or unset "
            "OTEL_EXPORTER_OTLP_HEADERS and take the password out of the endpoint and ~/.netrc"
        )
    if another := _for_another(endpoint, "logs", protocol):
        raise ROSConfigError(
            f"{another} names another collector than {without_password(endpoint)!r}, and the OTLP "
            "headers may be meant for that one: unset one of them"
        )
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
    options = exporter_kwargs(endpoint, "logs", protocol)
    if protocol == "grpc":
        # Unlike the nodes: TLS also on one's own network, unless something says otherwise.
        said = _asked_insecure("logs") is not None or urlsplit(endpoint).scheme == "http"
        options["insecure"] = said and is_insecure(endpoint, "logs")
    return cast(LogRecordExporter, _exporter(exporter, options, "logs", protocol))


@dataclass(frozen=True)
class Answer:
    """What a collector answered to one log export.

    Attributes:
        accepted: It took every record.
        why: What it said otherwise.
        try_later: It took nothing but did not judge the records (busy, or a gateway with no
            collector behind it): the same as an unreachable collector.
    """

    accepted: bool
    why: str = ""
    try_later: bool = False


def watch_answers(exporter: LogRecordExporter, note: Callable[[Answer], None]) -> bool:
    """Call ``note`` with every answer ``exporter`` gets; ``False`` if it is no OTLP exporter.

    ``note`` runs once per attempt, so the last answer of an export counts. An export with no
    answer at all never reached a collector. Accepted is only: over HTTP, a 2xx to the POST
    itself whose body is empty or an OTLP response without rejected records; over gRPC, OK
    without rejected records. Everything else is not.
    """
    modules = [cls.__module__ for cls in type(exporter).__mro__]
    if not any(name.startswith("opentelemetry.exporter.otlp.") for name in modules):
        return False
    if _session_of(exporter) is not None:
        # Before `_refuse_redirect`: it raises, and the hooks after it do not run.
        _on_answer(exporter, lambda resp: note(_http_answer(resp)))
        return True
    stub = getattr(exporter, "_stub", None)
    client = getattr(exporter, "_client", None)
    if stub is not None and client is not None:
        # The exporter builds a new client from ``_stub`` when it reconnects.
        exporter._stub = lambda channel: _WatchedStub(stub(channel), note)  # type: ignore[attr-defined]  # reason: OTel keeps no public hook
        exporter._client = _WatchedStub(client, note)  # type: ignore[attr-defined]  # reason: as above
    return True


class _Response(Protocol):
    """The part of ``requests.Response`` read here (requests ships no types before 2.34)."""

    status_code: int
    reason: str
    headers: Mapping[str, str]

    @property
    def content(self) -> bytes: ...


_SAID_MAX = 200
"""How much of a collector's own words is shown."""

_TOKEN = re.compile(
    r"(?i)\b(?:bearer|basic)\s+(?=\S*\d)\S{6,}|(?<=://)[^/\s@]+(?=@)|\beyj[\w.=-]{8,}"
)
"""A credential this exporter did not send: after its scheme, before the host of a URL, a JWT."""

_WORD = re.compile(r"[\w+=-]{24,}")
_KEY = re.compile(r"[a-zA-Z0-9]{24,}")
"""A word is a key if it has so long a run with a digit in it. Host and service names do not."""

_SECRET_MIN = 6
"""A shorter header value is no secret, and could be part of any word."""

_PLAIN_HEADERS = frozenset(
    {
        *("accept", "accept-encoding", "connection", "content-encoding", "content-length"),
        *("content-type", "host", "user-agent"),
    }
)
"""Request headers that hold no secret; any other may."""


def _said(text: object, sent: Iterable[tuple[str, str | bytes]] = ()) -> str:
    """A collector's own words for one line of output: short, printable, without credentials.

    ``sent`` are the headers of the request: a collector may quote the token it refuses.
    """
    if not isinstance(text, str):
        return ""
    text = text[: 10 * _SAID_MAX]
    secrets: set[str] = set()
    for name, raw in sent:
        if name.lower() not in _PLAIN_HEADERS:
            value = raw.decode("latin-1") if isinstance(raw, bytes) else raw
            secrets |= {*_secrets(name, value)}
    for secret in sorted((s for s in secrets if len(s) >= _SECRET_MIN), key=len, reverse=True):
        text = text.replace(secret, "***")
    text = _TOKEN.sub("***", text)
    text = _WORD.sub(lambda word: "***" if _is_key(word[0]) else word[0], text)
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text if len(text) <= _SAID_MAX else f"{text[: _SAID_MAX - 3]}..."


def _is_key(word: str) -> bool:
    return any(re.search(r"\d", run) for run in _KEY.findall(word))


def _secrets(name: str, value: str) -> Iterator[str]:
    """A header's value, and the parts of it that may be secret on their own."""
    yield value
    scheme, _, rest = value.partition(" ")
    if scheme.lower() == "basic":
        with contextlib.suppress(ValueError):  # not base64: nothing to decode
            user = base64.b64decode(rest).decode("utf-8", errors="replace")
            name_only, _, password = user.partition(":")
            yield from (user, password or name_only)  # a token may go as the user, alone
    if name.lower().endswith("authorization"):
        value = rest or value  # the scheme is no secret
        yield value
    for part in re.split(r'[\s,;:&"]+', value):
        key, _, secret = part.rstrip("=").partition("=")
        yield secret or key


def _error_text(resp: _Response) -> object:
    """The message in a refusal: OTLP's ``google.rpc.Status``, or what other servers write."""
    from google.protobuf.message import DecodeError
    from google.rpc import status_pb2  # type: ignore[import-untyped,unused-ignore]  # reason: stubs

    kind = resp.headers.get("content-type", "").lower()
    if "protobuf" in kind:
        try:
            return status_pb2.Status.FromString(resp.content).message
        except DecodeError:
            return ""
    text = resp.content.decode("utf-8", errors="replace")
    if "json" in kind:
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):  # not JSON, or nested without end
            return text
        # With other keys all of it is shown.
        while isinstance(data, dict) and (
            told := next((data[k] for k in ("message", "detail", "error") if data.get(k)), None)
        ):
            data = told
        if not isinstance(data, str):
            return json.dumps(data, ensure_ascii=False) if data else ""
        return data
    return text if kind.startswith("text/plain") else ""  # not a login page's HTML


def _http_answer(resp: _Response) -> Answer:
    sent = list(cast(Any, resp).request.headers.items())  # reason: untyped, see _Response
    status = f"HTTP {resp.status_code} {_said(resp.reason, sent)}".strip()
    body = _otlp_body(resp)
    said = _said(body.partial_success.error_message, sent) if body is not None else ""
    if body is not None and body.partial_success.rejected_log_records:
        why = said or "no reason given"
        return Answer(False, f"the collector rejected it ({status}): {why}")
    if resp.status_code in _HTTP_REDIRECT:
        # Followed or not, this answer took nothing; if followed, the next one is noted too.
        to = _said(resp.headers.get("location", "nowhere").partition("?")[0], sent)
        return Answer(False, f"redirected to {to} ({status})")
    if resp.status_code not in _HTTP_OK:
        said = said or _said(_error_text(resp), sent)
        why = f"{status}: {said}" if said else status
        return Answer(False, why, try_later=resp.status_code in _HTTP_TRY_LATER)
    if cast(Any, resp).request.method != "POST":  # reason: a redirect turned it into a GET
        return Answer(False, f"redirected to a page, not a collector ({status})")
    if body is None:
        return Answer(False, f"the answer is not from an OTLP collector ({status})")
    return Answer(True)


def _otlp_body(resp: _Response) -> ExportLogsServiceResponse | None:
    """The OTLP answer in ``resp``; ``None`` when its body is something else."""
    from google.protobuf import json_format
    from google.protobuf.message import DecodeError
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceResponse

    answer = ExportLogsServiceResponse()
    if not resp.content:
        return answer
    try:
        if "json" in resp.headers.get("content-type", ""):
            data = json.loads(resp.content)
            json_format.ParseDict(data, answer, ignore_unknown_fields=True)
            known = not data or "partialSuccess" in data or "partial_success" in data
        else:
            answer.ParseFromString(resp.content)
            known = answer.HasField("partial_success")
    except (
        DecodeError,
        json_format.ParseError,
        ValueError,
        TypeError,
        AttributeError,
        RecursionError,
    ):
        return None
    return answer if known else None


class _WatchedStub:
    """A ``LogsServiceStub`` that notes each answer before the exporter drops it."""

    def __init__(self, stub: Any, note: Callable[[Answer], None]) -> None:  # reason: untyped stub
        self._stub = stub
        self._note = note

    def Export(self, **call: Any) -> Any:  # noqa: N802  # reason: the gRPC method's name and args
        import grpc  # type: ignore[import-untyped,unused-ignore]  # reason: grpcio ships no types

        sent = list(call.get("metadata") or ())
        try:
            answer: ExportLogsServiceResponse = self._stub.Export(**call)
        except grpc.RpcError as error:
            code = error.code()
            try_later = code.name in _GRPC_TRY_LATER or (
                # OTLP: a full collector says when to come back; one that does not means it.
                code is grpc.StatusCode.RESOURCE_EXHAUSTED
                and "google.rpc.retryinfo-bin" in dict(error.trailing_metadata() or ())
            )
            why = f"gRPC {code.name}: {_said(error.details(), sent)}"
            self._note(Answer(False, why, try_later=try_later))
            raise
        partial = answer.partial_success
        if partial.rejected_log_records:
            why = _said(partial.error_message, sent) or "no reason given"
            self._note(Answer(False, f"the collector rejected it: {why}"))
        else:
            self._note(Answer(True))
        return answer
