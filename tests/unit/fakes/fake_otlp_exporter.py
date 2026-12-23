"""Fake OTLP collectors for the compliance-log ``ship`` tests (a network boundary)."""

from __future__ import annotations

import contextlib
import gzip
import json
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Self

import grpc  # type: ignore[import-untyped,unused-ignore]  # reason: grpcio ships no types
import requests  # type: ignore[import-untyped,unused-ignore]  # reason: typed since 2.34 only
from google.protobuf.json_format import MessageToJson
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.logs.v1.logs_service_pb2_grpc import (
    LogsServiceServicer,
    add_LogsServiceServicer_to_server,
)
from opentelemetry.sdk._logs import ReadableLogRecord
from opentelemetry.sdk._logs.export import LogRecordExporter, LogRecordExportResult


class FlakyCollector(LogRecordExporter):
    """Accepts ``ok`` records, then refuses: a collector going away mid-ship."""

    def __init__(self, ok: int) -> None:
        self.ok = ok
        self.got: list[str] = []

    def export(self, batch: Sequence[ReadableLogRecord]) -> LogRecordExportResult:
        if len(self.got) >= self.ok:
            return LogRecordExportResult.FAILURE
        self.got += [str(r.log_record.body) for r in batch]
        return LogRecordExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:  # abstract in newer SDKs
        return True


class UnreachableCollector(LogRecordExporter):
    """Raises on every export, as an exporter does when the host does not resolve."""

    def export(self, batch: Sequence[ReadableLogRecord]) -> LogRecordExportResult:
        raise ConnectionError("collector unreachable")

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:  # abstract in newer SDKs
        return True


class PickyCollector(OTLPLogExporter):
    """The real OTLP/HTTP exporter; what stands for the network answers 400 to some records.

    ``refuses`` gets each record as it was sent. ``asked`` are the ``record_id`` of all of them,
    ``got`` the bodies of the accepted ones.
    """

    def __init__(self, refuses: Callable[[dict[str, Any]], bool]) -> None:  # reason: any record
        self.got: list[str] = []
        self.asked: list[str] = []
        collector = self

        class _Network(requests.adapters.BaseAdapter):  # type: ignore[misc,unused-ignore]  # reason: as above
            def send(self, request: Any, **_: Any) -> Any:  # reason: requests' own types
                data = request.body
                if request.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                answer = requests.Response()
                answer.request, answer.url, answer.status_code = request, request.url, 200
                for resource in ExportLogsServiceRequest.FromString(data).resource_logs:
                    for sent in resource.scope_logs[0].log_records:
                        record = json.loads(sent.body.string_value)
                        collector.asked.append(record["record_id"])
                        if refuses(record):
                            answer.status_code, answer.reason = 400, "Bad Request"
                            answer.headers["Content-Type"] = "text/plain"
                            answer._content = b"timestamp too old"
                        else:
                            collector.got.append(sent.body.string_value)
                            answer._content = b""
                return answer

            def close(self) -> None:
                return None

        session = requests.Session()
        session.mount("http://", _Network())
        super().__init__(endpoint="http://collector.example/v1/logs", session=session)

    def shutdown(self) -> None:  # the next run asks the same collector
        return None


class RejectingPlane:
    """An OTLP/HTTP collector rejecting every record, with ``status``, while ``reason`` is set."""

    def __init__(self, content_type: str, reason: str, status: int = 200) -> None:
        self.status = status
        self.content_type = content_type
        self.reason = reason
        self.requests = 0
        self.paths: list[str] = []
        self.url = ""

    def _answer(self) -> tuple[int, dict[str, str], bytes]:
        answer = ExportLogsServiceResponse()
        if self.reason:
            answer.partial_success.rejected_log_records = 1
            answer.partial_success.error_message = self.reason
        body = (
            MessageToJson(answer).encode()
            if "json" in self.content_type
            else answer.SerializeToString()
        )
        return self.status if self.reason else 200, {"Content-Type": self.content_type}, body

    @contextlib.contextmanager
    def serving(self) -> Iterator[Self]:
        plane = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                plane.requests += 1
                plane.paths.append(self.path)
                self._send(*plane._answer())

            def do_GET(self) -> None:  # where a login redirect lands
                self._send(200, {"Content-Type": "text/html"}, b"")

            def _send(self, status: int, headers: dict[str, str], body: bytes) -> None:
                self.send_response(status)
                for name, value in {**headers, "Content-Length": str(len(body))}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return None

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield self
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


class AnsweringPlane(RejectingPlane):
    """An HTTP server that gives every POST the same answer, OTLP or not."""

    def __init__(self, status: int, headers: dict[str, str], body: bytes = b"") -> None:
        super().__init__("", "")
        self.answer = (status, headers, body)

    def _answer(self) -> tuple[int, dict[str, str], bytes]:
        return self.answer


class GrpcPlane(LogsServiceServicer):
    """An OTLP/gRPC collector: rejects each record while ``reason`` is set, or fails with ``code``,
    saying ``says``.

    ``busy`` calls are refused as UNAVAILABLE first: the exporter then reconnects.
    """

    def __init__(
        self, reason: str = "", code: grpc.StatusCode | None = None, busy: int = 0, says: str = "no"
    ) -> None:
        self.reason = reason
        self.code = code
        self.busy = busy
        self.says = says
        self.got = 0
        self.url = ""

    def Export(  # noqa: N802  # reason: the gRPC method's name
        self, request: ExportLogsServiceRequest, context: grpc.ServicerContext
    ) -> ExportLogsServiceResponse:
        if self.busy:
            self.busy -= 1
            context.abort(grpc.StatusCode.UNAVAILABLE, "starting")
        if self.code is not None:
            context.abort(self.code, self.says)
        answer = ExportLogsServiceResponse()
        if self.reason:
            answer.partial_success.rejected_log_records = 1
            answer.partial_success.error_message = self.reason
        else:
            self.got += 1
        return answer

    @contextlib.contextmanager
    def serving(self) -> Iterator[Self]:
        server = grpc.server(ThreadPoolExecutor(max_workers=2))
        add_LogsServiceServicer_to_server(self, server)  # type: ignore[no-untyped-call]  # reason: generated code
        self.url = f"http://127.0.0.1:{server.add_insecure_port('127.0.0.1:0')}"
        server.start()
        try:
            yield self
        finally:
            server.stop(None).wait()
