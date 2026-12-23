"""Fake OTLP collectors for the compliance-log ``ship`` tests (a network boundary)."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer

from google.protobuf.json_format import MessageToJson
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceResponse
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


class RejectingPlane:
    """An OTLP/HTTP collector rejecting every record, with ``status``, while ``reason`` is set."""

    def __init__(self, content_type: str, reason: str, status: int = 200) -> None:
        self.status = status
        self.content_type = content_type
        self.reason = reason
        self.requests = 0
        self.url = ""

    def _answer(self) -> bytes:
        self.requests += 1
        answer = ExportLogsServiceResponse()
        if self.reason:
            answer.partial_success.rejected_log_records = 1
            answer.partial_success.error_message = self.reason
        if "json" in self.content_type:
            return MessageToJson(answer).encode()
        return answer.SerializeToString()

    @contextlib.contextmanager
    def serving(self) -> Iterator[RejectingPlane]:
        plane = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                body = plane._answer()
                self.send_response(plane.status if plane.reason else 200)
                self.send_header("Content-Type", plane.content_type)
                self.send_header("Content-Length", str(len(body)))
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
