"""Typed Python client for the swarm node API v2 (apps). GENERATED from apps-v2.openapi.yaml
by `python -m swarm.apps.spec --write`; do not edit. Standard library only.

Errors raise ApiError with the RFC 9457 problem (`code`, `status`, `retry_after_ms`). Report bodies are
TypedDicts per kind (`<Kind>Body`), checked by the node against GET /api/v2/kinds. A conditional read
(`if_none_match=`) that matched answers None (304); `last_status` and `last_headers` hold the last
response's status and headers (e.g. its `ETag`). `stream_events()` reads the Server-Sent Events stream.
"""

# ruff: noqa: E501  (generated: one line per operation, as the spec words it)

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from typing import Any, TypedDict

API_VERSION = '2.0.0-beta.2'


class BearingSightingV1BodyRequired(TypedDict):
    angle_x_rad: float
    angle_y_rad: float
    confidence_pct: float


class BearingSightingV1Body(BearingSightingV1BodyRequired, total=False):
    """The body of a `bearing_sighting.v1` report."""

    angular_size_rad: float
    camera_id: str
    occupied: bool
    edge_clipped: bool
    fills_frame: bool
    size_mismatch: bool


class DetectionV1BodyRequired(TypedDict):
    lat: float
    lon: float
    alt_m: float
    confidence_pct: float
    label: str


class DetectionV1Body(DetectionV1BodyRequired, total=False):
    """The body of a `detection.v1` report."""

    pass


class LandingPadV1BodyRequired(TypedDict):
    lat: float
    lon: float
    confidence_pct: float
    sigma_n_m: float
    sigma_e_m: float


class LandingPadV1Body(LandingPadV1BodyRequired, total=False):
    """The body of a `landing_pad.v1` report."""

    alt_m: float
    occupied: bool
    size_m: float


class ApiError(Exception):
    def __init__(self, status: int, problem: Any) -> None:
        super().__init__(f"HTTP {status}: {problem}")
        self.status = status
        self.problem = problem if isinstance(problem, dict) else {}
        self.code = self.problem.get('code')
        self.retry_after_ms = self.problem.get('retry_after_ms')


class Client:
    """One app on one node: `Client("http://127.0.0.1:5000", token)`. Not thread-safe (it keeps the last
    response's status and headers): one Client per thread."""

    def __init__(self, base_url: str, token: str, timeout_s: float = 5.0) -> None:
        self.base_url, self.token, self.timeout_s = base_url.rstrip('/'), token, timeout_s
        self.last_status: int | None = None
        self.last_headers: dict[str, str] = {}
        self.last_event_id: str | None = None  # the id of the last event stream_events() yielded

    def _call(self, method: str, path: str, query: dict[str, Any], body: Any = None,
              headers: dict[str, str] | None = None) -> Any:
        params = {k: v for k, v in query.items() if v is not None}
        url = self.base_url + path + ('?' + urllib.parse.urlencode(params) if params else '')
        data = None if body is None else json.dumps(body).encode()
        sent = {'Authorization': f'Bearer {self.token}', 'Content-Type': 'application/json', **(headers or {})}
        request = urllib.request.Request(url, data=data, method=method, headers=sent)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                self.last_status, self.last_headers = response.status, dict(response.headers)
                raw = response.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as error:
            self.last_status, self.last_headers = error.code, dict(error.headers)
            if error.code == 304:
                return None  # If-None-Match matched: unchanged since that ETag
            raw = error.read()
            try:
                problem = json.loads(raw) if raw else None
            except ValueError:
                problem = None
            raise ApiError(error.code, problem) from None

    def get_picture(self, if_none_match: str | None = None, since_rev: int | None = None, stream: str | None = None) -> Any:
        """GET /api/v2/picture: The swarm picture with a stable rev (ETag; If-None-Match answers 304)"""
        return self._call('GET', '/api/v2/picture', {'since_rev': since_rev, 'stream': stream}, None, {k: v for k, v in {'If-None-Match': if_none_match}.items() if v is not None})

    def list_kinds(self, if_none_match: str | None = None) -> Any:
        """GET /api/v2/kinds: Every fact kind (JSON Schema 2020-12 per kind, version, delivery class, bounds) and table kind"""
        return self._call('GET', '/api/v2/kinds', {}, None, {k: v for k, v in {'If-None-Match': if_none_match}.items() if v is not None})

    def get_kind(self, kind: str, if_none_match: str | None = None) -> Any:
        """GET /api/v2/kinds/{kind}: One kind's schema and version"""
        return self._call('GET', f'/api/v2/kinds/{kind}', {}, None, {k: v for k, v in {'If-None-Match': if_none_match}.items() if v is not None})

    def list_reports(self, page_size: int | None = None, page_token: str | None = None) -> Any:
        """GET /api/v2/reports: This app's reports in publish order (opaque page tokens, bound to the node instance)"""
        return self._call('GET', '/api/v2/reports', {'page_size': page_size, 'page_token': page_token}, None)

    def publish_report(self, body: dict[str, Any], idempotency_key: str | None = None) -> Any:
        """POST /api/v2/reports: Publish one typed report; validated and bounded before any side effect"""
        return self._call('POST', '/api/v2/reports', {}, body, {k: v for k, v in {'Idempotency-Key': idempotency_key}.items() if v is not None})

    def get_report(self, report_id: str) -> Any:
        """GET /api/v2/reports/{report_id}: One of this app's reports (a tasked detection also from the node's ledger after a restart)"""
        return self._call('GET', f'/api/v2/reports/{report_id}', {}, None)

    def list_facts(self, kind: str | None = None, subject: str | None = None, page_size: int | None = None, page_token: str | None = None) -> Any:
        """GET /api/v2/facts: One kind's registry as a list, or its change feed from a page token (rows and removals in seq order)"""
        return self._call('GET', '/api/v2/facts', {'kind': kind, 'subject': subject, 'page_size': page_size, 'page_token': page_token}, None)

    def get_my_task(self, if_none_match: str | None = None) -> Any:
        """GET /api/v2/tasks/me: This drone's current task from any decision-table kind (ROS 2 action states, kind-defined step and needs)"""
        return self._call('GET', '/api/v2/tasks/me', {}, None, {k: v for k, v in {'If-None-Match': if_none_match}.items() if v is not None})

    def get_pose(self, at_mono_ns: int | None = None, at_unix_ms: int | None = None) -> Any:
        """GET /api/v2/pose: The latest pose sample, or the pose at a capture time (interpolated from a 10 s history; never extrapolated)"""
        return self._call('GET', '/api/v2/pose', {'at_mono_ns': at_mono_ns, 'at_unix_ms': at_unix_ms}, None)

    def get_cameras(self) -> Any:
        """GET /api/v2/self/cameras: The declared cameras (mount and intrinsics per camera_id; the drone profile, read-only)"""
        return self._call('GET', '/api/v2/self/cameras', {}, None)

    def get_health(self) -> Any:
        """GET /api/v2/health: This app's readiness on this node (reasons, counters, queue depths)"""
        return self._call('GET', '/api/v2/health', {}, None)

    def list_events(self, page_size: int | None = None, page_token: str | None = None) -> Any:
        """GET /api/v2/events: The stream's events as pages (resume with page_token = the last event id)"""
        return self._call('GET', '/api/v2/events', {'page_size': page_size, 'page_token': page_token}, None)

    def stream_events(self, last_event_id: str | None = None, picture_hz: float | None = None,
                      read_timeout_s: float = 30.0) -> Iterator[dict[str, Any]]:
        """GET /api/v2/stream: Server-Sent Events (CloudEvents JSON data); resume with Last-Event-ID; at most 2 per app and 8 per node.

        Yields each event's CloudEvent (its `data:` JSON), `picture` snapshots included, and keeps
        `last_event_id` at the last id seen. Returns when the node ends the stream (every 10 minutes, or a
        node restart) or nothing arrives for read_timeout_s (the node sends a heartbeat every 10 s): reconnect
        with `stream_events(last_event_id=client.last_event_id)` and nothing is lost (a `stream.gap` or
        `stream.reset` says when it was). A refusal raises ApiError (429 too-many-streams: wait
        retry_after_ms; a standard EventSource would not retry after a non-200)."""
        params = {} if picture_hz is None else {'picture_hz': picture_hz}
        url = self.base_url + '/api/v2/stream' + ('?' + urllib.parse.urlencode(params) if params else '')
        sent = {'Authorization': f'Bearer {self.token}', 'Accept': 'text/event-stream'}
        if last_event_id:
            sent['Last-Event-ID'] = last_event_id
        request = urllib.request.Request(url, method='GET', headers=sent)
        try:
            response = urllib.request.urlopen(request, timeout=read_timeout_s)
        except urllib.error.HTTPError as error:
            self.last_status, self.last_headers = error.code, dict(error.headers)
            raw = error.read()
            try:
                problem = json.loads(raw) if raw else None
            except ValueError:
                problem = None
            raise ApiError(error.code, problem) from None
        with response:
            self.last_status, self.last_headers = response.status, dict(response.headers)
            data: list[str] = []
            event_id: str | None = None
            try:
                for raw_line in response:
                    line = raw_line.decode('utf-8').rstrip('\r\n')
                    if not line:  # a blank line ends an event
                        if data:
                            event = json.loads('\n'.join(data))
                            if event_id:
                                self.last_event_id = event_id
                            yield event
                        data, event_id = [], None
                        continue
                    if line.startswith(':'):
                        continue  # a comment: the heartbeat
                    field, _, value = line.partition(':')
                    value = value[1:] if value.startswith(' ') else value
                    if field == 'data':
                        data.append(value)
                    elif field == 'id':
                        event_id = value
            except OSError:
                return  # the connection dropped or went silent: reconnect with last_event_id
