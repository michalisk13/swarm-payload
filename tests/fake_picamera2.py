"""A faithful stand-in for picamera2 0.3.39's request and job machinery, for Picamera2Source's tests.

Modelled line by line on the real source (picamera2.py, job.py, request.py of v0.3.39), keeping the
behaviour our read depends on, including the parts that make a careless read leak or hang:

- `dispatch_functions` appends a Job to `_job_list` and prods the event loop only when it is the only
  job and a completed request is waiting (or `immediate`); `wait(job, timeout)` is
  `job.get_result(timeout)`, a Future's result: on a timeout the Job STAYS in `_job_list`.
- `process_requests` (the camera's event loop thread) acquires each new request into
  `completed_requests`, runs queued jobs in order until one is not done, releases the loop's own
  reference, trims `completed_requests` to `_max_queue_len` (1 with queue=True and >1 buffers), and
  signals the finished jobs after the lock is released.
- `capture_request_` hands the caller the request's reference: until the caller releases it, the buffer
  is not requeued to the sensor. With every buffer held, the sensor stops delivering (starvation).
- `stop()` with the event loop running is itself a job (`dispatch_functions([stop_], wait=True,
  immediate=True)`) queued behind any pending job, and waits without a timeout.
- `cancel_all_and_flush` cancels every queued job (CancelledError to its waiter) and empties the list.

Two fault hooks (not picamera2 behaviour, the faults a test drives): `wedge()` makes the event loop take
`lock` and never return (a libcamera call stuck in a driver), and `signal_delay_s` delays the next signalling
of finished jobs after the lock is released, once (a slow loop: a job has taken its request but is not signalled
yet, so cancel_all_and_flush cannot cancel it).

What is not modelled: the display, encoders, mode switches, the DMA allocator. Buffers are counted so a
test can assert that every request handed out was released (`live_requests() == 0`).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError, Future
from functools import partial
from typing import Any

import numpy as np


class Job:
    """job.py: a list of functions run on successive event-loop passes; a Future carries the result."""

    def __init__(self, functions: list[Callable[[], tuple[bool, Any]]]) -> None:
        self._functions = functions
        self._future: Future[Any] = Future()
        self._future.set_running_or_notify_cancel()
        self._result: Any = None

    def execute(self) -> bool:
        try:
            while self._functions:
                done, result = self._functions[0]()
                if not done:
                    break
                self._functions.pop(0)
            if not self._functions:
                self._result = result
        except Exception as e:
            self._future.set_exception(e)
            self._functions = []
        return not self._functions

    def signal(self) -> None:
        if not self._future.done():
            self._future.set_result(self._result)

    def get_result(self, timeout: float | None = None) -> Any:
        return self._future.result(timeout=timeout)

    def cancel(self) -> None:
        self._future.set_exception(CancelledError())


class FakeRequest:
    """request.py CompletedRequest: reference counted; at zero it is requeued to the camera, if the
    camera is still the one that produced it (same stop_count, started)."""

    def __init__(self, cam: FakePicamera2, buffer: int, metadata: dict[str, Any], image: Any) -> None:
        self.cam, self.buffer, self.metadata, self.image = cam, buffer, metadata, image
        self.ref_count = 1
        self.stop_count = cam.stop_count
        self.lock = cam.request_lock

    def acquire(self) -> None:
        with self.lock:
            if self.ref_count == 0:
                raise RuntimeError("CompletedRequest: acquiring lock with ref_count 0")
            self.ref_count += 1

    def release(self) -> None:
        with self.lock:
            self.ref_count -= 1
            if self.ref_count < 0:
                raise RuntimeError("CompletedRequest: lock now has negative ref_count")
            if self.ref_count == 0:
                self.cam._returned(self)

    def get_metadata(self) -> dict[str, Any]:
        assert self.ref_count > 0, "metadata of a released request"
        return dict(self.metadata)

    def make_array(self, name: str) -> Any:
        assert self.ref_count > 0, "pixels of a released request"
        return np.copy(self.image)  # request.py make_array: a copy, the buffer goes back to the camera


class FakePicamera2:
    """One camera. `fps` paces the sensor thread; `stalled` (an Event) stops it delivering; `metadata`
    and `image` make each frame's content (defaults: a SensorTimestamp of now, 10 ms exposure)."""

    def __init__(self, num: int = 0, *, fps: float = 50.0, props: dict[str, Any] | None = None,
                 metadata: Callable[[int], dict[str, Any]] | None = None,
                 image: Callable[[int, int, int], Any] | None = None, channels: int = 3) -> None:
        self.num = num
        self.fps = fps
        self.camera_properties = props if props is not None else {"Model": "imx477", "Id": "/base/imx477@1a",
                                                                  "ColorFilterArrangement": 0}
        self.metadata_fn = metadata or (lambda seq: {"SensorTimestamp": time.monotonic_ns() - 2_000_000,
                                                     "ExposureTime": 10_000})
        self.channels = channels
        self.image_fn = image
        self.stalled = threading.Event()
        self.lock = threading.Lock()  # protects _job_list and completed_requests
        self.request_lock = threading.Lock()
        self._requests_lock = threading.Lock()
        self._job_list: list[Job] = []
        self.completed_requests: list[FakeRequest] = []
        self._requests: list[FakeRequest] = []
        self._max_queue_len = 0
        self.camera_config: dict[str, Any] = {}
        self.started = False
        self.stop_count = 0
        self.is_open = True
        self.free: list[int] = []
        self.live: set[FakeRequest] = set()
        self.frames = 0
        self._notify = threading.Event()
        self._quit = threading.Event()
        self._loop: threading.Thread | None = None
        self._sensor: threading.Thread | None = None
        self._event_loop_running = False
        self.stop_calls = self.close_calls = 0
        self.signal_delay_s = 0.0
        self.executed = threading.Event()  # set when a job has run to completion (taken its result)
        self._wedge = threading.Event()
        self.wedged = threading.Event()  # set once the loop holds the lock and is stuck
        self.unwedge = threading.Event()  # lets a test end the stuck loop thread at teardown

    # --- configuration ------------------------------------------------------------------------------
    def create_video_configuration(self, main: dict[str, Any], controls: dict[str, Any] | None = None,
                                   buffer_count: int = 6, queue: bool = True) -> dict[str, Any]:
        w, h = main["size"]
        return {"main": {"format": main.get("format", "XBGR8888"), "size": (w - w % 2, h - h % 2)},
                "controls": controls or {}, "buffer_count": buffer_count, "queue": queue}

    def configure(self, config: dict[str, Any]) -> None:
        self.camera_config = config
        self._max_queue_len = 1 if config["queue"] and config["buffer_count"] > 1 else 0

    def start(self) -> None:
        if self.started:
            return
        self.started = True
        self.free = list(range(self.camera_config["buffer_count"]))
        self._quit.clear()
        self._loop = threading.Thread(target=self._event_loop, name="fake-libcamera-loop", daemon=True)
        self._sensor = threading.Thread(target=self._sensor_loop, name="fake-sensor", daemon=True)
        self._event_loop_running = True
        self._loop.start()
        self._sensor.start()

    # --- the sensor and libcamera's completion path ------------------------------------------------------
    def _sensor_loop(self) -> None:
        seq = 0
        while not self._quit.wait(1.0 / self.fps):
            if self.stalled.is_set() or not self.started:
                continue
            with self.request_lock:
                if not self.free:
                    continue  # every buffer is held by someone: the sensor has nothing to fill
                buffer = self.free.pop(0)
            seq += 1
            w, h = self.camera_config["main"]["size"]
            image = self.image_fn(seq, w, h) if self.image_fn else np.full((h, w, self.channels), seq % 256, np.uint8)
            request = FakeRequest(self, buffer, self.metadata_fn(seq), image)
            with self.request_lock:
                self.live.add(request)
            with self._requests_lock:
                self._requests.append(request)
            self._notify.set()

    def _event_loop(self) -> None:
        while not self._quit.is_set():
            if self._wedge.is_set():
                with self.lock:
                    self.wedged.set()
                    self.unwedge.wait()
                return
            if self._notify.wait(0.05):
                self._notify.clear()
                self.process_requests()

    def _returned(self, request: FakeRequest) -> None:  # under request_lock
        self.live.discard(request)
        if self.started and request.stop_count == self.stop_count:
            self.free.append(request.buffer)

    def process_requests(self) -> None:
        with self._requests_lock:
            requests, self._requests = self._requests, []
        self.frames += len(requests)
        with self.lock:
            for req in requests:
                req.acquire()
            self.completed_requests += requests
            finished: list[Job] = []
            while self._job_list:
                if self._job_list[0].execute():
                    finished.append(self._job_list.pop(0))
                else:
                    break
            for req in requests:
                req.release()
            while len(self.completed_requests) > self._max_queue_len:
                self.completed_requests.pop(0).release()
        if finished:
            self.executed.set()
            delay, self.signal_delay_s = self.signal_delay_s, 0.0  # one slow pass, then a normal loop
            if delay:
                time.sleep(delay)
        for job in finished:
            job.signal()

    # --- the application API ----------------------------------------------------------------------------
    def dispatch_functions(self, functions: list[Callable[[], tuple[bool, Any]]], wait: Any,
                           immediate: bool = False) -> Any:
        timeout = None if wait is True else wait
        with self.lock:
            only_job = not self._job_list
            job = Job(functions)
            self._job_list.append(job)
            if only_job and (self.completed_requests or immediate):
                self._notify.set()
        return job.get_result(timeout=timeout) if wait else job

    def wait_for_timestamp_(self, timestamp_ns: int | None) -> tuple[bool, Any]:
        if not timestamp_ns:
            return (True, None)
        while self.completed_requests:
            md = self.completed_requests[0].get_metadata()
            if md["SensorTimestamp"] - 1000 * md["ExposureTime"] >= timestamp_ns:
                return (True, None)
            self.completed_requests.pop(0).release()
        return (False, None)

    def capture_request_(self) -> tuple[bool, Any]:
        if not self.completed_requests:
            return (False, None)
        return (True, self.completed_requests.pop(0))

    def capture_request(self, wait: Any = None, flush: Any = None) -> Any:
        if flush is True:
            flush = time.monotonic_ns()
        functions = [partial(self.wait_for_timestamp_, flush), self.capture_request_]
        return self.dispatch_functions(functions, True if wait is None else wait)

    def wait(self, job: Job, timeout: float | None = None) -> Any:
        return job.get_result(timeout=timeout)

    def cancel_all_and_flush(self) -> None:
        with self.lock:
            for job in self._job_list:
                job.cancel()
            self._job_list = []

    def stop_(self) -> tuple[bool, Any]:
        if self.started:
            self.stop_count += 1
            self.started = False
            with self._requests_lock:
                unseen, self._requests = self._requests, []
            for r in unseen:
                r.release()
            while self.completed_requests:
                self.completed_requests.pop(0).release()
        return (True, None)

    def stop(self) -> None:
        self.stop_calls += 1
        if not self.started:
            return
        if self._event_loop_running:
            self.dispatch_functions([self.stop_], wait=True, immediate=True)
        else:
            self.stop_()

    def close(self) -> None:
        self.close_calls += 1
        if not self.is_open:
            return
        self.stop()
        self._quit.set()
        for t in (self._loop, self._sensor):
            if t is not None:
                t.join(2.0)
        self._event_loop_running = False
        self.is_open = False

    # --- for the tests ----------------------------------------------------------------------------------
    def wedge(self) -> None:
        """The event loop takes `lock` on its next pass and never returns (until `unwedge` is set)."""
        self._wedge.set()
        self._notify.set()

    def live_requests(self) -> int:
        """Requests handed out by the camera and not yet released by everyone."""
        with self.request_lock:
            return len(self.live)

    def queued_jobs(self) -> int:
        with self.lock:
            return len(self._job_list)
