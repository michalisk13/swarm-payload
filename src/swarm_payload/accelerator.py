"""The AI accelerator's (Hailo-8's) recovery: the app asks, a small root helper acts.

What it answers (drone 1, 2026-12-21, kernel 6.18.65+rpt-rpi-2712, hailo_pci 4.23.0; README "AI accelerator
recovery"): the device stopped answering at the driver's wake from its low-power state (`Refused to change
power state from D3hot to D0`, then `Device disconnected while opening device` at every open), once at boot
and once after the app was killed by its watchdog. Every later open failed until a reboot; unloading the
driver, removing the device from the PCIe bus, rescanning it and loading the driver again brought it back.

The split keeps the app unprivileged (AGENTS.md: the service runs with only the camera and /dev/hailo0):

- **The app** (`RecoveryClient`, used by pipeline.DetectorStage) counts failed opens in a row. From
  `detector.recovery.after_open_failures` on it touches the request file in its own runtime directory, and it
  shows the helper's state as readiness reasons (`accelerator:recovering`, `accelerator:failed`) and on the
  video. It holds no handle on the device while its open fails, so the driver can be unloaded under it.
  It asks only for an open that could be the device's fault (`device_suspect`: not a model file, a missing
  HEF or a missing library), and once per streak of failed opens the helper may answer that the device opens
  for it (`healthy`): the app then stops asking until an open works again and says "detector open failing;
  accelerator healthy". It opens again at once only on `recovered` from a reload made after its request.
  Without these rules a fault the helper cannot fix (a bad model, a HailoRT or sandbox refusal) became a loop:
  ask, `healthy`, reopen at once, fail, ask, every 1-3 s, a root helper started each time until systemd's
  start limit (30 per 300 s) switched recovery off for the rest of the boot (review of 2026-12-22).
- **The helper** (`python -m swarm_payload.accelerator`, run as root by swarm-payload-accelerator.service:
  at boot before the app, and whenever swarm-payload-accelerator.path sees the request file modified)
  opens and closes /dev/hailo0 itself. When that works it does nothing more. When it fails and nothing
  holds the driver it reloads the driver around a PCIe remove and rescan of the device, bounded in
  attempts per boot and spaced by a doubling backoff, and writes what it did to its state file.

The request carries nothing the helper reads: its content is for a person, and the helper decides alone,
from its own state and the device. So a compromised app can at most make the helper look at the device
again, which it rate-limits itself. Nothing here reboots the Pi: the Pi also carries the swarm node, and a
reboot is the operator's decision on the ground (state `failed` says so).

Restart behaviour: the state lives on /run (tmpfs), so a reboot starts again at zero attempts; a restarted
helper or app reads the state the last helper run wrote. Times in the state are CLOCK_MONOTONIC (one clock
for every process of a boot).
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .config import ConfigError, RecoveryConfig, load
from .logs import log, setup

LOG = logging.getLogger("swarm_payload.accelerator")
STATE_VERSION = 1
# The interface between the app, the path unit and the helper: fixed paths, named in the two unit files too.
REQUEST_PATH = Path("/run/swarm-payload/accelerator-recover.request")
STATE_PATH = Path("/run/swarm-payload-accelerator/state.json")
DEVICE = Path("/dev/hailo0")
MODULE = "hailo_pci"
HAILO_PCI_VENDOR = "0x1e60"  # Hailo Technologies; the Hailo-8 is 1e60:2864
PAYLOAD_UNIT = "swarm-payload.service"
MAX_STATE_BYTES = 4096
MAX_REQUEST_BYTES = 512
MAX_DETAIL_CHARS = 240
MAX_HOLDERS = 4  # processes named in a `busy` or `failed` detail

HEALTHY, RECOVERING, RECOVERED, WAITING, BUSY, FAILED, DISABLED = (
    "healthy", "recovering", "recovered", "waiting", "busy", "failed", "disabled")
STATES = (HEALTHY, RECOVERING, RECOVERED, WAITING, BUSY, FAILED, DISABLED)
REBOOT_ADVICE = "reboot the Pi on the ground, disarmed (the swarm node restarts with it)"


@dataclass(frozen=True)
class RecoveryState:
    """What the helper's last run found and did. `attempts` counts reloads in this boot."""

    state: str
    attempts: int
    max_attempts: int
    detail: str
    updated_mono: float
    next_attempt_mono: float | None = None  # WAITING: no reload before this instant
    busy: int = 0  # BUSY: the looks in a row that found the driver held (absent in older files: 0)

    def to_json(self) -> bytes:
        return json.dumps({"version": STATE_VERSION, **asdict(self)}, sort_keys=True).encode()

    @staticmethod
    def parse(raw: bytes) -> RecoveryState:
        """Strict: anything but this version's fields with sane values raises ValueError."""
        if len(raw) > MAX_STATE_BYTES:
            raise ValueError("state file too large")
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
            raise ValueError("not a version 1 state")
        state, attempts, top = data.get("state"), data.get("attempts"), data.get("max_attempts")
        detail, updated, nxt = data.get("detail"), data.get("updated_mono"), data.get("next_attempt_mono")
        if state not in STATES or not isinstance(detail, str):
            raise ValueError("bad state or detail")
        if not (isinstance(attempts, int) and isinstance(top, int) and 0 <= attempts <= 1000 and 0 <= top <= 1000):
            raise ValueError("bad attempt counts")
        if not isinstance(updated, int | float) or isinstance(updated, bool):
            raise ValueError("bad updated_mono")
        if nxt is not None and (not isinstance(nxt, int | float) or isinstance(nxt, bool)):
            raise ValueError("bad next_attempt_mono")
        busy = data.get("busy", 0)
        if not isinstance(busy, int) or isinstance(busy, bool) or not 0 <= busy <= 1000:
            raise ValueError("bad busy count")
        return RecoveryState(state, attempts, top, detail[:MAX_DETAIL_CHARS], float(updated),
                             None if nxt is None else float(nxt), busy)


def read_state(path: Path) -> RecoveryState | None:
    """The state file, or None when there is none yet. Raises ValueError for a file that is not one."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_STATE_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ValueError(f"{path}: {error.strerror}") from None
    return RecoveryState.parse(raw)


def write_state(path: Path, state: RecoveryState) -> None:
    """Atomically, readable by everyone (the app reads it; it holds no secret)."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
    try:
        os.write(fd, state.to_json())
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def short(text: str) -> str:
    return " ".join(text.split())[:MAX_DETAIL_CHARS]


# --- the app's side ----------------------------------------------------------------------------------------

# What the helper's answer means for the app's next open (RecoveryClient.answer).
REOPEN, SETTLED = "reopen", "settled"


def device_suspect(error: BaseException) -> bool:
    """Whether a failed open could be the accelerator's fault, so that a driver reload could help.

    False only for what is known not to be: the model's own files (hailo.ModelFileError and the configuration's
    other ValueErrors), a HEF that is not there (hailo.HailoDetector.open raises FileNotFoundError), and a
    HailoRT that is not installed (ImportError). Everything else counts as suspect, HailoRT's own exceptions
    included: the real fault (drone 1, 2026-12-21) reached the app as HailoRTDriverOperationFailedException
    "Failure in hailort driver ioctl" (ENXIO in HailoRT's own log), and a HailoRT exception's class does not
    say for certain whether the device or the model is at fault. A suspect open that the helper finds healthy
    costs one request per streak (RecoveryClient.answer)."""
    if isinstance(error, FileNotFoundError):
        return str(DEVICE) in str(error)  # the device node gone (the driver lost it) is the device's fault
    return not isinstance(error, ValueError | ImportError)


def error_kind(error: BaseException) -> str:
    """What tells one open failure from another for `settled`: the class and the errno (when it has one), not
    the message, which may carry changing numbers and would end `settled` at every failure."""
    code = getattr(error, "errno", None)
    return f"{type(error).__name__}:{code}" if isinstance(code, int) else type(error).__name__


class RecoveryClient:
    """Used on the detector's thread only. Never raises: a fault here is logged and counted, and detection
    carries on as before (degraded, reopening with backoff).

    One streak of failed opens runs from the first failure to the next open that works (`reset`). Within it:
    a request is written at every suspect failure from `after_open_failures` on (the app's backoff, 1 s doubling
    to 30 s, spaces them, so a helper that waits or finds the driver held is asked again at most every 30 s),
    until the helper answers after the request that the device opens for it. A `healthy` answer (or a
    `recovered` one with no reload since the request) stops the asking (`settled`) for that kind of error
    (`error_kind`): an error of another kind asks again at once (the device may have dropped since: ENXIO
    after a "device in use"), and the same kind asks again after `reask_after_s` (300 s: one helper start per
    5 minutes, far under the unit's 30 per 300 s). A `recovered` answer from a reload made since the request
    lets the app open at once."""

    def __init__(self, cfg: RecoveryConfig, count: Callable[[str], None], request_path: Path = REQUEST_PATH,
                 state_path: Path = STATE_PATH, now_s: Callable[[], float] = time.monotonic) -> None:
        self.cfg, self.count, self.now_s = cfg, count, now_s
        self.request_path, self.state_path = request_path, state_path
        self.requested_mono: float | None = None
        self._attempts_at_request = 0  # the helper's reload count when we asked: a higher one is a new reload
        self.settled = False  # this streak: the helper found the device opening after our request
        self._settled_kind = ""  # the kind of error `settled` holds for, and since when (now_s)
        self._settled_mono = 0.0
        self._asked_kind = ""  # the kind of error of the last `wants` that said yes
        self._bad_state_logged = False

    def wants(self, error: BaseException) -> bool:
        """Whether this failed open should ask the helper (the threshold is the caller's)."""
        if not device_suspect(error):
            return False
        kind = error_kind(error)
        if self.settled:
            if kind == self._settled_kind and self.now_s() - self._settled_mono < self.cfg.reask_after_s:
                return False
            self.settled = False
            log(LOG, logging.WARNING, "accelerator-asking-again", error_kind=kind, settled_on=self._settled_kind,
                why="another kind of error" if kind != self._settled_kind else "quiet spell over")
        self._asked_kind = kind
        return True

    def reset(self) -> None:
        """An open worked: the streak is over."""
        self.requested_mono, self.settled, self._attempts_at_request = None, False, 0

    def request(self, open_failures: int, error: str) -> bool:
        """Ask the helper to look at the device. False when not asked (it already said a reboot is needed,
        or the file could not be written)."""
        current = self.state()
        if current is not None and current.state == FAILED:
            return False  # nothing more the helper can do in this boot; asking again only wakes it
        # The reload count before any reload of the helper's that may answer this request. `recovering` is
        # written with the new attempt's number before that reload runs, so it counts as not yet made. A request
        # still outstanding keeps the lower count it recorded: the answer may be to it.
        before = 0 if current is None else current.attempts - (1 if current.state == RECOVERING else 0)
        if self.requested_mono is not None:
            before = min(before, self._attempts_at_request)
        self._attempts_at_request = max(0, before)
        body = json.dumps({"open_failures": open_failures, "error": short(error), "mono": round(self.now_s(), 3)})
        try:
            # Rewritten (not just created) each time: the path unit triggers on the close after a write.
            fd = os.open(self.request_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o640)
            try:
                os.write(fd, body.encode()[:MAX_REQUEST_BYTES])
            finally:
                os.close(fd)
        except OSError as problem:
            self.count("accelerator:request-failed")
            log(LOG, logging.WARNING, "accelerator-request-failed", path=str(self.request_path), error=str(problem))
            return False
        self.requested_mono = self.now_s()
        self.count("accelerator:requested")
        log(LOG, logging.WARNING, "accelerator-recovery-requested", open_failures=open_failures, error=short(error))
        return True

    def state(self) -> RecoveryState | None:
        try:
            return read_state(self.state_path)
        except ValueError as error:
            self.count("accelerator:state-unreadable")
            if not self._bad_state_logged:
                self._bad_state_logged = True
                log(LOG, logging.WARNING, "accelerator-state-unreadable", path=str(self.state_path), error=str(error))
            return None

    def answer(self, state: RecoveryState | None) -> str | None:
        """What the helper's answer to our last request means: REOPEN (it reloaded the device since we asked
        and the device opens: open now, not after the backoff), SETTLED (the device opens for it without a
        reload: the open fails for another reason, so stop asking in this streak and keep the backoff), or
        None (no answer yet, or one that leaves the request standing: waiting, busy, recovering, failed).
        Each answer is acted on once: the request is then cleared."""
        if (state is None or self.requested_mono is None or state.updated_mono < self.requested_mono
                or state.state not in (HEALTHY, RECOVERED)):
            return None
        self.requested_mono = None
        if state.state == RECOVERED and state.attempts > self._attempts_at_request:
            return REOPEN
        # `healthy`, or `recovered` that only repeats an earlier reload's outcome (the helper keeps that word
        # while the device keeps opening): reopening at once would fail again and ask again, a loop.
        self.settled, self._settled_kind, self._settled_mono = True, self._asked_kind, self.now_s()
        self.count("accelerator:healthy-open-failing")
        log(LOG, logging.WARNING, "accelerator-healthy-open-failing", accelerator=state.state, detail=state.detail)
        return SETTLED


def reasons(state: RecoveryState | None, requested: bool) -> dict[str, str]:
    """The readiness reasons the app shows for the helper's state, while its own open keeps failing."""
    if state is not None and state.state == FAILED:
        return {"accelerator:failed": f"AI accelerator failed: {state.detail}"}
    if not requested:
        return {}
    if state is None:
        return {"accelerator:recovering": "AI accelerator recovering: asked the helper, no answer yet"}
    return {"accelerator:recovering": f"AI accelerator recovering ({state.state}, attempt {state.attempts} of "
                                      f"{state.max_attempts}): {state.detail}"}


def video_note(state: RecoveryState | None, requested: bool) -> str:
    """The same, short, for the video's header (ASCII; overlay.py bounds the length)."""
    if state is not None and state.state == FAILED:
        return "AI ACCEL FAILED - REBOOT ON GROUND"
    if not requested:
        return ""
    if state is None:
        return "AI ACCEL RECOVERING"
    return f"AI ACCEL RECOVERING {state.attempts}/{state.max_attempts}"


# --- the helper's side -------------------------------------------------------------------------------------


class System(Protocol):
    """What the helper does to the machine; tests replace it with a fake."""

    def probe(self) -> str | None:
        """Open and close the device: None when that worked, else why not."""
        ...

    def holders(self) -> int | None:
        """Open handles on the driver (the module's reference count); None when the driver is not loaded."""
        ...

    def holder_names(self) -> list[str] | None:
        """The processes with the device open, as "pid (command)"; None when none was found and some
        process could not be read."""
        ...

    def device_number(self) -> int | None: ...

    def pci_devices(self) -> list[str]:
        """The PCI addresses of every Hailo device on the bus."""
        ...

    def unload(self, timeout_s: float) -> str | None: ...

    def pci_remove(self, address: str) -> str | None:
        """Remove the device and return the sysfs path of the bridge above it, or None."""
        ...

    def pci_rescan(self, bridge: str | None) -> None: ...

    def load(self, timeout_s: float) -> str | None: ...

    def wait_device(self, timeout_s: float) -> bool: ...

    def restart_payload(self) -> str | None: ...


class Hung(Exception):
    """A step did not return within its timeout: a kernel call stuck (the module cannot be unloaded)."""


class LinuxSystem:
    """The real machine. `root` relocates /sys and /dev for tests; `run` runs one command with a timeout."""

    def __init__(self, root: Path = Path("/"), run: Callable[[Sequence[str], float], tuple[int, str]] | None = None,
                 sleep: Callable[[float], None] = time.sleep, now_s: Callable[[], float] = time.monotonic) -> None:
        self.root, self.sleep, self.now_s = root, sleep, now_s
        self.run = run or run_command
        self.device = root / str(DEVICE).lstrip("/")
        self.pci = root / "sys/bus/pci"

    def probe(self) -> str | None:
        try:
            # The driver's open wakes the device to D0 and checks that it answers (ENXIO: "disconnected").
            fd = os.open(self.device, os.O_RDWR | os.O_CLOEXEC)
        except OSError as error:
            return f"{errno.errorcode.get(error.errno or 0, error.errno)}: {error.strerror}"
        os.close(fd)
        return None

    def holders(self) -> int | None:
        try:
            return int((self.root / "sys/module" / MODULE / "refcnt").read_text().strip())
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return -1  # unknown: treated as held, nothing is unloaded

    def holder_names(self) -> list[str] | None:
        # The helper's unit keeps CAP_SYS_MODULE only, so another user's /proc/<pid>/fd (the payload's, for one)
        # is not readable to it (EACCES): then the holder is reported unknown rather than guessed.
        found, hidden = [], False
        for entry in sorted((self.root / "proc").glob("[0-9]*"), key=lambda p: int(p.name)):
            try:
                links = [os.readlink(fd) for fd in (entry / "fd").iterdir()]
            except OSError:
                hidden = True
                continue
            if str(DEVICE) in links:
                try:
                    command = (entry / "comm").read_text().strip()
                except OSError:
                    command = "?"
                found.append(f"{entry.name} ({command})")
                if len(found) >= MAX_HOLDERS:
                    break
        return found if found or not hidden else None

    def device_number(self) -> int | None:
        try:
            return os.stat(self.device).st_rdev
        except OSError:
            return None

    def pci_devices(self) -> list[str]:
        found = []
        for entry in sorted((self.pci / "devices").glob("*")):
            try:
                if (entry / "vendor").read_text().strip().lower() == HAILO_PCI_VENDOR:
                    found.append(entry.name)
            except OSError:
                continue
        return found

    def unload(self, timeout_s: float) -> str | None:
        code, out = self.run(["modprobe", "-r", MODULE], timeout_s)
        return None if code == 0 else f"modprobe -r {MODULE}: exit {code}: {short(out)}"

    def pci_remove(self, address: str) -> str | None:
        device = self.pci / "devices" / address
        # The port above the device: its `rescan` re-enumerates the port's own bus and the buses below it
        # (sysfs-bus-pci, .../rescan), on the Hailo's PCIe domain only (0001 on drone 1), never domain 0002
        # with the RP1 (Ethernet, USB, the cameras). The proven recovery used /sys/bus/pci/rescan, the
        # whole tree; that is kept only for a device no longer on the bus, whose port is unknown.
        bridge = device.resolve().parent
        (device / "remove").write_text("1")
        return str(bridge) if (bridge / "rescan").exists() else None

    def pci_rescan(self, bridge: str | None) -> None:
        target = Path(bridge) / "rescan" if bridge else self.pci / "rescan"
        target.write_text("1")

    def load(self, timeout_s: float) -> str | None:
        code, out = self.run(["modprobe", MODULE], timeout_s)
        return None if code == 0 else f"modprobe {MODULE}: exit {code}: {short(out)}"

    def wait_device(self, timeout_s: float) -> bool:
        end = self.now_s() + timeout_s
        while True:
            if self.device.exists():
                return True
            if self.now_s() >= end:
                return False
            self.sleep(0.1)

    def restart_payload(self) -> str | None:
        code, out = self.run(["systemctl", "--no-block", "try-restart", PAYLOAD_UNIT], 10.0)
        return None if code == 0 else f"systemctl try-restart: exit {code}: {short(out)}"


def run_command(argv: Sequence[str], timeout_s: float) -> tuple[int, str]:
    """Run with a timeout. A process that outlives it is killed, and if even that does not end it (stuck in
    the kernel, state D) it is left behind: raises Hung instead of waiting for it forever."""
    proc = subprocess.Popen(list(argv), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=2.0)
        raise Hung(f"{' '.join(argv)} did not finish in {timeout_s:g} s") from None
    return proc.returncode, out or ""


class Recoverer:
    """One helper run: look at the device, and reload it when it is lost and the rules allow."""

    def __init__(self, cfg: RecoveryConfig, system: System, state_path: Path = STATE_PATH,
                 now_s: Callable[[], float] = time.monotonic) -> None:
        self.cfg, self.system, self.state_path, self.now_s = cfg, system, state_path, now_s

    def _previous(self) -> RecoveryState | None:
        try:
            return read_state(self.state_path)
        except ValueError as error:
            # A state we cannot read must not reset the attempt bound to zero: count it as spent.
            log(LOG, logging.ERROR, "accelerator-state-unreadable", path=str(self.state_path), error=str(error))
            return RecoveryState(WAITING, self.cfg.max_attempts, self.cfg.max_attempts, "state unreadable", 0.0)

    def _save(self, state: str, attempts: int, detail: str, next_attempt: float | None = None,
              busy: int = 0) -> RecoveryState:
        out = RecoveryState(state, attempts, self.cfg.max_attempts, short(detail), self.now_s(), next_attempt, busy)
        try:
            write_state(self.state_path, out)
        except OSError as error:
            log(LOG, logging.ERROR, "accelerator-state-write-failed", path=str(self.state_path), error=str(error))
        return out

    def run(self) -> RecoveryState:
        if not self.cfg.enabled:
            log(LOG, logging.INFO, "accelerator-recovery-disabled")
            return self._save(DISABLED, 0, "detector.recovery.enabled is false")
        before = self._previous()
        attempts = before.attempts if before is not None else 0
        if before is not None and before.state == FAILED:
            log(LOG, logging.WARNING, "accelerator-recovery-exhausted", attempts=attempts, detail=before.detail)
            return before
        why = self.system.probe()
        if why is not None and self.system.device_number() is None and self.system.wait_device(self.cfg.device_wait_s):
            # At boot the driver may still be loading (udev): a device that appears is looked at again.
            why = self.system.probe()
        if why is None:
            log(LOG, logging.INFO, "accelerator-healthy", attempts=attempts)
            # After a reload the first open that works is what says it worked.
            state = RECOVERED if before is not None and before.state in (RECOVERING, WAITING, RECOVERED) else HEALTHY
            return self._save(state, attempts, f"{DEVICE} opens")
        log(LOG, logging.WARNING, "accelerator-lost", error=why, attempts=attempts)
        now = self.now_s()
        if before is not None and before.next_attempt_mono is not None and now < before.next_attempt_mono:
            wait = before.next_attempt_mono - now
            log(LOG, logging.INFO, "accelerator-recovery-waiting", retry_in_s=round(wait, 1), attempts=attempts)
            return self._save(WAITING, attempts, f"{why}; next reload in {wait:.0f} s", before.next_attempt_mono)
        if attempts >= self.cfg.max_attempts:
            log(LOG, logging.ERROR, "accelerator-recovery-exhausted", attempts=attempts, error=why)
            return self._save(FAILED, attempts, f"{why} after {attempts} reload(s); {REBOOT_ADVICE}")
        holders = self.system.holders()
        if holders is not None and holders != 0:
            return self._busy(before, attempts, holders, why)
        return self._reload(attempts + 1, why, unloaded=holders is None)

    def _busy(self, before: RecoveryState | None, attempts: int, holders: int, why: str) -> RecoveryState:
        """Never pull the driver from under a process that has the device open: it would lose it mid-call. But
        a holder that stays through `max_busy` looks in a row (each look is one app request, spaced by the
        app's backoff: see RecoveryConfig) is not a passing tool run: `failed`, with the reboot advice."""
        busy = (before.busy if before is not None and before.state == BUSY else 0) + 1
        names = self.system.holder_names()
        who = short(", ".join(names))[:60] if names else "holder unknown"
        log(LOG, logging.WARNING, "accelerator-busy", holders=holders, holder=who, busy=busy,
            max_busy=self.cfg.max_busy, error=why)
        if busy >= self.cfg.max_busy:
            log(LOG, logging.ERROR, "accelerator-busy-exhausted", holder=who, busy=busy, error=why)
            return self._save(FAILED, attempts, f"driver held by {who} through {busy} looks ({why[:50]}); "
                                                f"{REBOOT_ADVICE}", busy=busy)
        return self._save(BUSY, attempts, f"{why}; the driver is held ({holders} handle(s), {who}): not "
                                          f"reloaded, look {busy} of {self.cfg.max_busy}", busy=busy)

    def _reload(self, attempt: int, why: str, unloaded: bool) -> RecoveryState:
        cfg = self.cfg
        self._save(RECOVERING, attempt, f"{why}; reloading the driver")
        log(LOG, logging.WARNING, "accelerator-recovery-start", attempt=attempt, max_attempts=cfg.max_attempts,
            error=why)
        number = self.system.device_number()
        try:
            failure = self._steps(unloaded)
        except Hung as error:
            # A module stuck in the kernel stays stuck: no further attempt can succeed in this boot.
            log(LOG, logging.ERROR, "accelerator-recovery-hung", attempt=attempt, error=str(error))
            return self._save(FAILED, attempt, f"{error}; {REBOOT_ADVICE}")
        except OSError as error:
            failure = f"sysfs: {error}"
        if failure is None:
            failure = self.system.probe()
        if failure is None:
            log(LOG, logging.WARNING, "accelerator-recovered", attempt=attempt)
            after = self.system.device_number()
            if number is not None and after is not None and os.major(after) != os.major(number):
                # The payload unit allows /dev/hailo0 by the number it had when the unit started
                # (DeviceAllow=): with a new number its opens are refused until the unit starts again.
                problem = self.system.restart_payload()
                log(LOG, logging.WARNING, "accelerator-device-number-changed", before=os.major(number),
                    after=os.major(after), payload_restart=problem or "requested")
            return self._save(RECOVERED, attempt, f"reloaded at attempt {attempt}; {DEVICE} opens")
        log(LOG, logging.ERROR, "accelerator-recovery-failed", attempt=attempt, error=failure)
        if attempt >= cfg.max_attempts:
            return self._save(FAILED, attempt, f"{failure} after {attempt} reload(s); {REBOOT_ADVICE}")
        wait = min(cfg.backoff_max_s, cfg.backoff_s * 2 ** (attempt - 1))
        return self._save(WAITING, attempt, f"reload {attempt} failed: {failure}", self.now_s() + wait)

    def _steps(self, unloaded: bool) -> str | None:
        """The sequence that brought drone 1's Hailo-8 back on 2026-12-21: unload, PCIe remove, rescan, load.
        None when every step worked."""
        cfg, system = self.cfg, self.system
        if not unloaded and (problem := system.unload(cfg.step_timeout_s)) is not None:
            return problem
        bridges = []
        for address in system.pci_devices():
            bridges.append(system.pci_remove(address))
            log(LOG, logging.INFO, "accelerator-pci-removed", address=address)
        for bridge in dict.fromkeys(bridges or [None]):  # no device on the bus: the whole bus is rescanned
            system.pci_rescan(bridge)
        if (problem := system.load(cfg.step_timeout_s)) is not None:
            return problem
        if not system.wait_device(cfg.device_wait_s):
            return f"{DEVICE} did not appear within {cfg.device_wait_s:g} s"
        return None


def main(argv: list[str] | None = None, system: System | None = None) -> int:
    parser = argparse.ArgumentParser(prog="swarm-payload-accelerator",
                                     description="Check the Hailo-8 and recover it when it is lost (run as root)")
    parser.add_argument("--config", type=Path, default=Path("/etc/swarm-payload/config.yaml"))
    parser.add_argument("--state", type=Path, default=STATE_PATH, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    setup("INFO")
    try:
        cfg = load(args.config)
    except ConfigError as error:
        # Without a configuration there are no bounds to act within: look, but change nothing.
        log(LOG, logging.ERROR, "accelerator-config-invalid", error=str(error))
        return 2
    if cfg.detector.backend != "hailo":
        log(LOG, logging.INFO, "accelerator-not-used", backend=cfg.detector.backend)
        return 0
    result = Recoverer(cfg.detector.recovery, system or LinuxSystem(), args.state).run()
    log(LOG, logging.INFO, "accelerator-state", **asdict(result))
    return 1 if result.state == FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
