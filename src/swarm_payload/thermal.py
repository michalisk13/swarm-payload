"""The Pi's temperature and supply state, read from sysfs (no vcgencmd, no firmware mailbox).

Sources, each a plain world-readable sysfs file:

- SoC temperature: `/sys/class/thermal/thermal_zone*/temp` of the zone whose `type` is `cpu-thermal`, in
  millidegrees Celsius (the kernel's thermal sysfs ABI, Documentation/ABI/testing/sysfs-class-thermal).
- Under-voltage: the `rpi_volt` hwmon device's `in0_lcrit_alarm` (raspberrypi/linux
  drivers/hwmon/raspberrypi-hwmon.c: the driver polls the firmware's GET_THROTTLED every 2 s and exposes
  the under-voltage sticky bit, bit 16, as the `in` channel's LCRIT alarm, 0 or 1).

Not available this way: the firmware's frequency-capped / throttled / soft-temperature-limit bits
(`vcgencmd get_throttled` bits 1-3). The kernel does not expose them in sysfs; reading them needs the
firmware mailbox (/dev/vcio), which can also set clocks and voltages, so this service is not given it.
The temperature stands in: the Pi 5's firmware throttles the ARM from 80 °C (bench test T8 wants the
payload to stay below that, and checks `vcgencmd get_throttled` from outside the service).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

HOT_C = 80.0  # the Pi 5 firmware's throttling point; readiness is degraded from here
SYS = Path("/sys")


@dataclass(frozen=True, slots=True)
class Thermal:
    soc_temp_c: float | None  # None: no cpu-thermal zone (not a Pi, a container)
    undervoltage: bool | None  # None: no rpi_volt hwmon (not a Pi, or the firmware lacks GET_THROTTLED)

    def as_dict(self) -> dict[str, float | bool | None]:
        return {"soc_temp_c": self.soc_temp_c, "undervoltage": self.undervoltage}


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii", errors="replace").strip()
    except OSError:
        return None


def read(sys_root: Path = SYS) -> Thermal:
    temp: float | None = None
    for zone in sorted((sys_root / "class" / "thermal").glob("thermal_zone*")):
        if _read(zone / "type") == "cpu-thermal":
            raw = _read(zone / "temp")
            if raw is not None and raw.lstrip("-").isdigit():
                temp = int(raw) / 1000.0
            break
    undervoltage: bool | None = None
    for hwmon in sorted((sys_root / "class" / "hwmon").glob("hwmon*")):
        if _read(hwmon / "name") == "rpi_volt":
            raw = _read(hwmon / "in0_lcrit_alarm")
            if raw in ("0", "1"):
                undervoltage = raw == "1"
            break
    return Thermal(temp, undervoltage)
