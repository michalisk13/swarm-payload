"""A scratch root and stubbed system commands for running the deploy scripts in tests.

The scripts run for real under bash, with every path relocated under `root` (SWARM_PAYLOAD_TEST_ROOT) and
the commands that need root or a Raspberry Pi replaced by small scripts first on the PATH. Each stub
appends its command line to `log`. The package database is a directory, `state/installed/<package>`
holding the version; held packages are the lines of `state/held`. The "venv" the installer creates runs
this checkout's code with the test interpreter, so `swarm_payload.provision`, `--check` and the doctor
are the real ones.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEPLOY = REPO / "deploy"
BASE_PACKAGES = {"python3-venv": "3.13.5-1", "python3-setuptools": "78.1.1-0.1", "python3-numpy": "1:2.2.4",
                 "python3-picamera2": "0.3.31-1", "python3-opencv": "4.10.0",
                 "gstreamer1.0-plugins-good": "1.26.2", "gstreamer1.0-plugins-bad": "1.26.2",
                 "gstreamer1.0-libav": "1.26.2", "python3-hailort": "4.23.0-1",
                 "hailort": "4.23.0", "hailort-test-driver": "4.23.0"}

STUBS = {
    "id": '''case "$*" in
  -u) echo "${STUB_UID:-0}" ;;
  "-nG "*) echo "swarm-payload video" ;;
  *) [ -f "$STUB_STATE/user" ] ;;
esac''',
    "useradd": 'touch "$STUB_STATE/user"',
    "usermod": ":", "gpasswd": ":", "chown": ":", "sync": ":",
    "hostname": "echo test-pi",
    "uname": 'if [ "$1" = -m ]; then echo "${STUB_ARCH:-aarch64}"; else /usr/bin/uname "$@"; fi',
    "df": 'echo "Filesystem 1048576-blocks Used Available Capacity Mounted on"\n'
          'echo "/dev/x 30000 100 ${STUB_FREE_MB:-20000} 1% /"',
    # Ownership needs root: dropped here, everything else is the real install(1).
    "install": '''args=()
while [ $# -gt 0 ]; do
  case "$1" in -o|-g) shift ;; *) args+=("$1") ;; esac
  shift
done
exec /usr/bin/install "${args[@]}"''',
    "systemctl": '''case "$1" in is-enabled) echo enabled ;; is-active) echo active ;; esac''',
    "runuser": '''while [ "$1" != -- ]; do shift; done
shift
exec "$@"''',
    "dpkg": '[ "$1" = -s ] && [ -f "$STUB_STATE/installed/$2" ]',
    "dpkg-query": '''fmt=""; pkgs=()
for a in "$@"; do case "$a" in -W) ;; -f=*) fmt=${a#-f=} ;; *) pkgs+=("$a") ;; esac; done
if [[ "${pkgs[0]}" == *'*'* ]]; then
  for f in "$STUB_STATE"/installed/*; do
    n=$(basename "$f"); case "$n" in hailo*|python3-hailo*) echo "installed $n" ;; esac
  done
  exit 0
fi
[ -f "$STUB_STATE/installed/${pkgs[0]}" ] || exit 1
case "$fmt" in *Status*) printf installed ;; *) cat "$STUB_STATE/installed/${pkgs[0]}" ;; esac''',
    "apt-mark": '''case "$1" in
  showhold) cat "$STUB_STATE/held" 2>/dev/null || true ;;
  hold) echo "$2" >> "$STUB_STATE/held" ;;
esac''',
    "apt-get": '''for a in "$@"; do
  case "$a" in -*|install|update) ;; *=*) printf %s "${a#*=}" > "$STUB_STATE/installed/${a%%=*}" ;;
    *) printf 1.0 > "$STUB_STATE/installed/$a" ;; esac
done''',
    "python3": '''case "$1" in
  -c) case "$2" in *__version__*) echo 4.10.0 ;; esac; exit 0 ;;
  -m) if [ "$2" = venv ]; then
        dir="${@: -1}"; mkdir -p "$dir/bin"
        printf '#!/bin/bash\\necho "pip $*" >> "$STUB_LOG"\\n' > "$dir/bin/pip"
        cp "$STUB_STATE/venv-python" "$dir/bin/python"
        chmod +x "$dir/bin/pip" "$dir/bin/python"; exit 0
      fi ;;
esac
exec "$STUB_PYTHON" "$@"''',
}


# The installed interpreter. The service and the doctor read the configuration's absolute token path
# (/etc/swarm-payload/token): for them the configuration is read from a copy that names the scratch root's
# token instead. `provision`, which edits the file in place, gets the file itself.
VENV_PYTHON = '''#!/bin/bash
if [ "$1" = -m ] && { [ "$2" = swarm_payload ] || [ "$2" = swarm_payload.doctor ]; }; then
  args=("$@")
  for i in "${!args[@]}"; do
    if [ "${args[$i]}" = --config ]; then
      copy=$(mktemp)
      sed -e "s#/etc/swarm-payload/token#$SWARM_PAYLOAD_TEST_ROOT/etc/swarm-payload/token#" \\
          -e "s#/run/swarm-payload#$SWARM_PAYLOAD_TEST_ROOT/run#" "${args[$((i + 1))]}" > "$copy"
      args[$((i + 1))]=$copy
    fi
  done
  "$STUB_PYTHON" "${args[@]}"
  status=$?
  rm -f "$copy"
  exit $status
fi
exec "$STUB_PYTHON" "$@"
'''


class Pi:
    """One pretend Raspberry Pi: `run("install.sh", ...)` runs the real script against it."""

    def __init__(self, tmp: Path, *, token: bool = False) -> None:
        self.root, self.state, self.bin, self.log = tmp / "root", tmp / "state", tmp / "bin", tmp / "calls.log"
        for directory in (self.root / "etc", self.state / "installed", self.bin):
            directory.mkdir(parents=True)
        (self.root / "etc" / "os-release").write_text("VERSION_CODENAME=trixie\n")
        (self.state / "user").touch()
        for name, version in BASE_PACKAGES.items():
            (self.state / "installed" / name).write_text(version)
        (self.state / "venv-python").write_text(VENV_PYTHON)
        for name, body in STUBS.items():
            path = self.bin / name
            path.write_text(f'#!/bin/bash\necho "{name} $*" >> "$STUB_LOG"\n{body}\n')
            path.chmod(0o755)
        self.etc = self.root / "etc" / "swarm-payload"
        self.config = self.etc / "config.yaml"
        self.systemd = self.root / "etc" / "systemd" / "system"
        self.dropin = self.systemd / "swarm-payload.service.d" / "20-network.conf"
        self.env = {
            **os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}", "SWARM_PAYLOAD_TEST_ROOT": str(self.root),
            "STUB_LOG": str(self.log), "STUB_STATE": str(self.state), "STUB_PYTHON": sys.executable,
            "PYTHONPATH": os.pathsep.join([str(REPO / "src"), *sys.path]),
        }
        if token:
            self.etc.mkdir(parents=True)
            (self.etc / "token").write_text("not-a-real-token\n")
            (self.etc / "token").chmod(0o640)

    def package(self, name: str, version: str | None) -> None:
        path = self.state / "installed" / name
        if version is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(version)

    def run(self, script: str, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["bash", str(DEPLOY / script), *args], env={**self.env, **env}, capture_output=True,
                              text=True, timeout=120, check=False)

    def calls(self, command: str) -> list[str]:
        if not self.log.exists():
            return []
        return [line for line in self.log.read_text().splitlines() if line.split()[0] == command]
