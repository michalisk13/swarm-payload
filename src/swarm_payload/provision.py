"""What the installer needs from the configuration file, and the two edits it makes to it.

    python -m swarm_payload.provision allow --config FILE
    python -m swarm_payload.provision video --config FILE (--target IP[:PORT] | --off)
    python -m swarm_payload.provision node --config FILE --node-config NODE_FILE

`allow` prints the addresses the service must reach beyond loopback, one `address<TAB>role` per line (roles:
camera, gimbal, video). `deploy/net-allow.sh` writes them into the unit's network drop-in, so the sandbox
follows the configuration and nothing is allowed that the file does not name.

`video` turns video out on for one ground station (`sink: udp`, `udp_target`) or off. It changes only those
keys of the `video_out` block, keeps every other line and comment, and writes nothing unless the result
loads and differs from the old configuration in `video_out` alone. The file is replaced atomically and
flushed to the disk (a power loss once left a just-copied config full of NUL bytes).

`node` points `node.url` at the port this Pi's swarm node listens on (`api.port` of the node's own
configuration: 5000 + the drone's number on the fleet, 5001 on drone 1). Only that file's `api.host` and
`api.port` are used, nothing else of it is kept or printed; the edit is made and checked as `video`'s is.

Exit status: 0 done (`video` and `node` print `changed` or `unchanged`), 2 refused, with one line on stderr.
"""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import os
import re
import sys
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .config import MAX_CONFIG_BYTES, Config, ConfigError, _StrictLoader, parse

DEFAULT_VIDEO_PORT = 5600
ROLES = ("camera", "gimbal", "video")
_BLOCK_START = re.compile(r"^video_out:\s*(#.*)?$")
_KEY_LINE = re.compile(r"^(\s+)([a-z_]+)(:\s*)(\S+)(.*)$")


class ProvisionError(ValueError):
    pass


def _unicast_ipv4(text: str, what: str) -> ipaddress.IPv4Address:
    try:
        address = ipaddress.IPv4Address(text)
    except ValueError:
        # The unit's sandbox allows addresses, not names: a name would need a resolver, and what it
        # resolved to at install time is not what it resolves to in flight.
        raise ProvisionError(f"{what}: must be an IPv4 address, not a name") from None
    if address.is_multicast or address.is_unspecified or address.is_reserved:
        raise ProvisionError(f"{what}: must be one station's unicast address")
    return address


def allowed_addresses(cfg: Config) -> list[tuple[str, str]]:
    """(address, role) for everything the service connects to beyond loopback, in a stable order. Loopback
    (the node, a local RTSP server) is already allowed by the unit itself."""
    found: list[tuple[str, str]] = []
    if cfg.camera.backend == "rtsp" and cfg.camera.rtsp is not None:
        host = urlsplit(cfg.camera.rtsp.url).hostname or ""
        found.append((str(_unicast_ipv4(host, "camera.rtsp.url host")), "camera"))
    if cfg.gimbal is not None:
        found.append((str(_unicast_ipv4(cfg.gimbal.host, "gimbal.host")), "gimbal"))
    video = cfg.video_out
    if video.enabled and video.sink == "udp" and video.udp_target is not None:
        found.append((str(_unicast_ipv4(video.udp_target.rpartition(":")[0], "video_out.udp_target")), "video"))
    out: list[tuple[str, str]] = []
    for address, role in found:
        if ipaddress.IPv4Address(address).is_loopback or (address, role) in out:
            continue
        out.append((address, role))
    return out


def video_target(text: str) -> str:
    """`IP[:PORT]` as given to the installer -> `IP:PORT` (default port 5600), or ProvisionError."""
    host, sep, port_text = text.partition(":")
    address = _unicast_ipv4(host, "--video")
    if not sep:
        port = DEFAULT_VIDEO_PORT
    elif port_text.isdecimal() and 1024 <= int(port_text) <= 65535:
        port = int(port_text)
    else:
        raise ProvisionError("--video: the port must be 1024..65535")
    if str(address).endswith(".255"):
        raise ProvisionError("--video: must be one station's unicast address")
    return f"{address}:{port}"


def _load(text: str, where: str) -> Config:
    try:
        return parse(yaml.load(text, Loader=_StrictLoader))  # a SafeLoader subclass
    except yaml.YAMLError as error:
        raise ConfigError(f"{where}: not valid YAML ({error})") from None


def set_video(text: str, target: str | None) -> str:
    """The configuration text with video out on for `target` (`IP:PORT`), or off (None).

    Only `enabled`, `sink` and `udp_target` inside the top-level `video_out:` block are touched; a key that
    is missing is added under the block's first line, a missing block is appended. Raises ProvisionError
    when the text before or after does not load, or when anything but `video_out` would change."""
    try:
        before = _load(text, "the configuration")
    except ConfigError as error:
        raise ProvisionError(f"the configuration does not load, not editing it: {error}") from None
    wanted = {"enabled": "false"} if target is None else {"enabled": "true", "sink": "udp", "udp_target": target}
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if _BLOCK_START.match(line)), None)
    if start is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append("video_out:")
        start = len(lines) - 1
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or lines[end][0] in " \t"):
        end += 1
    seen: set[str] = set()
    for index in range(start + 1, end):
        match = _KEY_LINE.match(lines[index])
        if match is None or match.group(2) not in wanted or match.group(2) in seen:
            continue
        key = match.group(2)
        seen.add(key)
        value, old = wanted[key], match.group(4)
        # Keep a trailing comment in its column where the new value is no longer than the old one.
        pad = " " * max(0, len(old) - len(value)) if match.group(5).lstrip().startswith("#") else ""
        lines[index] = f"{match.group(1)}{key}{match.group(3)}{value}{pad}{match.group(5)}"
    missing = [f"  {key}: {value}" for key, value in wanted.items() if key not in seen]
    lines[start + 1:start + 1] = missing
    result = "\n".join(lines) + "\n"
    try:
        after = _load(result, "the edited configuration")
    except ConfigError as error:
        raise ProvisionError(f"the edit would not load, nothing written: {error}") from None
    out = after.video_out
    done = (not out.enabled) if target is None else (out.enabled and out.sink == "udp" and out.udp_target == target)
    if not done or replace(after, video_out=before.video_out) != before:
        raise ProvisionError("the edit did not come out as asked (an unusual video_out block?): nothing written; "
                             "edit video_out by hand")
    return result


def node_port(text: str) -> int:
    """The loopback port in a swarm node's configuration text (`api.port`), or ProvisionError."""
    try:
        data = yaml.load(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        raise ProvisionError("the node's configuration is not valid YAML") from None  # its content is not repeated
    api = data.get("api") if isinstance(data, dict) else None
    port = api.get("port") if isinstance(api, dict) else None
    host = api.get("host", "127.0.0.1") if isinstance(api, dict) else None
    if type(port) is not int or not 1 <= port <= 65535:
        raise ProvisionError("the node's configuration has no api.port")
    if host not in ("127.0.0.1", "localhost", "0.0.0.0"):
        raise ProvisionError("the node's api.host is not reachable over 127.0.0.1")
    return port


def set_node_port(text: str, port: int) -> str:
    """The configuration text with `node.url` at 127.0.0.1:`port`; no other line changes."""
    try:
        before = _load(text, "the configuration")
    except ConfigError as error:
        raise ProvisionError(f"the configuration does not load, not editing it: {error}") from None
    url = f"http://127.0.0.1:{port}"
    if before.node.url == url:
        return text
    lines = text.splitlines()
    inside = False
    for index, line in enumerate(lines):
        if line.strip() and line[0] not in " \t#":
            inside = line.startswith("node:")
        match = _KEY_LINE.match(line)
        if inside and match is not None and match.group(2) == "url":
            lines[index] = f"{match.group(1)}url{match.group(3)}{url}{match.group(5)}"
            break
    result = "\n".join(lines) + "\n"
    try:
        after = _load(result, "the edited configuration")
    except ConfigError as error:
        raise ProvisionError(f"the edit would not load, nothing written: {error}") from None
    if after.node.url != url or replace(after, node=before.node) != before \
            or replace(after.node, url=before.node.url) != before.node:
        raise ProvisionError("the edit did not come out as asked (an unusual node block?): edit node.url by hand")
    return result


def write_atomically(path: Path, text: str) -> None:
    """Replace `path` with `text`, keeping its mode and owner, flushed to the disk before and after the
    rename."""
    info = path.stat()
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        try:
            os.write(fd, text.encode())
            os.fchmod(fd, info.st_mode & 0o7777)
            with contextlib.suppress(PermissionError):  # not root (a test, a bench copy): the mode still holds
                os.fchown(fd, info.st_uid, info.st_gid)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _read(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ProvisionError(f"{path}: {error.strerror}") from None
    if len(raw) > MAX_CONFIG_BYTES:
        raise ProvisionError(f"{path}: larger than {MAX_CONFIG_BYTES} bytes")
    try:
        return raw.decode()
    except UnicodeDecodeError:
        raise ProvisionError(f"{path}: not UTF-8 text") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m swarm_payload.provision",
                                     description="What the installer reads from, and edits in, the configuration")
    sub = parser.add_subparsers(dest="command", required=True)
    allow = sub.add_parser("allow", help="print the addresses the service must reach, address<TAB>role")
    allow.add_argument("--config", type=Path, required=True)
    video = sub.add_parser("video", help="turn video out on for one ground station, or off")
    video.add_argument("--config", type=Path, required=True)
    choice = video.add_mutually_exclusive_group(required=True)
    choice.add_argument("--target", metavar="IP[:PORT]")
    choice.add_argument("--off", action="store_true")
    node = sub.add_parser("node", help="point node.url at the port this Pi's swarm node listens on")
    node.add_argument("--config", type=Path, required=True)
    node.add_argument("--node-config", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        text = _read(args.config)
        if args.command == "allow":
            try:
                cfg = _load(text, str(args.config))
            except ConfigError as error:
                raise ProvisionError(str(error)) from None
            for address, role in allowed_addresses(cfg):
                print(f"{address}\t{role}")
            return 0
        if args.command == "node":
            edited = set_node_port(text, node_port(_read(args.node_config)))
        else:
            edited = set_video(text, None if args.off else video_target(args.target))
        if edited == text:
            print("unchanged")
            return 0
        write_atomically(args.config, edited)
        print("changed")
        return 0
    except ProvisionError as error:
        print(f"swarm-payload provision: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
