"""`python -m swarm_payload.siyi_cli <command>`: talk to a SIYI A8 mini over its UDP SDK (see siyi.py).

`probe` and `attitude` only read. `set-pitch`, `centre`, `set-stream` and `set-ip` change the camera;
their commands follow SIYI's SDK document and are not verified on hardware, so each prints the state
before and after and judges by what it reads back, not by the camera's acknowledgement.

Exit status: 0 done (and, for a change, read back as requested); 1 the camera did not answer, answered
badly, or the read-back differs; 2 bad arguments or a change this tool refuses to send.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import sys
import time
from collections.abc import Callable
from typing import Any

from . import siyi, siyi_pointing
from .siyi import Attitude, SiyiClient, SiyiError, SiyiNoReply, SiyiValueError, StreamConfig
from .siyi_pointing import attitude_line

EXIT_OK = 0
EXIT_CAMERA = 1
EXIT_REFUSED = 2
MAX_WATCH = 100_000

Clock = Callable[[], float]
Sleep = Callable[[float], None]


def _stream_line(cfg: StreamConfig) -> str:
    fps = "?" if cfg.fps_inferred is None else str(cfg.fps_inferred)
    return (f"{cfg.stream_name}: {cfg.encoding_name} {cfg.width}x{cfg.height} {cfg.bitrate_kbps} kbit/s "
            f"{fps} fps (fps inferred)")


def _stream_json(cfg: StreamConfig) -> dict[str, Any]:
    return {"stream": cfg.stream_name, "codec": cfg.encoding_name, "width": cfg.width, "height": cfg.height,
            "bitrate_kbps": cfg.bitrate_kbps, "fps_inferred": cfg.fps_inferred}


def _attitude_json(att: Attitude) -> dict[str, float]:
    return {"yaw_deg": att.yaw_deg, "pitch_deg": att.pitch_deg, "roll_deg": att.roll_deg,
            "yaw_rate_dps": att.yaw_rate_dps, "pitch_rate_dps": att.pitch_rate_dps,
            "roll_rate_dps": att.roll_rate_dps}


def _fail(message: str, status: int = EXIT_CAMERA) -> int:
    print(f"siyi: {message}", file=sys.stderr)
    return status


def _probe(client: SiyiClient, args: argparse.Namespace) -> int:
    """Reads only. The basics are the firmware version and the hardware id; the rest is reported as found."""
    result: dict[str, Any] = {
        "host": args.host, "port": args.port, "ok": False, "reason": None, "firmware": None, "hardware_id": None,
        "model": None, "attitude": None, "gimbal_mode": None, "stream_main": None, "stream_sub": None,
        "ip_config_supported": None, "errors": {},
    }
    errors: dict[str, str] = result["errors"]

    def read(key: str, fetch: Callable[[], Any]) -> Any:
        try:
            return fetch()
        except SiyiError as error:
            errors[key] = str(error)
            return None

    firmware = read("firmware", client.firmware_version)
    # A camera that does not answer the first read is not asked the rest: each would wait out its
    # own retries for the same silence.
    hardware = read("hardware_id", client.hardware_id) if firmware is not None else None
    if firmware is not None and hardware is not None:
        result["ok"] = True
        result["firmware"] = {"camera": str(firmware.camera), "gimbal": str(firmware.gimbal),
                              "zoom": None if firmware.zoom is None else str(firmware.zoom),
                              "raw": firmware.raw.hex()}
        result["hardware_id"] = hardware.text
        result["model"] = hardware.model
        attitude = read("attitude", client.attitude)
        mode = read("gimbal_mode", client.gimbal_mode)
        main = read("stream_main", lambda: client.stream_config(siyi.STREAM_MAIN))
        sub = read("stream_sub", lambda: client.stream_config(siyi.STREAM_SUB))
        result["attitude"] = None if attitude is None else _attitude_json(attitude)
        result["gimbal_mode"] = None if mode is None else mode.name
        result["stream_main"] = None if main is None else _stream_json(main)
        result["stream_sub"] = None if sub is None else _stream_json(sub)
        try:
            client.ip_config()
            result["ip_config_supported"] = True
        except SiyiNoReply:
            result["ip_config_supported"] = False
        except SiyiError as error:
            errors["ip_config"] = str(error)
    else:
        result["reason"] = errors.get("firmware") or errors.get("hardware_id")

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    elif result["ok"]:
        fw = result["firmware"]
        model = result["model"] or "unknown model (hardware id prefix not seen before)"
        zoom = "" if fw["zoom"] is None else f", zoom {fw['zoom']}"
        print(f"camera       {args.host}:{args.port}")
        print(f"firmware     camera {fw['camera']}, gimbal {fw['gimbal']}{zoom}")
        print(f"hardware id  {result['hardware_id']} ({model})")
        print(f"attitude     {attitude_line(attitude) if attitude else 'no answer: ' + errors['attitude']}")
        print(f"gimbal mode  {result['gimbal_mode'] or 'no answer: ' + errors['gimbal_mode']}")
        print(f"stream       {_stream_line(main) if main else 'main: no answer: ' + errors['stream_main']}")
        print(f"stream       {_stream_line(sub) if sub else 'sub: no answer: ' + errors['stream_sub']}")
        supported = result["ip_config_supported"]
        ip_text = {True: "answers", False: "no reply (not supported by this firmware)"}.get(
            supported, "bad answer: " + errors.get("ip_config", ""))
        print(f"IP config    0x81 {ip_text}")
    if not result["ok"]:
        return _fail(f"probe failed: {result['reason']}")
    return EXIT_OK


def _attitude(client: SiyiClient, args: argparse.Namespace, sleep: Sleep) -> int:
    for index in range(args.watch):
        if index:
            sleep(args.interval)
        print(attitude_line(client.attitude()), flush=True)
    return EXIT_OK


def _set_pitch(client: SiyiClient, args: argparse.Namespace, clock: Clock, sleep: Sleep) -> int:
    # The procedure is siyi_pointing's (the service uses the same one); a read-back that differs is a
    # GimbalNotConfirmed, which main() reports as exit status 1.
    siyi_pointing.set_pitch(client, args.yaw, args.pitch, tolerance_deg=args.tolerance, settle_s=args.settle,
                            clock=clock, sleep=sleep, report=print)
    return EXIT_OK


def _set_mode(client: SiyiClient, args: argparse.Namespace, clock: Clock, sleep: Sleep) -> int:
    siyi_pointing.point(client, args.mode, args.pitch, tolerance_deg=args.tolerance, settle_s=args.settle,
                        clock=clock, sleep=sleep, report=print)
    return EXIT_OK


def _centre(client: SiyiClient, args: argparse.Namespace, clock: Clock, sleep: Sleep) -> int:
    print(f"before  {attitude_line(client.attitude())}")
    status = client.centre()
    print(f"sent    centre (camera replied status {status})")
    deadline = clock() + args.settle
    while True:
        after = client.attitude()
        reached = abs(after.pitch_deg) <= args.tolerance and abs(after.yaw_deg) <= args.tolerance
        if reached or clock() >= deadline:
            break
        sleep(0.2)
    print(f"after   {attitude_line(after)}")
    if not reached:
        return _fail(f"gimbal not within {args.tolerance:g} deg of centre after {args.settle:g} s")
    print(f"ok      within {args.tolerance:g} deg of centre")
    return EXIT_OK


def _set_stream(client: SiyiClient, args: argparse.Namespace, clock: Clock, sleep: Sleep) -> int:
    stream = siyi.STREAM_MAIN if args.stream == "main" else siyi.STREAM_SUB
    encoding = siyi.ENCODING_H264 if args.codec == "h264" else siyi.ENCODING_H265
    siyi.encode_set_codec(stream, encoding, args.width, args.height, args.bitrate_kbps)
    print(f"before  {_stream_line(client.stream_config(stream))}")
    result = client.set_stream_config(stream, encoding, args.width, args.height, args.bitrate_kbps)
    print(f"sent    {args.stream}: {args.codec} {args.width}x{args.height} {args.bitrate_kbps} kbit/s "
          f"(camera replied result {result})")
    # The encoder may restart on a change, so the read-back is retried for a bounded time.
    deadline = clock() + args.settle
    after: StreamConfig | None = None
    problem = ""
    while True:
        try:
            after = client.stream_config(stream)
        except SiyiError as error:
            problem = str(error)
        matches = (after is not None and after.encoding == encoding and after.width == args.width
                   and after.height == args.height)
        if matches or clock() >= deadline:
            break
        sleep(0.5)
    if after is None:
        return _fail(f"no read-back of the {args.stream} stream after the change: {problem}")
    print(f"after   {_stream_line(after)}")
    if not matches:
        return _fail(f"the {args.stream} stream does not read back as requested")
    if after.bitrate_kbps != args.bitrate_kbps:
        # Not a failure: the unit measured reports 1570 kbit/s, which may be a measured rate, not a setting.
        print(f"note    bitrate reads back {after.bitrate_kbps} kbit/s, {args.bitrate_kbps} requested")
    print("ok      codec and resolution read back as requested")
    return EXIT_OK


def _set_ip(client: SiyiClient, args: argparse.Namespace) -> int:
    try:
        host = ipaddress.IPv4Address(args.host)
    except ValueError:
        return _fail("set-ip refused: --host must be the camera's IPv4 address, not a name", EXIT_REFUSED)
    try:
        current = client.ip_config()
    except SiyiNoReply:
        return _fail("set-ip refused: the camera gives no reply to 0x81 (get IP), so this firmware does not "
                     "support changing the address over the SDK, or the camera is unreachable; nothing was sent",
                     EXIT_REFUSED)
    print(f"before  ip {current.ip} mask {current.mask} gateway {current.gateway}")
    if current.ip != host:
        # 0x82 is unverified, and so is the byte order of its fields. If 0x81 does not decode to the
        # address being talked to, the same encoding would write a scrambled address into the camera.
        return _fail(f"set-ip refused: the camera's 0x81 reply decodes to {current.ip}, not {host}; the field "
                     "layout of this firmware is not the one this tool assumes; nothing was sent", EXIT_REFUSED)
    status = client.set_ip(args.ip, args.mask, args.gateway)
    print(f"sent    ip {args.ip} mask {args.mask} gateway {args.gateway} (camera replied status {status})")
    print("note    not read back: the camera may now answer only on the new address (possibly after a power cycle)")
    return EXIT_OK


def _positive(text: str) -> float:
    value = float(text)
    if not 0 < value <= siyi.MAX_TIMEOUT_S:
        raise argparse.ArgumentTypeError(f"must be in (0, {siyi.MAX_TIMEOUT_S:g}] seconds")
    return value


def _count(text: str) -> int:
    value = int(text)
    if not 1 <= value <= MAX_WATCH:
        raise argparse.ArgumentTypeError(f"must be in 1..{MAX_WATCH}")
    return value


def _u16(text: str) -> int:
    value = int(text)
    if not 1 <= value <= 0xFFFF:
        raise argparse.ArgumentTypeError("must be in 1..65535")
    return value


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--host", default=siyi.DEFAULT_HOST, help=f"camera address (default {siyi.DEFAULT_HOST})")
    common.add_argument("--port", type=int, default=siyi.DEFAULT_PORT, help=f"camera UDP port ({siyi.DEFAULT_PORT})")
    common.add_argument("--bind", metavar="ADDR", default=None,
                        help="local source address (the interface the camera is on); default: the route's")
    common.add_argument("--timeout", type=_positive, default=siyi.DEFAULT_TIMEOUT_S,
                        help=f"seconds to wait for each reply (default {siyi.DEFAULT_TIMEOUT_S:g})")
    common.add_argument("--retries", type=int, default=siyi.DEFAULT_RETRIES,
                        help=f"resends after a silent wait (default {siyi.DEFAULT_RETRIES})")

    parser = argparse.ArgumentParser(prog="python -m swarm_payload.siyi_cli",
                                     description="SIYI A8 mini gimbal camera over its UDP SDK")
    sub = parser.add_subparsers(dest="command", required=True)

    probe = sub.add_parser("probe", parents=[common], help="read identity, attitude, mode and streams (read-only)")
    probe.add_argument("--json", action="store_true", help="print one JSON object")

    attitude = sub.add_parser("attitude", parents=[common], help="read the gimbal attitude (read-only)")
    attitude.add_argument("--watch", type=_count, default=1, metavar="N", help="read N times (default 1)")
    attitude.add_argument("--interval", type=_positive, default=0.5, help="seconds between reads (default 0.5)")

    settle_help = "seconds to wait for the read-back to match (default %(default)s)"
    pitch = sub.add_parser("set-pitch", parents=[common], help="point the gimbal")
    pitch.add_argument("pitch", type=float, metavar="DEG",
                       help=f"pitch in degrees, {siyi.PITCH_MIN_DEG:g}..{siyi.PITCH_MAX_DEG:g}")
    pitch.add_argument("--yaw", type=float, default=0.0, metavar="DEG",
                       help=f"yaw in degrees, {siyi.YAW_MIN_DEG:g}..{siyi.YAW_MAX_DEG:g} (default 0: the command "
                            "always sets both axes)")
    pitch.add_argument("--tolerance", type=float, default=2.0, help="degrees (default 2)")
    pitch.add_argument("--settle", type=_positive, default=5.0, help=settle_help)

    mode = sub.add_parser("set-mode", parents=[common],
                          help="select lock, follow or fpv, then optionally point the gimbal")
    mode.add_argument("mode", choices=tuple(siyi.GIMBAL_MODE_FUNCTION))
    mode.add_argument("--pitch", type=float, default=None, metavar="DEG",
                      help=f"then set this pitch, {siyi.PITCH_MIN_DEG:g}..{siyi.PITCH_MAX_DEG:g} (negative is down); "
                           "a mode change recentres the gimbal, so give it to keep an angle")
    mode.add_argument("--tolerance", type=float, default=2.0, help="degrees (default 2)")
    mode.add_argument("--settle", type=_positive, default=5.0, help=settle_help)

    centre = sub.add_parser("centre", parents=[common], help="centre the gimbal (NOT verified on hardware)")
    centre.add_argument("--tolerance", type=float, default=2.0, help="degrees (default 2)")
    centre.add_argument("--settle", type=_positive, default=5.0, help=settle_help)

    stream = sub.add_parser("set-stream", parents=[common], help="set a video stream (NOT verified on hardware)")
    stream.add_argument("--width", type=_u16, required=True)
    stream.add_argument("--height", type=_u16, required=True)
    stream.add_argument("--bitrate-kbps", type=_u16, required=True)
    stream.add_argument("--codec", choices=("h264", "h265"), required=True)
    stream.add_argument("--stream", choices=("main", "sub"), default="main")
    stream.add_argument("--settle", type=_positive, default=5.0, help=settle_help)

    set_ip = sub.add_parser("set-ip", parents=[common],
                            help="set the camera's address (NOT verified; refused unless 0x81 answers)")
    set_ip.add_argument("--ip", type=ipaddress.IPv4Address, required=True)
    set_ip.add_argument("--mask", type=ipaddress.IPv4Address, required=True)
    set_ip.add_argument("--gateway", type=ipaddress.IPv4Address, required=True)
    return parser


def main(argv: list[str] | None = None, *, clock: Clock = time.monotonic, sleep: Sleep = time.sleep) -> int:
    args = build_parser().parse_args(argv)
    try:
        with SiyiClient.open(args.host, args.port, bind=args.bind, timeout_s=args.timeout,
                             retries=args.retries) as client:
            if args.command == "probe":
                return _probe(client, args)
            if args.command == "attitude":
                return _attitude(client, args, sleep)
            if args.command == "set-pitch":
                return _set_pitch(client, args, clock, sleep)
            if args.command == "set-mode":
                return _set_mode(client, args, clock, sleep)
            if args.command == "centre":
                return _centre(client, args, clock, sleep)
            if args.command == "set-stream":
                return _set_stream(client, args, clock, sleep)
            return _set_ip(client, args)
    except SiyiValueError as error:
        return _fail(f"refused, nothing sent: {error}", EXIT_REFUSED)
    except SiyiError as error:
        return _fail(str(error))
    except KeyboardInterrupt:
        return _fail("interrupted")


if __name__ == "__main__":
    raise SystemExit(main())
