#!/usr/bin/env python3
"""The light for `python -m swarm_payload.latency --screen <this laptop>:5700` when there is no LED.

Shows a window that turns white on a datagram "1" and black on "0". Put it in the camera's view, large. Any
screen will do (the laptop's own or an external one); keep the same one for a whole measurement, since each adds
its own delay. While the drone sends its aim view (`--aim-view`), the lower half shows the camera's live picture
and whether it sees the flashing half; when the aim is good, the whole window becomes the light again.

    python3 tools/latency_screen.py --bind 192.168.144.30 --port 5700 [--size 1900x1000+1920+0]

Standard library; the aim picture also needs Pillow (python3-pil.imagetk). Close the window or press Escape to stop.
"""

from __future__ import annotations

import argparse
import io
import socket
import time
import tkinter
from typing import Any

PICTURE_GONE_S = 1.2  # no aim picture for this long: the whole window is the light


def newest(datagrams: list[bytes]) -> tuple[bytes | None, bytes | None]:
    """(the newest switch, the newest JPEG) of what has arrived; only the newest of each matters."""
    state = picture = None
    for data in datagrams:
        if data[:1] == b"J" and len(data) > 1:
            picture = data[1:]
        elif data[:1] in (b"0", b"1"):
            state = data[:1]
    return state, picture


def main() -> int:  # noqa: PLR0915  (one window and its two callbacks)
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--bind", default="0.0.0.0", help="this laptop's address on the drone's network")
    parser.add_argument("--port", type=int, default=5700)
    parser.add_argument("--size", default="900x700", help="window size, with +X+Y to place it (default %(default)s)")
    args = parser.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.bind, args.port))
    sock.setblocking(False)
    root = tkinter.Tk()
    root.title("latency light")
    root.geometry(args.size)
    # Once more when the window is up: some window managers place a new window themselves, on another screen.
    root.after(400, lambda: root.geometry(args.size))
    root.configure(background="black")
    root.bind("<Escape>", lambda _event: root.destroy())
    label = tkinter.Label(root, background="#203040", borderwidth=0)
    shown: dict[str, Any] = {"photo": None, "at": None}

    def draw(jpeg: bytes) -> None:
        try:
            from PIL import Image, ImageTk  # noqa: PLC0415  (optional: only the aim picture needs it)
            picture: Any = Image.open(io.BytesIO(jpeg))
            width, height = max(root.winfo_width(), 320), max(root.winfo_height() // 2, 180)
            scale = min(width / picture.width, height / picture.height)
            picture = picture.resize((max(1, int(picture.width * scale)), max(1, int(picture.height * scale))))
            shown["photo"] = ImageTk.PhotoImage(picture)  # kept: Tk does not hold a reference itself
            label.configure(image=shown["photo"], text="")
        except ImportError:
            label.configure(text="no picture: install python3-pil.imagetk", foreground="white")
        except (OSError, ValueError):
            return  # a damaged picture: the next one replaces it
        if shown["at"] is None:
            label.place(relx=0, rely=0.5, relwidth=1, relheight=0.5)
        shown["at"] = time.monotonic()

    def poll() -> None:
        datagrams = []
        try:
            while True:
                datagrams.append(sock.recv(65535))
        except BlockingIOError:
            pass
        state, jpeg = newest(datagrams)
        if state is not None:  # the light first: a picture must not delay it
            root.configure(background="white" if state == b"1" else "black")
            root.update_idletasks()  # draw now, not at the next idle moment
        if jpeg is not None:
            draw(jpeg)
        elif shown["at"] is not None and time.monotonic() - shown["at"] > PICTURE_GONE_S:
            label.place_forget()
            shown["at"] = None
        root.after(1, poll)

    poll()
    root.mainloop()
    sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
