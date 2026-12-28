#!/usr/bin/env python3
"""Play any video as coloured ASCII art in the terminal.

    python3 ascii_player.py clip.mp4 [--cols 100] [--edges 0.7] [--mono]

Needs numpy, plus ffmpeg/ffprobe on PATH.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np

RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"


@dataclass
class Settings:
    ramp: str = RAMP
    color: bool = True
    edges: float = 0.7        # 0 = off, 1 = trace every contour
    saturation: float = 1.25
    gamma: float = 0.9
    bg_tint: float = 0.16     # how much colour leaks behind each glyph


class Renderer:
    def __init__(self, cols, rows, settings=None, out=sys.stdout):
        self.cols, self.rows = cols, rows
        self.s = settings or Settings()
        self.ramp = np.array(list(self.s.ramp))
        self.out = out
        self.prev = [None] * rows

    def convert(self, frame: np.ndarray):
        s, cols, rows = self.s, self.cols, self.rows

        # average every block of pixels into one character cell
        h, w = frame.shape[:2]
        ys = np.linspace(0, h, rows + 1).astype(int)
        xs = np.linspace(0, w, cols + 1).astype(int)
        rgb = np.add.reduceat(frame.astype(np.float32), ys[:-1], axis=0)
        rgb = np.add.reduceat(rgb, xs[:-1], axis=1)
        rgb /= (np.diff(ys)[:, None] * np.diff(xs)[None, :])[..., None]
        rgb = 255.0 * (rgb / 255.0) ** s.gamma

        # brightness picks the glyph
        lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0
        n = len(self.ramp)
        idx = np.clip((lum * (n - 1) + 0.5).astype(int), 0, n - 1)
        idx[lum < 0.05] = 0
        glyph = self.ramp[idx]

        # strong contours become strokes: - \ | /
        if s.edges > 0:
            gy, gx = np.gradient(lum)
            mag = np.hypot(gx, gy) * 2.0
            ang = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0
            stroke = np.array(["-", "\\", "|", "/"])
            sel = stroke[((ang + 22.5) % 180.0 // 45).astype(int)]
            mask = (mag > 0.8 - 0.6 * s.edges) & (lum > 0.12)
            glyph = np.where(mask, sel, glyph)

        if not s.color:
            return glyph, None, None

        # push the hue, then lift dark cells so glyphs stay visible
        grey = lum[..., None] * 255.0
        rgb = np.clip(grey + (rgb - grey) * s.saturation, 0, 255)
        peak = np.maximum(rgb.max(-1, keepdims=True), 1.0)
        fg = rgb * 0.55 + rgb * (255.0 / peak) * 0.45
        bg = rgb * s.bg_tint
        fg[glyph == " "] = 0
        return glyph, fg.astype(np.uint8), bg.astype(np.uint8)

    def draw(self, grid) -> int:
        glyph, fg, bg = grid
        out: list[str] = []
        for y in range(self.rows):
            # only repaint the rows that changed
            row = glyph[y].tobytes()
            if fg is not None:
                row += fg[y].tobytes() + bg[y].tobytes()
            if self.prev[y] == row:
                continue
            self.prev[y] = row
            out.append(f"\x1b[{y + 1};1H")
            last = None
            for x in range(self.cols):
                if fg is not None:
                    pen = (*fg[y, x], *bg[y, x])
                    if pen != last:
                        r, g, b, br, bg_, bb = pen
                        out.append(f"\x1b[38;2;{r};{g};{b}m")
                        out.append(f"\x1b[48;2;{br};{bg_};{bb}m")
                        last = pen
                out.append(glyph[y, x])
            out.append("\x1b[0m")
        text = "".join(out)
        self.out.write(text)
        self.out.flush()
        return len(text)


def probe(path):
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate", "-of", "csv=p=0", path],
        check=True, capture_output=True, text=True).stdout.strip().split(",")
    num, den = res[2].split("/")
    return int(res[0]), int(res[1]), float(num) / float(den)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("--cols", type=int, help="width in characters")
    ap.add_argument("--edges", type=float, default=0.7)
    ap.add_argument("--mono", action="store_true")
    a = ap.parse_args()

    w, h, fps = probe(a.video)
    term = shutil.get_terminal_size()
    cols = min(a.cols or term.columns, term.columns)
    rows = max(1, round(cols * h / w * 0.5))
    if rows > term.lines - 1:
        rows = max(1, term.lines - 1)
        cols = max(2, min(cols, round(rows * w / h * 2)))
    sw, sh = cols * 4, rows * 8
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", a.video, "-vf", f"scale={sw}:{sh}",
         "-r", str(fps), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE)
    r = Renderer(cols, rows, Settings(color=not a.mono, edges=a.edges))
    sys.stdout.write("\x1b[?25l\x1b[2J")
    t0, i = time.perf_counter(), 0
    try:
        while len(buf := dec.stdout.read(sw * sh * 3)) == sw * sh * 3:
            i += 1
            late = time.perf_counter() - t0 - i / fps
            if late > 1 / fps:
                continue  # drop frames rather than fall behind
            r.draw(r.convert(np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)))
            time.sleep(max(0.0, t0 + i / fps - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        dec.kill()
        sys.stdout.write("\x1b[0m\x1b[?25h\n")


if __name__ == "__main__":
    main()
