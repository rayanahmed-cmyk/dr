#!/usr/bin/env python3
"""Render ascii_flowers.mp4: ASCII bouquet on top, its own source code below.

    python3 make_video.py [--still SECONDS out.png]
"""
import argparse
import inspect
import io
import keyword
import builtins
import subprocess
import tempfile
import tokenize
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ascii_player import RAMP, Renderer
from flowers import scene

HERE = Path(__file__).parent
W, H, FPS, DUR = 1080, 1920, 30, 17.6
CW, CH, COLS, ROWS = 6, 13, 103, 84           # character cell and grid
AX, PANEL, BAR, LH = 231, 1099, 66, 28        # layout in pixels


def find_font():
    """First monospace font available: Linux, Windows, then macOS."""
    names = ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf",
             "consola.ttf", "Menlo.ttc", "cour.ttf")
    for name in names:
        try:
            ImageFont.truetype(name, 10)
            return name
        except OSError:
            pass
    raise SystemExit("No monospace font found: install DejaVu Sans Mono")


FONT = find_font()
BG, PBG, HL = (9, 10, 19), (20, 23, 31), (35, 38, 56)

# ---------- ASCII ----------
GLYPHS = sorted(set(RAMP + "-\\|/"))


def atlas():
    f = ImageFont.truetype(FONT, 10 * 4)
    out = []
    for g in GLYPHS:
        im = Image.new("L", (CW * 4, CH * 4))
        ImageDraw.Draw(im).text((0, 1), g, font=f, fill=255)
        out.append(np.asarray(im.resize((CW, CH), Image.LANCZOS), np.float32) / 255)
    return np.clip(np.stack(out) * 1.25, 0, 1)


def ascii_image(t):
    glyph, fg, bg = Renderer(COLS, ROWS).convert(scene(t))
    m = ATLAS[np.searchsorted(GLYPHS, glyph)]                       # rows, cols, CH, CW
    m = m.transpose(0, 2, 1, 3).reshape(ROWS * CH, COLS * CW, 1)
    big = lambda a: a.repeat(CH, 0).repeat(CW, 1).astype(np.float32)
    img = big(bg) * (1 - m) + big(fg) * m
    glow = Image.fromarray(img.astype(np.uint8)).filter(ImageFilter.GaussianBlur(9))
    return np.clip(img + np.asarray(glow, np.float32) * .45, 0, 255).astype(np.uint8)


# ---------- code panel ----------
def code_strip():
    """Highlighted source of the two methods doing the work, with real line numbers."""
    parts = [inspect.getsourcelines(m) for m in (Renderer.convert, Renderer.draw)]
    lines = [(no + i, s[4:].rstrip("\n") if s.strip() else "")
             for src, no in parts for i, s in enumerate(src + ["\n"])][:-1]
    src = "\n".join(s for _, s in lines) + "\n"
    kw, blue, orange, purple = (255, 123, 114), (121, 192, 255), (255, 166, 87), (210, 168, 255)
    colour, prev = {}, ""
    for tk in tokenize.generate_tokens(io.StringIO(src).readline):
        c = None
        if tk.type == tokenize.COMMENT:
            c = (110, 118, 135)
        elif tokenize.tok_name[tk.type].startswith(("STRING", "FSTRING")):
            c = (165, 214, 255)
        elif tk.type == tokenize.NUMBER or tk.string in ("None", "True", "False"):
            c = blue
        elif tk.type == tokenize.OP and tk.string not in "()[]{}.,:;":
            c = kw
        elif tk.type == tokenize.NAME:
            c = (purple if prev == "def" else kw if keyword.iskeyword(tk.string) else
                 orange if tk.string == "self" else blue if hasattr(builtins, tk.string) else None)
        if tk.string.strip():
            prev = tk.string
        if c and tk.start[0] == tk.end[0]:
            for x in range(tk.start[1], tk.end[1]):
                colour[tk.start[0] - 1, x] = c
    f = ImageFont.truetype(FONT, 19)
    im = Image.new("RGBA", (W, LH * len(lines)))
    d = ImageDraw.Draw(im)
    for y, (no, s) in enumerate(lines):
        d.text((26, y * LH + 2), f"{no:>3}", font=f, fill=(82, 88, 104))
        for x, ch in enumerate(s):
            if ch != " ":
                d.text((78 + x * f.getlength("0"), y * LH + 2), ch, font=f,
                       fill=colour.get((y, x), (212, 217, 226)))
    return im, len(lines)


def chrome():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, PANEL, W, H), fill=PBG)
    return im


def titlebar():
    im = Image.new("RGB", (W * 2, BAR * 2), (32, 36, 48))
    d = ImageDraw.Draw(im)
    d.line((0, 0, W * 2, 0), fill=(52, 57, 74), width=3)
    for x, c in ((32, (255, 95, 87)), (66, (254, 188, 46)), (100, (40, 200, 64))):
        d.ellipse((2 * x - 21, BAR - 21, 2 * x + 21, BAR + 21), fill=c)
    d.text((300, BAR), "ascii_player.py  —  Renderer.convert() + draw()", anchor="lm",
           font=ImageFont.truetype(FONT, 42), fill=(170, 176, 190))
    return im.resize((W, BAR), Image.LANCZOS)


def frame(i):
    t = i / FPS
    im = BASE.copy()
    im.paste(Image.fromarray(ascii_image(t)), (AX, 0))
    # highlight walks down, the page scrolls beneath it, both ease in and out
    view = H - PANEL - BAR
    p = np.clip((t - 1.0) / 15.0, 0, 1)
    p = p + .06 * -np.sin(2 * np.pi * p)
    scroll = p * max(0, NLINES * LH + 24 - view)
    hy = PANEL + BAR + 12 * LH + 8
    ImageDraw.Draw(im).rectangle((0, hy, W, hy + LH - 1), fill=HL)
    part = CODE.crop((0, round(scroll), W, round(scroll) + view - 8))
    im.paste(part, (0, PANEL + BAR + 8), part)
    im.paste(TITLE, (0, PANEL))
    return im


ATLAS, BASE, TITLE = atlas(), chrome(), titlebar()
CODE, NLINES = code_strip()


def raw(i):
    return frame(i).tobytes()


# ---------- music ----------
def music(path):
    """Original slow harp-and-pad arpeggio in D, one chord per 2.88 s."""
    sr, bar, start = 44100, 2.88, 1.2
    n = int(DUR * sr)
    mix = np.zeros((n, 2))
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    rng = np.random.default_rng(3)

    def add(t0, sig, pan):
        a = int(t0 * sr)
        sig = sig[:max(0, n - a)]
        mix[a:a + len(sig), 0] += sig * np.cos(pan * np.pi / 2)
        mix[a:a + len(sig), 1] += sig * np.sin(pan * np.pi / 2)

    def pluck(t0, m, v, pan):
        t = np.arange(int(3.2 * sr)) / sr
        s = sum(np.sin(2 * np.pi * hz(m) * k * t) * np.exp(-t * (1.3 + .9 * k)) / k ** 1.9
                for k in (1, 2, 3, 4))
        add(t0, s * v * np.minimum(t / .006, 1), pan)

    def pad(t0, m, v, pan):
        t = np.arange(int((bar + 1.4) * sr)) / sr
        env = np.minimum(t / .9, 1) * np.minimum((t[-1] - t) / 1.4, 1)
        s = sum(np.sin(2 * np.pi * hz(m) * d * t + d) for d in (.997, 1, 1.003))
        add(t0, s * env * v, pan)

    chords = [(38, 62, 66, 69, 73, 78), (47, 62, 66, 69, 74, 78), (43, 59, 62, 66, 71, 74),
              (45, 61, 64, 69, 71, 76), (43, 62, 66, 67, 71, 78), (38, 62, 66, 69, 74, 81)]
    pluck(.15, 81, .10, .6)
    pluck(.65, 78, .08, .4)
    for b, ch in enumerate(chords):
        t0 = start + b * bar
        pad(t0, ch[0], .13, .5)
        for j, m in enumerate(ch[1:4]):
            pad(t0, m - 12 * (j == 0), .035, .3 + .2 * j)
        pluck(t0, ch[0] + 12, .22, .5)
        for j in range(8):
            m = ch[1:][[0, 1, 2, 3, 4, 3, 2, 3][j]]
            pluck(t0 + j * bar / 8 + rng.uniform(0, .012), m, .17 + .03 * (j == 4), .25 + .07 * j)
    # airy reverb: convolve with decaying noise
    m = int(2.6 * sr)
    ir = rng.normal(size=(m, 2)) * np.exp(-np.arange(m) / sr * 2.4)[:, None]
    spec = np.fft.rfft(ir, n + m, axis=0)
    f = np.fft.rfftfreq(n + m, 1 / sr)[:, None]
    wet = np.fft.irfft(np.fft.rfft(mix, n + m, axis=0) * spec / (1 + (f / 2500) ** 2), axis=0)[:n]
    mix = mix + wet / np.abs(wet).max() * np.abs(mix).max() * .45
    mix *= np.minimum((DUR - np.arange(n) / sr) / 1.2, 1)[:, None]
    mix = np.tanh(mix / np.abs(mix).max() * 1.3) * .85
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((mix * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", nargs=2, metavar=("SECONDS", "PNG"))
    a = ap.parse_args()
    if a.still:
        frame(int(float(a.still[0]) * FPS)).save(a.still[1])
        raise SystemExit
    with tempfile.TemporaryDirectory() as tmp:
        music(f"{tmp}/music.wav")
        enc = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", f"{tmp}/music.wav",
             "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
             str(HERE / "ascii_flowers.mp4")], stdin=subprocess.PIPE)
        with Pool() as pool:
            for buf in pool.imap(raw, range(int(DUR * FPS)), chunksize=4):
                enc.stdin.write(buf)
        enc.stdin.close()
        raise SystemExit(enc.wait())
