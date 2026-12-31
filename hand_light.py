#!/usr/bin/env python3
"""Render hand_light.mp4: an ASCII hand touches the screen and light pours out.

    python3 hand_light.py [--audio music.m4a] [--still SECONDS out.png]

Full-frame 1080x1920, 30 fps. The hand's motion is stored in hand_frames.npz;
the light is all maths. Needs numpy, Pillow, ffmpeg and DejaVu Sans Mono.
"""
import argparse
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ascii_player import RAMP, Renderer, Settings

HERE = Path(__file__).parent
W, H, FPS, DUR = 1080, 1920, 30, 13.0
CW, CH = 8, 16                                # character cell in pixels
COLS, ROWS = W // CW, H // CH
SW, SH = 270, 480                             # scene resolution
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

TOUCH = 2.0                                   # when the finger meets the screen
TIP = (168.0, 193.0)                          # where, in scene pixels
WHITE, GOLD, AMBER, BLUE, VIOLET = (np.array(c, np.float32) for c in (
    (255, 248, 235), (255, 176, 84), (255, 104, 40), (70, 150, 255), (150, 90, 255)))

HAND = np.load(HERE / "hand_frames.npz")["hand"].astype(np.float32) / 255
Y, X = np.mgrid[0:SH, 0:SW].astype(np.float32)
DX, DY = (X - TIP[0]) / (SW / 2), (Y - TIP[1]) / (SW / 2)
R, TH = np.hypot(DX, DY) + 1e-4, np.arctan2(DY, DX)

# sparks: launch time, angle, speed, swirl, life, colour, brightness
RNG = np.random.default_rng(11)
N = 620
BORN = np.concatenate([np.full(130, TOUCH) + RNG.uniform(0, .15, 130),
                       RNG.uniform(TOUCH, 11.0, N - 130)])
ANG, SPD = RNG.uniform(-np.pi, np.pi, N), RNG.uniform(.25, 1.25, N)
SWIRL, LIFE = RNG.uniform(-.2, .9, N), RNG.uniform(1.0, 2.6, N)
TINT, POWER = RNG.random(N), RNG.uniform(.4, 1.0, N)


def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def ray_field(t):
    """Soft beams around the finger: thin ones and wide ones drifting past each other."""
    wide = (.5 + .5 * np.sin(TH * 5 + t * .55 + .8 * np.sin(TH * 2 - t * .4))) ** 3
    mid = (.5 + .5 * np.sin(TH * 11 - t * .8 + 1.3 * np.sin(TH * 3 + t * .3))) ** 5
    thin = (.5 + .5 * np.sin(TH * 23 + t * 1.1 + 2.0 * np.sin(TH * 4 - t * .5))) ** 9
    return .55 * wide + .75 * mid + .6 * thin


def sparks(t):
    img = np.zeros((SH, SW, 3), np.float32)
    for back in range(5):                     # a short tail behind each spark
        age = t - back * .022 - BORN
        p = age / LIFE
        ok = (age > 0) & (p < 1)
        gone = smooth(11.0, 12.5, t)          # at the end they fall back to the finger
        dist = SPD * (1 - np.exp(-1.6 * np.maximum(age, 0))) * (1 - gone)
        a = ANG + SWIRL * dist
        x = (TIP[0] + np.cos(a) * dist * SW / 2)
        y = (TIP[1] + (np.sin(a) * dist + .05 * np.maximum(age, 0) ** 2) * SW / 2)
        xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
        ok &= (xi > 0) & (xi < SW - 2) & (yi > 1) & (yi < SH - 3)
        col = GOLD + (BLUE - GOLD) * smooth(.45, .75, TINT)[:, None]
        v = (col * (POWER * (1 - np.clip(p, 0, 1)) ** .7 * (1 - back * .19))[:, None])[ok]
        for ox in (0, 1):
            for oy in (-1, 0, 1, 2):
                np.add.at(img, (yi[ok] + oy, xi[ok] + ox), v * .8)
    return img


def light(t):
    """The light alone, as linear-ish RGB. Opens as a burst, becomes a halo, then collapses."""
    s = t - TOUCH
    if s < 0:                                 # a faint gathering glow just before contact
        return np.exp(-(R / .05) ** 2)[..., None] * GOLD * .5 * smooth(-.25, 0, s)
    end = 1 - smooth(10.6, 12.4, t)           # everything draws back into the fingertip
    out = 1 - smooth(12.45, 12.8, t)
    grow = float(smooth(-.2, 5.0, s))
    pulse = 1 + .07 * np.sin(t * 2.6) + .04 * np.sin(t * 6.1)
    halo = float(smooth(6.4, 8.4, t)) * end
    img = np.zeros((SH, SW, 3), np.float32)

    # core
    core = .035 + (.05 + .09 * grow) * end
    img += np.exp(-(R / core) ** 1.5)[..., None] * WHITE * 1.5 * pulse
    img += np.exp(-R / (.04 + .17 * grow * end))[..., None] * GOLD * .8 * pulse * (1 - .35 * halo)

    # beams, gold near the finger and blue-violet far away
    reach = (.10 + .62 * grow) * end + .01
    beams = ray_field(t) * np.exp(-(R / reach) ** 1.35) * smooth(.02, .16, R)
    far = smooth(.18, .95, R / (.45 + .55 * grow))[..., None]
    side = (.5 + .5 * np.sin(TH * 2 + t * .35))[..., None]
    cool = BLUE * side + VIOLET * (1 - side)
    img += beams[..., None] * ((GOLD * .8 + AMBER * .3) * (1 - far) + cool * far) * 1.15 * pulse * (1 - .55 * halo)

    # spiral ribbons of light
    twist = TH * 3 + 5.5 * np.log(R + .12) - s * 1.5 + .5 * np.sin(TH * 2 + t)
    ribbon = (.5 + .5 * np.sin(twist)) ** 10 * np.exp(-((R - .55 * grow * end) / .33) ** 2)
    img += ribbon[..., None] * (GOLD * (1 - far) + cool * far) * .8 * smooth(1.2, 3.5, s) * end * (1 - .6 * halo)

    # halo: a rippling ring that the finger holds open
    if halo > 0:
        for k in range(3):
            wob = .035 * np.sin(TH * (4 + k) + t * (1.6 - k * 1.1) + k * 2)
            rad = (.30 + .34 * halo) * (1 + .03 * np.sin(t * 2)) + wob + (k - 1) * .035
            ring = np.exp(-(np.abs(R - rad) / .022) ** 1.3) + .22 * np.exp(-np.abs(R - rad) / .07)
            img += ring[..., None] * (WHITE * .45 + (GOLD, AMBER, BLUE)[k] * .55) * .62 * halo

    # shock rings: the touch itself, then softer echoes
    for t0, v in ((0, 1.0), (.22, .6), (.5, .4), (2.4, .4), (4.6, .55), (6.6, .5)):
        a = s - t0
        if 0 < a < 2.2:
            rad = 1.5 * (1 - np.exp(-1.15 * a))
            ring = np.exp(-((R - rad) / (.018 + .03 * a)) ** 2) * (1 - a / 2.2) ** 1.6
            mix = smooth(.1, .9, rad)
            img += ring[..., None] * (WHITE * (1 - mix) + BLUE * mix) * 1.1 * v

    img += sparks(t) * (.35 + .65 * end)
    img += (WHITE * .4 + GOLD * .6) * .55 * np.exp(-s * 7) * np.exp(-R * .9)[..., None]    # flash
    return img * out


def rim(mask):
    """Red glow hugging the outside of the hand."""
    im = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(5))
    return np.asarray(im, np.float32) / 255


def scene(t):
    # the hand reaches in, then rests with a slight breathing sway pinned at the fingertip
    pos = np.clip(t / TOUCH, 0, 1) * (len(HAND) - 1)
    hand = HAND[int(round(pos))]           # no blending: it would ghost the moving finger
    if t > TOUCH:
        # a tiny shear towards the wrist; left/bottom edges clamp so no gap appears
        sway = .9 * np.sin((t - TOUCH) * 1.3) * smooth(0, 1, t - TOUCH)
        shift = sway * np.clip((np.arange(SH) - TIP[1]) / 150, 0, 1.2)
        xs = np.arange(SW, dtype=np.float32)
        hand = np.stack([np.interp(xs + d, xs, row) for d, row in zip(shift, hand)])
    mask = smooth(.16, .34, hand)

    glow = light(t)
    lum = hand[..., None]
    skin = lum * np.array([255, 132, 96], np.float32) + lum ** 2 * np.array([0, 50, 42], np.float32)
    power = float(smooth(-.05, .6, t - TOUCH) * (1 - .93 * smooth(10.6, 12.7, t)))
    fall = np.exp(-R / .55) * power * (1 + .08 * np.sin(t * 2.6))
    # surfaces facing the finger catch the light
    gy, gx = np.gradient(hand)
    facing = np.clip(-(gx * -DX + gy * -DY) / R * 9, 0, 1)
    lit = skin * (.72 - .12 * power + 1.0 * fall[..., None])
    lit += (mask * fall * (.05 + 1.1 * facing))[..., None] * GOLD
    # close to the source the finger turns into a glowing ember silhouette
    near = (np.exp(-(R / .34) ** 2) * power)[..., None]
    lit = lit * (1 - .72 * near) + near * np.array([95, 26, 10], np.float32)
    # the finger blocks most of the light behind it, except right at the tip
    block = mask * (1 - .9 * np.exp(-(R / .055) ** 2)) * .97
    img = lit * mask[..., None] + glow * (1 - block)[..., None]
    img += (rim(mask) * (1 - mask))[..., None] * np.array([120, 14, 8], np.float32)
    img *= 1 - smooth(DUR - .3, DUR, t + 1 / FPS)
    peak = img.max(-1, keepdims=True)                                  # roll highlights to white
    img = np.where(peak > 200, img + (peak - 200) * .25, img)
    return np.clip(255 * (1 - np.exp(-img / 165)), 0, 255)


GLYPHS = sorted(set(RAMP + "-\\|/"))


def atlas():
    f = ImageFont.truetype(FONT, 13 * 4)
    out = []
    for g in GLYPHS:
        im = Image.new("L", (CW * 4, CH * 4))
        ImageDraw.Draw(im).text((0, 0), g, font=f, fill=255)
        out.append(np.asarray(im.resize((CW, CH), Image.LANCZOS), np.float32) / 255)
    return np.clip(np.stack(out) * 1.3, 0, 1)


ATLAS = atlas()
STYLE = Settings(edges=.35, saturation=1.2, gamma=.95, bg_tint=.22)


def frame(i):
    glyph, fg, bg = Renderer(COLS, ROWS, STYLE).convert(scene(i / FPS))
    m = ATLAS[np.searchsorted(GLYPHS, glyph)]
    m = m.transpose(0, 2, 1, 3).reshape(H, W, 1)
    big = lambda a: a.repeat(CH, 0).repeat(CW, 1).astype(np.float32)
    img = big(bg) * (1 - m) + big(fg) * m
    small = Image.fromarray(img.astype(np.uint8)).resize((W // 4, H // 4), Image.BOX)
    for rad, amt in ((3, .55), (14, .45)):                              # bloom
        b = small.filter(ImageFilter.GaussianBlur(rad)).resize((W, H), Image.BILINEAR)
        img += np.asarray(b, np.float32) * amt
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def raw(i):
    return frame(i).tobytes()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audio", help="audio (or video) file to use as the soundtrack")
    ap.add_argument("--out", default=str(HERE / "hand_light.mp4"))
    ap.add_argument("--still", nargs=2, metavar=("SECONDS", "PNG"))
    a = ap.parse_args()
    if a.still:
        frame(int(float(a.still[0]) * FPS)).save(a.still[1])
        raise SystemExit
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if a.audio:
        cmd += ["-i", a.audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k",
                "-af", f"afade=t=out:st={DUR - .8}:d=0.8", "-t", str(DUR)]
    cmd += ["-c:v", "libx264", "-crf", "19", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", a.out]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool() as pool:
        for buf in pool.imap(raw, range(int(DUR * FPS)), chunksize=4):
            enc.stdin.write(buf)
    enc.stdin.close()
    raise SystemExit(enc.wait())
