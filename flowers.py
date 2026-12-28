"""Procedural morphing bouquet: scene(t) -> RGB frame. All shapes are maths."""
import numpy as np

W, H = 309, 546                      # half of the on-screen ASCII area
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
X = (X - W / 2) / (W / 2)            # -1..1 across
Y = (Y - H / 2) / (W / 2)            # same unit; about -1.77..1.77

C = dict(pink=(240, 70, 150), rose=(225, 40, 85), red=(235, 45, 40), coral=(250, 105, 95),
         orange=(255, 125, 45), white=(250, 245, 250), cream=(255, 228, 175), blue=(60, 105, 235),
         sky=(110, 195, 250), violet=(135, 80, 225), lilac=(200, 150, 245), yellow=(255, 205, 50),
         gold=(240, 165, 45), green=(70, 170, 60), teal=(50, 150, 160), navy=(45, 70, 180),
         black=(0, 0, 0))
C = {k: np.array(v, np.float32) for k, v in C.items()}

# vase outline: half-width at 8 heights, neck -> foot
CONE = [.20, .17, .14, .11, .08, .055, .04, .04]
HEART = [.12, .22, .25, .21, .14, .07, .04, .06]
ROUND = [.14, .20, .30, .34, .32, .24, .13, .16]
POT = [.30, .26, .27, .29, .28, .25, .22, .20]
URN = [.27, .22, .24, .30, .31, .27, .22, .26]
BUCKET = [.33, .32, .31, .29, .27, .25, .23, .22]
TAPER = [.38, .37, .35, .31, .26, .21, .18, .22]
CHINA = [.20, .17, .24, .33, .33, .25, .18, .24]

# t, bouquet centre y, spread x, spread y, bloom size, vase(top, bottom, profile, left, right, alpha),
# handles(alpha, colour), stem alpha, flower colours
K = [
 (0.0, .85, .00, .00, .36, (.95, 1.8, CONE, 'green', 'green', 0), (0, 'gold'), 1, ['pink']),
 (1.7, .75, .06, .03, .43, (.95, 1.8, CONE, 'teal', 'green', 0), (0, 'gold'), 1, ['pink']),
 (2.8, .62, .34, .16, .27, (.85, 1.8, CONE, 'teal', 'sky', .75), (0, 'gold'), .2, ['white', 'coral', 'white', 'orange', 'lilac', 'white']),
 (4.2, .45, .38, .20, .29, (.72, 1.7, HEART, 'rose', 'coral', 1), (0, 'gold'), 0, ['white', 'orange', 'red', 'white', 'sky', 'cream']),
 (5.8, .28, .46, .24, .31, (.62, 1.38, ROUND, 'rose', 'pink', 1), (1, 'gold'), 0, ['red', 'white', 'rose', 'cream', 'white', 'sky']),
 (7.4, .20, .54, .28, .31, (.60, 1.25, POT, 'pink', 'lilac', 1), (1, 'gold'), 0, ['rose', 'cream', 'pink', 'white', 'sky', 'pink']),
 (9.0, .10, .60, .30, .30, (.55, 1.25, URN, 'navy', 'violet', 1), (1, 'orange'), 0, ['rose', 'white', 'coral', 'blue', 'rose', 'lilac']),
 (10.6, .02, .62, .32, .32, (.52, 1.27, URN, 'violet', 'white', 1), (.7, 'lilac'), 0, ['rose', 'cream', 'violet', 'white', 'pink', 'white']),
 (12.1, -.04, .62, .33, .34, (.46, 1.25, BUCKET, 'coral', 'white', 1), (0, 'lilac'), 0, ['pink', 'lilac', 'white', 'rose', 'sky', 'coral']),
 (13.6, -.10, .64, .37, .34, (.42, 1.25, TAPER, 'blue', 'cream', 1), (0, 'cream'), 0, ['rose', 'blue', 'coral', 'violet', 'sky', 'cream']),
 (15.2, -.18, .64, .44, .35, (.40, 1.25, TAPER, 'navy', 'sky', 1), (0, 'cream'), 0, ['coral', 'white', 'red', 'blue', 'rose', 'orange']),
 (16.6, -.16, .66, .46, .36, (.38, 1.25, CHINA, 'blue', 'white', 1), (1, 'cream'), 0, ['coral', 'pink', 'white', 'blue', 'coral', 'rose']),
 (18.5, -.16, .67, .47, .36, (.38, 1.25, CHINA, 'blue', 'white', 1), (1, 'cream'), 0, ['coral', 'pink', 'white', 'blue', 'coral', 'rose']),
]

# bloom slots inside the bouquet (unit disc), back to front
SLOTS = [(-.55, -.85), (.5, -.95), (0, -1.0), (-1.0, -.35), (1.0, -.4), (-.45, -.3), (.5, -.25),
         (-.95, .45), (.98, .4), (.02, .02), (-.45, .62), (.52, .66)]
RNG = np.random.default_rng(7)
JIT = RNG.uniform(-1, 1, (len(SLOTS), 6))


def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def over(img, col, a):
    img += (col - img) * a[..., None]


def box(cx, cy, r):
    """Pixel window around a shape, so each bloom only touches its own area."""
    s = W / 2
    x0, x1 = (int(np.clip((cx + d) * s + W / 2, 0, W)) for d in (-r, r))
    y0, y1 = (int(np.clip((cy + d) * s + H / 2, 0, H)) for d in (-r, r))
    return np.s_[y0:y1, x0:x1]


def bloom(img, x, y, r, col, seed, t, warp):
    w = box(x, y, r * 1.45)
    if r < .02 or img[w].size == 0:
        return
    im = img[w]
    dx, dy = X[w] + warp[0][w] - x, Y[w] + warp[1][w] - y
    tilt = .80 + .12 * seed[0]
    a = seed[1] * .5
    u, v = dx * np.cos(a) + dy * np.sin(a), (dy * np.cos(a) - dx * np.sin(a)) / tilt
    rad, th = np.hypot(u, v) / r, np.arctan2(v, u)
    n = 7 + int(abs(seed[2]) * 5)
    spin = seed[3] * 3 + t * .18 * np.sign(seed[4])
    over(im, C['black'], .75 * (1 - smooth(.85, 1.2, rad)))          # separation shadow
    for k, (size, dark) in enumerate([(1.0, .62), (.74, .84), (.48, 1.0)]):
        petal = np.abs(np.cos((th + spin + k * .45) * n / 2))
        edge = size * (.70 + .30 * petal ** .55)
        q = rad / edge
        shade = dark * (.22 + .78 * petal ** .8) * (.40 + .60 * np.clip(q, 0, 1))
        shade = shade * (1.02 - .22 * v / r + .16 * u / r)
        c = np.clip(col * shade[..., None] + 26 * np.clip(q - .6, 0, 1)[..., None], 0, 255)
        over(im, c, 1 - smooth(.93, 1.03, q))
    heart = C['yellow'] if col[2] > 60 or col[1] < 90 else C['rose']
    c = heart * (1.0 - .45 * np.clip(rad / .25, 0, 1))[..., None]
    over(im, c, 1 - smooth(.19, .26, rad))


def leaf(img, x, y, ang, ln, wd, col, warp):
    w = box(x, y, ln * 1.05)
    if ln < .02 or img[w].size == 0:
        return
    dx, dy = X[w] + warp[0][w] - x, Y[w] + warp[1][w] - y
    u = (dx * np.cos(ang) + dy * np.sin(ang)) / ln
    v = (-dx * np.sin(ang) + dy * np.cos(ang)) - .10 * ln * np.sin(np.clip(u, 0, 1) * 3) * -np.sign(np.cos(ang))
    half = min(wd, ln * .16) * np.sin(np.pi * np.clip(u, 0, 1) ** .8) + 1e-4
    a = (1 - smooth(.8, 1.1, np.abs(v) / half)) * ((u > 0) & (u < 1))
    shade = .45 + .5 * np.clip(u, 0, 1) + .25 * (v > 0)
    over(img[w], np.clip(col * shade[..., None], 0, 255), a)


def vase(img, top, bot, prof, left, right, alpha, ha, hc, warp):
    if alpha <= .01:
        return
    x, y = X + warp[0] * .5, Y
    h = np.clip((y - top) / (bot - top), 0, 1)
    half = np.interp(h, np.linspace(0, 1, 8), prof)
    # soften the polyline outline
    half = (half + np.interp(np.clip(h - .05, 0, 1), np.linspace(0, 1, 8), prof)
            + np.interp(np.clip(h + .05, 0, 1), np.linspace(0, 1, 8), prof)) / 3
    if ha > .01:
        hy, ry = top + (bot - top) * .36, (bot - top) * .25
        for s in (-1, 1):
            d = np.hypot((x - s * max(prof[2:5])) / .17, (y - hy) / ry)
            ring = np.exp(-((d - .85) / .15) ** 2)
            over(img, hc * (.75 + .25 * s), np.clip(ring * 1.6, 0, 1) * ha)
    q = x / half
    mix = smooth(-.55, .55, q + .15 * np.sin(h * 5))[..., None]
    shade = .35 + .65 * np.sqrt(np.clip(1 - (q * .95 - .25) ** 2 * .75, 0, 1))
    shade += .35 * np.exp(-((q - .45) / .16) ** 2) * (1 - h)
    shade *= 1 - .3 * h
    shade *= 1 + .22 * np.exp(-((h - .04) / .03) ** 2)                # bright lip
    c = np.clip((left * (1 - mix) + right * mix) * shade[..., None], 0, 255)
    a = (1 - smooth(.95, 1.05, np.abs(q))) * smooth(top - .015, top + .015, y)
    a *= 1 - smooth(bot - .015, bot + .015, y)
    over(img, c, a * alpha)


def scene(t):
    i = max(j for j in range(len(K) - 1) if K[j][0] <= t)
    A, B = K[i], K[i + 1]
    f = float(smooth(A[0], B[0], t))
    L = lambda a, b: a + (b - a) * f
    cy, sx, sy, size = (L(A[j], B[j]) for j in range(1, 5))
    va, vb = A[5], B[5]
    prof = L(np.array(va[2]), np.array(vb[2]))
    img = np.zeros((H, W, 3), np.float32)

    # liquid domain warp, strongest halfway through each change
    m = .010 + .035 * np.sin(np.pi * f) * (t > 1.7)
    warp = (m * np.sin(Y * 7 + t * 2.3 + 1.5 * np.sin(X * 4)),
            m * np.cos(X * 8 - t * 1.9 + np.sin(Y * 5)))

    # drifting column of light above the first blooms
    beam = (1 - smooth(6, 9, t)) * (.65 + .35 * np.sin(t * 3))
    if beam > 0:
        path = .05 * np.sin(Y * 3.2 + t * 1.7) + .02 * np.sin(Y * 11 - t * 4)
        a = np.exp(-((X - path) / .045) ** 2) * (.55 + .45 * np.sin(Y * 16 + t * 9))
        over(img, C['blue'] * .75, np.clip(a * beam, 0, 1) * (Y < cy))

    # stem and ground leaves of the opening flower
    st = L(A[7], B[7])
    if st > 0:
        path = .03 * np.sin(Y * 4 + 1)
        a = (1 - smooth(.045, .07, np.abs(X - path))) * (Y > cy)
        over(img, C['green'] * .85, a * min(st * 1.5, 1))
        g = float(smooth(.2, 2.0, t)) * st
        for s, y0, ang in ((1, 1.7, -1.05), (-1, 1.75, -2.1), (1, 1.45, -.75), (-1, 1.5, -2.4)):
            leaf(img, .02 * s, y0, ang, .75 * g, .10, C['green'], warp)

    # foliage fan behind the bouquet
    top = L(va[0], vb[0])
    fol = float(smooth(1.9, 3.4, t))
    late = float(smooth(14.2, 17, t))
    for j in range(20):
        ang = -np.pi / 2 + (j - 9.5) * .165 + .05 * np.sin(t * 1.3 + j)
        ln = (.55 + .22 * np.sin(j * 2.7)) * (.6 + sy + sx * .55) * 1.25 * fol
        ln *= 1 + .22 * late * (j % 3 == 0)
        col = C['green'] if j % 3 else C['teal']
        leaf(img, 0, top + .05, ang, ln, .055, col * (.75 + .25 * (j % 2)), warp)
    vase(img, top, L(va[1], vb[1]), prof, L(C[va[3]], C[vb[3]]), L(C[va[4]], C[vb[4]]),
         L(va[5], vb[5]), L(A[6][0], B[6][0]), L(C[A[6][1]], C[B[6][1]]), warp)
    for j, ang in enumerate((-.30, .28, np.pi - .28, np.pi + .30)):   # leaves over the rim
        leaf(img, 0, top - .02, ang, .36 * fol * (.6 + sx), .065, C['green'], warp)

    # blooms: each slot has its own timing, so colours ripple through the bouquet
    for j, (ux, uy) in enumerate(SLOTS):
        s = JIT[j]
        fj = float(smooth(.0 + .25 * (s[5] + 1) / 2, .72 + .25 * (s[5] + 1) / 2, f))
        col = C[A[8][(j * 5) % len(A[8])]] * (1 - fj) + C[B[8][(j * 5) % len(B[8])]] * fj
        turn = .10 * np.sin(t * .8 + j)
        x = (ux + turn * uy) * sx + .02 * np.sin(t * 1.4 + j * 2)
        y = cy + (uy - turn * ux) * sy + .02 * np.cos(t * 1.2 + j)
        lone = float(smooth(1.6, 2.7, t))
        r = size * (1 + .16 * s[2]) * (1 + .05 * np.sin(t * 2 + j))
        if j != 9:
            r *= lone * (.86 + .1 * np.sin(np.pi * f))
        else:
            r = size * (1 + .03 * np.sin(t * 2)) * (.45 + .55 * float(smooth(-.8, 1.0, t)))
        bloom(img, x, y, r, col, s, t, warp)
    return np.clip(img, 0, 255).astype(np.uint8)
