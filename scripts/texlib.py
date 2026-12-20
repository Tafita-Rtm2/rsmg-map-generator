#!/usr/bin/env python3
"""Textures procedurales detaillees, style ETS2 / Madagascar (sans telechargement, sans reseau).

- herbe : savane seche (vert olive + paille + terre nue), brins d'herbe individuels
- bord  : accotement de sable/gravier clair avec cailloux, brins secs
- route : asphalte granuleux, traces de roues polies, fissures, rustines, nids de poule,
          bord effrite avec sable, lignes de rive delavees (la ligne centrale est desactivee)
- laterite / falaise : sol rouge avec cailloux, falaise de deblai erodee (ravines verticales)
- murs, toits (tole rouillee, tuiles), brique, beton, bois ...
Toutes les textures se raccordent sans couture (tileable)."""
import gc
import os
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

RNG = np.random.default_rng(2026)


# ----------------------------------------------------------------------------- bruit
def noise(h, w, cycles, rng=None):
    """Bruit gaussien filtre, sans couture, centre-reduit (z-score)."""
    rng = rng or RNG
    f = np.fft.fft2(rng.normal(size=(h, w)))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.hypot(fx, fy) * w
    o = np.real(np.fft.ifft2(f * np.exp(-(r / cycles) ** 2)))
    return (o - o.mean()) / (o.std() + 1e-9)


def n01(z, k=0.26):
    return np.clip(0.5 + k * z, 0.0, 1.0)


def fbm(h, w, base, octs=5, gain=0.55, rng=None):
    tot = 0
    amp = 1.0
    for i in range(octs):
        tot = tot + amp * noise(h, w, base * 2 ** i, rng)
        amp *= gain
    return n01(tot / (tot.std() + 1e-9))


def ramp(t, stops):
    pos = [s[0] for s in stops]
    return np.stack([np.interp(t, pos, [s[1][c] for s in stops]) for c in range(3)], -1)


def lerp(a, b, t):
    t = np.asarray(t, float)
    if t.ndim == 2:
        t = t[..., None]
    return a * (1 - t) + b * t


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def to_img(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def save(out, name, arr, q=88):
    im = arr if isinstance(arr, Image.Image) else to_img(arr)
    im.convert("RGB").save(f"{out}/{name}.jpg", quality=q, optimize=True)


def grain(h, w, amt=0.06):
    return 1 + amt * noise(h, w, w / 2.0)


# ----------------------------------------------------------------------------- dessin (avec raccord)
def _offsets(x0, y0, x1, y1, w, h):
    xs = [0]
    ys = [0]
    if min(x0, x1) < 0:
        xs.append(w)
    if max(x0, x1) >= w:
        xs.append(-w)
    if min(y0, y1) < 0:
        ys.append(h)
    if max(y0, y1) >= h:
        ys.append(-h)
    return [(a, b) for a in xs for b in ys]


def strokes(arr, n, length, width, colfn, angle=0.0, spread=0.35, rng=None, hscale=1.0):
    """Brins : lignes courtes orientees (angle depuis la verticale), couleur = colfn(x, y) -> (n,3)."""
    rng = rng or RNG
    h, w = arr.shape[:2]
    im = to_img(arr).convert("RGBA")
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    xs = rng.uniform(0, w, n)
    ys = rng.uniform(0, h, n)
    L = rng.uniform(length[0], length[1], n) * hscale
    A = angle + rng.normal(0, spread, n)
    cols = np.clip(colfn(xs.astype(int) % w, ys.astype(int) % h), 0, 255).astype(int)
    wd = rng.integers(width[0], width[1] + 1, n)
    for i in range(n):
        x0, y0 = xs[i], ys[i]
        x1, y1 = x0 + np.sin(A[i]) * L[i], y0 - np.cos(A[i]) * L[i]
        c = (int(cols[i, 0]), int(cols[i, 1]), int(cols[i, 2]), 255)
        for ox, oy in _offsets(x0, y0, x1, y1, w, h):
            d.line([x0 + ox, y0 + oy, x1 + ox, y1 + oy], fill=c, width=int(wd[i]))
    return np.array(Image.alpha_composite(im, lay).convert("RGB"), float)


def pebbles(arr, n, rad, palette, rng=None, shadow=0.55, hscale=1.0):
    """Cailloux ombres (ombre en bas a droite, reflet en haut a gauche)."""
    rng = rng or RNG
    h, w = arr.shape[:2]
    im = to_img(arr).convert("RGBA")
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    xs, ys = rng.uniform(0, w, n), rng.uniform(0, h, n)
    rs = rng.uniform(rad[0], rad[1], n) * hscale
    asp = rng.uniform(0.65, 1.0, n)
    for i in range(n):
        x, y, r = xs[i], ys[i], rs[i]
        col = palette[rng.integers(len(palette))]
        col = tuple(int(c * rng.uniform(0.85, 1.12)) for c in col)
        dark = tuple(int(c * shadow) for c in col)
        lite = tuple(min(255, int(c * 1.22)) for c in col)
        for ox, oy in _offsets(x - r, y - r, x + r, y + r, w, h):
            cx, cy = x + ox, y + oy
            d.ellipse([cx - r * 0.95 + r * 0.35, cy - r * asp[i] + r * 0.35, cx + r * 1.05 + r * 0.35, cy + r * asp[i] + r * 0.4], fill=dark + (190,))
            d.ellipse([cx - r, cy - r * asp[i], cx + r, cy + r * asp[i]], fill=col + (255,))
            d.ellipse([cx - r * 0.7, cy - r * asp[i] * 0.75, cx + r * 0.1, cy - r * asp[i] * 0.05], fill=lite + (120,))
    return np.array(Image.alpha_composite(im, lay).convert("RGB"), float)


def polylines(arr, paths, color, width=1, alpha=1.0):
    """paths: liste de listes de points (x, y); dessine avec raccord."""
    h, w = arr.shape[:2]
    im = to_img(arr).convert("RGBA")
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for pts in paths:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        for ox, oy in _offsets(min(xs), min(ys), max(xs), max(ys), w, h):
            d.line([(x + ox, y + oy) for x, y in pts], fill=tuple(int(c) for c in color) + (int(255 * alpha),), width=width)
    return np.array(Image.alpha_composite(im, lay).convert("RGB"), float)


def crack_paths(n, w, h, length, rng, vertical=False, wander=0.25, branch=0.25):
    paths = []
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        ang = (np.pi / 2 if vertical else 0.0) + rng.normal(0, 0.5)
        pts = [(x, y)]
        for _k in range(int(rng.integers(6, 22))):
            ang += rng.normal(0, wander)
            step = length / 12 * rng.uniform(0.6, 1.4)
            x, y = x + np.cos(ang) * step, y + np.sin(ang) * step
            pts.append((x, y))
            if rng.random() < branch * 0.15:
                a2 = ang + rng.choice([-1, 1]) * rng.uniform(0.5, 1.1)
                pts2 = [(x, y)]
                xx, yy = x, y
                for _j in range(int(rng.integers(2, 6))):
                    a2 += rng.normal(0, wander)
                    xx, yy = xx + np.cos(a2) * step * 0.8, yy + np.sin(a2) * step * 0.8
                    pts2.append((xx, yy))
                paths.append(pts2)
        paths.append(pts)
    return paths



# ----------------------------------------------------------------------------- relief
# Le jeu n'affiche qu'une texture de couleur : le relief (creux, bosses, ombres) est donc « cuit » dans l'image,
# avec un soleil venant d'en haut a gauche.
def relief(img, height, strength=1.0, sun=(-0.55, -0.60, 0.58)):
    """height en pixels (positif = bosse) ; raccord conserve."""
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    lit = (-gx * sun[0] - gy * sun[1] + sun[2]) / np.sqrt(gx ** 2 + gy ** 2 + 1)
    shade = np.clip(1 + 0.85 * (lit - sun[2]), 0.45, 1.5)
    cavity = np.clip(1 + 0.03 * (height - gaussian_filter(height, 6, mode="wrap")), 0.7, 1.15)     # creux assombris
    return img * (shade * cavity)[..., None]


def voronoi(h, w, n, rng, warp=0.0):
    """Cellules sans couture : (distance au bord de cellule en pixels, numero de cellule). Bords tordus par `warp` pixels."""
    pts = rng.uniform(0, 1, (n, 2)) * (w, h)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    if warp:
        xx = xx + warp * noise(h, w, w / 24, rng)
        yy = yy + warp * noise(h, w, w / 24, rng)
    q = np.column_stack([xx.ravel() % w, yy.ravel() % h])
    q[q >= (w, h)] = 0
    d, i = cKDTree(pts, boxsize=(w, h)).query(q, k=2)
    return (d[:, 1] - d[:, 0]).reshape(h, w), i[:, 0].reshape(h, w)


# ----------------------------------------------------------------------------- sols
def gravel(h, w, n, rng, pal, warp=1.5, gap=(70, 60, 50), dome_k=0.5, hmax=6.0):
    """Gravier dense : une cellule de Voronoi = un caillou (dome ombre, couleur propre, joints sombres).
    Retourne (couleur, hauteur). Raccord conserve."""
    cs = np.sqrt(h * w / n)
    edge, cid = voronoi(h, w, n, rng, warp=warp * cs / 8)
    dome = smooth(edge, 0.0, dome_k * cs)
    pal = np.array(pal, float)
    cols = pal[rng.integers(len(pal), size=n)] * rng.uniform(0.78, 1.18, (n, 1))
    col = cols[cid]
    top = rng.uniform(0.55, 1.0, n)[cid]
    tex = 1 + 0.10 * noise(h, w, w / 2.2, rng)
    col = lerp(np.array(gap, float), col * tex[..., None], 0.18 + 0.82 * dome)
    return col, hmax * dome * top


def herbe(S, rng=RNG):
    """Savane malgache : sous-couche sombre, touffes olive et paille, terre rouge discrete, brins en 3 couches."""
    k = S / 1024.0
    m = fbm(S, S, 2.5, 4, rng=rng)
    m2 = fbm(S, S, 9, 4, rng=rng)
    m3 = fbm(S, S, 26, 3, rng=rng)
    base = ramp(m, [(0.0, (56, 68, 32)), (0.35, (88, 96, 46)), (0.65, (128, 122, 62)), (1.0, (168, 150, 84))])
    soil = smooth(m2 + 0.25 * (m3 - 0.5), 0.70, 0.86) * 0.62
    base = lerp(base, ramp(m3, [(0, (112, 70, 44)), (1, (156, 104, 68))]), soil)
    base = base * (0.78 + 0.44 * fbm(S, S, 55, 3, rng=rng))[..., None]
    dark_amt = 0.78 + 0.22 * fbm(S, S, 6, 3, rng=rng)

    def mk(light, spread_c):
        def col(x, y):
            c = base[y, x] * light
            r = rng.random(len(x))[:, None]
            c = c * rng.uniform(1 - spread_c, 1 + spread_c, (len(x), 1))
            c = np.where(r < 0.10, np.array([196, 174, 108]) * rng.uniform(0.8, 1.05, (len(x), 1)) * light, c)
            c = np.where(r > 0.88, np.array([62, 84, 36]) * rng.uniform(0.8, 1.25, (len(x), 1)), c)
            return c
        return col

    base = strokes(base * dark_amt[..., None], int(S * S / 14), (5, 15), (1, 1), mk(0.62, 0.25), spread=0.9, rng=rng, hscale=k)   # sous-couche
    base = strokes(base, int(S * S / 24), (8, 24), (1, 1), mk(0.95, 0.28), spread=0.6, rng=rng, hscale=k)
    base = strokes(base, int(S * S / 80), (12, 32), (1, 1), mk(1.04, 0.2), angle=0.1, spread=0.5, rng=rng, hscale=k)               # grands brins clairs
    # ombres douces entre les touffes + micro contraste
    tuft = fbm(S, S, 38, 3, rng=rng)
    base = base * (0.84 + 0.30 * tuft)[..., None]
    return base


def bord(S, rng=RNG):
    """Accotement : sable compacte + vrai gravier (cailloux ombres, couleurs naturelles), poussiere, brins secs."""
    k = S / 1024.0
    sand = ramp(fbm(S, S, 4, 4, rng=rng), [(0, (150, 128, 98)), (0.5, (182, 160, 124)), (1, (208, 190, 152))])
    sand = sand * (0.9 + 0.2 * fbm(S, S, 80, 3, rng=rng))[..., None] * (1 + 0.05 * noise(S, S, S / 2.2, rng))[..., None]
    pal = [(150, 138, 122), (178, 160, 134), (120, 108, 94), (196, 178, 148), (160, 120, 92), (214, 202, 180), (100, 92, 84)]
    g1, h1 = gravel(S, S, int(S * S / 60 / k / k), rng, pal, warp=0.8, gap=(96, 80, 62), hmax=4.0)        # gravillon fin dense
    g2, h2 = gravel(S, S, int(S * S / 420 / k / k), rng, pal, warp=0.8, gap=(96, 80, 62), hmax=6.0)       # gros cailloux
    m_fine = smooth(fbm(S, S, 5, 4, rng=rng), 0.42, 0.66)
    m_big = smooth(fbm(S, S, 9, 3, rng=rng), 0.64, 0.78) * 0.85
    img = lerp(sand, g1, m_fine)
    height = h1 * m_fine
    img = lerp(img, g2, m_big)
    height = height * (1 - m_big) + h2 * m_big
    img = relief(img, height * k, 0.55)
    # poussiere claire dans les creux
    dust = smooth(fbm(S, S, 14, 3, rng=rng), 0.55, 0.8) * 0.35 * (1 - np.clip(height / 6, 0, 1))
    img = lerp(img, np.array([204, 186, 150.0]), dust)

    def col(x, y):
        return np.array([150, 136, 84]) * rng.uniform(0.65, 1.3, (len(x), 1))
    img = strokes(img, int(S * S / 2400), (8, 24), (1, 1), col, spread=0.6, rng=rng, hscale=k)
    return img * (0.94 + 0.10 * smooth(fbm(S, S, 3, 2, rng=rng), 0.4, 0.7))[..., None]


def laterite(S, rng=RNG):
    """Terre rouge : mottes, rigoles de pluie, petits cailloux de la meme famille de couleur."""
    k = S / 1024.0
    t = fbm(S, S, 3, 5, rng=rng)
    base = ramp(t, [(0, (120, 52, 32)), (0.35, (150, 68, 38)), (0.7, (176, 88, 48)), (1, (196, 112, 66))])
    h = (2.4 * noise(S, S, 14, rng) + 1.3 * noise(S, S, 45, rng) + 0.6 * noise(S, S, 140, rng)) * k
    base = relief(base * (0.92 + 0.16 * fbm(S, S, 90, 2, rng=rng))[..., None], h, 1.1)
    pal = [(178, 128, 94), (142, 90, 64), (100, 52, 38), (166, 100, 64)]
    base = pebbles(base, int(S * S / 900), (1.0, 3.8), pal, rng=rng, hscale=k)
    base = pebbles(base, int(S * S / 14000), (4, 10), pal, rng=rng, shadow=0.4, hscale=k)

    def col(x, y):
        return np.array([140, 126, 66]) * rng.uniform(0.7, 1.25, (len(x), 1))
    return strokes(base, int(S * S / 2500), (8, 22), (1, 1), col, spread=0.6, rng=rng, hscale=k)


def falaise(S, rng=RNG):
    """Talus de deblai : ravines d'erosion irregulieres, strates, blocs et touffes, avec relief."""
    k = S / 1024.0
    xx = np.arange(S)[None, :] + 9 * k * noise(S, S, 5, rng) + 2.5 * k * noise(S, S, 30, rng)
    gul = gaussian_filter(rng.normal(size=(1, S)), sigma=(0, S / 110), mode="wrap")[0]
    gul = (gul - gul.mean()) / gul.std()
    gully = np.interp(xx % S, np.arange(S), gul, period=S) * (0.55 + 0.45 * fbm(S, S, 4, 3, rng=rng))
    strat = gaussian_filter(rng.normal(size=(S, S)), sigma=(S / 130, S / 12), mode="wrap")
    strat = (strat - strat.mean()) / strat.std()
    h = (11 * gully + 1.6 * strat + 2.0 * noise(S, S, 12, rng) + 1.4 * noise(S, S, 40, rng) + 0.5 * noise(S, S, 150, rng)) * k
    t = n01(0.45 * noise(S, S, 4, rng) + 0.5 * strat + 0.35 * gully, 0.24)
    base = ramp(t, [(0, (116, 50, 34)), (0.3, (148, 66, 40)), (0.58, (178, 88, 50)), (0.82, (196, 114, 68)), (1, (208, 150, 104))])
    base = relief(base * (0.9 + 0.2 * fbm(S, S, 70, 3, rng=rng))[..., None], h, 0.9)
    pal = [(184, 122, 82), (140, 68, 44), (104, 50, 36)]
    base = pebbles(base, int(S * S / 3000), (1.2, 5.0), pal, rng=rng, shadow=0.45, hscale=k)

    def col(x, y):
        return np.array([112, 108, 56]) * rng.uniform(0.7, 1.3, (len(x), 1))
    return strokes(base, int(S * S / 2600), (8, 24), (1, 1), col, angle=np.pi, spread=0.5, rng=rng, hscale=k)


def sol_foret(S, rng=RNG):
    t = fbm(S, S, 4, 4)
    base = ramp(t, [(0, (44, 38, 22)), (0.5, (74, 58, 34)), (1, (104, 80, 46))])
    base *= (0.8 + 0.4 * fbm(S, S, 40, 3))[..., None]
    k = S / 1024.0
    pal = [(118, 88, 46), (150, 104, 52), (84, 76, 36), (170, 128, 70), (100, 70, 40)]

    def col(x, y):
        return np.array(pal)[rng.integers(len(pal), size=len(x))] * rng.uniform(0.75, 1.2, (len(x), 1))
    base = strokes(base, int(S * S / 70), (5, 16), (2, 3), col, angle=0.0, spread=3.0, rng=rng, hscale=k)       # feuilles mortes
    base = strokes(base, int(S * S / 40), (8, 22), (1, 1), col, angle=0.0, spread=3.0, rng=rng, hscale=k)       # aiguilles / brindilles
    base *= (0.8 + 0.3 * fbm(S, S, 14, 3))[..., None]
    return base


def riziere(S, rng=RNG):
    """Rizieres : rangs de plants verts sur eau boueuse qui reflete le ciel."""
    mud = ramp(fbm(S, S, 4, 4), [(0, (86, 78, 50)), (1, (130, 124, 80))])
    sky = smooth(fbm(S, S, 5, 3), 0.62, 0.8)
    base = lerp(mud, np.array([156, 166, 150.0]), sky * 0.45)
    xs = np.arange(S)[None, :]
    nrow = 16
    rows = 0.5 + 0.5 * np.sin(2 * np.pi * (xs / S * nrow + 0.35 * noise(S, S, 4)))
    base = lerp(base, np.array([96, 150, 52.0]), smooth(rows, 0.55, 1.0) * 0.4)
    k = S / 1024.0
    n = int(S * S / 16)
    cen = (rng.integers(0, nrow, n) + 0.5) / nrow * S + rng.normal(0, S / nrow * 0.14, n)
    ys = rng.uniform(0, S, n)
    im = to_img(base).convert("RGBA")
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    greens = np.array([(88, 150, 46), (118, 176, 62), (150, 196, 84), (70, 122, 40), (176, 200, 100)])
    for i in range(n):
        x, y = cen[i] % S, ys[i]
        L = rng.uniform(6, 20) * k
        a = rng.normal(0, 0.5)
        c = greens[rng.integers(len(greens))] * rng.uniform(0.85, 1.15)
        d.line([x, y, x + np.sin(a) * L, y - np.cos(a) * L], fill=tuple(int(v) for v in np.clip(c, 0, 255)) + (255,), width=1)
    base = np.array(Image.alpha_composite(im, lay).convert("RGB"), float)
    return base * (0.88 + 0.24 * fbm(S, S, 30, 3))[..., None]


def boue(S, rng=RNG):
    """Boue : mottes en relief et flaques qui refletent le ciel."""
    k = S / 1024.0
    t = fbm(S, S, 4, 5, rng=rng)
    base = ramp(t, [(0, (72, 46, 30)), (0.5, (108, 72, 46)), (1, (146, 104, 70))])
    low = noise(S, S, 5, rng) + 0.35 * noise(S, S, 16, rng)
    h = (4.0 * low + 1.8 * noise(S, S, 36, rng) + 0.6 * noise(S, S, 130, rng)) * k
    water = smooth(-low, 1.15, 1.3)
    base = relief(base, h * (1 - water), 1.1)
    base *= (1 - 0.3 * smooth(-low, 0.6, 1.2))[..., None]                          # terre mouillee autour des flaques
    sky = ramp(fbm(S, S, 6, 3, rng=rng), [(0, (84, 76, 66)), (0.55, (112, 108, 100)), (1, (150, 158, 162))])
    base = lerp(base, sky, water * 0.85)
    return pebbles(base, int(S * S / 5000), (1.5, 4), [(132, 104, 82), (100, 76, 58)], rng=rng, hscale=k)


def roche(S, rng=RNG):
    """Rocher : blocs fractures en relief, strates et lichen."""
    k = S / 1024.0
    edge, cell = voronoi(S, S, 40, rng, warp=5 * k)
    tone = rng.uniform(-1, 1, 40)[cell]
    crack = 1 - smooth(edge, 0, 9 * k)
    h = (6 * tone - 8 * crack + 3.0 * noise(S, S, 14, rng) + 1.2 * noise(S, S, 50, rng) + 0.5 * noise(S, S, 160, rng)) * k
    base = ramp(n01(noise(S, S, 4, rng) + 0.8 * tone, 0.24), [(0, (92, 84, 76)), (0.5, (132, 122, 108)), (1, (172, 160, 142))])
    base = relief(base * (0.88 + 0.24 * fbm(S, S, 70, 3, rng=rng))[..., None], h, 1.0)
    base *= (1 - 0.35 * crack * smooth(fbm(S, S, 6, 2, rng=rng), 0.35, 0.65))[..., None]
    lich = smooth(fbm(S, S, 18, 3, rng=rng), 0.74, 0.9)
    return lerp(base, np.array([138, 140, 88.0]), lich * 0.35)


def eau(S, rng=RNG):
    t = fbm(S, S, 3, 4)
    base = ramp(t, [(0, (54, 78, 66)), (0.5, (72, 96, 82)), (1, (98, 120, 102))])
    rip = np.abs(noise(S, S, 22))
    base = lerp(base, np.array([170, 186, 180.0]), smooth(0.1 - rip, 0, 0.1) * 0.25)
    return base * (0.94 + 0.12 * fbm(S, S, 50, 2))[..., None]


# ----------------------------------------------------------------------------- route
def route(W=768, H=3072, rng=RNG, edge_lines=True, center_line=False):
    """Route nationale usee, 7 m x 28 m (texture) : granulats, traces de roues, rustines, faiencage,
    nids de poule irreguliers (terre ou eau), bords casses avec laterite. Le relief est cuit dans la couleur."""
    u = ((np.arange(W) + 0.5) / W)[None, :]
    v = ((np.arange(H) + 0.5) / H)[:, None]
    d = np.minimum(u, 1 - u) * 7.0                      # distance au bord (m)
    mpx = W / 7.0                                       # pixels par metre
    X = np.arange(W)[None, :].astype(float)
    Y = np.arange(H)[:, None].astype(float)
    warp_x = 9 * noise(H, W, W / 14, rng) + 4 * noise(H, W, W / 5, rng)
    warp_y = 9 * noise(H, W, W / 14, rng) + 4 * noise(H, W, W / 5, rng)

    def blob(cx, cy, rx, ry, angle=0.0, wob=1.0, p=2):
        """q < 1 a l'interieur d'une forme irreguliere (metres -> pixels), raccordee en longueur."""
        dx = X + wob * warp_x - cx
        dy = ((Y + wob * warp_y - cy + H / 2) % H) - H / 2
        c, sn = np.cos(angle), np.sin(angle)
        return (np.abs((dx * c + dy * sn) / rx) ** p + np.abs((dy * c - dx * sn) / ry) ** p) ** (1.0 / p)   # p grand = rectangle

    wheel = np.zeros((1, W))
    for c in (0.136, 0.364, 0.636, 0.864):
        wheel = np.maximum(wheel, np.exp(-((u - c) / 0.045) ** 2))
    wheel = wheel * (0.65 + 0.35 * n01(noise(H, 1, 6, rng)))
    oil = np.maximum(np.exp(-((u - 0.25) / 0.02) ** 2), np.exp(-((u - 0.75) / 0.02) ** 2)) * n01(noise(H, 1, 12, rng), 0.35)

    L = 68 + 26 * (fbm(H, W, 5, 4, rng=rng) - 0.5)
    L = L * (1 - 0.14 * wheel) * (1 - 0.14 * oil)
    fine = noise(H, W, W / 2.6, rng)
    L = L + (1 - 0.4 * wheel) * (5.5 * fine + 3.5 * noise(H, W, W / 7, rng))
    img = np.stack([L + 2.0, L + 0.5, L + 1.5], -1)
    height = 0.55 * (1 - 0.6 * wheel) * fine + 0.35 * noise(H, W, W / 9, rng) - 1.6 * wheel       # ornieres legeres

    # gravillons (granulats de l'enrobe)
    pal = [(128, 122, 114), (96, 92, 90), (150, 140, 124), (58, 56, 58)]
    
    # fissures fines
    img = polylines(img, crack_paths(26, W, H, 330, rng, vertical=True, wander=0.2, branch=1.0), (28, 27, 28), 1, 0.8)
    img = polylines(img, crack_paths(16, W, H, 130, rng, wander=0.35, branch=1.2), (30, 29, 30), 1, 0.7)

    # joints de colmatage au bitume (lignes sombres longitudinales ondulees) + gravillons visibles
    for _ in range(3):
        cx0 = rng.uniform(0.9, 6.1) * mpx
        path = [(cx0 + 5 * mpx * 0.02 * np.sin(yv / 90.0 + cx0) + 3 * np.sin(yv / 21.0), yv) for yv in np.arange(0, H, 6)]
        img = polylines(img, [path], (22, 22, 24), 2, 0.55)
    # faiencage (bitume craquele en ecailles), surtout sur les traces de roues et les bords
    edge, _ = voronoi(H, W, 2200, rng, warp=3.0)
    zone = smooth(fbm(H, W, 7, 3, rng=rng), 0.56, 0.76) * np.clip(wheel + (d < 1.1) * 0.9, 0, 1)
    cr = (1 - smooth(edge, 0.3, 2.2)) * zone
    img = img * (1 - 0.55 * cr)[..., None]
    height = height - 2.0 * cr

    # rustines : bitume frais plus sombre, bords irreguliers legerement en relief
    for _ in range(8):
        q = blob(rng.uniform(0.8, 6.2) * mpx, rng.uniform(0, H), rng.uniform(0.35, 1.0) * mpx, rng.uniform(0.6, 2.2) * mpx, wob=1.1, p=3.2)
        m = smooth(1.0 - q, -0.04, 0.05)
        tar = (50 + 5.5 * fine)[..., None] * np.array([1.0, 0.99, 1.02])
        img = lerp(img, tar, m * 0.62)
        seam = np.clip(smooth(1.06 - q, 0, 0.04) - smooth(0.98 - q, 0, 0.04), 0, 1)
        img = lerp(img, np.array([26, 25, 26.0]), seam * 0.7)          # joint de la rustine
        height = height + 1.2 * m - 1.0 * seam

    # nids de poule : forme irreguliere, fond de terre et de gravier, certains remplis d'eau
    dirt = ramp(fbm(H, W, 30, 3, rng=rng), [(0, (98, 66, 46)), (0.5, (128, 92, 64)), (1, (164, 130, 96))])
    gcol, gh = gravel(H, W, int(W * H / 90), rng, [(150, 132, 110), (112, 90, 72), (172, 156, 134), (132, 100, 78)], gap=(70, 50, 38), hmax=3.0)
    stones = lerp(dirt, gcol, 0.8)
    stones = relief(stones, gh, 1.0)
    sky = ramp(fbm(H, W, 12, 3, rng=rng), [(0, (70, 66, 60)), (0.55, (112, 116, 118)), (1, (170, 184, 194))])
    for i in range(14):
        big = i < 4
        r = rng.uniform(0.45, 0.7) if big else rng.uniform(0.18, 0.36)
        cx = rng.choice([0.6, 1.3, 2.3, 3.0, 4.1, 4.9, 5.7, 6.4]) * mpx + rng.uniform(-20, 20)
        cy = rng.uniform(0, H)
        q = blob(cx, cy, r * mpx, r * mpx * rng.uniform(1.0, 1.7), rng.uniform(-0.6, 0.6), wob=0.55)
        hole = smooth(1.0 - q, -0.04, 0.1)
        crumble = np.clip(smooth(1.45 - q, 0, 0.4) - hole, 0, 1)
        img = lerp(img, stones, hole * 0.95)
        lip = np.clip(smooth(1.16 - q, 0, 0.1) - smooth(0.9 - q, 0, 0.1), 0, 1)
        img = img * (1 - 0.35 * lip)[..., None]                                   # tranche sombre du bitume casse
        img = img * (1 - 0.3 * crumble * smooth(noise(H, W, W / 9, rng), -0.3, 0.6))[..., None]
        depth = 12.0 if big else 7.0
        height = height * (1 - hole) - depth * smooth(1.0 - q, -0.05, 0.3)
        if big and i % 2 == 0:
            wet = smooth(0.74 - q, -0.02, 0.04)
            img = lerp(img, sky, wet * 0.9)
            height = height * (1 - wet) - depth * wet

    # lignes de rive delavees (la ligne centrale n'existe pas sur les routes nationales rurales)
    wear = n01(noise(H, W, 11, rng) + 0.8 * noise(H, W, W / 5, rng))
    if edge_lines:
        line = np.clip(1 - np.abs(d - 0.62) / 0.085, 0, 1)
        line = smooth(line, 0.0, 0.5) * np.clip((wear - 0.30) * 2.2, 0, 1) * (noise(H, W, W / 2.5, rng) > -1.1) * (height > -2.5)
        img = lerp(img, np.array([214, 210, 196.0]) * (0.9 + 0.07 * fine[..., None]), line * 0.82)
    if center_line:
        dash = ((v * 28.0) % 9.0 < 3.0).astype(float)
        cl = np.clip(1 - np.abs(u - 0.5) * 7.0 / 0.07, 0, 1) * dash * np.clip((wear - 0.3) * 2, 0, 1)
        img = lerp(img, np.array([230, 226, 200.0]), cl * 0.8)

    # bords casses : bitume en morceaux, puis laterite et sable pousses sur la chaussee
    e_b = 0.20 + 0.13 * noise(H, W, 16, rng) + 0.06 * noise(H, W, 60, rng)
    broken = smooth(e_b - d, -0.02, 0.03)
    earth = ramp(fbm(H, W, 12, 3, rng=rng), [(0, (142, 90, 60)), (0.5, (170, 122, 86)), (1, (196, 162, 122))]) * (0.93 + 0.08 * fine[..., None])
    img = lerp(img, earth, broken)
    height = height - 4.0 * broken
    drift = np.clip(1 - d / (0.5 + 0.7 * n01(noise(H, W, 9, rng))), 0, 1) * n01(noise(H, W, 7, rng), 0.4)
    img = lerp(img, earth, drift * 0.6)

    dust_r = smooth(fbm(H, W, 6, 3, rng=rng), 0.60, 0.82) * 0.25 * (1 - wheel)[..., None].squeeze() if False else 0
    out = relief(img, gaussian_filter(height, 0.7, mode="wrap"), 1.1)
    # poussiere claire qui s'accumule hors des traces de roues
    dm = smooth(fbm(H, W, 12, 3, rng=rng), 0.60, 0.84) * 0.16 * (1 - np.clip(wheel, 0, 1))
    out = lerp(out, np.array([156, 146, 130.0]) * (0.9 + 0.1 * fine[..., None]), dm)
    # grain : micro contraste de l'enrobe
    out = out * (1 + 0.07 * noise(H, W, W / 1.8, rng))[..., None]
    return out


def route_secondaire(S, rng=RNG):
    base = ramp(fbm(S, S, 4, 4), [(0, (66, 62, 60)), (1, (96, 90, 84))])
    base *= (0.88 + 0.22 * fbm(S, S, S / 3, 2))[..., None]
    base = lerp(base, np.array([170, 130, 98.0]), smooth(fbm(S, S, 6, 3), 0.62, 0.82) * 0.55)       # latérite qui remonte
    base = polylines(base, crack_paths(22, S, S, S / 3, rng, wander=0.3), (30, 28, 28), 1, 0.7)
    k = S / 256.0
    base = pebbles(base, int(S * S / 900), (0.6, 1.8), [(132, 120, 108), (166, 150, 130), (100, 90, 82)], rng=rng, hscale=k)
    return base


def route_gravier(S, rng=RNG):
    """Route en gravier / cailloutis : gris-beige, cailloux, deux traces plus lisses."""
    xs = (np.arange(S)[None, :] + 0.5) / S
    base = ramp(fbm(S, S, 5, 4), [(0, (128, 118, 104)), (0.5, (158, 146, 128)), (1, (184, 172, 150))])
    base *= (0.86 + 0.28 * fbm(S, S, S / 4, 2))[..., None]
    wheel = np.exp(-((xs - 0.3) / 0.09) ** 2) + np.exp(-((xs - 0.7) / 0.09) ** 2)
    base = lerp(base, np.array([118, 108, 96.0]), np.clip(wheel, 0, 1)[..., None] * 0.35)
    k = S / 256.0
    base = pebbles(base, int(S * S / 260), (0.8, 2.6), [(206, 196, 178), (150, 140, 124), (110, 102, 92), (176, 150, 120)], rng=rng, hscale=k)
    return base


def route_beton(S, rng=RNG):
    """Dalles de beton claires avec joints et salissures."""
    base = ramp(fbm(S, S, 4, 4), [(0, (150, 148, 142)), (1, (186, 184, 176))])
    base *= (0.92 + 0.14 * fbm(S, S, S / 3, 2))[..., None]
    ys, xs = np.mgrid[0:S, 0:S]
    jx = (np.abs(((xs / S) * 1.0) % 1.0 - 0.0) < 0.006) | (np.abs(((xs / S) * 1.0) % 1.0 - 1.0) < 0.006)
    jy = (np.abs(((ys / S) * 4.0) % 1.0) < 0.02)
    base[jx | jy] *= 0.62
    base = lerp(base, np.array([108, 100, 92.0]), smooth(fbm(S, S, 6, 3), 0.68, 0.86)[..., None] * 0.4)
    base = polylines(base, crack_paths(10, S, S, S / 3, rng, wander=0.3), (70, 68, 64), 1, 0.6)
    return base


def route_terre(S, rng=RNG):
    """Route de terre rouge (laterite) compactee : lisse, ornieres, cailloux, sans herbe au milieu."""
    xs = (np.arange(S)[None, :] + 0.5) / S
    base = ramp(fbm(S, S, 4, 4), [(0, (150, 84, 54)), (0.5, (180, 102, 64)), (1, (204, 130, 86))])
    rut = np.exp(-((xs - 0.3) / 0.08) ** 2) + np.exp(-((xs - 0.7) / 0.08) ** 2)
    base *= (1 - 0.2 * rut)[..., None]
    edge = np.clip(np.abs(xs - 0.5) * 2 - 0.9, 0, 1) / 0.1
    base = lerp(base, np.array([120, 112, 62.0]), (edge * (0.4 + 0.6 * fbm(S, S, 14, 3)))[..., None] * 0.5)
    k = S / 256.0
    base = pebbles(base, int(S * S / 600), (0.7, 2.2), [(206, 172, 138), (140, 90, 64), (112, 72, 56)], rng=rng, hscale=k)
    return base


def piste(S, rng=RNG):
    """Piste de terre : deux ornieres, bande d'herbe au milieu, bords herbeux."""
    xs = (np.arange(S)[None, :] + 0.5) / S
    t = fbm(S, S, 4, 4)
    base = ramp(t, [(0, (140, 70, 44)), (0.5, (176, 94, 56)), (1, (204, 124, 76))])
    rut = np.exp(-((xs - 0.28) / 0.07) ** 2) + np.exp(-((xs - 0.72) / 0.07) ** 2)
    base *= (1 - 0.22 * rut)[..., None]
    rut_sheen = rut * smooth(fbm(S, S, 6, 3), 0.65, 0.85)
    base = lerp(base, np.array([96, 70, 60.0]), rut_sheen * 0.5)
    center = np.exp(-((xs - 0.5) / 0.07) ** 2)
    edges = np.clip(np.abs(xs - 0.5) * 2 - 0.84, 0, 1) / 0.16
    gmask = np.clip(center * 0.8 + edges, 0, 1) * (0.55 + 0.45 * fbm(S, S, 14, 3))
    k = S / 256.0
    base = lerp(base, ramp(fbm(S, S, 20, 2), [(0, (92, 98, 48)), (1, (150, 134, 72))]), gmask * 0.85)

    def col(x, y):
        return np.array([130, 128, 66]) * rng.uniform(0.7, 1.3, (len(x), 1))
    # brins uniquement la ou il y a de l'herbe (rejet simple)
    base = strokes(base, int(S * S / 28), (5, 14), (1, 1), col, spread=0.5, rng=rng, hscale=k)
    base = pebbles(base, int(S * S / 700), (0.7, 2.4), [(206, 172, 138), (140, 90, 64), (110, 70, 54)], rng=rng, hscale=k)
    return base


# ----------------------------------------------------------------------------- batiments
def _plaster(h, w, base, rng, stain=True):
    t = fbm(h, w, 4, 4)
    img = np.array(base, float)[None, None, :] * (0.88 + 0.22 * t[..., None])
    img *= (0.93 + 0.14 * fbm(h, w, 40, 3))[..., None]
    if stain:
        # coulees de pluie
        streak = gaussian_filter(rng.normal(size=(h, w)), sigma=(h / 8, 1.2), mode="wrap")
        streak = (streak - streak.mean()) / streak.std()
        img *= (1 - 0.07 * np.clip(streak, 0, 3))[..., None]
        # eclaboussures de terre rouge + humidite en bas du mur
        ys = np.arange(h)[:, None] / h
        splash = np.clip((ys - (0.78 - 0.07 * noise(h, w, 14))) / 0.22, 0, 1)
        img = lerp(img, np.array([150, 80, 52.0]) * (0.8 + 0.3 * fbm(h, w, 30, 2))[..., None], splash * 0.6)
        mold = smooth(fbm(h, w, 8, 3), 0.7, 0.86)
        img = lerp(img, np.array([86, 98, 70.0]), mold * 0.25 * (ys < 0.9))
    return img


def mur(S_w, S_h, base, brick=False, shutter=(70, 112, 76), rng=RNG):
    w, h = S_w, S_h
    k = w / 256.0
    img = _plaster(h, w, base, rng)
    if brick:
        bh, bw = int(8 * k), int(24 * k)
        for r_, y in enumerate(range(0, h, bh)):
            img[y:y + max(1, int(k)), :, :] = (206, 190, 166)
            off = 0 if r_ % 2 == 0 else bw // 2
            for x in range(off, w, bw):
                img[y:y + bh, x:x + max(1, int(k)), :] = (206, 190, 166)
        tone = np.kron(rng.uniform(0.82, 1.12, (h // bh + 1, w // bw + 2)), np.ones((bh, bw)))[:h, :w]
        img = img * tone[..., None]
    img = polylines(img, crack_paths(5, w, h, w / 3, rng, wander=0.4), (60, 54, 50), max(1, int(k)), 0.45)
    im = to_img(img)
    dr = ImageDraw.Draw(im)
    s = lambda *a: [int(v * k) for v in a]
    sc = tuple(int(c * 0.65) for c in shutter)
    # volets de bois (lames)
    for x0 in (70, 162):
        dr.rectangle(s(x0, 62, x0 + 24, 142), fill=shutter)
        for y in range(66, 142, 6):
            dr.line(s(x0, y, x0 + 24, y), fill=sc, width=max(1, int(k)))
        dr.line(s(x0, 62, x0, 142), fill=sc, width=max(1, int(k)))
    # cadre + vitre avec reflet de ciel
    dr.rectangle(s(94, 62, 162, 142), fill=(226, 220, 208))
    dr.rectangle(s(98, 66, 158, 138), fill=(40, 50, 60))
    for i in range(0, 72, 3):
        c = 70 + int(i * 0.9)
        dr.line(s(98, 66 + i, 158, 66 + i), fill=(c, c + 14, c + 26), width=max(1, int(k * 3)))
    dr.line(s(128, 66, 128, 138), fill=(226, 220, 208), width=max(2, int(3 * k)))
    dr.line(s(98, 102, 158, 102), fill=(226, 220, 208), width=max(2, int(3 * k)))
    # linteau / appui
    dr.rectangle(s(90, 140, 166, 145), fill=(190, 184, 172))
    im = ImageEnhance.Contrast(im).enhance(1.06)
    return np.array(im, float)


def toit_tole(S, rng=RNG):
    xs = np.arange(S)[None, :]
    prof = np.repeat(0.78 + 0.22 * np.sin(xs * 2 * np.pi / (S / 12)), S, axis=0)
    t = fbm(S, S, 5, 4)
    rust = smooth(fbm(S, S, 6, 4), 0.52, 0.72)
    base = ramp(t, [(0, (120, 124, 126)), (1, (168, 172, 172))])
    base = lerp(base, ramp(fbm(S, S, 18, 3), [(0, (112, 58, 36)), (1, (176, 96, 54))]), rust * 0.85)
    base *= prof[..., None] * (0.9 + 0.2 * fbm(S, S, 50, 2))[..., None]
    streak = gaussian_filter(rng.normal(size=(S, S)), sigma=(S / 6, 1.0), mode="wrap")
    streak = (streak - streak.mean()) / streak.std()
    base *= (1 - 0.08 * np.clip(streak, 0, 3))[..., None]
    for y in (S // 4, 3 * S // 4):     # lignes de clous
        for x in range(0, S, S // 12):
            base[y - 1:y + 2, x + 2:x + 5, :] *= 0.55
    return base


def toit_tuile(S, rng=RNG):
    tw, th = S // 10, S // 11
    gh, gw = S // th + 1, S // tw + 2
    tone = rng.uniform(0.75, 1.15, (gh, gw))
    tint = rng.uniform(-1, 1, (gh, gw))
    T = np.kron(tone, np.ones((th, tw)))[:S, :S]
    Ti = np.kron(tint, np.ones((th, tw)))[:S, :S]
    base = np.stack([170 * T + 10 * Ti, 78 * T - 6 * Ti, 48 * T - 8 * Ti], -1)
    xs = np.arange(S)[None, :]
    ys = np.arange(S)[:, None]
    shade = (0.82 + 0.18 * np.sin(xs * 2 * np.pi / tw)) * (0.62 + 0.38 * ((ys % th) / th) ** 0.6)
    base *= shade[..., None]
    base *= (0.88 + 0.24 * fbm(S, S, 30, 3))[..., None]
    moss = smooth(fbm(S, S, 6, 3), 0.7, 0.86)
    base = lerp(base, np.array([76, 96, 56.0]), moss * 0.5)
    return base


def brique(S, rng=RNG):
    bh, bw = max(4, S // 16), max(8, S // 8)
    gh, gw = S // bh + 1, S // bw + 2
    tone = np.kron(rng.uniform(0.78, 1.18, (gh, gw)), np.ones((bh, bw)))[:S, :S]
    tint = np.kron(rng.uniform(-1, 1, (gh, gw)), np.ones((bh, bw)))[:S, :S]
    base = np.stack([158 * tone + 14 * tint, 78 * tone, 56 * tone - 10 * tint], -1)
    base *= (0.85 + 0.3 * fbm(S, S, 40, 3))[..., None]
    mortar = np.zeros((S, S))
    for r_, y in enumerate(range(0, S, bh)):
        mortar[y:y + max(1, bh // 8), :] = 1
        off = 0 if r_ % 2 == 0 else bw // 2
        for x in range(off, S, bw):
            mortar[y:y + bh, x:x + max(1, bw // 16)] = 1
    return lerp(base, np.array([196, 184, 164.0]) * (0.9 + 0.15 * fbm(S, S, 50, 2))[..., None], mortar * 0.9)


def beton(S, base=(158, 156, 150), rng=RNG, rough=1.0):
    t = fbm(S, S, 4, 4)
    img = np.array(base, float)[None, None, :] * (0.84 + 0.3 * t[..., None])
    img *= (0.9 + 0.18 * fbm(S, S, S / 4, 2))[..., None]
    pores = noise(S, S, S / 2.5) < -1.7
    img = np.where(pores[..., None], img * 0.62, img)
    img = polylines(img, crack_paths(6, S, S, S / 2.5, rng, wander=0.4), (70, 68, 64), 1, 0.5)
    stain = smooth(fbm(S, S, 6, 3), 0.7, 0.88)
    return lerp(img, img * np.array([0.78, 0.82, 0.74]), stain * 0.6 * rough)


def bois(S, rng=RNG):
    ys = np.arange(S)[:, None]
    base = ramp(fbm(S, S, 3, 3), [(0, (96, 66, 40)), (1, (146, 108, 68))])
    grain_ = gaussian_filter(rng.normal(size=(S, S)), sigma=(1.0, S / 8), mode="wrap")
    grain_ = (grain_ - grain_.mean()) / grain_.std()
    base *= (0.86 + 0.12 * grain_)[..., None]
    pw = S // 5
    for y in range(0, S, pw):
        base[y:y + 2, :, :] *= 0.45
        base[y:y + pw, :, :] *= rng.uniform(0.85, 1.12)
    return base * (0.9 + 0.2 * fbm(S, S, 25, 2))[..., None]


def trottoir(S, rng=RNG):
    """Trottoir urbain : dalles de beton usees, joints, microfissures, poussiere et traces sombres."""
    img = beton(S, (166, 163, 156), rng, rough=0.85)
    yy, xx = np.mgrid[0:S, 0:S]
    # Dalles de 2 m environ, joints creux et legerement irreguliers.
    warp = 1.5 * noise(S, S, S / 18.0, rng)
    gx = np.abs(((xx + warp) % (S / 2)) - S / 4)
    gy = np.abs(((yy + warp) % (S / 2)) - S / 4)
    joints = (gx < max(1.0, S * 0.003)) | (gy < max(1.0, S * 0.003))
    img[joints] *= 0.58
    # Variations par dalle : certaines plus claires, d'autres patinees par les pneus et la pluie.
    slab = 0.96 + 0.07 * noise(S, S, S / 3.0, rng)
    img *= slab[..., None]
    stains = smooth(fbm(S, S, 5, 3, rng=rng), 0.68, 0.86) * 0.22
    img = lerp(img, np.array([92.0, 88.0, 82.0]), stains)
    # Fissures fines et eclats sur quelques dalles, sans aspect abandonne.
    img = polylines(img, crack_paths(max(8, S // 48), S, S, S / 7, rng, wander=0.42, branch=0.55),
                    (78, 76, 72), max(1, S // 512), 0.48)
    edge_wear = smooth(fbm(S, S, 12, 3, rng=rng), 0.72, 0.9) * 0.12
    img = lerp(img, np.array([194.0, 184.0, 164.0]), edge_wear)
    return shade(img, 0.45 * noise(S, S, S / 12.0, rng), 0.7, ao=0.55, gain=0.7)


# ----------------------------------------------------------------------------- orchestration
# ----------------------------------------------------------------------------- v3 : rendu ultra realiste
def shade(img, height, k=1.0, ao=1.0, sun=(-0.55, -0.60, 0.58), gain=1.0):
    """Eclairage cuit : lumiere directionnelle + occlusion ambiante a 2 echelles + cavites. height en pixels."""
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * k
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * k
    lit = (-gx * sun[0] - gy * sun[1] + sun[2]) / np.sqrt(gx ** 2 + gy ** 2 + 1)
    d = np.clip(1 + 1.1 * gain * (lit - sun[2]), 0.32, 1.65)
    a1 = height - gaussian_filter(height, 2.5, mode="wrap")
    a2 = height - gaussian_filter(height, 10, mode="wrap")
    occ = np.clip(1 + ao * (0.10 * a1 + 0.035 * a2), 0.40, 1.2)
    return img * (d * occ)[..., None]


def tufts(arr, n_clumps, per, length, colfn, rng, hscale=1.0, spread=6.0, width=1, tip=1.18, root=0.55, bend_s=0.55):
    """Touffes d'herbe vues de dessus : brins courbes qui rayonnent depuis un centre, base sombre -> pointe claire."""
    h, w = arr.shape[:2]
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cxs = rng.uniform(0, w, n_clumps)
    cys = rng.uniform(0, h, n_clumps)
    N = n_clumps * per
    ox = rng.normal(0, spread * hscale, N)
    oy = rng.normal(0, spread * hscale, N)
    cid = np.repeat(np.arange(n_clumps), per)
    x0 = cxs[cid] + ox
    y0 = cys[cid] + oy
    ang = rng.uniform(0, 2 * np.pi, N)
    L = rng.uniform(length[0], length[1], N) * hscale
    bend = rng.normal(0, bend_s, N)
    cols = np.clip(colfn(x0.astype(int) % w, y0.astype(int) % h), 0, 255)
    for i in range(N):
        pts = [(x0[i], y0[i])]
        a = ang[i]
        for s in (1, 2, 3):
            a += bend[i] / 3
            px, py = pts[-1]
            pts.append((px + np.cos(a) * L[i] / 3, py + np.sin(a) * L[i] / 3))
        c = cols[i]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        for ox_, oy_ in _offsets(min(xs), min(ys), max(xs), max(ys), w, h):
            for j, f in enumerate((root, 0.85, 1.0)):
                cc = np.clip(c * f * (tip if j == 2 else 1.0), 0, 255).astype(int)
                d.line([pts[j][0] + ox_, pts[j][1] + oy_, pts[j + 1][0] + ox_, pts[j + 1][1] + oy_],
                       fill=(int(cc[0]), int(cc[1]), int(cc[2]), 255), width=width)
    return np.array(Image.alpha_composite(to_img(arr).convert("RGBA"), lay).convert("RGB"), float)


def gravel2(h, w, n, rng, pal, sand, warp=1.0, hmax=7.0, dust=0.28):
    """Gravier photo-realiste : cailloux arrondis (profil de dome), grain interne, poussiere, joints de sable ombres."""
    cs = np.sqrt(h * w / n)
    wz = warp * cs / 3
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    # forme irreguliere : double deformation
    q = np.column_stack([((xx + wz * noise(h, w, w / 18, rng) + 0.5 * wz * noise(h, w, w / 6, rng)) % w).ravel(),
                         ((yy + wz * noise(h, w, w / 18, rng) + 0.5 * wz * noise(h, w, w / 6, rng)) % h).ravel()])
    pts = rng.uniform(0, 1, (n, 2)) * (w, h)
    q[q >= (w, h)] = 0
    dd, ii = cKDTree(pts, boxsize=(w, h)).query(q, k=2)
    edge = (dd[:, 1] - dd[:, 0]).reshape(h, w)
    cid = ii[:, 0].reshape(h, w)
    t = np.clip(edge / (0.95 * cs), 0, 1)
    prof = 1 - (1 - t) ** 2.4
    per = rng.uniform(0.55, 1.0, n)[cid]
    height = hmax * prof * per
    pal = np.array(pal, float)
    base = pal[rng.integers(len(pal), size=n)] * rng.uniform(0.8, 1.15, (n, 1))
    col = base[cid]
    grain = fbm(h, w, w / 3, 2, rng=rng)
    spec = noise(h, w, w / 1.6, rng)
    col = col * (0.82 + 0.34 * grain)[..., None] * (1 + 0.10 * spec)[..., None]
    col = col * (0.88 + 0.22 * prof)[..., None]                                       # sommet plus clair
    dust_m = np.clip(dust + 0.35 * fbm(h, w, 9, 3, rng=rng) - 0.18, 0, 0.7) * (1 - 0.6 * prof)
    col = lerp(col, sand, dust_m)                                                     # poussiere sur les cailloux
    gap = lerp(sand * 0.6, sand * 0.42, fbm(h, w, 20, 2, rng=rng))
    col = lerp(gap, col, smooth(t, 0.0, 0.22))
    return col, height


def bord(S, rng=RNG):
    """Accotement ultra realiste : sable tasse, gravier roule, gros cailloux, poussiere, traces de passage, herbe seche."""
    k = S / 1024.0
    sand = ramp(fbm(S, S, 4, 4, rng=rng), [(0, (150, 128, 98)), (0.5, (184, 162, 126)), (1, (212, 194, 156))])
    sand = sand * (0.88 + 0.24 * fbm(S, S, 70, 3, rng=rng))[..., None] * (1 + 0.06 * noise(S, S, S / 2.0, rng))[..., None]
    pal = [(150, 138, 122), (180, 162, 136), (118, 106, 92), (198, 180, 150), (164, 124, 94), (210, 198, 176), (96, 88, 80), (140, 122, 98)]
    g1, h1 = gravel2(S, S, int(S * S / 70 / k / k), rng, pal, sand, warp=0.3, hmax=4.5)
    g2, h2 = gravel2(S, S, int(S * S / 460 / k / k), rng, pal, sand, warp=0.4, hmax=8.0)
    m_fine = smooth(fbm(S, S, 5, 4, rng=rng), 0.40, 0.62)
    m_big = smooth(fbm(S, S, 9, 3, rng=rng), 0.62, 0.76) * 0.9
    sh = 0.9 + 0.4 * noise(S, S, S / 2.5, rng)
    height_sand = 1.2 * fbm(S, S, 25, 3, rng=rng) + 0.8 * noise(S, S, S / 2.2, rng) * 0.3
    img = lerp(sand, g1, m_fine)
    height = height_sand * (1 - m_fine) + h1 * m_fine
    img = lerp(img, g2, m_big)
    height = height * (1 - m_big) + h2 * m_big
    img = shade(img, height * k, 1.0, ao=1.0, gain=0.85)
    tr = smooth(fbm(S, S, 3, 2, rng=rng), 0.45, 0.75)
    img = img * (0.93 + 0.1 * tr)[..., None]                                          # traces de passage (compactage)

    def col(x, y):
        return np.array([154, 140, 86]) * rng.uniform(0.65, 1.25, (len(x), 1))
    img = tufts(img, int(S * S / 90000), 7, (14, 30), col, rng, k, spread=8, tip=1.1, root=0.5)  # quelques brins secs
    return img


def herbe(S, rng=RNG):
    """Savane malgache ultra realiste : touffes rayonnantes (3 couches), sous-bois sombre, paille, terre, ombrage cuit."""
    k = S / 1024.0
    m = fbm(S, S, 2.5, 4, rng=rng)
    m2 = fbm(S, S, 8, 4, rng=rng)
    m3 = fbm(S, S, 24, 3, rng=rng)
    base = ramp(m, [(0.0, (44, 58, 26)), (0.35, (78, 90, 40)), (0.65, (122, 116, 58)), (1.0, (170, 150, 84))])
    soil = smooth(m2 + 0.2 * (m3 - 0.5), 0.70, 0.86) * 0.6
    base = lerp(base, ramp(m3, [(0, (96, 62, 40)), (1, (146, 98, 62))]), soil)
    base = base * (0.74 + 0.5 * fbm(S, S, 50, 3, rng=rng))[..., None]
    mean = base.copy()

    def mk(light, var, straw=0.14, dark=0.10):
        def col(x, y):
            c = mean[y, x] * light * rng.uniform(1 - var, 1 + var, (len(x), 1))
            r = rng.random(len(x))[:, None]
            c = np.where(r < straw, np.array([196, 172, 104]) * rng.uniform(0.78, 1.05, (len(x), 1)), c)
            c = np.where(r > 1 - dark, np.array([54, 76, 30]) * rng.uniform(0.8, 1.25, (len(x), 1)), c)
            return c
        return col

    img = base * 0.62                                                                      # sous-couche dans l'ombre
    img = tufts(img, int(S * S / 900), 30, (5, 14), mk(0.55, 0.25, 0.08, 0.2), rng, k, spread=9, tip=1.0, root=0.7, bend_s=0.9)
    img = tufts(img, int(S * S / 1300), 28, (9, 24), mk(0.9, 0.25), rng, k, spread=10, tip=1.1, root=0.6, bend_s=0.7, width=2)
    img = tufts(img, int(S * S / 3000), 22, (14, 34), mk(1.05, 0.22, 0.2, 0.06), rng, k, spread=12, tip=1.15, root=0.55, bend_s=0.5, width=2)
    # ombrage entre touffes (grandes touffes => volume)
    tuft_h = fbm(S, S, 70, 3, rng=rng)
    img = img * (0.86 + 0.28 * tuft_h)[..., None]
    img = img * (0.92 + 0.16 * fbm(S, S, 5, 3, rng=rng))[..., None]
    return img


def laterite(S, rng=RNG):
    """Terre rouge ultra realiste : mottes, craquelures de secheresse, rigoles, cailloux de laterite, poussiere, ombrage cuit."""
    k = S / 1024.0
    t = fbm(S, S, 3, 5, rng=rng)
    base = ramp(t, [(0, (112, 48, 30)), (0.35, (146, 66, 38)), (0.7, (176, 88, 48)), (1, (200, 118, 70))])
    base = base * (0.9 + 0.2 * fbm(S, S, 90, 2, rng=rng))[..., None]
    h = 3.2 * noise(S, S, 12, rng) + 1.8 * noise(S, S, 40, rng) + 1.0 * noise(S, S, 130, rng) + 0.5 * noise(S, S, S / 2.2, rng)
    # craquelures de terre seche (polygones)
    edge, _ = voronoi(S, S, int(S * S / 9000), rng, warp=6 * k)
    cr = (1 - smooth(edge, 0.5, 3.5 * k)) * smooth(fbm(S, S, 6, 3, rng=rng), 0.35, 0.6)
    h = h - 3.5 * cr
    base = base * (1 - 0.22 * cr)[..., None]
    # cailloux de laterite (gravier fin + gros blocs epars)
    pal = [(168, 110, 78), (132, 78, 56), (190, 140, 104), (104, 58, 42), (150, 96, 66)]
    g, gh = gravel2(S, S, int(S * S / 400 / k / k), rng, pal, np.array([176, 100, 60.0]), warp=0.35, hmax=7.0, dust=0.35)
    gm = smooth(fbm(S, S, 8, 3, rng=rng), 0.58, 0.72) * 0.8
    base = lerp(base, g, gm)
    h = h * (1 - gm) + gh * gm
    img = shade(base, h * k, 1.0, ao=1.0, gain=0.95)
    dust = smooth(fbm(S, S, 14, 3, rng=rng), 0.62, 0.85) * 0.28
    img = lerp(img, np.array([204, 140, 96.0]), dust)

    def col(x, y):
        return np.array([150, 134, 70]) * rng.uniform(0.7, 1.25, (len(x), 1))
    return tufts(img, int(S * S / 70000), 6, (10, 22), col, rng, k, spread=7, tip=1.1, root=0.5)


def build(OUT, SIZE=1024, edge_lines=None, rng=None):
    rng = rng or RNG
    if edge_lines is None:
        edge_lines = os.environ.get("ROAD_EDGE_LINES", "1") != "0"
    center = os.environ.get("ROAD_CENTER_LINE", "0") == "1"
    os.makedirs(OUT, exist_ok=True)
    big = SIZE                                  # textures maitres (jusqu'en 4K) : herbe, bord de route, terre rouge
    mid = min(SIZE, 2048)                       # les autres sols : 2K au maximum (memoire du serveur de generation)
    jobs = [
        ("grass", lambda: herbe(big, rng)),
        ("shoulder", lambda: bord(big, rng)),
        ("laterite", lambda: laterite(big, rng)),
        ("falaise", lambda: falaise(mid, rng)),
        ("forest", lambda: sol_foret(mid, rng)),
        ("paddy", lambda: riziere(mid, rng)),
        ("mud", lambda: boue(mid, rng)),
        ("rock", lambda: roche(mid, rng)),
        ("water", lambda: eau(512, rng)),
        ("water_surface", lambda: eau(256, rng)),
    ]
    for name, fn in jobs:
        save(OUT, name, fn(), 94)
        gc.collect()
        print(f"[texlib] {name}", flush=True)
    rw_, rh_ = (1024, 4096) if SIZE >= 2048 else (768, 3072)      # route : 1024x4096 max (4096x... depasse la memoire du serveur)
    save(OUT, "road_main", route(rw_, rh_, rng, edge_lines, center), 94)
    print("[texlib] road_main", flush=True)
    save(OUT, "road_minor", route_secondaire(512, rng), 88)
    save(OUT, "track", piste(512, rng), 88)
    save(OUT, "road_gravel", route_gravier(512, rng), 88)
    save(OUT, "road_beton", route_beton(512, rng), 88)
    save(OUT, "road_terre", route_terre(512, rng), 88)
    for nm, base, br, sh in (("wall_white", (222, 216, 204), False, (70, 112, 76)), ("wall_ochre", (206, 170, 108), False, (60, 100, 120)),
                             ("wall_pink", (206, 150, 132), False, (76, 108, 70)), ("wall_brick", (164, 86, 60), True, (110, 70, 40)),
                             ("wall_green", (150, 178, 150), False, (130, 70, 50))):
        save(OUT, nm, mur(512, 384, base, br, sh, rng), 88)
    save(OUT, "roof_tin", toit_tole(512, rng), 88)
    save(OUT, "roof_tile", toit_tuile(512, rng), 88)
    save(OUT, "brique", brique(512, rng), 88)
    save(OUT, "beton", beton(512, rng=rng), 88)
    save(OUT, "pole", beton(512, (140, 138, 130), rng), 88)
    save(OUT, "trottoir", trottoir(512, rng), 88)
    save(OUT, "bois", bois(512, rng), 88)
    print("[texlib] termine", flush=True)
