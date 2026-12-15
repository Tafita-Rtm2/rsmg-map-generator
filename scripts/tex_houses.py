"""Textures des maisons malgaches (procedurales, libres de droits, raccordables) : briques, enduits, terre, tuiles,
toles, chainages et atlas des portes / fenetres. Une repetition de mur ou de toit = 2,4 m x 2,4 m."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

S = 1024


def fbm(rng, size, cycles, octs=4):
    """Bruit fractal raccordable, valeurs 0..1."""
    out, amp = np.zeros((size, size)), 1.0
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2) * size
    for o in range(octs):
        f = np.fft.fft2(rng.normal(size=(size, size)))
        n = np.real(np.fft.ifft2(f * np.exp(-(r / (cycles * 2 ** o)) ** 2)))
        out += amp * n / (n.std() + 1e-9)
        amp *= 0.55
    return np.clip(0.5 + out / 5.0, 0, 1)


def streaks(rng, size, sy, sx):
    n = gaussian_filter(rng.normal(size=(size, size)), sigma=(sy, sx), mode="wrap")
    return (n - n.mean()) / (n.std() + 1e-9)


def rgb(c):
    return np.array(c, float)


def mix(a, b, t):
    t = np.asarray(t)[..., None]
    return a * (1 - t) + b * t


def relief(img, height, k=1.0):
    """Eclairage cuit (soleil haut a gauche) + creux assombris."""
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * k
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * k
    light = np.clip(1 + (gx + gy) * 0.55, 0.55, 1.45)
    ao = np.clip(1 + (height - gaussian_filter(height, 6, mode="wrap")) * 0.035, 0.7, 1.1)
    return img * (light * ao)[..., None]


def save(out, name, arr, q=90):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(f"{out}/{name}.jpg", quality=q)


def brick(rng, palette, mortar, courses=30, per_row=10):
    """Briques artisanales cuites : teintes variees, joints creux, aretes usees."""
    bh, bw = S / courses, S / per_row
    yy, xx = np.mgrid[0:S, 0:S].astype(float)
    yy += (fbm(rng, S, 40, 3) - 0.5) * 7
    xx += (fbm(rng, S, 40, 3) - 0.5) * 7
    row = np.floor(yy / bh).astype(int) % courses
    xs = xx + (row % 2) * bw / 2
    col = np.floor(xs / bw).astype(int) % per_row
    pal = rgb(palette)
    idx = rng.integers(0, len(pal), (courses, per_row))
    tone = rng.uniform(0.88, 1.12, (courses, per_row))
    base = pal[idx[row, col]] * tone[row, col][..., None]
    base *= (0.82 + 0.36 * fbm(rng, S, 90, 3))[..., None]
    dy = np.minimum(yy % bh, bh - yy % bh)
    dx = np.minimum(xs % bw, bw - xs % bw)
    joint = np.clip((4.2 - np.minimum(dx, dy)) / 1.5, 0, 1)
    edge = np.clip(np.minimum(dx, dy) / 7.0, 0, 1)
    m = rgb(mortar) * (0.85 + 0.3 * fbm(rng, S, 140, 2))[..., None]
    img = mix(base, m, joint)
    height = edge * 4.0 + fbm(rng, S, 70, 3) * 2.2 - joint * 1.0
    return relief(img, height, 1.0)


def plaster(rng, base, patch_brick=None):
    """Enduit a la chaux : grain, coulees de pluie, taches, et par endroits la brique qui reapparait."""
    img = rgb(base) * (0.92 + 0.16 * fbm(rng, S, 4))[..., None]
    img *= (0.96 + 0.08 * fbm(rng, S, 80, 3))[..., None]
    img *= (1 - 0.045 * np.clip(streaks(rng, S, 90, 2.0), 0, 3))[..., None]
    img = mix(img, rgb((128, 92, 66)), np.clip((fbm(rng, S, 5) - 0.66) * 2.5, 0, 1) * 0.35)
    img = relief(img, fbm(rng, S, 110, 3) * 2.0, 0.7)
    if patch_brick is not None:
        mask = np.clip((fbm(rng, S, 4, 5) - 0.90) * 14, 0, 1)
        img = mix(img, patch_brick * 0.95, mask)
        img *= (1 - 0.25 * np.clip(mask - np.roll(mask, 5, 0), 0, 1))[..., None]
    return img


def earth(rng):
    """Mur en terre rouge (pise / banco) : couches, fissures, cailloux."""
    img = mix(np.ones((S, S, 3)) * rgb((172, 92, 54)), rgb((196, 122, 74)), fbm(rng, S, 5))
    img *= (0.88 + 0.24 * fbm(rng, S, 60, 4))[..., None]
    yy = np.arange(S)[:, None] + (fbm(rng, S, 8, 3) - 0.5) * 30
    layer = np.clip(1 - np.abs((yy % (S / 5)) - 6) / 6, 0, 1)
    img *= (1 - 0.28 * layer)[..., None]
    crack = np.clip(1 - np.abs(fbm(rng, S, 9, 4) - 0.5) * 90, 0, 1) * (fbm(rng, S, 5) > 0.55)
    img *= (1 - 0.4 * crack)[..., None]
    return relief(img, fbm(rng, S, 50, 4) * 4.0 - layer * 3 - crack * 2, 0.9)


def tiles(rng, palette, cols=12, rows=13):
    """Tuiles plates ecaillees : ombre portee de chaque rang, teintes variees, mousse."""
    tw, th = S / cols, S / rows
    yy, xx = np.mgrid[0:S, 0:S].astype(float)
    row = np.floor(yy / th).astype(int) % rows
    xs = xx + (row % 2) * tw / 2
    col = np.floor(xs / tw).astype(int) % cols
    fx = (xs % tw) / tw
    nose = th * (1 - 0.22 * (2 * fx - 1) ** 2)                  # bas arrondi
    low = (yy % th) > nose
    row_i = np.where(low, (row + 1) % rows, row)
    pal = rgb(palette)
    idx = rng.integers(0, len(pal), (rows, cols))
    tone = rng.uniform(0.86, 1.14, (rows, cols))
    img = pal[idx[row_i, col]] * tone[row_i, col][..., None]
    img *= (0.84 + 0.32 * fbm(rng, S, 70, 3))[..., None]
    fy = (yy % th) / th
    img *= (0.66 + 0.42 * np.clip(fy * 1.6, 0, 1))[..., None]   # ombre du rang du dessus
    gap = np.clip((2.2 - np.minimum(xs % tw, tw - xs % tw)) / 1.5, 0, 1)
    img *= (1 - 0.45 * gap)[..., None]
    img = relief(img, np.sin(fx * np.pi) * 5.0 + fy * 3, 0.8)
    img = mix(img, rgb((92, 98, 62)), np.clip((fbm(rng, S, 6) - 0.68) * 3, 0, 1) * 0.55)
    return img


def tin(rng, rust_level):
    """Tole ondulee (ondes dans le sens de la pente), recouvrements, clous, rouille."""
    xx = np.arange(S)[None, :].repeat(S, 0).astype(float)
    wave = np.sin(xx / S * 2 * np.pi * 30)
    img = mix(np.ones((S, S, 3)) * rgb((142, 150, 156)), rgb((190, 196, 200)), fbm(rng, S, 5))
    img *= (0.94 + 0.12 * fbm(rng, S, 60, 3))[..., None]
    rust = np.clip((fbm(rng, S, 6, 5) - (0.92 - 0.34 * rust_level)) * 3, 0, 1)
    rust = np.clip(rust + np.clip(streaks(rng, S, 60, 3.0) - 1.0, 0, 2) * 0.35 * rust_level, 0, 1)
    rc = mix(np.ones((S, S, 3)) * rgb((122, 62, 34)), rgb((178, 100, 52)), fbm(rng, S, 30, 3))
    img = mix(img, rc, rust)
    img *= (0.8 + 0.28 * wave)[..., None]
    for y in (0, S // 2):
        img[y:y + 6] *= 0.6
        img[y + 6:y + 10] *= 1.15
        for k in range(30):
            x = int((k + 0.25) * S / 30)
            img[y + 20:y + 28, x:x + 8] *= 0.45
    return img


def thatch(rng, c1=(168, 138, 84), c2=(196, 168, 108), g1=(112, 96, 72), g2=(138, 122, 92)):
    """Chaume (herbe seche / paille) : brins longs dans le sens de la pente, bottes liees par rangs, vieilli et grisonne."""
    yy = np.arange(S)[:, None].repeat(S, 1).astype(float)
    base = mix(np.ones((S, S, 3)) * rgb(c1), rgb(c2), fbm(rng, S, 7))
    grey = mix(np.ones((S, S, 3)) * rgb(g1), rgb(g2), fbm(rng, S, 9))
    img = mix(base, grey, np.clip((fbm(rng, S, 4, 5) - 0.45) * 2.2, 0, 1) * 0.8)
    strand = streaks(rng, S, 30, 0.8)
    img *= (0.90 + 0.07 * np.clip(strand, -1.6, 1.6) + 0.06 * streaks(rng, S, 12, 0.7) + 0.05 * streaks(rng, S, 5, 5))[..., None]
    band = np.clip(1 - np.abs((yy % (S / 9)) - 5) / 7, 0, 1)                   # ligature d'une botte
    img *= (1 - 0.08 * band * (0.5 + fbm(rng, S, 12, 3)))[..., None]
    img = mix(img, rgb((74, 78, 46)), np.clip((fbm(rng, S, 6, 4) - 0.74) * 4, 0, 1) * 0.5)   # mousse / humidite
    h = strand * 2.0 + band * -3.0 + fbm(rng, S, 40, 3) * 2.0
    return relief(img, h, 0.35)


def leaf_roof(rng):
    """Toit de feuilles de ravinala / palmes : rangs de feuilles qui se chevauchent, vert-brun fane."""
    img = thatch(rng, (118, 118, 70), (150, 146, 88), (84, 84, 52), (108, 104, 66))
    yy = np.arange(S)[:, None].repeat(S, 1).astype(float)
    row = np.clip(1 - ((yy % (S / 7)) / (S / 7)), 0, 1)                # chaque rang de feuilles : ombre sous le bord
    return img * (0.78 + 0.3 * row)[..., None]


def wood_planks(rng):
    """Planches verticales de bois grisonne (maisons sur pilotis de la cote est)."""
    n = 9
    xx = np.arange(S)[None, :].repeat(S, 0).astype(float)
    col = np.floor(xx / (S / n)).astype(int)
    tone = rng.uniform(0.72, 1.12, n)
    warm = rng.uniform(0, 1, n)
    base = mix(np.ones((S, S, 3)) * rgb((134, 100, 68)), rgb((150, 146, 138)), warm[col])
    img = base * tone[col][..., None]
    img *= (0.78 + 0.34 * streaks(rng, S, 60, 1.2).clip(-2, 2) * 0.35 + 0.22 * fbm(rng, S, 20, 3))[..., None]
    gap = np.clip((3.5 - np.minimum(xx % (S / n), (S / n) - xx % (S / n))) / 1.8, 0, 1)
    img = mix(img, rgb((40, 30, 22)), gap)
    for k in range(n):                                                    # clous / noeuds du bois
        for y in (int(S * 0.1), int(S * 0.5), int(S * 0.9)):
            x = int((k + 0.5) * S / n)
            img[y:y + 6, x - 3:x + 3] *= 0.45
    return relief(img, gap * -3 + fbm(rng, S, 90, 3) * 1.5, 0.7)


def bamboo_weave(rng):
    """Natte tressee de bambou / ravinala : lamelles croisees (parois des cases de la cote)."""
    n = 18
    yy, xx = np.mgrid[0:S, 0:S].astype(float)
    cx, cy = np.floor(xx / (S / n)).astype(int), np.floor(yy / (S / n)).astype(int)
    over = ((cx + cy) % 2 == 0)
    pos_x, pos_y = (xx % (S / n)) / (S / n), (yy % (S / n)) / (S / n)
    lamel = np.where(over, np.abs(np.sin(pos_x * np.pi)), np.abs(np.sin(pos_y * np.pi)))
    base = mix(np.ones((S, S, 3)) * rgb((176, 142, 84)), rgb((142, 108, 62)), fbm(rng, S, 8))
    img = base * (0.62 + 0.5 * lamel)[..., None] * (0.86 + 0.28 * fbm(rng, S, 50, 3))[..., None]
    img *= (1 - 0.35 * (np.minimum(pos_x, 1 - pos_x) < 0.04) - 0.35 * (np.minimum(pos_y, 1 - pos_y) < 0.04))[..., None]
    return relief(img, lamel * 3 + fbm(rng, S, 60, 3), 0.8)


def tin_color(rng, color, wear=0.2):
    """Tole peinte (rouge, verte, bleue) : la peinture s'ecaille et laisse voir la rouille."""
    base = tin(rng, wear)
    lum = base.mean(-1, keepdims=True) / 165.0
    paint = lum * rgb(color)[None, None, :]
    chip = np.clip((fbm(rng, S, 7, 5) - 0.72) * 4, 0, 1)
    rust = mix(np.ones((S, S, 3)) * rgb((130, 70, 40)), rgb((176, 100, 54)), fbm(rng, S, 30, 3))
    return mix(paint, rust * (0.8 + 0.2 * lum), chip * wear * 1.6)


def pave(rng, cols=12, rows=12):
    """Paves de granit / basalte (rues des villes et des places) : pierres irregulieres, joints de terre, bords usés."""
    tw, th = S / cols, S / rows
    yy, xx = np.mgrid[0:S, 0:S].astype(float)
    row = np.floor(yy / th).astype(int) % rows
    xs = xx + (row % 2) * tw / 2 + (fbm(rng, S, 14, 3) - 0.5) * 22
    ys = yy + (fbm(rng, S, 14, 3) - 0.5) * 18
    col = np.floor(xs / tw).astype(int) % cols
    row2 = np.floor(ys / th).astype(int) % rows
    fx, fy = (xs % tw) / tw, (ys % th) / th
    edge = np.minimum(np.minimum(fx, 1 - fx) * tw, np.minimum(fy, 1 - fy) * th)
    tone = rng.uniform(0.70, 1.12, (rows, cols))
    warm = rng.uniform(0.0, 1.0, (rows, cols))
    pal_a, pal_b = rgb((126, 122, 116)), rgb((142, 112, 88))
    stone = (pal_a[None, None, :] * (1 - warm[row2, col][..., None]) + pal_b[None, None, :] * warm[row2, col][..., None]) * tone[row2, col][..., None]
    stone *= (0.86 + 0.28 * fbm(rng, S, 60, 3))[..., None]
    joint = np.clip((3.2 - edge) / 2.2, 0, 1)
    earth_ = mix(np.ones((S, S, 3)) * rgb((96, 70, 48)), rgb((128, 96, 64)), fbm(rng, S, 40, 3))
    img = mix(stone, earth_, joint)
    img = mix(img, rgb((84, 92, 52)), np.clip((fbm(rng, S, 7, 4) - 0.7) * 3, 0, 1) * joint * 0.7)
    return relief(img, np.clip(edge / 12.0, 0, 1) * 5.0 + fbm(rng, S, 50, 3) * 1.2, 0.9)


def concrete(rng, base):
    img = rgb(base) * (0.9 + 0.2 * fbm(rng, S, 6))[..., None]
    img *= (0.95 + 0.1 * fbm(rng, S, 120, 2))[..., None]
    img *= (1 - 0.04 * np.clip(streaks(rng, S, 70, 2.0), 0, 3))[..., None]
    return relief(img, fbm(rng, S, 90, 3) * 1.8, 0.7)


# ----------------------------------------------------------------------------- portes et fenetres
def shade_(c, k):
    return tuple(int(min(max(v * k, 0), 255)) for v in c)


NIGHT = False


def glass(d, box):
    x0, y0, x1, y1 = box
    if NIGHT:
        for y in range(int(y0), int(y1)):
            t = (y - y0) / max(y1 - y0, 1)
            d.line([x0, y, x1, y], fill=(255, int(226 - 40 * t), int(150 - 60 * t)))
        return
    for y in range(int(y0), int(y1)):
        t = (y - y0) / max(y1 - y0, 1)
        d.line([x0, y, x1, y], fill=(int(96 - 62 * t), int(122 - 74 * t), int(146 - 86 * t)))
    d.polygon([(x0 + (x1 - x0) * 0.12, y1), (x0 + (x1 - x0) * 0.5, y0), (x0 + (x1 - x0) * 0.66, y0),
               (x0 + (x1 - x0) * 0.28, y1)], fill=(84, 106, 126))


def bevel(d, box, c, depth=6):
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=c)
    for i in range(depth):
        d.line([x0 + i, y0 + i, x1 - i, y0 + i], fill=shade_(c, 1.25))
        d.line([x0 + i, y0 + i, x0 + i, y1 - i], fill=shade_(c, 1.12))
        d.line([x0 + i, y1 - i, x1 - i, y1 - i], fill=shade_(c, 0.55))
        d.line([x1 - i, y0 + i, x1 - i, y1 - i], fill=shade_(c, 0.68))


def louvres(d, box, c):
    """Volet persienne en bois."""
    bevel(d, box, c, 5)
    x0, y0, x1, y1 = box
    for y in range(int(y0) + 16, int(y1) - 16, 17):
        d.rectangle([x0 + 11, y, x1 - 11, y + 9], fill=shade_(c, 0.55))
        d.line([x0 + 11, y + 10, x1 - 11, y + 10], fill=shade_(c, 1.3), width=3)
    d.line([x0 + 8, (y0 + y1) // 2, x1 - 8, (y0 + y1) // 2], fill=shade_(c, 0.8), width=14)


def window(W, H, frame, shutter, grid=True):
    im = Image.new("RGB", (W, H), frame)
    d = ImageDraw.Draw(im)
    bevel(d, [0, 0, W - 1, H - 1], frame, 10)
    m = 22
    if shutter:
        sw = int(W * 0.22)
        x0, x1 = m + sw, W - m - sw
    else:
        x0, x1 = m, W - m
    glass(d, (x0, m, x1, H - m))
    d.rectangle([x0, m, x1, m + 14], fill=(18, 22, 28))         # ombre du linteau
    for x in (x0, (x0 + x1) // 2, x1):
        d.rectangle([x - 6, m, x + 6, H - m], fill=frame)
    if grid:
        for k in (1, 2):
            y = m + (H - 2 * m) * k // 3
            d.rectangle([x0, y - 4, x1, y + 4], fill=frame)
    if shutter:
        louvres(d, (m - 8, m - 6, x0 - 4, H - m + 6), shutter)
        louvres(d, (x1 + 4, m - 6, W - m + 8, H - m + 6), shutter)
    return im


def french(W, H, wood):
    im = Image.new("RGB", (W, H), wood)
    d = ImageDraw.Draw(im)
    bevel(d, [0, 0, W - 1, H - 1], wood, 10)
    for x0, x1 in ((24, W // 2 - 5), (W // 2 + 5, W - 24)):
        bevel(d, [x0, 24, x1, H - 12], shade_(wood, 1.08), 5)
        glass(d, (x0 + 20, 46, x1 - 20, int(H * 0.68)))
        mid = (x0 + x1) // 2
        d.rectangle([mid - 4, 46, mid + 4, int(H * 0.68)], fill=wood)
        for k in (1, 2, 3):
            y = 46 + (int(H * 0.68) - 46) * k // 4
            d.rectangle([x0 + 20, y - 4, x1 - 20, y + 4], fill=wood)
        bevel(d, [x0 + 20, int(H * 0.73), x1 - 20, H - 40], shade_(wood, 0.9), 8)
    return im


def door(W, H, wood, arched):
    im = Image.new("RGB", (W, H), shade_(wood, 0.6))
    d = ImageDraw.Draw(im)
    bevel(d, [0, 0, W - 1, H - 1], shade_(wood, 0.72), 12)
    for x0, x1 in ((26, W // 2 - 3), (W // 2 + 3, W - 26)):
        bevel(d, [x0, 26, x1, H - 4], wood, 5)
        for y0, y1 in ((60, int(H * 0.42)), (int(H * 0.47), int(H * 0.63)), (int(H * 0.68), H - 45)):
            bevel(d, [x0 + 24, y0, x1 - 24, y1], shade_(wood, 0.86), 9)
            bevel(d, [x0 + 40, y0 + 16, x1 - 40, y1 - 16], shade_(wood, 1.06), 6)
        if arched:
            d.pieslice([x0 + 24, 34, x1 - 24, 130], 180, 360, fill=(44, 60, 76))
    for x in (W // 2 - 26, W // 2 + 26):
        d.ellipse([x - 9, int(H * 0.52), x + 9, int(H * 0.52) + 18], fill=(206, 172, 90))
    return im


def openings(out, rng):
    """Atlas 4 x 4 (voir houses.py)."""
    A = Image.new("RGB", (1024, 1024), (90, 70, 56))

    def put(col, row, im):
        noise = (fbm(rng, 512, 60, 2)[:im.height, :im.width] - 0.5) * 26
        a = np.asarray(im, float)
        a = np.clip(a + noise[..., None], 0, 255).astype(np.uint8)
        A.paste(Image.fromarray(a).resize((256, 256), Image.LANCZOS), (col * 256, row * 256))

    wins = [((122, 74, 42), (138, 84, 46)), ((232, 228, 216), (58, 122, 118)), ((226, 222, 210), (70, 106, 140)),
            ((150, 92, 52), None)]
    for i, (f, s) in enumerate(wins):
        put(i, 0, window(400, 470, f, s))
    for i, c in enumerate([(128, 76, 42), (64, 112, 108), (225, 220, 206), (96, 56, 36)]):
        put(i, 1, french(300, 512, c))
    for i, (c, ar) in enumerate([((124, 70, 38), True), ((60, 98, 122), False), ((86, 50, 32), False), ((68, 112, 82), False)]):
        put(i, 2, door(280, 512, c, ar))
    # rideau metallique de boutique
    im = Image.new("RGB", (480, 440), (120, 124, 128))
    d = ImageDraw.Draw(im)
    bevel(d, [0, 0, 479, 439], (74, 78, 84), 10)
    for y in range(20, 430, 18):
        d.rectangle([18, y, 461, y + 9], fill=(150, 154, 158))
        d.line([18, y + 12, 461, y + 12], fill=(86, 90, 94), width=4)
    d.rectangle([210, 395, 270, 415], fill=(58, 60, 64))
    put(0, 3, im)
    # fenetre cintree (eglise)
    im = Image.new("RGB", (240, 500), (206, 196, 176))
    d = ImageDraw.Draw(im)
    d.pieslice([24, 20, 216, 212], 180, 360, fill=(56, 82, 112))
    glass(d, (24, 116, 216, 476))
    for x in (72, 120, 168):
        d.line([x, 50, x, 476], fill=(206, 196, 176), width=7)
    for y in range(150, 476, 70):
        d.line([24, y, 216, y], fill=(206, 196, 176), width=7)
    put(1, 3, im)
    # oculus sur fond brique clair
    im = Image.new("RGB", (400, 400), (158, 92, 62))
    d = ImageDraw.Draw(im)
    d.ellipse([20, 20, 380, 380], fill=(214, 204, 186))
    d.ellipse([70, 70, 330, 330], fill=(40, 54, 68))
    d.line([200, 70, 200, 330], fill=(214, 204, 186), width=16)
    d.line([70, 200, 330, 200], fill=(214, 204, 186), width=16)
    put(2, 3, im)
    put(3, 3, window(400, 400, (132, 82, 46), None, grid=False))
    A.save(f"{out}/ouvertures{'_nuit' if NIGHT else ''}.jpg", quality=92)


def build(out, seed=23):
    rng = np.random.default_rng(seed)
    red = brick(rng, [(178, 82, 46), (190, 96, 54), (160, 70, 40), (201, 112, 66), (146, 72, 48)], (188, 170, 148))
    save(out, "wall_brick", red)
    save(out, "wall_terre", earth(rng))
    save(out, "wall_white", plaster(rng, (232, 226, 212), red))
    save(out, "wall_ochre", plaster(rng, (222, 172, 98), red))
    save(out, "wall_pink", plaster(rng, (214, 146, 122), red))
    save(out, "wall_green", plaster(rng, (156, 186, 164), red))
    save(out, "wall_blue", plaster(rng, (126, 164, 196), red))
    save(out, "wall_yellow", plaster(rng, (232, 204, 104), red))
    save(out, "wall_parpaing", brick(rng, [(150, 150, 146), (164, 162, 158), (138, 138, 136), (172, 168, 160)], (196, 194, 188), courses=22, per_row=8))
    save(out, "wall_wood", wood_planks(rng))
    save(out, "wall_bamboo", bamboo_weave(rng))
    save(out, "roof_tile", tiles(rng, [(166, 72, 46), (184, 90, 56), (148, 62, 44), (190, 108, 66)]))
    save(out, "roof_tile_grey", tiles(rng, [(104, 108, 114), (122, 126, 130), (90, 92, 100)]))
    save(out, "roof_tin", tin(rng, 0.03))
    save(out, "roof_tin_rust", tin(rng, 0.55))
    save(out, "roof_thatch", thatch(rng))
    save(out, "roof_leaf", leaf_roof(rng))
    save(out, "roof_tin_red", tin_color(rng, (176, 52, 40)))
    save(out, "roof_tin_green", tin_color(rng, (58, 128, 80)))
    save(out, "roof_tin_blue", tin_color(rng, (52, 96, 168)))
    save(out, "road_pave", pave(rng))
    save(out, "trim_gris", concrete(rng, (178, 174, 164)))
    save(out, "trim_jaune", concrete(rng, (236, 188, 44)))
    save(out, "trim_blanc", concrete(rng, (232, 230, 222)))
    save(out, "trim_brique", concrete(rng, (158, 80, 52)))
    st_ = rng.bit_generator.state
    yy_, xx_ = np.mgrid[-1:1:256j, -1:1:256j]
    rr_ = np.sqrt(xx_ ** 2 + yy_ ** 2)
    g_ = np.clip(1 - rr_, 0, 1) ** 2.2                  # noir = rien ajoute (melange additif)
    gl_ = np.stack([g_ * 255, g_ * 205, g_ * 120], -1).astype(np.uint8)
    Image.fromarray(gl_).save(f"{out}/lumiere_nuit.jpg", quality=95)
    openings(out, rng)
    global NIGHT
    NIGHT = True
    rng.bit_generator.state = st_
    openings(out, rng)
    NIGHT = False
    from PIL import Image as _I, ImageEnhance as _E
    # le reste de l'atlas est assombri : seules les vitres restent vives (le jeu affiche cette texture sans eclairage la nuit)
    im_ = _I.open(f"{out}/ouvertures_nuit.jpg").convert("RGB")
    a_ = np.asarray(im_, float)
    lit = (a_[..., 0] > 200) & (a_[..., 1] > 150) & (a_[..., 2] < 170)
    a_ = np.where(lit[..., None], a_, a_ * 0.3)
    _I.fromarray(a_.astype(np.uint8)).save(f"{out}/ouvertures_nuit.jpg", quality=92)
    print("[textures maisons] briques, enduits, tuiles, toles, portes et fenetres", flush=True)


if __name__ == "__main__":
    import sys
    build(sys.argv[1])
