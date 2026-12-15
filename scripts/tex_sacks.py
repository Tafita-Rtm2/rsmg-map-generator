#!/usr/bin/env python3
"""Textures des sacs de charbon (polypropylene tisse gris-blanc, bandes roses ou rouges, texte imprime, salissures noires),
de la paille qui lie les bouts et du charbon de bois. Cree d'apres les photos de reference (assets/sacs_ref_*.jpg).
UV d'un sac : u = tour du sac, v = longueur."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

import tex_houses as th

W_, H_ = 1024, 1024


def _font(size):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except Exception:  # noqa
            pass
    try:
        return ImageFont.load_default(size)
    except Exception:  # noqa
        return ImageFont.load_default()


def sack(rng, stripe, name_txt, faded=False):
    th.S = 1024
    yy, xx = np.mgrid[0:H_, 0:W_].astype(float)
    base = np.array([196, 194, 190], float) if not faded else np.array([150, 150, 150], float)
    img = np.ones((H_, W_, 3)) * base
    img *= (0.88 + 0.16 * th.fbm(rng, 1024, 5, 4))[..., None]
    # tissage : fils chaine / trame
    weave = 0.93 + 0.07 * (np.sin(xx * 2.0 * np.pi / 4.0) * np.sin(yy * 2.0 * np.pi / 4.0) > 0)
    img *= weave[..., None]
    # bande principale dans le sens de la longueur + fines bandes
    def band(u0, u1, col, a=1.0):
        m = ((xx / W_ >= u0) & (xx / W_ < u1))[..., None]
        wv = (0.85 + 0.15 * weave)[..., None]
        return np.where(m, img * (1 - a) + np.array(col, float) * wv * a, img)
    img = band(0.08, 0.24, stripe)
    img = band(0.26, 0.275, stripe, 0.7)
    img = band(0.30, 0.31, stripe, 0.5)
    # zone imprimee (face visible du sac)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    ink = tuple(int(c * 0.92) for c in stripe)
    f1, f2 = _font(78), _font(36)
    cx = int(W_ * 0.655)
    for txt, fy, fnt in ((name_txt, 0.30, f1), ("POIDS NET 250 KGS", 0.70, f2)):
        wtxt = d.textlength(txt, font=fnt)
        d.text((cx - wtxt / 2, int(H_ * fy)), txt, fill=ink, font=fnt)
    # logo : epi de mais vert
    gx, gy = cx, int(H_ * 0.52)
    for k in range(5):
        d.ellipse([gx - 14 + k * 3 - 26, gy - 70 + k * 18 - 18, gx + 14 + k * 3 - 26, gy - 70 + k * 18 + 18], fill=(96, 176, 130))
    for dx in (-56, 56):
        d.polygon([(gx, gy + 40), (gx + dx, gy - 10), (gx + dx * 0.4, gy + 50)], fill=(80, 160, 116))
    img = np.asarray(im, float)
    # salissures : poussiere de charbon, plis, saleté en bas du sac
    dirt = np.clip((th.fbm(rng, 1024, 9, 4) - 0.52) * 2.2, 0, 1) * 0.22
    dirt += np.clip((yy / H_ - 0.82) * 2.5, 0, 1) * 0.22
    img *= (1 - np.clip(dirt, 0, 0.45))[..., None] * np.array([1.0, 0.99, 0.97])
    folds = th.streaks(rng, 1024, 6, 30)
    img *= (0.94 + 0.05 * np.clip(folds, -1.5, 1.5))[..., None]
    return np.clip(img, 0, 255)


def paille(rng):
    th.S = 512
    base = np.array([128, 112, 74], float)
    img = np.ones((512, 512, 3)) * base * (0.7 + 0.5 * th.fbm(rng, 512, 8, 4))[..., None]
    st = th.streaks(rng, 512, 40, 2)
    img *= (0.8 + 0.2 * np.clip(st, -1.5, 1.5))[..., None]
    th.S = 1024
    return np.clip(img, 0, 255)


def charbon(rng):
    th.S = 512
    img = np.ones((512, 512, 3)) * np.array([34, 32, 30], float) * (0.5 + 1.1 * th.fbm(rng, 512, 14, 4))[..., None]
    st = th.streaks(rng, 512, 3, 18)                                  # ecorce / fibres du bois carbonise
    img *= (0.75 + 0.22 * np.clip(st, -1.5, 1.5))[..., None]
    img += np.clip((th.fbm(rng, 512, 30, 3) - 0.65) * 4, 0, 1)[..., None] * 38      # reflets gris de cendre
    th.S = 1024
    return np.clip(img, 0, 255)


def build(out, seed=77):
    rng = np.random.default_rng(seed)
    specs = {"sac_charbon_rose": ((228, 128, 142), "MATANJAKA", False),
             "sac_charbon_rouge": ((205, 62, 58), "TSARA BE", False),
             "sac_charbon_gris": ((214, 150, 158), "VARY GASY", True)}
    for name, (col, txt, faded) in specs.items():
        Image.fromarray(sack(rng, col, txt, faded).astype(np.uint8)).save(f"{out}/{name}.jpg", quality=88)
    Image.fromarray(paille(rng).astype(np.uint8)).save(f"{out}/paille_sac.jpg", quality=88)
    Image.fromarray(charbon(rng).astype(np.uint8)).save(f"{out}/charbon_bois.jpg", quality=88)


if __name__ == "__main__":
    import sys
    build(sys.argv[1])
