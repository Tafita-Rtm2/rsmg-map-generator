"""Atlas de textures generees avec du texte (bornes kilometriques, panneaux de villes)."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"]


def font(size):
    for p in FONTS:
        try:
            return ImageFont.truetype(p, size)
        except Exception:  # noqa
            pass
    try:
        return ImageFont.load_default(size)
    except Exception:  # noqa
        return ImageFont.load_default()


def fit(draw, text, width, max_size, min_size=10):
    for s in range(max_size, min_size - 1, -2):
        f = font(s)
        if draw.textlength(text, font=f) <= width:
            return f
    return font(min_size)


class Atlas:
    def __init__(self, prefix, cw, ch, page=1024):
        self.prefix, self.cw, self.ch, self.page = prefix, cw, ch, page
        self.cols, self.rows = page // cw, page // ch
        self.items = []

    def add(self, fn):
        idx = len(self.items)
        per = self.cols * self.rows
        pg, k = idx // per, idx % per
        col, row = k % self.cols, k // self.cols
        self.items.append((pg, col, row, fn))
        u0, u1 = col * self.cw / self.page, (col + 1) * self.cw / self.page
        v1, v0 = 1 - row * self.ch / self.page, 1 - (row + 1) * self.ch / self.page
        return f"{self.prefix}_{pg}", (u0, v0, u1, v1)

    def save(self, outdir):
        pages = {}
        for pg, col, row, fn in self.items:
            im = pages.setdefault(pg, Image.new("RGB", (self.page, self.page), (255, 255, 255)))
            im.paste(fn(self.cw, self.ch), (col * self.cw, row * self.ch))
        for pg, im in pages.items():
            im.save(os.path.join(outdir, f"{self.prefix}_{pg}.jpg"), quality=90, optimize=True)
        return len(pages)


def plaster(w, h, base=(232, 232, 226), amp=14, seed=3):
    r = np.random.default_rng(seed)
    n = r.normal(0, amp, (h, w, 1))
    return Image.fromarray(np.clip(np.array(base, float)[None, None, :] + n, 0, 255).astype(np.uint8))


def draw_borne(w, h, code, town, km, seed=0):
    """Borne kilometrique malgache : sommet rouge avec le code de la route, corps blanc avec la ville et le km."""
    im = plaster(w, h, seed=seed)
    d = ImageDraw.Draw(im)
    top = int(h * 0.32)
    d.rectangle([0, 0, w, top], fill=(200, 32, 38))
    d.rectangle([0, top, w, top + 6], fill=(150, 20, 25))
    f = fit(d, code, w * 0.7, int(h * 0.2))
    d.text((w / 2, top / 2), code, font=f, fill=(255, 255, 255), anchor="mm")
    if town:
        f = fit(d, town, w * 0.92, int(h * 0.1))
        d.text((w / 2, top + (h - top) * 0.28), town, font=f, fill=(15, 15, 15), anchor="mm")
    f = fit(d, f"{km}", w * 0.7, int(h * 0.2))
    d.text((w / 2, top + (h - top) * 0.62), f"{km}", font=f, fill=(15, 15, 15), anchor="mm")
    f = fit(d, "km", w * 0.5, int(h * 0.08))
    d.text((w / 2, top + (h - top) * 0.80), "km", font=f, fill=(15, 15, 15), anchor="mm")
    d.rectangle([0, int(h * 0.93), w, h], fill=(190, 190, 184))
    return im


FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts")


def road_font(size, black=False):
    """Police routiere Overpass (fournie, licence OFL)."""
    try:
        return ImageFont.truetype(os.path.join(FONT_DIR, "Overpass-Black.ttf" if black else "Overpass-ExtraBold.ttf"), size)
    except Exception:  # noqa
        return font(size)


def _fit_road(d, text, width, max_size, black=False):
    for s in range(max_size, 9, -2):
        f = road_font(s, black)
        if d.textlength(text, font=f) <= width:
            return f
    return road_font(10, black)


def _weather(im, seed, amount=1.0):
    """Patine legere d'une plaque exterieure : lumiere du ciel en haut, poussiere rouge en bas, grain."""
    w, h = im.size
    r = np.random.default_rng(seed)
    a = np.array(im, float)
    y = np.linspace(0, 1, h)[:, None, None]
    a *= 1.04 - 0.09 * y * amount
    dust = np.clip((y - 0.72) / 0.28, 0, 1) * 0.22 * amount
    low = np.array(Image.fromarray((r.random((h // 8 + 1, w // 8 + 1)) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), float) / 255
    dust = dust * (0.4 + low[..., None])
    a = a * (1 - dust) + np.array([150, 96, 68], float) * dust
    a += r.normal(0, 2.2 * amount, (h, w, 1))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def draw_panneau(w, h, text, style="ville", sub=""):
    """Plaque dessinee en 3x puis reduite (bords nets) : ville (blanche, lisere rouge), direction (bleue), commerce (jaune)."""
    W, H = w * 3, h * 3
    if style == "shop":
        bg, edge, fg = (250, 208, 46), (188, 28, 34), (170, 20, 28)
    elif style == "ville":
        bg, edge, fg = (248, 248, 244), (196, 24, 34), (14, 14, 16)
    else:
        bg, edge, fg = (6, 78, 158), (250, 250, 250), (255, 255, 255)
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    m, lw = int(H * 0.04), int(H * (0.085 if style == "ville" else 0.04))
    d.rounded_rectangle([m, m, W - 1 - m, H - 1 - m], radius=int(H * 0.11), outline=edge, width=lw)
    if style == "dest":                                                          # fleche + nom sur une ligne
        f = _fit_road(d, text, W * 0.72, int(H * 0.46))
        d.text((W * 0.43, H * 0.53), text, font=f, fill=fg, anchor="mm")
        x0, x1, y = W * 0.82, W * 0.93, H * 0.5
        d.rectangle([x0, y - H * 0.045, x1 - H * 0.14, y + H * 0.045], fill=fg)
        d.polygon([(x1, y), (x1 - H * 0.2, y - H * 0.16), (x1 - H * 0.2, y + H * 0.16)], fill=fg)
    else:
        f = _fit_road(d, text, W * 0.87, int(H * (0.5 if not sub else 0.42)), black=style == "shop")
        d.text((W / 2, H * (0.4 if sub else 0.52)), text, font=f, fill=fg, anchor="mm")
        if sub:
            f2 = _fit_road(d, sub, W * 0.8, int(H * 0.22))
            d.text((W / 2, H * 0.74), sub, font=f2, fill=fg, anchor="mm")
    for bx in (W * 0.045, W * 0.955):                                            # boulons
        for by in (H * 0.19, H * 0.81):
            if style != "shop":
                q = H * 0.022
                d.ellipse([bx - q, by - q, bx + q, by + q], fill=(132, 136, 142), outline=(70, 72, 78), width=3)
    return _weather(im.resize((w, h), Image.LANCZOS), sum(map(ord, text)), 0.5 if style == "shop" else 1.0)


def draw_bienvenue(w, h, town):
    """Plaque d'entree de ville : BIENVENUE A / TONGASOA ETO + nom de la ville (bandeau vert)."""
    im = Image.new("RGB", (w, h), (244, 246, 244))
    d = ImageDraw.Draw(im)
    green = (0, 140, 84)
    d.rectangle([0, 0, w - 1, h - 1], outline=green, width=max(8, h // 40))
    f = fit(d, "BIENVENUE À / TONGASOA ETO", w * 0.86, int(h * 0.14))
    d.text((w / 2, h * 0.22), "BIENVENUE À", font=f, fill=green, anchor="mm")
    d.text((w / 2, h * 0.40), "TONGASOA ETO", font=f, fill=green, anchor="mm")
    d.rectangle([w * 0.03, h * 0.54, w * 0.97, h * 0.88], fill=green)
    f2 = fit(d, town, w * 0.86, int(h * 0.26))
    d.text((w / 2, h * 0.71), town, font=f2, fill=(255, 255, 255), anchor="mm")
    return im


def fontserif(size):
    for q in ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
              "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf"):
        try:
            return ImageFont.truetype(q, size)
        except Exception:  # noqa
            pass
    return font(size)


def draw_boa(w, h, town, src):
    """Plaque Bank of Africa (fournie par l'utilisateur) : le bandeau vert est repeint avec BIENVENUE A / TONGASOA ETO / <ville>."""
    out_w, out_h = w, h
    w, h = w * 3, h * 3
    im = Image.open(src).convert("RGB").resize((w, h), Image.LANCZOS)
    green = im.getpixel((max(2, int(w * 0.02)), int(h * 0.55)))
    d = ImageDraw.Draw(im)
    d.rectangle([0, int(h * 0.385), w, int(h * 0.745)], fill=green)
    t1 = "BIENVENUE À   TONGASOA ETO"
    for s_ in range(int(h * 0.085), 9, -2):
        f1 = fontserif(s_)
        if d.textlength(t1, font=f1) <= w * 0.86:
            break
    d.text((w / 2, h * 0.47), t1, font=f1, fill=(255, 255, 255), anchor="mm")
    for s_ in range(int(h * 0.17), 9, -2):
        f2 = fontserif(s_)
        if d.textlength(town, font=f2) <= w * 0.82:
            break
    d.text((w / 2, h * 0.64), town, font=f2, fill=(255, 255, 255), anchor="mm")
    return _weather(im.resize((out_w, out_h), Image.LANCZOS), sum(map(ord, town)), 0.6)
