#!/usr/bin/env python3
"""Outil HORS LIGNE : baked_raw.npz (maillage + mini texture par modele) -> assets/props/props.npz + props.json + palette.png.

- UN SEUL atlas (palette.png, PNG indexe 256 couleurs) qui contient la mini texture de chaque modele (96 a 160 px) ;
- les variantes de tenue des passants (chemise / pantalon recolores texel par texel) ne dupliquent QUE la texture, jamais la geometrie ;
- couleurs nommees (drapeau, cones, barriere...) dans un petit coin de l'atlas, pour les objets construits par le generateur.
Sommets en centimetres (int16), UV en uint16 : quelques dizaines de Ko pour les 13 modeles."""
import colorsys, json, os, sys
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "assets", "props")
NAMED = {"blanc": (240, 240, 236), "rouge": (200, 30, 36), "vert": (20, 130, 60), "noir": (28, 28, 30), "orange": (240, 110, 20),
         "bleu_gend": (30, 50, 110), "kaki": (150, 140, 96), "gris": (120, 120, 124), "jaune": (240, 200, 30), "bois": (110, 72, 40),
         "metal": (170, 172, 176), "vitre": (60, 80, 96), "beige": (214, 196, 160), "terre": (150, 100, 70)}
SHIRTS = [(200, 40, 40), (40, 90, 170), (240, 200, 50), (240, 240, 235), (50, 140, 80), (225, 120, 40), (170, 60, 140), (60, 60, 70)]
PANTS = [(40, 60, 110), (30, 30, 34), (150, 130, 90), (90, 90, 96), (70, 50, 40), (120, 140, 160)]
PERSON_SETS = {"homme_rouge": 2, "homme_ps1": 2}


def hsv(c):
    return colorsys.rgb_to_hsv(*(np.asarray(c) / 255.0))


def is_skin(c):
    h, s, v = hsv(c)
    return (h < 0.1 or h > 0.93) and 0.15 < s < 0.7 and v > 0.2


def luma(c):
    return 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]



def hsv_arr(img):
    x = img.astype(float) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(d == 0, 0, np.where(mx == r, ((g - b) / np.maximum(d, 1e-6)) % 6, np.where(mx == g, (b - r) / np.maximum(d, 1e-6) + 2, (r - g) / np.maximum(d, 1e-6) + 4))) / 6
    return h, s, mx


def variant_tex(tex, zmap, H, rng):
    """Recolore chemise (torse) et pantalon (jambes) texel par texel en gardant les ombres ; peau, cheveux, chaussures inchanges."""
    h, s, v = hsv_arr(tex)
    skin = ((h < 0.1) | (h > 0.93)) & (s > 0.15) & (s < 0.7) & (v > 0.2)
    lum = 0.3 * tex[..., 0] + 0.59 * tex[..., 1] + 0.11 * tex[..., 2]
    sh = np.array(SHIRTS[int(rng.integers(len(SHIRTS)))], float)
    pa = np.array(PANTS[int(rng.integers(len(PANTS)))], float)
    torso = (zmap > 0.5 * H) & (zmap < 0.84 * H) & ~skin
    legs = (zmap > 0.09 * H) & (zmap < 0.5 * H) & ~skin
    out = tex.astype(float)
    for m, col in ((torso, sh), (legs, pa)):
        if m.sum() < 10:
            continue
        ml = max(lum[m].mean(), 1.0)
        out[m] = col * np.clip(lum[m] / ml, 0.55, 1.4)[:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def shelf_pack(items, W):
    """items = [(nom, w, h)] -> {nom: (x, y)}, hauteur utilisee."""
    pos, x, y, rowh = {}, 0, 0, 0
    for nm, w, h in sorted(items, key=lambda t: -t[2]):
        if x + w > W:
            x, y, rowh = 0, y + rowh, 0
        pos[nm] = (x, y)
        x += w
        rowh = max(rowh, h)
    return pos, y + rowh


def main():
    raw = np.load(os.path.join(OUT, "baked_raw.npz"))
    names = sorted({k.split("__")[0] for k in raw.files})
    rng = np.random.default_rng(11)
    tiles = {}                                            # nom -> (base, tex)
    for n in names:
        tex, zm = raw[n + "__tex"], raw[n + "__zmap"]
        tiles[n] = (n, tex)
        H = float(raw[n + "__V"][:, 2].max())
        for k in range(PERSON_SETS.get(n, 0)):
            tiles[f"{n}#{k + 1}"] = (n, variant_tex(tex, zm, H, rng))
    named_w = 4 * len(NAMED)
    items = [(nm, t.shape[1], t.shape[0]) for nm, (_, t) in tiles.items()] + [("__named", named_w, 4)]
    W = 1024
    pos, Hh = shelf_pack(items, W)
    Hh = 1 << (int(Hh) - 1).bit_length()
    img = np.zeros((Hh, W, 3), np.uint8)
    img[:] = (128, 128, 128)
    for nm, (_, t) in tiles.items():
        x, y = pos[nm]
        img[y:y + t.shape[0], x:x + t.shape[1]] = t
    nx, ny = pos["__named"]
    named = {}
    for i, (k, c) in enumerate(NAMED.items()):
        img[ny:ny + 4, nx + 4 * i:nx + 4 * i + 4] = c
        named[k] = [nx + 4 * i + 2, ny + 2]
    q = Image.fromarray(img).quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q.save(os.path.join(OUT, "palette.png"), optimize=True)
    pack = {}
    meta = {"atlas": [W, Hh], "named": named, "assets": {}}
    for n in names:
        V = raw[n + "__V"]
        pack[n + "__V"] = np.round(V * 100).astype(np.int16)
        pack[n + "__F"] = raw[n + "__F"].astype(np.uint16)
        pack[n + "__UV"] = np.round(np.clip(raw[n + "__UV"], 0, 1) * 65535).astype(np.uint16)
    for nm, (base, t) in tiles.items():
        V = raw[base + "__V"]
        ext = V.max(0) - V.min(0)
        x, y = pos[nm]
        meta["assets"][nm] = {"base": base, "rect": [x, y, t.shape[1], t.shape[0]], "tris": int(len(raw[base + "__F"])),
                              "size": [round(float(e), 2) for e in ext]}
    np.savez_compressed(os.path.join(OUT, "props.npz"), **pack)
    json.dump(meta, open(os.path.join(OUT, "props.json"), "w"), indent=1)
    tot = sum(raw[n + "__F"].shape[0] for n in names)
    print(f"{len(tiles)} textures, {len(names)} modeles, {tot} triangles, atlas {W}x{Hh}, props.npz = {os.path.getsize(os.path.join(OUT, 'props.npz')) / 1024:.0f} Ko, "
          f"palette.png = {os.path.getsize(os.path.join(OUT, 'palette.png')) / 1024:.0f} Ko")


if __name__ == "__main__":
    main()
