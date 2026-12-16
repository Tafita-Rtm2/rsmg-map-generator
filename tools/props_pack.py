#!/usr/bin/env python3
"""Outil HORS LIGNE : baked_raw.npz (couleurs par triangle) -> assets/props/props.npz + palette.png.

- une PALETTE UNIQUE (atlas 256 x 256, cases de 4 x 4 px = 4096 couleurs max, classee par teinte pour que le melange des mipmaps reste discret) ;
- chaque triangle ne garde que l'indice de sa case : zero texture par modele ;
- variantes de tenue pour les passants (chemise / pantalon recolores) : les memes 6 modeles donnent ~24 personnes differentes ;
- couleurs nommees (drapeau, cones, barriere...) pour les petits objets construits par le generateur.
Sommets en centimetres (int16) : le fichier complet fait quelques dizaines de Ko."""
import colorsys, json, os, sys
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "assets", "props")
CELL, ATLAS = 4, 256
NAMED = {"blanc": (240, 240, 236), "rouge": (200, 30, 36), "vert": (20, 130, 60), "noir": (28, 28, 30), "orange": (240, 110, 20),
         "bleu_gend": (30, 50, 110), "kaki": (150, 140, 96), "gris": (120, 120, 124), "jaune": (240, 200, 30), "bois": (110, 72, 40),
         "metal": (170, 172, 176), "vitre": (60, 80, 96), "beige": (214, 196, 160), "terre": (150, 100, 70)}
SHIRTS = [(200, 40, 40), (40, 90, 170), (240, 200, 50), (240, 240, 235), (50, 140, 80), (225, 120, 40), (170, 60, 140), (60, 60, 70)]
PANTS = [(40, 60, 110), (30, 30, 34), (150, 130, 90), (90, 90, 96), (70, 50, 40), (120, 140, 160)]
PERSON_SETS = {"homme_gris": 3, "femme": 3, "homme_rouge": 3, "ouvrier": 1, "homme_ps1": 3}


def hsv(c):
    return colorsys.rgb_to_hsv(*(np.asarray(c) / 255.0))


def is_skin(c):
    h, s, v = hsv(c)
    return (h < 0.1 or h > 0.93) and 0.15 < s < 0.7 and v > 0.2


def luma(c):
    return 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]


def reduce_colors(cols, k):
    """Quantifie les couleurs de triangles a k couleurs (mediancut)."""
    im = Image.fromarray(np.clip(cols, 0, 255).astype(np.uint8)[None, :, :])
    q = im.quantize(colors=k, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = np.array(q.getpalette()[:3 * k], np.uint8).reshape(-1, 3)
    idx = np.asarray(q)[0]
    return pal[idx].astype(int)


def variant(col, zc, H, rng):
    """Recolore chemise (torse) et pantalon (jambes) en gardant les ombres du modele ; peau, cheveux et chaussures inchanges."""
    out = col.copy().astype(float)
    sh = SHIRTS[int(rng.integers(len(SHIRTS)))]
    pa = PANTS[int(rng.integers(len(PANTS)))]
    cs = [c for c, z in zip(col, zc) if 0.5 * H < z < 0.84 * H and not is_skin(c)]
    cp = [c for c, z in zip(col, zc) if 0.09 * H < z < 0.5 * H and not is_skin(c)]
    ms = np.mean([luma(c) for c in cs]) if cs else 100.0
    mp = np.mean([luma(c) for c in cp]) if cp else 100.0
    for i, (c, z) in enumerate(zip(col, zc)):
        if is_skin(c):
            continue
        if 0.5 * H < z < 0.84 * H:
            out[i] = np.array(sh) * np.clip(luma(c) / ms, 0.55, 1.4)
        elif 0.09 * H < z < 0.5 * H:
            out[i] = np.array(pa) * np.clip(luma(c) / mp, 0.55, 1.4)
    return np.clip(out, 0, 255).astype(int)


def main():
    raw = np.load(os.path.join(OUT, "baked_raw.npz"))
    names = sorted({k.split("__")[0] for k in raw.files})
    rng = np.random.default_rng(11)
    sets = []                                             # (nom_asset, V, F, couleurs par triangle)
    for n in names:
        V, F, C = raw[n + "__V"], raw[n + "__F"], raw[n + "__col"]
        H = V[:, 2].max()
        veh = n in ("tuktux", "tuktuk", "sprinter_2005", "sprinter_2019", "iveco", "renault4", "voiture_panne")
        base = reduce_colors(C, 28 if veh else 22)
        sets.append((n, V, F, base))
        zc = V[F][:, :, 2].mean(1)
        for k in range(PERSON_SETS.get(n, 0)):
            sets.append((f"{n}#{k + 1}", V, F, variant(base, zc, H, rng)))
    allc = {tuple(c) for _, _, _, cols in sets for c in cols} | {tuple(v) for v in NAMED.values()}
    allc = sorted(allc, key=lambda c: (round(hsv(c)[0] * 14) if hsv(c)[1] > 0.18 else -1, hsv(c)[2]))
    assert len(allc) <= (ATLAS // CELL) ** 2, len(allc)
    cell_of = {c: i for i, c in enumerate(allc)}
    per = ATLAS // CELL
    img = np.zeros((ATLAS, ATLAS, 3), np.uint8)
    for c, i in cell_of.items():
        y, x = divmod(i, per)
        img[y * CELL:(y + 1) * CELL, x * CELL:(x + 1) * CELL] = c
    Image.fromarray(img).save(os.path.join(OUT, "palette.png"), optimize=True)
    pack = {}
    meta = {"cell": CELL, "atlas": ATLAS, "named": {k: cell_of[tuple(v)] for k, v in NAMED.items()}, "assets": {}}
    for nm, V, F, cols in sets:
        pack[nm + "__V"] = np.round(V * 100).astype(np.int16)
        pack[nm + "__F"] = F.astype(np.uint16)
        pack[nm + "__cell"] = np.array([cell_of[tuple(c)] for c in cols], np.uint16)
        ext = V.max(0) - V.min(0)
        meta["assets"][nm] = {"tris": int(len(F)), "size": [round(float(e), 2) for e in ext]}
    np.savez_compressed(os.path.join(OUT, "props.npz"), **pack)
    json.dump(meta, open(os.path.join(OUT, "props.json"), "w"), indent=1)
    tot = sum(m["tris"] for m in meta["assets"].values())
    print(f"{len(sets)} modeles, {tot} triangles au total, {len(allc)} couleurs dans la palette, "
          f"props.npz = {os.path.getsize(os.path.join(OUT, 'props.npz')) / 1024:.0f} Ko, palette.png = {os.path.getsize(os.path.join(OUT, 'palette.png')) / 1024:.1f} Ko")


if __name__ == "__main__":
    main()
