#!/usr/bin/env python3
"""Textures des commerces et des stations-service (procedurales, sans reseau, libres de droits).

Fichiers produits dans le dossier de textures (jpg) :
  cm_devanture   atlas 4 x 2 (cases de 512) : epicerie, bazar, pharmacie, boulangerie, grossiste (rideau ouvert), quincaillerie,
                 mobile money, hotely. Chaque case = facade de boutique avec vitrine, etageres garnies, porte, enseigne vierge.
  cm_vitrine     vitrine large de la boutique de station-service (frigo a boissons, etageres, comptoir, porte vitree)
  cm_auvent_blanc  dessous / bandeau blanc de l'auvent avec tubes lumineux (raccordable, 4 m)
  cm_dalle       dalle de beton de la piste (joints, taches d'huile, traces de pneus) (raccordable, 4 m)
  cm_bordure     bordure peinte rouge et blanc (raccordable, 2 m = 4 segments)
  cm_divers      atlas 4 x 4 (cases de 256) : produits (tomates, carottes, feuilles, mais, riz, manioc, fruits, haricots),
                 caisse en bois, caisse plastique rouge, bouchons de bouteilles, sac de riz, toile rayee bleue / rouge, sac de farine, bidon jaune
  cm_gens        palette des personnages (peaux, vetements, cheveux, lamba) : atlas 8 x 8 de couleurs unies legerement bruitees
  cm_jaune       jaune de securite (bornes, marquage)
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter

from tex_houses import fbm, bevel, glass, shade_, save


def _noise(rng, size, cycles):
    return fbm(rng, size, cycles, 3)


def _speckle(img, rng, amp=10):
    a = np.asarray(img, float)
    n = (rng.random(a.shape[:2]) - 0.5) * amp
    return Image.fromarray(np.clip(a + n[..., None], 0, 255).astype(np.uint8))


# ----------------------------------------------------------------------------- marchandises dessinees
PACK = [(206, 52, 42), (236, 186, 40), (46, 118, 176), (60, 140, 72), (240, 238, 230), (222, 120, 40), (150, 60, 120), (34, 34, 38),
        (180, 36, 60), (40, 160, 160)]


def goods(d, box, rng, kind="packs", rows=1):
    """Remplit un rayon (x0, y0, x1, y1) de marchandises (le bas du rayon = y1)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    h = y1 - y0
    x = x0 + 2
    while x < x1 - 4:
        c = PACK[int(rng.integers(len(PACK)))]
        t = kind if kind != "mix" else ("packs", "bottles", "cans", "boxes")[int(rng.integers(4))]
        if t == "packs":                                  # sachets / paquets : rectangles avec bandeau et logo
            w = int(rng.integers(max(8, h // 5), max(10, h // 3)))
            ph = int(h * rng.uniform(0.55, 0.9))
            d.rectangle([x, y1 - ph, x + w, y1], fill=c, outline=shade_(c, 0.55))
            d.rectangle([x + 2, y1 - ph * 0.62, x + w - 2, y1 - ph * 0.38], fill=(250, 244, 226))
            d.ellipse([x + w * 0.3, y1 - ph * 0.9, x + w * 0.7, y1 - ph * 0.7], fill=shade_(c, 1.25))
        elif t == "bottles":                              # bouteilles : corps + goulot + bouchon
            w = max(6, h // 6)
            bh = int(h * rng.uniform(0.7, 0.95))
            bc = (c[0] // 2 + 90, c[1] // 2 + 70, c[2] // 2 + 50) if rng.random() < 0.5 else c
            d.rounded_rectangle([x, y1 - bh * 0.7, x + w, y1], radius=3, fill=bc, outline=shade_(bc, 0.5))
            d.rectangle([x + w * 0.35, y1 - bh, x + w * 0.65, y1 - bh * 0.68], fill=bc, outline=shade_(bc, 0.5))
            d.rectangle([x + w * 0.3, y1 - bh - 3, x + w * 0.7, y1 - bh], fill=(200, 40, 40))
            d.rectangle([x + 1, y1 - bh * 0.5, x + w - 1, y1 - bh * 0.25], fill=(250, 244, 226))
            w += 1
        elif t == "cans":
            w = max(7, h // 6)
            ch = int(h * 0.42)
            for k in range(max(1, int(h * 0.9 // max(ch, 1)))):
                cc = PACK[int(rng.integers(len(PACK)))]
                d.rectangle([x, y1 - ch * (k + 1), x + w, y1 - ch * k - 1], fill=cc, outline=shade_(cc, 0.5))
                d.line([x + 1, y1 - ch * (k + 1) + 3, x + w - 1, y1 - ch * (k + 1) + 3], fill=(220, 220, 224))
        else:                                             # cartons
            w = int(rng.integers(max(10, h // 3), max(12, h // 2)))
            bh = int(h * rng.uniform(0.4, 0.8))
            d.rectangle([x, y1 - bh, x + w, y1], fill=(188, 148, 98), outline=(110, 82, 52))
            d.line([x, y1 - bh * 0.55, x + w, y1 - bh * 0.55], fill=(150, 112, 70), width=2)
        x += w + int(rng.integers(1, 5))


def shelf_unit(d, box, rng, rows=4, kind="mix", frame=(120, 84, 52)):
    x0, y0, x1, y1 = [int(v) for v in box]
    d.rectangle([x0, y0, x1, y1], fill=(36, 30, 28))
    rh = (y1 - y0) // rows
    for r in range(rows):
        top = y0 + r * rh
        goods(d, (x0 + 3, top + 3, x1 - 3, top + rh - 6), rng, kind)
        d.rectangle([x0, top + rh - 6, x1, top + rh - 1], fill=frame)
        d.line([x0, top + rh - 6, x1, top + rh - 6], fill=shade_(frame, 1.3), width=1)
    d.rectangle([x0, y0, x0 + 4, y1], fill=frame)
    d.rectangle([x1 - 4, y0, x1, y1], fill=frame)


def storefront(W, H, kind, rng):
    """Facade de boutique vue de face : enduit, linteau avec bande d'enseigne vierge, vitrine garnie, porte, appui de fenetre."""
    wallc = [(232, 214, 168), (214, 150, 128), (236, 232, 220), (164, 196, 170), (210, 190, 120), (200, 160, 110), (190, 210, 222), (226, 190, 120)][kind % 8]
    im = Image.new("RGB", (W, H), wallc)
    d = ImageDraw.Draw(im)
    nz = (_noise(rng, 512, 40)[:H, :W] - 0.5) * 36
    im = Image.fromarray(np.clip(np.asarray(im, float) + nz[..., None], 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    # bandeau d'enseigne (laisse jaune pale : l'enseigne vraie est ajoutee en 3D) + ombre du linteau
    band = int(H * 0.2)
    d.rectangle([0, 0, W, band], fill=shade_(wallc, 0.9))
    d.rectangle([0, band, W, band + 8], fill=shade_(wallc, 0.55))
    wb = (int(W * 0.06), band + 22, int(W * 0.66), int(H * 0.84))      # vitrine
    door = (int(W * 0.70), band + 14, int(W * 0.95), H - 4)             # porte
    frame = [(124, 76, 44), (50, 108, 120), (210, 208, 200), (92, 56, 36), (60, 100, 70), (180, 40, 36), (60, 76, 120), (90, 80, 70)][kind % 8]
    # vitrine : cadre, verre, etageres garnies
    bevel(d, [wb[0] - 10, wb[1] - 10, wb[2] + 10, wb[3] + 10], frame, 8)
    th = ["mix", "mix", "boxes", "packs", "boxes", "boxes", "packs", "bottles"][kind % 8]
    if kind == 0:                                              # epicerie : 4 etageres de produits varies
        shelf_unit(d, wb, rng, 4, "mix")
    elif kind == 1:                                            # bazar / vetements : tissus suspendus + chaussures
        d.rectangle(wb, fill=(54, 46, 44))
        for i in range(7):
            x = wb[0] + 8 + i * (wb[2] - wb[0] - 16) // 7
            cc = [(196, 52, 60), (240, 200, 60), (50, 120, 176), (70, 150, 90), (230, 230, 226), (150, 70, 130), (230, 130, 50)][i % 7]
            d.line([x, wb[1], x, wb[1] + 14], fill=(200, 200, 200), width=2)
            d.polygon([(x - 24, wb[1] + 14), (x + 24, wb[1] + 14), (x + 30, wb[1] + 130), (x - 30, wb[1] + 130)], fill=cc, outline=shade_(cc, 0.6))
        for i in range(8):
            x = wb[0] + 14 + i * (wb[2] - wb[0] - 28) // 8
            d.rounded_rectangle([x, wb[3] - 40, x + 30, wb[3] - 12], radius=6, fill=PACK[(i * 3) % len(PACK)])
    elif kind == 2:                                            # pharmacie : etageres blanches de boites + croix verte
        d.rectangle(wb, fill=(240, 244, 240))
        shelf_unit(d, (wb[0] + 6, wb[1] + 6, wb[2] - 6, wb[3] - 6), rng, 4, "boxes", frame=(220, 224, 220))
        cx, cy = (wb[0] + wb[2]) // 2, wb[1] + 40
        d.rectangle([cx - 8, cy - 30, cx + 8, cy + 30], fill=(40, 160, 80))
        d.rectangle([cx - 30, cy - 8, cx + 30, cy + 8], fill=(40, 160, 80))
    elif kind == 3:                                            # boulangerie : vitrine a pains
        d.rectangle(wb, fill=(70, 46, 30))
        for r in range(3):
            y = wb[1] + 20 + r * ((wb[3] - wb[1] - 30) // 3)
            for i in range(9):
                x = wb[0] + 12 + i * (wb[2] - wb[0] - 24) // 9
                d.ellipse([x, y + 8, x + 40, y + 36], fill=(206 + int(rng.integers(-20, 20)), 148 + int(rng.integers(-18, 18)), 70), outline=(130, 84, 36))
                d.arc([x + 6, y + 12, x + 34, y + 30], 200, 340, fill=(240, 200, 120), width=2)
            d.rectangle([wb[0], y + 44, wb[2], y + 50], fill=(200, 200, 204))
    elif kind == 4:                                            # grossiste : rideau releve, sacs de 50 kg empiles a l'interieur
        wb = (int(W * 0.05), band + 18, int(W * 0.95), H - 6)
        d.rectangle([wb[0] - 8, wb[1] - 8, wb[2] + 8, wb[3] + 8], fill=(86, 90, 94))
        d.rectangle(wb, fill=(34, 30, 28))
        for r in range(5):
            y = wb[3] - (r + 1) * 56
            n_ = 6 - (r // 2)
            for i in range(n_):
                x = wb[0] + 14 + i * (wb[2] - wb[0] - 28) // 6
                sc = [(236, 232, 220), (226, 216, 190), (210, 196, 170), (90, 120, 190)][int(rng.integers(0, 4))]
                d.rounded_rectangle([x, y, x + 62, y + 52], radius=8, fill=sc, outline=shade_(sc, 0.6))
                d.rectangle([x + 10, y + 16, x + 52, y + 34], fill=(200, 50, 40) if rng.random() < 0.5 else (40, 110, 170))
        d.rectangle([wb[0], wb[1], wb[2], wb[1] + 34], fill=(120, 124, 128))          # rideau enroule en haut
        for y in range(wb[1] + 2, wb[1] + 34, 8):
            d.line([wb[0], y, wb[2], y], fill=(86, 90, 94), width=2)
        door = (W, H, W, H)
    elif kind == 5:                                            # quincaillerie : seaux, tuyaux, outils
        d.rectangle(wb, fill=(44, 40, 38))
        for i in range(6):
            x = wb[0] + 10 + i * (wb[2] - wb[0] - 20) // 6
            cc = [(220, 60, 40), (40, 110, 190), (230, 190, 40), (60, 150, 80)][i % 4]
            d.polygon([(x, wb[3] - 70), (x + 42, wb[3] - 70), (x + 36, wb[3] - 14), (x + 6, wb[3] - 14)], fill=cc, outline=shade_(cc, 0.5))
        for i in range(8):
            x = wb[0] + 16 + i * (wb[2] - wb[0] - 32) // 8
            d.line([x, wb[1] + 12, x, wb[1] + 120], fill=(180, 180, 186), width=3)
            d.rectangle([x - 6, wb[1] + 112, x + 6, wb[1] + 150], fill=(190, 70, 40))
    elif kind == 6:                                            # mobile money / recharge : comptoir a grille
        d.rectangle(wb, fill=(58, 60, 64))
        for x in range(wb[0] + 8, wb[2], 16):
            d.line([x, wb[1], x, wb[3]], fill=(150, 154, 158), width=3)
        d.rectangle([wb[0], wb[3] - 40, wb[2], wb[3]], fill=(180, 140, 90))
        for i in range(5):
            x = wb[0] + 20 + i * (wb[2] - wb[0] - 40) // 5
            d.rectangle([x, wb[1] + 20, x + 50, wb[1] + 62], fill=PACK[i * 2 % len(PACK)])
    else:                                                      # hotely : comptoir vitre + salle sombre avec tables
        d.rectangle(wb, fill=(50, 38, 30))
        for i in range(3):
            x = wb[0] + 40 + i * 120
            d.ellipse([x, wb[3] - 62, x + 60, wb[3] - 38], fill=(150, 100, 60))
            d.line([x + 30, wb[3] - 40, x + 30, wb[3] - 6], fill=(110, 76, 44), width=5)
        d.rectangle([wb[0] + 6, wb[1] + 12, wb[0] + 170, wb[1] + 92], fill=(20, 24, 24))
        d.text((wb[0] + 14, wb[1] + 22), "MENU", fill=(240, 240, 220))
        for i in range(4):
            d.line([wb[0] + 14, wb[1] + 44 + i * 12, wb[0] + 150, wb[1] + 44 + i * 12], fill=(200, 210, 190), width=2)
    if kind != 4:
        # reflets sur le verre
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        do = ImageDraw.Draw(ov)
        do.polygon([(wb[0] + 30, wb[3]), (wb[0] + 120, wb[1]), (wb[0] + 170, wb[1]), (wb[0] + 80, wb[3])], fill=(255, 255, 255, 46))
        do.polygon([(wb[0] + 210, wb[3]), (wb[0] + 270, wb[1]), (wb[0] + 290, wb[1]), (wb[0] + 230, wb[3])], fill=(255, 255, 255, 30))
        im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
        d = ImageDraw.Draw(im)
        # montant central
        d.rectangle([(wb[0] + wb[2]) // 2 - 4, wb[1], (wb[0] + wb[2]) // 2 + 4, wb[3]], fill=frame)
        # appui + porte
        d.rectangle([wb[0] - 14, wb[3] + 10, wb[2] + 14, wb[3] + 22], fill=(188, 184, 174))
        bevel(d, list(door), frame, 8)
        d.rectangle([door[0] + 12, door[1] + 14, door[2] - 12, door[1] + int((door[3] - door[1]) * 0.62)], fill=(36, 44, 52))
        d.polygon([(door[0] + 20, door[1] + 14 + int((door[3] - door[1]) * 0.6)), (door[0] + 40, door[1] + 14),
                   (door[0] + 58, door[1] + 14), (door[0] + 38, door[1] + 14 + int((door[3] - door[1]) * 0.6))], fill=(64, 80, 92))
        d.rectangle([door[0] + 12, door[1] + int((door[3] - door[1]) * 0.66), door[2] - 12, door[3] - 14], fill=shade_(frame, 0.82))
        d.ellipse([door[2] - 26, door[1] + int((door[3] - door[1]) * 0.55), door[2] - 14, door[1] + int((door[3] - door[1]) * 0.55) + 12], fill=(210, 176, 90))
        d.rectangle([door[0] + 24, door[1] + 22, door[0] + 90, door[1] + 40], fill=(250, 246, 226))
        d.text((door[0] + 30, door[1] + 26), "OUVERT", fill=(190, 30, 36))
    # seuil / soubassement
    d.rectangle([0, H - 14, W, H], fill=(120, 116, 108))
    return im


def devanture(out, rng):
    A = Image.new("RGB", (2048, 1024), (200, 190, 170))
    for k in range(8):
        im = storefront(512, 512, k, rng)
        A.paste(im, ((k % 4) * 512, (k // 4) * 512))
    A.save(f"{out}/cm_devanture.jpg", quality=90, optimize=True)


def vitrine(out, rng):
    """Boutique de station-service : 1024 x 512. Frigo a boissons a gauche, etageres au centre, caisse, porte vitree a droite."""
    W, H = 1024, 512
    im = Image.new("RGB", (W, H), (236, 234, 226))
    nz = (_noise(rng, 512, 30)[:, :] - 0.5) * 22
    nz = np.concatenate([nz, nz], 1)[:H, :W]
    im = Image.fromarray(np.clip(np.asarray(im, float) + nz[..., None], 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 70], fill=(196, 58, 38))                       # bandeau rouge
    d.rectangle([0, 70, W, 78], fill=(130, 34, 24))
    g = (30, 96, 620, 470)                                                # grande baie
    d.rectangle([g[0] - 12, g[1] - 12, g[2] + 12, g[3] + 12], fill=(96, 98, 104))
    d.rectangle(g, fill=(30, 34, 40))
    fr = (g[0] + 10, g[1] + 10, g[0] + 190, g[3] - 10)                  # frigo
    d.rectangle(fr, fill=(210, 226, 236))
    for r in range(4):
        y = fr[1] + 8 + r * 88
        for i in range(6):
            c = PACK[int(rng.integers(len(PACK)))]
            x = fr[0] + 8 + i * 28
            d.rounded_rectangle([x, y + 18, x + 20, y + 80], radius=5, fill=c)
            d.rectangle([x + 6, y + 10, x + 14, y + 20], fill=(210, 40, 40))
        d.line([fr[0], y + 84, fr[2], y + 84], fill=(150, 160, 170), width=3)
    shelf_unit(d, (fr[2] + 14, g[1] + 10, g[2] - 10, g[3] - 70), rng, 4, "mix")
    d.rectangle([fr[2] + 14, g[3] - 66, g[2] - 10, g[3] - 10], fill=(170, 130, 86))   # comptoir
    d.rectangle([fr[2] + 40, g[3] - 100, fr[2] + 100, g[3] - 66], fill=(60, 64, 70))  # caisse
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    do = ImageDraw.Draw(ov)
    do.polygon([(g[0] + 60, g[3]), (g[0] + 180, g[1]), (g[0] + 250, g[1]), (g[0] + 130, g[3])], fill=(255, 255, 255, 44))
    do.polygon([(g[0] + 330, g[3]), (g[0] + 430, g[1]), (g[0] + 450, g[1]), (g[0] + 350, g[3])], fill=(255, 255, 255, 28))
    im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
    d = ImageDraw.Draw(im)
    for x in (g[0] + 195, g[0] + 420):
        d.rectangle([x - 5, g[1], x + 5, g[3]], fill=(96, 98, 104))
    dr = (660, 96, 990, 480)                                              # porte vitree double
    d.rectangle([dr[0] - 12, dr[1] - 12, dr[2] + 12, dr[3] + 12], fill=(96, 98, 104))
    glass(d, (dr[0], dr[1], dr[2], dr[3]))
    d.rectangle([(dr[0] + dr[2]) // 2 - 6, dr[1], (dr[0] + dr[2]) // 2 + 6, dr[3]], fill=(96, 98, 104))
    d.rectangle([dr[0] + 12, dr[3] - 70, dr[2] - 12, dr[3]], fill=(120, 124, 130))
    d.rectangle([dr[0] + 120, dr[1] + 160, dr[0] + 128, dr[1] + 230], fill=(200, 200, 204))
    d.rectangle([dr[2] - 128, dr[1] + 160, dr[2] - 120, dr[1] + 230], fill=(200, 200, 204))
    d.rectangle([dr[0] + 50, dr[1] + 30, dr[2] - 50, dr[1] + 64], fill=(250, 246, 226))
    d.text((dr[0] + 120, dr[1] + 40), "OUVERT 24H/24", fill=(190, 30, 36))
    d.rectangle([0, H - 22, W, H], fill=(130, 126, 118))
    im.save(f"{out}/cm_vitrine.jpg", quality=90, optimize=True)


# ----------------------------------------------------------------------------- station : auvent, dalle, bordure
def auvent(out, rng):
    S = 512
    a = np.full((S, S, 3), (236, 236, 232), float)
    a += (_noise(rng, S, 50) - 0.5)[..., None] * 14
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for k in (0, 1, 2, 3):                                               # joints de panneaux tous les metres (tuile = 4 m)
        d.line([k * 128, 0, k * 128, S], fill=(198, 198, 196), width=2)
        d.line([0, k * 128, S, k * 128], fill=(198, 198, 196), width=2)
    for y in (64, 192, 320, 448):                                        # tubes lumineux
        d.rounded_rectangle([40, y - 6, S - 40, y + 6], radius=5, fill=(255, 255, 246), outline=(210, 210, 200))
    im.save(f"{out}/cm_auvent_blanc.jpg", quality=90)


def dalle(out, rng):
    S = 512
    n = _noise(rng, S, 30)
    base = np.full((S, S, 3), (172, 170, 164), float) * (0.9 + 0.2 * n)[..., None]
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for k in (0, 1):                                                     # joints de dilatation tous les 2 m (tuile = 4 m)
        d.line([k * 256, 0, k * 256, S], fill=(110, 108, 104), width=3)
        d.line([0, k * 256, S, k * 256], fill=(110, 108, 104), width=3)
    a = np.asarray(im, float)
    st = gaussian_filter(rng.random((S, S)), 14, mode="wrap")
    st = (st - st.min()) / (st.max() - st.min() + 1e-9)
    stain = np.clip((st - 0.62) * 5.0, 0, 1)                             # taches d'huile / gasoil
    a = a * (1 - 0.55 * stain)[..., None] + np.array([46, 44, 50]) * (0.55 * stain)[..., None]
    for _ in range(2):                                                   # traces de pneus
        x = int(rng.integers(40, S - 40))
        a[:, x:x + 22] *= 0.9
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(f"{out}/cm_dalle.jpg", quality=90)


def bordure(out, rng):
    im = Image.new("RGB", (256, 128), (236, 234, 228))
    d = ImageDraw.Draw(im)
    for k in range(4):
        d.rectangle([k * 64, 0, k * 64 + 31, 128], fill=(200, 44, 36))
    a = np.asarray(im, float) + (rng.random((128, 256)) - 0.5)[..., None] * 18
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(f"{out}/cm_bordure.jpg", quality=90)


# ----------------------------------------------------------------------------- atlas de petits objets
def divers(out, rng):
    C = 256
    A = Image.new("RGB", (1024, 1024), (128, 128, 128))

    def put(col, row, im):
        A.paste(im.resize((C, C), Image.LANCZOS), (col * C, row * C))

    def pile(bg, items, n=160, rad=(7, 13)):
        im = Image.new("RGB", (C, C), bg)
        d = ImageDraw.Draw(im)
        for _ in range(n):
            x, y = int(rng.integers(0, C)), int(rng.integers(0, C))
            r = int(rng.integers(*rad))
            c = items[int(rng.integers(len(items)))]
            d.ellipse([x - r, y - r, x + r, y + r], fill=c, outline=shade_(c, 0.6))
            d.ellipse([x - r // 2, y - r // 2 - 2, x, y - r // 4], fill=shade_(c, 1.35))
        return im

    put(0, 0, pile((60, 90, 40), [(206, 44, 36), (222, 60, 40), (190, 34, 30)]))                         # tomates
    im = Image.new("RGB", (C, C), (80, 60, 40))
    d = ImageDraw.Draw(im)
    for _ in range(70):
        x, y = int(rng.integers(0, C)), int(rng.integers(0, C))
        d.line([x, y, x + int(rng.integers(-40, 40)), y + int(rng.integers(30, 70))], fill=(232, 118, 30), width=int(rng.integers(8, 14)))
    put(1, 0, im)                                                                                       # carottes
    im = Image.new("RGB", (C, C), (40, 90, 40))
    d = ImageDraw.Draw(im)
    for _ in range(140):
        x, y = int(rng.integers(0, C)), int(rng.integers(0, C))
        c = (50 + int(rng.integers(0, 50)), 120 + int(rng.integers(0, 60)), 50)
        d.ellipse([x - 22, y - 10, x + 22, y + 10], fill=c, outline=shade_(c, 0.6))
    put(2, 0, im)                                                                                       # feuilles / brèdes
    put(3, 0, pile((196, 150, 40), [(236, 200, 60), (226, 184, 50), (246, 214, 90)], 240, (4, 8)))   # maïs
    put(0, 1, pile((226, 224, 214), [(244, 242, 232), (232, 228, 214), (250, 248, 240)], 500, (2, 4)))  # riz
    put(1, 1, pile((140, 104, 72), [(168, 128, 90), (150, 112, 76), (190, 150, 106)], 90, (9, 16)))     # manioc
    put(2, 1, pile((110, 80, 40), [(240, 170, 40), (230, 130, 30), (240, 200, 60), (150, 190, 60)], 120, (9, 15)))   # fruits
    put(3, 1, pile((60, 40, 30), [(110, 60, 40), (150, 80, 50), (90, 50, 36)], 380, (3, 6)))           # haricots
    # caisse en bois (lattes) cote
    im = Image.new("RGB", (C, C), (150, 110, 70))
    d = ImageDraw.Draw(im)
    for k in range(5):
        y = k * 51
        d.rectangle([0, y + 3, C, y + 46], fill=(172 + int(rng.integers(-14, 14)), 128 + int(rng.integers(-12, 12)), 82), outline=(100, 70, 44))
    d.rectangle([0, 0, 16, C], fill=(120, 86, 54))
    d.rectangle([C - 16, 0, C, C], fill=(120, 86, 54))
    put(0, 2, im)
    # casier plastique rouge (cote)
    im = Image.new("RGB", (C, C), (196, 40, 34))
    d = ImageDraw.Draw(im)
    for k in range(8):
        d.rectangle([k * 32 + 4, 40, k * 32 + 26, C - 40], fill=(170, 28, 26))
    d.rectangle([0, 0, C, 26], fill=(220, 60, 50))
    d.rectangle([0, C - 26, C, C], fill=(150, 24, 22))
    put(1, 2, im)
    # bouchons de bouteilles (dessus du casier)
    im = Image.new("RGB", (C, C), (150, 28, 26))
    d = ImageDraw.Draw(im)
    for i in range(6):
        for j in range(6):
            c = [(220, 40, 40), (240, 240, 230), (40, 150, 70), (240, 190, 40)][int(rng.integers(4))]
            x, y = 16 + i * 40, 16 + j * 40
            d.ellipse([x, y, x + 32, y + 32], fill=c, outline=shade_(c, 0.5))
    put(2, 2, im)
    # sac de riz 50 kg (blanc tisse + bandeau imprimé)
    im = Image.new("RGB", (C, C), (238, 236, 226))
    d = ImageDraw.Draw(im)
    for k in range(0, C, 4):
        d.line([k, 0, k, C], fill=(222, 220, 208), width=1)
        d.line([0, k, C, k], fill=(226, 224, 212), width=1)
    d.rectangle([20, 70, C - 20, 190], fill=(206, 46, 40))
    d.rectangle([30, 80, C - 30, 180], outline=(250, 240, 220), width=3)
    d.text((80, 112), "RIZ 50KG", fill=(250, 244, 226))
    put(3, 2, im)
    # toile rayee bleu / blanc, toile rouge / jaune
    im = Image.new("RGB", (C, C), (240, 240, 236))
    d = ImageDraw.Draw(im)
    for k in range(0, C, 64):
        d.rectangle([k, 0, k + 31, C], fill=(30, 90, 170))
    put(0, 3, im)
    im = Image.new("RGB", (C, C), (238, 196, 50))
    d = ImageDraw.Draw(im)
    for k in range(0, C, 64):
        d.rectangle([k, 0, k + 31, C], fill=(196, 40, 36))
    put(1, 3, im)
    # sac de farine bleu / bidon jaune
    im = Image.new("RGB", (C, C), (70, 110, 190))
    d = ImageDraw.Draw(im)
    d.rectangle([24, 80, C - 24, 176], fill=(240, 240, 232))
    d.text((70, 118), "FARINE", fill=(30, 70, 140))
    put(2, 3, im)
    im = Image.new("RGB", (C, C), (236, 196, 40))
    d = ImageDraw.Draw(im)
    for k in range(4):
        d.rectangle([0, 30 + k * 60, C, 40 + k * 60], fill=(214, 172, 30))
    put(3, 3, im)
    a = np.asarray(A, float)
    a += (rng.random(a.shape[:2]) - 0.5)[..., None] * 10
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(f"{out}/cm_divers.jpg", quality=90, optimize=True)


# ----------------------------------------------------------------------------- personnages
SKIN = [(122, 82, 58), (142, 98, 68), (104, 68, 48), (160, 112, 78), (176, 128, 92), (92, 58, 40), (150, 104, 70), (134, 90, 62)]
SHIRT = [(206, 52, 42), (46, 118, 176), (240, 240, 232), (60, 140, 72), (236, 186, 40), (34, 34, 38), (150, 60, 120), (230, 120, 40)]
SHIRT2 = [(150, 150, 154), (190, 160, 120), (70, 76, 110), (176, 36, 60), (40, 150, 150), (120, 80, 50), (250, 200, 210), (90, 110, 60)]
TROUS = [(50, 56, 80), (34, 34, 40), (90, 80, 60), (70, 90, 120), (120, 110, 96), (60, 60, 66), (100, 60, 50), (40, 70, 60)]
HAIR = [(20, 16, 14), (30, 22, 18), (44, 32, 24), (110, 100, 90), (20, 16, 14), (60, 40, 30), (230, 220, 200), (28, 20, 16)]
LAMBA = [(214, 70, 60), (240, 190, 50), (50, 150, 110), (40, 100, 180), (200, 60, 140), (240, 130, 40), (90, 60, 160), (60, 170, 200)]
VEST = [(240, 120, 20), (240, 120, 20), (250, 220, 30), (200, 40, 36), (46, 118, 176), (240, 240, 232), (60, 140, 72), (34, 34, 38)]
SHOES = [(30, 26, 24), (60, 40, 30), (220, 220, 216), (40, 60, 120), (100, 70, 50), (24, 24, 28), (170, 40, 40), (90, 90, 94)]


def gens(out, rng):
    """Palette des personnages : chaque case 32 x 32 est une couleur. Ligne 0 peaux, 1 t-shirts, 2 chemises, 3 pantalons, 4 cheveux,
    5 lamba (tissus vifs), 6 gilets, 7 chaussures."""
    rows = [SKIN, SHIRT, SHIRT2, TROUS, HAIR, LAMBA, VEST, SHOES]
    im = np.zeros((256, 256, 3), float)
    for r, row in enumerate(rows):
        for c, col in enumerate(row):
            im[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32] = col
    im += (rng.random((256, 256)) - 0.5)[..., None] * 6
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(f"{out}/cm_gens.jpg", quality=95)


def build(out, seed=77):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    devanture(out, rng)
    vitrine(out, rng)
    auvent(out, rng)
    dalle(out, rng)
    bordure(out, rng)
    divers(out, rng)
    gens(out, rng)
    Image.new("RGB", (16, 16), (240, 200, 30)).save(f"{out}/cm_jaune.jpg", quality=92)
    print("[textures commerce] vitrines garnies, station, produits, sacs, personnages", flush=True)


if __name__ == "__main__":
    import sys
    build(sys.argv[1] if len(sys.argv) > 1 else "work/tex")
