#!/usr/bin/env python3
"""Stations-service, epiceries, grossistes, hotely et etals de marche detailles (formes 3D, comme extras.py).

Toutes les fonctions renvoient {materiau: [(V, UV, F), ...]} dans le repere de la carte (x = est, y = nord, z = altitude).

Repere local d'un batiment : `ang` = direction de l'axe `a` (le long de la facade), `b` = perpendiculaire.
FACE AVANT = +b (celle qui regarde la route). Les textures sont donc orientees pour qu'un client placé du cote +b
les voie à l'endroit.

Materiaux utilises (textures dans scripts/tex_commerce.py et scripts/tex_houses.py) :
  cm_devanture, cm_vitrine, cm_auvent_blanc, cm_dalle, cm_bordure, cm_divers, cm_jaune  + materiaux existants (wall_*, roof_*, beton,
  bois, ouvertures#d, jovena_*, road_main, plaque_egout, ligne, cable, pole, bache).
"""
import math
import numpy as np
import extras as ex3d

# type de collision par materiau (make_geometry : KIND.setdefault)
KIND_HINT = {
    "cm_devanture#d": "DETAIL", "cm_vitrine": "DETAIL", "cm_divers": "DETAIL", "cm_bordure": "DETAIL", "cm_bordure#s": "SOLID",
    "cm_auvent_blanc": "SOLID", "cm_dalle": "GND", "cm_jaune": "DETAIL", "cm_gens": "DECOR", "cable": "DETAIL", "ligne": "DETAIL",
    "plaque_egout": "DETAIL", "ouvertures#d": "DETAIL", "road_main": "GND",
}
DEV_MAT = "cm_devanture"
DIV_MAT = "cm_divers"
VIT_MAT = "cm_vitrine"


def _cell(col, row, cols, rows, e=0.004):
    return (col / cols + e, 1 - (row + 1) / rows + e, (col + 1) / cols - e, 1 - row / rows - e)


def dev_cell(k):
    """Case k (0..7) de l'atlas cm_devanture : epicerie, bazar, pharmacie, boulangerie, grossiste, quincaillerie, mobile money, hotely."""
    return _cell(k % 4, k // 4, 4, 2)


def div_cell(col, row):
    return _cell(col, row, 4, 4)


# cases de cm_divers
TOMATE, CAROTTE, FEUILLE, MAIS, RIZ, MANIOC, FRUIT, HARICOT = [div_cell(i % 4, i // 4) for i in range(8)]
CAISSE_BOIS, CASIER, BOUCHONS, SAC_RIZ, TOILE_BLEUE, TOILE_ROUGE, SAC_FARINE, BIDON = [div_cell(i % 4, 2 + i // 4) for i in range(8)]
PRODUITS = [TOMATE, CAROTTE, FEUILLE, MAIS, RIZ, MANIOC, FRUIT, HARICOT]

# cases de la texture des fenetres / portes de houses.py (atlas ouvertures 4 x 4)
OUV = "ouvertures#d"


def _ouv(col, row):
    return _cell(col, row, 4, 4)


OUV_WIN = [_ouv(i, 0) for i in range(4)]
OUV_DOOR = [_ouv(i, 2) for i in range(4)]
OUV_ROLLER = _ouv(0, 3)


class Frame:
    """Repere local : origine (x, y, z), `a` le long de la facade, `b` vers l'avant."""

    def __init__(self, x, y, z, ang):
        self.x, self.y, self.z, self.ang = x, y, z, ang
        self.ax = np.array([math.cos(ang), math.sin(ang)])
        self.bx = np.array([-self.ax[1], self.ax[0]])

    def at(self, a, b):
        return self.x + self.ax[0] * a + self.bx[0] * b, self.y + self.ax[1] * a + self.bx[1] * b

    def p3(self, a, b, h):
        px, py = self.at(a, b)
        return [px, py, self.z + h]


def _cbox(cx, cy, z0, ang, ha, hb, h, uv_side, uv_top=None, bottom=False):
    """Boite dont chaque face est etiree sur une case de l'atlas (uv_side) ; le dessus peut avoir une autre case."""
    ax = np.array([math.cos(ang), math.sin(ang)])
    bx = np.array([-ax[1], ax[0]])
    c = np.array([cx, cy])
    cor = [c - ax * ha - bx * hb, c + ax * ha - bx * hb, c + ax * ha + bx * hb, c - ax * ha + bx * hb]
    u0, v0, u1, v1 = uv_side
    V, UV, F = [], [], []
    for k in range(4):
        p0, p1 = cor[k], cor[(k + 1) % 4]
        b = len(V)
        V += [[p0[0], p0[1], z0], [p1[0], p1[1], z0], [p1[0], p1[1], z0 + h], [p0[0], p0[1], z0 + h]]
        UV += [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
        F += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    ut = uv_top or uv_side
    b = len(V)
    for q, (uu, vv) in zip(cor, ((ut[0], ut[1]), (ut[2], ut[1]), (ut[2], ut[3]), (ut[0], ut[3]))):
        V.append([q[0], q[1], z0 + h])
        UV.append([uu, vv])
    F += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    if bottom:
        b = len(V)
        for q in cor:
            V.append([q[0], q[1], z0])
            UV.append([ut[0], ut[1]])
        F += [[b, b + 2, b + 1], [b, b + 3, b + 2]]
    return np.array(V, float), np.array(UV, float), np.array(F, int)


def _poly(pts3, uvs):
    """Polygone convexe (4 points) double face."""
    return ex3d.quad2(pts3[0], pts3[1], pts3[2], pts3[3], uv=uvs)


def _lpoly(fr, loc, su, sv, ground=True):
    """Polygone (liste de (a, b, h) locaux, convexe) vu de dessus ; UV = coordonnees LOCALES / (su, sv) : petits nombres, pas de
    derive de precision dans le jeu, et la meme grain que la route (road_main : 1 repetition = 8,4 m x 33,6 m)."""
    V = np.array([fr.p3(a, b, h) for a, b, h in loc], float)
    UV = np.array([[a / su, b / sv] for a, b, h in loc], float)
    F = np.array([[0, i, i + 1] for i in range(1, len(V) - 1)])
    n = np.cross(V[1] - V[0], V[2] - V[0])
    if n[2] < 0:
        F = F[:, [0, 2, 1]]
    return V, UV, F


def _ground_quad(fr, a0, a1, b0, b1, h0, h1):
    return _lpoly(fr, [(a0, b0, h0), (a1, b0, h0), (a1, b1, h1), (a0, b1, h1)], 8.4, 33.6)


def _tile_quad(fr, a0, a1, b0, b1, h, tile=4.0):
    return _lpoly(fr, [(a0, b0, h), (a1, b0, h), (a1, b1, h), (a0, b1, h)], tile, tile)


class Parts(dict):
    def add(self, m, p):
        self.setdefault(m, []).append(p)

    def extend(self, other):
        for m, pl in other.items():
            self.setdefault(m, []).extend(pl)


# ============================================================================ petits objets de commerce
def crate(fr, a, b, h0, ang_off, parts, produce=None, rng=None):
    """Caisse en bois de 0,52 x 0,36 x 0,22 m, garnie de produits (tas colore sur le dessus)."""
    cx, cy = fr.at(a, b)
    ang = fr.ang + ang_off
    z = fr.z + h0
    pr = produce if produce is not None else PRODUITS[int(rng.integers(len(PRODUITS)))] if rng is not None else TOMATE
    parts.add(DIV_MAT, _cbox(cx, cy, z, ang, 0.26, 0.18, 0.2, CAISSE_BOIS, CAISSE_BOIS))
    parts.add(DIV_MAT, _cbox(cx, cy, z + 0.2, ang, 0.23, 0.15, 0.07, pr, pr))


def crate_stack(fr, a, b, rng, parts, cols=3, rows=2, ang_off=0.0):
    for i in range(cols):
        for j in range(rows):
            if j > 0 and rng.random() < 0.25:
                continue
            crate(fr, a + (i - (cols - 1) / 2) * 0.56, b, j * 0.28, ang_off + float(rng.uniform(-0.05, 0.05)), parts, rng=rng)


def soda_stack(fr, a, b, rng, parts, cols=2, rows=3):
    """Casiers de boissons rouges empiles (bouchons visibles sur le dessus)."""
    for i in range(cols):
        for j in range(rows):
            cx, cy = fr.at(a + (i - (cols - 1) / 2) * 0.46, b)
            parts.add(DIV_MAT, _cbox(cx, cy, fr.z + j * 0.3, fr.ang, 0.22, 0.17, 0.3, CASIER, BOUCHONS if j == rows - 1 else CASIER))


def sacks(fr, a, b, rng, parts, n=6, kinds=(SAC_RIZ, SAC_RIZ, SAC_FARINE)):
    """Pile de sacs de riz / farine de 50 kg couches, en pyramide (3 puis 2 puis 1)."""
    k = 0
    for row, cnt in enumerate((3, 2, 1)):
        for i in range(cnt):
            if k >= n:
                return
            uv = kinds[int(rng.integers(len(kinds)))]
            cx, cy = fr.at(a + (i - (cnt - 1) / 2) * 0.76, b + float(rng.uniform(-0.03, 0.03)))
            parts.add(DIV_MAT, ex3d.skin_box(cx, cy, fr.z + row * 0.2, fr.ang + float(rng.uniform(-0.06, 0.06)), 0.38, 0.14, 0.24, big=uv,
                                             plain=(uv[0] + 0.02, uv[1] + 0.02)))
            k += 1


def jerrycans(fr, a, b, rng, parts, n=3):
    for i in range(n):
        cx, cy = fr.at(a + i * 0.3, b)
        parts.add(DIV_MAT, _cbox(cx, cy, fr.z, fr.ang + float(rng.uniform(-0.2, 0.2)), 0.12, 0.09, 0.32, BIDON, BIDON))


def table_chairs(fr, a, b, parts, n_chairs=4):
    cx, cy = fr.at(a, b)
    parts.add("bois", ex3d.box(cx, cy, fr.z + 0.72, fr.ang, 0.45, 0.45, 0.05, 1.0))
    for sa, sb in ((-0.38, -0.38), (0.38, -0.38), (0.38, 0.38), (-0.38, 0.38)):
        px, py = fr.at(a + sa, b + sb)
        parts.add("bois", ex3d.box(px, py, fr.z, fr.ang, 0.03, 0.03, 0.72, 1.0))
    for k, (ca, cb) in enumerate(((0, 0.72), (0, -0.72), (0.72, 0), (-0.72, 0))[:n_chairs]):
        px, py = fr.at(a + ca, b + cb)
        parts.add("bois", ex3d.box(px, py, fr.z + 0.42, fr.ang, 0.2, 0.2, 0.04, 1.0))
        for sa, sb in ((-0.17, -0.17), (0.17, -0.17), (0.17, 0.17), (-0.17, 0.17)):
            qx, qy = fr.at(a + ca + sa, b + cb + sb)
            parts.add("bois", ex3d.box(qx, qy, fr.z, fr.ang, 0.025, 0.025, 0.42, 1.0))
        bk = fr.at(a + ca * 1.3, b + cb * 1.3)
        parts.add("bois", ex3d.box(bk[0], bk[1], fr.z + 0.46, fr.ang, 0.2 if cb else 0.02, 0.02 if cb else 0.2, 0.4, 1.0))


def bench(fr, a, b, parts, length=1.4):
    cx, cy = fr.at(a, b)
    parts.add("bois", ex3d.box(cx, cy, fr.z + 0.42, fr.ang, length / 2, 0.2, 0.05, 1.0))
    for s in (-1, 1):
        px, py = fr.at(a + s * (length / 2 - 0.1), b)
        parts.add("bois", ex3d.box(px, py, fr.z, fr.ang, 0.04, 0.17, 0.42, 1.0))


def tyres(fr, a, b, n, parts):
    for k in range(n):
        px, py = fr.at(a, b)
        parts.add("cable", ex3d.cylinder(px, py, fr.z + k * 0.22, 0.2, 0.34, 0.34, 10))


def drum(fr, a, b, parts, mat="jovena_rouge"):
    px, py = fr.at(a, b)
    parts.add(mat, ex3d.cylinder(px, py, fr.z, 0.88, 0.29, 0.29, 10))


# ============================================================================ epiceries, grossiste, hotely
ROOFS = ["roof_tin", "roof_tin_red", "roof_tin_green", "roof_tin_blue", "roof_tin_rust"]
WALLS = ["wall_ochre", "wall_pink", "wall_white", "wall_green", "wall_blue", "wall_yellow"]


def _facade_panel(fr, a_c, w, b, z0, h, uv, parts, mat=DEV_MAT):
    """Panneau texture plaque sur la face +b (gauche a l'ecran = +a). Pas de face arriere."""
    p0, p1 = fr.p3(a_c + w / 2, b, z0), fr.p3(a_c - w / 2, b, z0)
    p2, p3 = fr.p3(a_c - w / 2, b, z0 + h), fr.p3(a_c + w / 2, b, z0 + h)
    u0, v0, u1, v1 = uv
    V = np.array([p0, p1, p2, p3], float)
    UV = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    n = np.cross(V[1] - V[0], V[2] - V[0])
    if np.dot(n[:2], fr.bx) < 0:
        F = F[:, [0, 2, 1]]
    parts.add(mat, (V, UV, F))


def _side_panel(fr, a, b_c, w, z0, h, uv, parts, mat=OUV, outward=1):
    """Fenetre / porte sur une face laterale (normale = +/- a)."""
    s = 1 if outward > 0 else -1
    p0 = fr.p3(a, b_c - s * w / 2, z0)           # a l'ecran : de la gauche vers la droite en regardant la face de l'exterieur
    p1 = fr.p3(a, b_c + s * w / 2, z0)
    p2 = fr.p3(a, b_c + s * w / 2, z0 + h)
    p3 = fr.p3(a, b_c - s * w / 2, z0 + h)
    u0, v0, u1, v1 = uv
    V = np.array([p0, p1, p2, p3], float)
    UV = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    n = np.cross(V[1] - V[0], V[2] - V[0])
    if np.dot(n[:2], fr.ax * s) < 0:
        F = F[:, [0, 2, 1]]
    parts.add(mat, (V, UV, F))


def _awning(fr, a_c, w, b0, b1, z0, z1, uv, parts, mat=DIV_MAT):
    """Toile rayee inclinee (double face) de b0 (haut, au mur) a b1 (bas, devant)."""
    p0, p1 = fr.p3(a_c - w / 2, b0, z0), fr.p3(a_c + w / 2, b0, z0)
    p2, p3 = fr.p3(a_c + w / 2, b1, z1), fr.p3(a_c - w / 2, b1, z1)
    u0, v0, u1, v1 = uv
    parts.add(mat, ex3d.quad2(p0, p1, p2, p3, uv=((u0, v0), (u1, v0), (u1, v1), (u0, v1))))


def epicerie(x, y, z, ang, rng, sign_mat, sign_uv, wall=None, kind=None, ad=None):
    """Epicerie / bazar / pharmacie / boulangerie de bord de route : batiment 5,4 x 4,4 m, 2 vitrines garnies (textures de marchandises),
    porte, bandeau d'enseigne, toit de tole, varangue avec toile rayee, caisses de legumes, sacs de riz, casiers de boissons, banc.
    `kind` = case de cm_devanture (0 epicerie, 1 bazar, 2 pharmacie, 3 boulangerie, 5 quincaillerie, 6 mobile money)."""
    fr = Frame(x, y, z, ang)
    P = Parts()
    wall = wall or WALLS[int(rng.integers(len(WALLS)))]
    k1 = int(kind) if kind is not None else int(rng.choice([0, 0, 0, 1, 2, 3, 5, 6]))
    k2 = int(rng.choice([0, 1, 3, 5, 6]))
    hh = 3.0
    P.add(wall, ex3d.box(*fr.at(0, 0), z, ang, 2.7, 2.2, hh, 3.0))
    roof = ROOFS[int(rng.integers(len(ROOFS)))]
    P.add(roof, ex3d.box(*fr.at(0, 0.3), z + hh, ang, 3.0, 2.9, 0.16, 2.4))
    for sa in (-1, 1):                                                         # chainages d'angle (beton)
        P.add("beton", ex3d.box(*fr.at(sa * 2.72, 2.22), z, ang, 0.1, 0.1, hh, 1.0))
    P.add("beton", ex3d.box(*fr.at(0, 2.2), z, ang, 2.72, 0.06, 0.16, 1.0))      # soubassement
    _facade_panel(fr, -1.33, 2.55, 2.23, 0.14, 2.55, dev_cell(k1), P)
    _facade_panel(fr, 1.33, 2.55, 2.23, 0.14, 2.55, dev_cell(k2), P)
    # enseigne
    P.add(sign_mat, ex3d.skin_box(*fr.at(0, 2.28), z + 2.45, ang, 1.6, 0.04, 0.5, big=sign_uv, plain=(sign_uv[0] + 0.01, sign_uv[1] + 0.01)))
    if ad is not None:                                                         # panneau publicitaire sur le mur lateral
        _side_panel(fr, 2.72, 0.2, 1.8, 1.3, 0.9, ad[1], P, mat=ad[0], outward=1)
    # fenetres laterales + porte arriere
    _side_panel(fr, -2.72, -0.4, 1.0, 1.0, 1.1, OUV_WIN[int(rng.integers(0, 4))], P, outward=-1)
    _side_panel(fr, 2.72, -1.1, 0.9, 0.0, 2.0, OUV_DOOR[int(rng.integers(0, 4))], P, outward=1)
    # varangue : dalle, 2 poteaux, tole inclinee ou toile rayee
    P.add("beton", ex3d.box(*fr.at(0, 3.25), z, ang, 2.9, 1.05, 0.1, 2.0))
    for sa in (-2.7, 0.0, 2.7):
        P.add("bois", ex3d.box(*fr.at(sa, 4.22), z + 0.1, ang, 0.05, 0.05, 2.3, 1.0))
    if rng.random() < 0.55:
        _awning(fr, 0, 5.8, 2.25, 4.3, z + 2.75, z + 2.4, TOILE_BLEUE if rng.random() < 0.5 else TOILE_ROUGE, P)
    else:
        P.add(roof, ex3d.box(*fr.at(0, 3.3), z + 2.62, ang, 2.95, 1.1, 0.07, 2.4))
    # marchandises devant : caisses de legumes, sacs, casiers, bidons, banc
    crate_stack(fr, -1.6, 3.5, rng, P, cols=int(rng.integers(2, 4)), rows=2)
    if rng.random() < 0.8:
        sacks(fr, 1.7, 3.2, rng, P, n=int(rng.integers(3, 7)))
    if rng.random() < 0.6:
        soda_stack(fr, 0.1, 3.7, rng, P, cols=2, rows=int(rng.integers(2, 4)))
    if rng.random() < 0.5:
        jerrycans(fr, -0.5, 3.0, rng, P, int(rng.integers(2, 5)))
    if rng.random() < 0.5:
        bench(fr, 2.45, 3.0, P, 1.3)
    return P


def grossiste(x, y, z, ang, rng, sign_mat, sign_uv, wall="wall_white"):
    """Grossiste / depot : hangar 8 x 6 m, grand rideau releve avec sacs empiles visibles, enseigne, palettes de sacs de riz et de
    casiers de boissons devant, porte laterale, toit de tole a debord."""
    fr = Frame(x, y, z, ang)
    P = Parts()
    hh = 3.8
    P.add(wall, ex3d.box(*fr.at(0, 0), z, ang, 4.0, 3.0, hh, 3.0))
    roof = ROOFS[int(rng.integers(len(ROOFS)))]
    P.add(roof, ex3d.box(*fr.at(0, 0.4), z + hh, ang, 4.4, 3.6, 0.18, 2.4))
    P.add("beton", ex3d.box(*fr.at(0, 3.0), z, ang, 4.0, 0.06, 0.2, 1.0))
    _facade_panel(fr, -0.6, 4.4, 3.03, 0.1, 3.3, dev_cell(4), P)                # rideau releve, sacs empiles
    _facade_panel(fr, 3.0, 1.0, 3.03, 0.0, 2.2, OUV_DOOR[int(rng.integers(0, 4))], P, mat=OUV)
    P.add(sign_mat, ex3d.skin_box(*fr.at(-0.6, 3.08), z + 3.3, ang, 2.0, 0.05, 0.5, big=sign_uv, plain=(sign_uv[0] + 0.01, sign_uv[1] + 0.01)))
    P.add("beton", ex3d.box(*fr.at(0, 4.4), z, ang, 4.0, 1.4, 0.08, 2.0))       # quai
    for s in (-1, 1):
        P.add("bois", ex3d.box(*fr.at(s * 3.9, 4.4), z + 0.08, ang, 0.06, 0.06, 2.8, 1.0))
    P.add(roof, ex3d.box(*fr.at(0, 4.2), z + 2.88, ang, 4.1, 1.5, 0.07, 2.4))
    sacks(fr, -2.8, 4.2, rng, P, n=6)
    sacks(fr, 0.6, 4.3, rng, P, n=6)
    soda_stack(fr, 2.2, 4.5, rng, P, cols=3, rows=3)
    crate_stack(fr, -1.0, 5.4, rng, P, cols=4, rows=2)
    for s in (-1, 1):                                                            # fenetres laterales hautes
        _side_panel(fr, s * 4.0, 0.0, 1.0, 1.9, 0.9, OUV_WIN[1], P, outward=s)
    return P


def hotely(x, y, z, ang, rng, sign_mat, sign_uv, wall=None):
    """Hotely (petit restaurant) : salle ouverte devant (comptoir vitre), terrasse sous toile avec tables et chaises, marmite sur
    reverbere a charbon, tableau de menu."""
    fr = Frame(x, y, z, ang)
    P = Parts()
    wall = wall or WALLS[int(rng.integers(len(WALLS)))]
    hh = 2.9
    P.add(wall, ex3d.box(*fr.at(0, 0), z, ang, 2.5, 2.0, hh, 3.0))
    roof = ROOFS[int(rng.integers(len(ROOFS)))]
    P.add(roof, ex3d.box(*fr.at(0, 0.3), z + hh, ang, 2.8, 2.7, 0.16, 2.4))
    _facade_panel(fr, -0.95, 2.4, 2.03, 0.14, 2.5, dev_cell(7), P)
    _facade_panel(fr, 1.55, 1.7, 2.03, 0.14, 2.5, dev_cell(0), P)
    P.add(sign_mat, ex3d.skin_box(*fr.at(0, 2.08), z + 2.4, ang, 1.5, 0.04, 0.48, big=sign_uv, plain=(sign_uv[0] + 0.01, sign_uv[1] + 0.01)))
    P.add("beton", ex3d.box(*fr.at(0, 3.4), z, ang, 3.0, 1.45, 0.08, 2.0))
    for sa in (-2.9, 2.9):
        for sb in (4.7,):
            P.add("bois", ex3d.box(*fr.at(sa, sb), z + 0.08, ang, 0.05, 0.05, 2.3, 1.0))
    _awning(fr, 0, 6.2, 2.1, 4.85, z + 2.7, z + 2.35, TOILE_ROUGE if rng.random() < 0.5 else TOILE_BLEUE, P)
    table_chairs(fr, -1.6, 3.4, P)
    table_chairs(fr, 0.6, 3.6, P, 3)
    table_chairs(fr, 2.5, 3.3, P, 2)
    px, py = fr.at(2.9, 2.5)                                                       # marmite sur charbon
    P.add("cable", ex3d.cylinder(px, py, z, 0.5, 0.2, 0.24, 8))
    P.add("pole", ex3d.cylinder(px, py, z + 0.5, 0.3, 0.3, 0.3, 8))
    jerrycans(fr, -2.6, 2.6, rng, P, 2)
    return P


def cafe(x, y, z, ang, rng, sign_mat, sign_uv, wall=None):
    """Vendeur de cafe / the (kiosque) : cabane de planches ou de crepi, comptoir avec bouilloires et thermos, rechaud a charbon,
    toit de tole qui avance sur 2,8 m, tables et bancs, bidon d'eau, enseigne. Face avant = +b."""
    fr = Frame(x, y, z, ang)
    P = Parts()
    wall = wall or ("wall_wood" if rng.random() < 0.5 else WALLS[int(rng.integers(len(WALLS)))])
    roof = ROOFS[int(rng.integers(len(ROOFS)))]
    hh = 2.5
    P.add(wall, ex3d.box(*fr.at(0, -0.5), z, ang, 1.9, 1.1, hh, 2.4))                       # cabane
    P.add(roof, ex3d.quad2(fr.p3(-2.3, -1.8, hh + 0.2), fr.p3(2.3, -1.8, hh + 0.2), fr.p3(2.3, 3.0, hh - 0.1), fr.p3(-2.3, 3.0, hh - 0.1),
                           uv=((0, 0), (2.0, 0), (2.0, 2.0), (0, 2.0))))
    for sa in (-2.1, 2.1):
        P.add("bois", ex3d.box(*fr.at(sa, 2.8), z, ang, 0.045, 0.045, hh - 0.05, 1.0))
    P.add("bois", ex3d.box(*fr.at(0, 0.95), z, ang, 1.9, 0.3, 0.9, 1.0))                     # comptoir
    P.add("beton", ex3d.box(*fr.at(0, 0.95), z + 0.9, ang, 1.95, 0.34, 0.04, 2.0))
    for k, sa in enumerate((-1.2, -0.5, 0.2)):                                                  # bouilloires et thermos
        px, py = fr.at(sa, 0.95)
        P.add("pole", ex3d.cylinder(px, py, z + 0.94, 0.38, 0.13, 0.1, 8))
        P.add("jovena_rouge", ex3d.cylinder(px, py, z + 1.32, 0.05, 0.1, 0.05, 8))
    px, py = fr.at(1.2, 0.95)                                                                    # rechaud a charbon
    P.add("beton", ex3d.cylinder(px, py, z + 0.94, 0.22, 0.2, 0.16, 8))
    for sa in (-1.3, 1.0):                                                                       # gobelets / sachets de the
        P.add(DIV_MAT, _cbox(*fr.at(sa, 0.85), z + 0.94, ang, 0.17, 0.12, 0.2, CASIER, BOUCHONS))
    P.add(sign_mat, ex3d.skin_box(*fr.at(0, 3.0), z + 2.0, ang, 1.5, 0.04, 0.42, big=sign_uv, plain=(sign_uv[0] + 0.01, sign_uv[1] + 0.01)))
    table_chairs(fr, -1.2, 2.0, P, 2)
    table_chairs(fr, 1.2, 2.0, P, 2)
    bench(fr, 0.0, 3.4, P, 1.6)
    jerrycans(fr, 2.1, 0.5, rng, P, 2)
    return P


def stall_pro(x, y, z, ang, rng, kind=None):
    """Etal de marche : 4 poteaux, toile rayee (bleue/blanche ou rouge/jaune) ou tole, table basse avec caisses garnies de produits
    (tomates, carottes, feuilles, mais, riz, manioc, fruits, haricots), sacs de riz ouverts, ou tissus suspendus ; sacs de charbon pour
    `charbon`. Face avant = +b."""
    fr = Frame(x, y, z, ang)
    P = Parts()
    kind = kind or str(rng.choice(["legumes", "legumes", "fruits", "riz", "tissus", "boissons"]))
    roofed = rng.random() < 0.85                      # la plupart des etals ont un toit de tole au-dessus de la toile
    ph_ = 0.36 if roofed else 0.0
    for a in (-1.3, 1.3):
        P.add("bois", ex3d.box(*fr.at(a, 1.0), z, ang, 0.04, 0.04, 2.35 + ph_, 1.0))
        P.add("bois", ex3d.box(*fr.at(a, -1.0), z, ang, 0.04, 0.04, 1.95 + ph_, 1.0))
    _awning(fr, 0, 3.0, -1.2, 1.25, z + 1.95, z + 2.35, TOILE_BLEUE if rng.random() < 0.5 else TOILE_ROUGE, P)
    if roofed:
        rm = ROOFS[int(rng.integers(len(ROOFS)))]
        P.add(rm, ex3d.quad2(fr.p3(-1.65, -1.25, 2.38), fr.p3(1.65, -1.25, 2.38), fr.p3(1.65, 1.45, 2.78), fr.p3(-1.65, 1.45, 2.78),
                             uv=((0, 0), (1.4, 0), (1.4, 1.2), (0, 1.2))))
        P.add(rm, ex3d.quad2(fr.p3(-1.65, -1.25, 2.38), fr.p3(1.65, -1.25, 2.38), fr.p3(1.65, -1.25, 2.3), fr.p3(-1.65, -1.25, 2.3),
                             uv=((0, 0), (1.4, 0), (1.4, 0.05), (0, 0.05))))
    # table
    P.add("bois", ex3d.box(*fr.at(0, 0.55), z + 0.72, ang, 1.2, 0.42, 0.05, 1.0))
    for a in (-1.05, 1.05):
        P.add("bois", ex3d.box(*fr.at(a, 0.55), z, ang, 0.04, 0.34, 0.72, 1.0))
    if kind in ("legumes", "fruits"):
        pool = [TOMATE, CAROTTE, FEUILLE, MAIS, MANIOC] if kind == "legumes" else [FRUIT, FRUIT, TOMATE, MANIOC]
        for i in range(4):
            crate(fr, -0.85 + i * 0.57, 0.55, 0.77, 0.0, P, produce=pool[int(rng.integers(len(pool)))])
        for i in range(2):
            crate(fr, -0.55 + i * 1.1, 1.35, 0.0, 0.0, P, produce=pool[int(rng.integers(len(pool)))])
    elif kind == "riz":
        for i, uv in enumerate((RIZ, HARICOT, MAIS)):
            crate(fr, -0.8 + i * 0.8, 0.55, 0.77, 0.0, P, produce=uv)
        sacks(fr, 0.0, 1.4, rng, P, n=4)
    elif kind == "boissons":
        soda_stack(fr, -0.7, 0.55, rng, P, cols=2, rows=1)
        soda_stack(fr, 0.8, 0.55, rng, P, cols=2, rows=2)
        jerrycans(fr, 0.0, 1.4, rng, P, 3)
    else:                                                                          # tissus : etoffes suspendues au bord avant de la toile
        for i in range(7):
            a = -1.2 + i * 0.4
            uv = (TOILE_BLEUE, TOILE_ROUGE)[i % 2]
            p0, p1 = fr.p3(a - 0.18, 1.2, 1.95), fr.p3(a + 0.18, 1.2, 1.95)
            p2, p3 = fr.p3(a + 0.18, 1.2, 1.15), fr.p3(a - 0.18, 1.2, 1.15)
            P.add(DIV_MAT, ex3d.quad2(p0, p1, p2, p3, uv=((uv[0], uv[1]), (uv[2], uv[1]), (uv[2], uv[3]), (uv[0], uv[3]))))
    return P


# ============================================================================ STATION-SERVICE
def station(x, y, z, ang, z_road, rng, skirt=1.5, wall="wall_white", road_edge_b=1.8):
    """Station-service COLLEE A LA ROUTE (marque Jovena, comme les textures fournies) :

    Repere : origine = milieu du bord avant de la piste (a `road_edge_b` m du bord de la chaussee), +b = vers la route.
      - bretelles / parvis en goudron (`road_main`, meme texture que la route) qui raccordent le bord de la chaussee a la piste, avec
        pente douce de `z_road` (hauteur de la route) a `z` (hauteur de la piste) ;
      - piste en goudron, dalle de beton sous l'auvent (joints, taches d'huile), bordures peintes rouge et blanc ;
      - auvent blanc a bandeau rouge et logos, 4 poteaux a pied peint, tubes lumineux ;
      - 2 ilots, 4 pompes (photo Jovena) avec flexibles, bornes de protection peintes ;
      - boutique vitree (vitrine garnie, frigo de boissons, caisse) + facade a fenetres, atelier d'entretien avec rideau et pneus ;
      - pylone de prix, lampadaires, bacs a fleurs, murs d'enceinte (fond et cotes), regards de cuves, events, marquage des places.
    Renvoie (parts, footprint_local) ; footprint_local = (a_min, a_max, b_min, b_max)."""
    fr = Frame(x, y, z, ang)
    P = Parts()
    A, B_FR = 18.0, -1.2                      # demi-largeur de la piste, bord avant de la piste (apres la rampe)
    B_BACK = -24.5
    # ---- goudron : bretelle (rampe) + piste
    zr = z_road + 0.005 - z                                                      # hauteur du bord de chaussee, relative a la piste
    P.add("road_main", _ground_quad(fr, -A, A, road_edge_b, B_FR, zr, 0.0))      # bretelle entre la chaussee et la piste
    P.add("road_main", _ground_quad(fr, -A, A, B_FR, B_BACK + 0.2, 0.0, 0.0))    # piste
    for sa in (-1, 1):                                                           # raccord en entonnoir aux extremites de la bretelle
        P.add("road_main", _lpoly(fr, [(sa * 22.0, road_edge_b, zr), (sa * A, road_edge_b, zr), (sa * A, B_FR, 0.0)], 8.4, 33.6))
    # ---- soubassement de beton sous la piste (cache la difference avec le terrain)
    sk = skirt
    P.add("beton", ex3d.box(*fr.at(0, (B_FR + B_BACK) / 2), z - sk, ang, A, (B_FR - B_BACK) / 2, sk - 0.02, 3.0))
    sx, sy = fr.at(0, (road_edge_b + B_FR) / 2 - 0.0)
    P.add("beton", ex3d.box(sx, sy, z - sk, ang, 22.0, (road_edge_b - B_FR) / 2 - 0.02, sk - 0.04 + min(z_road - z, 0.0), 3.0))
    # ---- dalle sous l'auvent + bordures peintes
    sl_a, sl_b0, sl_b1 = 9.9, -2.3, -15.7
    P.add("cm_dalle", _tile_quad(fr, -sl_a, sl_a, sl_b0, sl_b1, 0.02))
    for sa in (-1, 1):
        P.add("cm_bordure", ex3d.box(*fr.at(sa * (sl_a + 0.1), (sl_b0 + sl_b1) / 2), z, ang, 0.1, abs(sl_b0 - sl_b1) / 2 + 0.1, 0.1, 2.0))
    P.add("cm_bordure", ex3d.box(*fr.at(0, sl_b1 - 0.1), z, ang, sl_a + 0.2, 0.1, 0.1, 2.0))
    # ---- auvent
    cb = (sl_b0 + sl_b1) / 2 - 0.1
    ch = abs(sl_b0 - sl_b1) / 2 - 0.4
    P.add("cm_auvent_blanc", ex3d.box(*fr.at(0, cb), z + 5.0, ang, 9.3, ch, 0.55, 4.0, bottom=True))
    for sb, edge in ((1, cb + ch), (-1, cb - ch)):                              # bandeau rouge avant / arriere
        P.add("jovena_rouge", ex3d.box(*fr.at(0, edge + sb * 0.03), z + 5.12, ang, 9.32, 0.03, 0.3, 4.0))
    for sa in (-1, 1):
        P.add("jovena_rouge", ex3d.box(*fr.at(sa * 9.33, cb), z + 5.12, ang, 0.03, ch, 0.3, 4.0))
    for sb, edge in ((1, cb + ch), (-1, cb - ch)):
        P.add("jovena_logo", ex3d.skin_box(*fr.at(0, edge + sb * 0.06), z + 5.1, ang, 1.7, 0.02, 0.34, big=(0, 0, 0.5, 1)))
    for sa in (-7.4, 7.4):                                                      # 4 poteaux : fut blanc, pied peint rouge/blanc
        for sb in (-5.2, -13.0):
            P.add("trim_blanc", ex3d.box(*fr.at(sa, sb), z, ang, 0.24, 0.24, 5.0, 2.0))
            P.add("cm_bordure#s", ex3d.box(*fr.at(sa, sb), z, ang, 0.28, 0.28, 0.9, 1.4))
    # ---- ilots et pompes
    for ia in (-3.7, 3.7):
        P.add("beton", ex3d.box(*fr.at(ia, -9.0), z + 0.02, ang, 0.58, 4.45, 0.2, 2.0))
        for pb in (-6.9, -11.1):
            px, py = fr.at(ia, pb)
            P.add("jovena_pompe", ex3d.skin_box(px, py, z + 0.22, ang + math.pi / 2, 0.31, 0.27, 1.65, big=(0, 0, 0.5, 1)))
            P.add("jovena_rouge", ex3d.box(px, py, z + 1.87, ang, 0.29, 0.34, 0.14, 2.0))
            for sa in (-1, 1):                                                  # pistolet dans son support + flexible
                hx, hy = fr.at(ia + sa * 0.3, pb)
                P.add("cable", ex3d.box(hx, hy, z + 0.95, ang, 0.05, 0.07, 0.22, 1.0))
                top = fr.p3(ia + sa * 0.14, pb, 1.8)
                bot = fr.p3(ia + sa * 0.33, pb + 0.1, 1.0)
                P.add("cable", ex3d.ribbon(top, bot, 0.025))
        for pb in (-4.35, -13.65):                                              # bornes de protection peintes
            bx_, by_ = fr.at(ia, pb)
            P.add("cm_bordure#s", ex3d.box(bx_, by_, z + 0.02, ang, 0.09, 0.09, 0.95, 1.0))
    # ---- pylone de prix + panneau marque (visibles depuis la route)
    pxx, pyy = fr.at(-19.8, 0.2)
    P.add("pole", ex3d.cylinder(pxx, pyy, z, 6.0, 0.13, 0.1, 8))
    P.add("jovena_panneau", ex3d.skin_box(pxx, pyy, z + 3.4, ang + math.pi / 2, 0.74, 0.03, 1.95, big=(0, 0, 0.5, 1)))
    P.add("jovena_prix", ex3d.skin_box(pxx, pyy, z + 1.75, ang + math.pi / 2, 0.57, 0.03, 1.5, big=(0, 0, 0.5, 1)))
    # ---- boutique
    sc, sb_c = -8.0, -20.0
    hh = 3.5
    P.add(wall, ex3d.box(*fr.at(sc, sb_c), z, ang, 8.0, 3.0, hh, 3.0))
    P.add("roof_tin", ex3d.box(*fr.at(sc, sb_c + 0.5), z + hh, ang, 8.5, 3.5, 0.2, 3.0))
    P.add("beton", ex3d.box(*fr.at(sc, sb_c + 3.0), z, ang, 8.0, 0.06, 0.18, 1.0))
    P.add("cm_bordure", ex3d.box(*fr.at(sc, sb_c + 3.3), z, ang, 8.4, 0.3, 0.1, 2.0))     # trottoir peint devant la boutique
    # vitrine (1024 x 512 : 7 m x 3,5 m)
    p0, p1 = fr.p3(-4.5, -16.96, 0.0), fr.p3(-11.5, -16.96, 0.0)
    p2, p3 = fr.p3(-11.5, -16.96, 3.5), fr.p3(-4.5, -16.96, 3.5)
    Vv = np.array([p0, p1, p2, p3], float)
    Fv = np.array([[0, 1, 2], [0, 2, 3]])
    if np.dot(np.cross(Vv[1] - Vv[0], Vv[2] - Vv[0])[:2], fr.bx) < 0:
        Fv = Fv[:, [0, 2, 1]]
    P.add(VIT_MAT, (Vv, np.array([[0.002, 0.002], [0.998, 0.002], [0.998, 0.998], [0.002, 0.998]]), Fv))
    # facade a droite de la vitrine : bandeau rouge + logo + 2 fenetres
    P.add("jovena_rouge", ex3d.box(*fr.at(-2.0, -16.97), z + 3.05, ang, 2.5, 0.03, 0.45, 4.0))
    P.add("jovena_logo", ex3d.skin_box(*fr.at(-2.0, -16.99), z + 3.1, ang, 1.5, 0.02, 0.34, big=(0, 0, 0.5, 1)))
    for aa in (-3.0, -0.9):
        _side_wall_win(fr, aa, -16.96, 1.2, 0.95, 1.4, OUV_WIN[int(rng.integers(0, 4))], P)
    # auvent de la porte de la boutique
    P.add("roof_tin", ex3d.box(*fr.at(-8.0, -17.8), z + 3.0, ang, 3.6, 1.0, 0.1, 3.0))
    for sa in (-11.4, -4.6):
        P.add("trim_blanc", ex3d.box(*fr.at(sa, -18.55), z, ang, 0.12, 0.12, 3.0, 1.0))
    # ---- atelier d'entretien
    gc, gb = 6.8, -20.5
    P.add(wall, ex3d.box(*fr.at(gc, gb), z, ang, 5.3, 3.5, 3.9, 3.0))
    P.add("roof_tin", ex3d.box(*fr.at(gc, gb + 0.4), z + 3.9, ang, 5.7, 3.9, 0.2, 3.0))
    p0, p1 = fr.p3(gc + 2.0, -17.03, 0.0), fr.p3(gc - 2.0, -17.03, 0.0)
    p2, p3 = fr.p3(gc - 2.0, -17.03, 3.2), fr.p3(gc + 2.0, -17.03, 3.2)
    Vr = np.array([p0, p1, p2, p3], float)
    Fr = np.array([[0, 1, 2], [0, 2, 3]])
    if np.dot(np.cross(Vr[1] - Vr[0], Vr[2] - Vr[0])[:2], fr.bx) < 0:
        Fr = Fr[:, [0, 2, 1]]
    u0, v0, u1, v1 = OUV_ROLLER
    P.add(OUV, (Vr, np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]]), Fr))
    P.add("jovena_entretien", ex3d.skin_box(*fr.at(gc + 3.9, -17.1), z + 2.1, ang, 1.1, 0.05, 1.0, big=(0, 0, 0.5, 1)))
    tyres(fr, 12.8, -16.1, 4, P)
    tyres(fr, 13.6, -16.2, 3, P)
    drum(fr, 14.6, -16.3, P)
    drum(fr, 15.2, -16.3, P, "pole")
    # ---- lampadaires, bacs a fleurs, regards de cuves, events, marquage, murs
    for sa in (-16.6, 16.6):
        P.add("pole", ex3d.lamp(*fr.at(sa, -7.0), z, ang + (math.pi if sa > 0 else 0.0), 6.5))
    for sa in (-1, 1):
        px, py = fr.at(sa * 19.6, -0.5)
        P.add("cm_bordure", ex3d.box(px, py, z, ang, 2.0, 0.65, 0.4, 2.0))
        P.add("grass", _tile_quad(fr, sa * 19.6 - 1.9, sa * 19.6 + 1.9, -1.05, 0.05, 0.41, 2.0))
    for ra in (-4.5, 4.5, 0.0):
        px, py = fr.at(ra, -14.4)
        P.add("plaque_egout", ex3d.cylinder(px, py, z + 0.025, 0.03, 0.45, 0.45, 12))
    for va in (-12.0, -9.0, -6.0):
        px, py = fr.at(va, B_BACK - 0.4)
        P.add("pole", ex3d.cylinder(px, py, z, 3.6, 0.05, 0.05, 6))
    for k in range(5):                                                          # places de stationnement marquees (gauche et droite)
        P.add("ligne", _mark(fr, -17.4 + k * 1.75, -16.7, -12.0, z))
    for k in range(5):
        P.add("ligne", _mark(fr, 9.6 + k * 2.2, -15.7, -11.0, z))
    P.add("ligne", _mark_h(fr, -5.5, 5.5, 0.4, z))                              # ligne d'arret sur le parvis (cote piste)
    # murs d'enceinte (fond et deux cotes), peints en blanc
    P.add(wall, ex3d.box(*fr.at(0, B_BACK - 0.15), z, ang, A + 0.35, 0.15, 2.4, 3.0))
    for sa in (-1, 1):
        P.add(wall, ex3d.box(*fr.at(sa * (A + 0.2), (-3.0 + B_BACK) / 2), z, ang, 0.15, (3.0 - B_BACK) / 2, 2.0, 3.0))
    # poubelle + extincteur
    px, py = fr.at(-10.5, -14.9)
    P.add("jovena_rouge", ex3d.box(px, py, z, ang, 0.2, 0.2, 0.55, 1.0))
    return P, (-22.0, 22.0, B_BACK - 1.0, road_edge_b)


def _mark(fr, a, b0, b1, z, w=0.07):
    return _lpoly(fr, [(a - w, b0, 0.03), (a + w, b0, 0.03), (a + w, b1, 0.03), (a - w, b1, 0.03)], 1.0, 1.0)


def _mark_h(fr, a0, a1, b, z, w=0.1):
    return _lpoly(fr, [(a0, b - w, 0.03), (a1, b - w, 0.03), (a1, b + w, 0.03), (a0, b + w, 0.03)], 1.0, 1.0)


def _side_wall_win(fr, a_c, b, w, z0, h, uv, parts):
    _facade_panel(fr, a_c, w, b, z0, h, uv, parts, mat=OUV)
