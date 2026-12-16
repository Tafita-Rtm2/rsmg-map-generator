"""Maisons malgaches : modele 3D construit sur l'emprise REELLE d'OpenStreetMap (les murs suivent le polygone exact).

  - hauteur : tags `height` / `building:levels` d'OSM, sinon estimee d'apres la surface et le type ;
  - toit : deux pentes / croupe cale sur la maison ; les formes en L, T, U sont decoupees en rectangles (toits croises) ;
  - facades : vraies fenetres et portes posees une par une (jamais coupees par un angle), porte cote route ;
  - detail selon la distance a la route : 2 = complet (soubassement, chainages, appuis, varangue, balcon, cheminee),
    1 = fenetres, portes, toit, varangue ; 0 = volume, fenetres et toit (lointain).

Meme maison (meme identifiant OSM) = meme resultat a chaque generation.
Les materiaux suffixes `#d` sont des decors sans collision (le jeu ne les indexe pas)."""
import math

import mapbox_earcut as earcut
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

import extras as ex3d
import commerce as cm

TW = 2.4                     # metres par repetition des textures de mur et de toit
FH = 2.8                     # hauteur d'un etage (m)
WALL_MATS = ["wall_brick", "wall_terre", "wall_white", "wall_ochre", "wall_pink", "wall_green",
             "wall_blue", "wall_yellow", "wall_parpaing", "wall_wood", "wall_bamboo"]
ROOF_MATS = ["roof_tile", "roof_tile_grey", "roof_tin", "roof_tin_rust", "roof_thatch", "roof_tin_red", "roof_tin_green", "roof_tin_blue", "roof_leaf"]
TIN_PAINTED = ["roof_tin_red", "roof_tin_green", "roof_tin_blue"]
PLASTERS = ["wall_white", "wall_ochre", "wall_pink", "wall_yellow", "wall_blue", "wall_green"]
TRIM_MATS = ["trim_gris", "trim_jaune", "trim_blanc", "trim_brique"]
OPENINGS = "ouvertures"      # atlas 4 x 4 : fenetres (ligne 0), portes-fenetres (1), portes (2), divers (3)
NEW_MATS = WALL_MATS + ROOF_MATS + TRIM_MATS + [OPENINGS, "bois"]


def cell(col, row):
    e = 0.004
    return (col / 4 + e, 1 - (row + 1) / 4 + e, (col + 1) / 4 - e, 1 - row / 4 - e)


WINDOWS = [cell(i, 0) for i in range(4)]
FRENCH = [cell(i, 1) for i in range(4)]
DOORS = [cell(i, 2) for i in range(4)]
SHOPFRONT, ARCHWIN, OCULUS, SMALLWIN = [cell(i, 3) for i in range(4)]
# commerces de village : devanture = case de l'atlas cm_devanture (0 epicerie, 1 bazar, 2 pharmacie, 3 boulangerie, 4 grossiste, 5 quincaillerie, 6 mobile money, 7 hotely)
SHOP_SIGN = {0: "EPICERIE", 1: "BOUTIQUE", 2: "PHARMACIE", 3: "BOULANGERIE", 4: "GROSSISTE", 5: "QUINCAILLERIE", 6: "MOBILE MONEY", 7: "HOTELY"}
_SHOP_MAP = {"convenience": 0, "general": 0, "kiosk": 0, "grocery": 0, "supermarket": 0, "greengrocer": 0, "food": 0, "butcher": 0, "bakery": 3,
             "wholesale": 4, "hardware": 5, "doityourself": 5, "trade": 5, "building_materials": 5, "chemist": 2, "pharmacy": 2,
             "clothes": 1, "fabric": 1, "shoes": 1, "mobile_phone": 6, "hairdresser": 1, "restaurant": 7, "cafe": 7, "fast_food": 7, "bar": 7}


def shop_kind(tags, rng):
    """Case de devanture d'un commerce (None si le batiment n'en est pas un). tags['_shop'] force le type (villages)."""
    if "_shop" in tags:
        return int(tags["_shop"])
    for key in (str(tags.get("shop", "")), str(tags.get("amenity", ""))):
        if key in _SHOP_MAP:
            return _SHOP_MAP[key]
    b = str(tags.get("building", "yes"))
    if b in ("commercial", "retail", "supermarket", "kiosk") or "shop" in tags:
        return int(rng.choice([0, 0, 1, 4, 5]))
    return None


# ----------------------------------------------------------------------------- caracteristiques
def _float(v):
    try:
        return float(str(v).replace(",", ".").split()[0].split(";")[0])
    except (ValueError, IndexError):
        return None


def kind_of(tags, area):
    b = str(tags.get("building", "yes"))
    if b in ("church", "chapel", "cathedral", "mosque", "temple") or tags.get("amenity") == "place_of_worship":
        return "church"
    if b == "roof":
        return "openroof"
    if b in ("school", "college", "university", "kindergarten") or tags.get("amenity") in ("school", "college", "university"):
        return "school"
    if b in ("warehouse", "industrial", "hangar", "barn", "farm_auxiliary"):
        return "hangar"
    if b in ("commercial", "retail", "supermarket", "kiosk") or "shop" in tags:
        return "shop"
    if b in ("hut", "shed", "garage", "cabin", "toilets", "service", "container") or area < 14:
        return "hut"
    return "house"


def levels_of(tags, area, kind, highland, rng):
    """Nombre d'etages : valeur OSM si elle existe, sinon proportionnee a la surface reelle."""
    lv = _float(tags.get("building:levels"))
    if lv:
        return int(np.clip(round(lv), 1, 15))
    h = _float(tags.get("height"))
    if h:
        return int(np.clip(round((h - 1.0) / FH), 1, 15))
    if kind in ("hut", "hangar", "church", "openroof"):
        return 1
    u = rng.random()
    if kind == "school":
        return 2 if u < 0.35 else 1
    if area < 22:
        return 2 if highland and u < 0.12 else 1
    if area < 40:
        return 2 if u < (0.6 if highland else 0.2) else 1
    if area < 160:
        if highland:
            return 1 if u < 0.2 else (2 if u < 0.92 else 3)
        return 1 if u < 0.7 else 2
    return 2 if u < 0.65 else (3 if highland and u > 0.85 else 1)


def style_of(tags, kind, highland, rng):
    """(mur, toit, chainage) d'apres les tags OSM quand ils existent, sinon d'apres la region."""
    pick = lambda names, p: str(rng.choice(names, p=np.array(p) / np.sum(p)))
    if highland:                       # Hautes Terres : brique et terre dominent, beaucoup de couleurs de crepi, parpaing brut
        wall = pick(WALL_MATS, [30, 14, 10, 10, 6, 4, 5, 7, 12, 1, 0])
        roof = pick(ROOF_MATS[:4] + TIN_PAINTED, [34, 10, 22, 12, 8, 7, 7])
    else:                              # cote : crepi colore, bois et bambou sur pilotis, toles peintes
        wall = pick(WALL_MATS, [8, 6, 14, 10, 8, 8, 10, 8, 10, 10, 8])
        roof = pick(ROOF_MATS[:4] + TIN_PAINTED, [8, 3, 26, 16, 15, 12, 12])
    if wall == "wall_bamboo":
        roof = "roof_leaf" if rng.random() < 0.8 else roof
    elif wall == "wall_wood" and rng.random() < 0.3:
        roof = "roof_leaf"
    if kind in ("church", "school"):
        wall = "wall_brick" if (kind == "church" and rng.random() < 0.6) else ("wall_ochre" if kind == "school" else "wall_white")
    if kind == "hangar":
        wall, roof = "wall_white", pick(["roof_tin", "roof_tin_rust"], [6, 4])
    if kind == "hut":
        wall = pick(["wall_terre", "wall_brick", "wall_white", "wall_wood", "wall_bamboo", "wall_parpaing"], [5, 3, 2, 2, 2, 2] if highland else [2, 1, 2, 4, 4, 2])
        roof = pick(["roof_tin", "roof_tin_rust"] + TIN_PAINTED, [4, 6, 2, 2, 2])
        if wall == "wall_bamboo":
            roof = "roof_leaf"
    if kind in ("house", "hut") and (wall == "wall_terre" or kind == "hut"):          # maisons en terre : toit de chaume (Hautes Terres surtout)
        if rng.random() < (0.62 if highland else 0.30):
            roof = "roof_thatch"
    mat = str(tags.get("building:material", tags.get("material", ""))).lower()
    wall = {"brick": "wall_brick", "mud": "wall_terre", "earth": "wall_terre", "adobe": "wall_terre",
            "concrete": "wall_white", "cement_block": "wall_parpaing", "plaster": "wall_ochre", "wood": "wall_wood", "bamboo": "wall_bamboo"}.get(mat, wall)
    rm = str(tags.get("roof:material", "")).lower()
    roof = {"roof_tiles": "roof_tile", "tile": "roof_tile", "slate": "roof_tile_grey", "metal": "roof_tin",
            "metal_sheet": "roof_tin", "tin": "roof_tin", "corrugated_iron": "roof_tin_rust", "thatch": "roof_thatch", "reed": "roof_thatch",
            "grass": "roof_thatch", "straw": "roof_thatch", "leaves": "roof_leaf", "palm": "roof_leaf"}.get(rm, roof)
    if wall in ("wall_brick", "wall_terre", "wall_parpaing", "wall_wood", "wall_bamboo"):
        trim = pick(TRIM_MATS, [45, 25, 30, 0])
    else:
        trim = pick(TRIM_MATS, [25, 12, 13, 50])
    return wall, roof, trim


# ----------------------------------------------------------------------------- formes du toit
def _axes(poly):
    rr = poly.minimum_rotated_rectangle
    if rr.geom_type != "Polygon":
        return np.array([1.0, 0.0]), np.array([0.0, 1.0])
    c = np.array(rr.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    ax = e / max(np.linalg.norm(e), 1e-9)
    return ax, np.array([-ax[1], ax[0]])


def _cluster(vals, tol):
    vals = np.sort(vals)
    groups = [[vals[0]]]
    for v in vals[1:]:
        (groups[-1].append(v) if v - groups[-1][-1] <= tol else groups.append([v]))
    out = np.array([np.mean(g) for g in groups])
    out[0], out[-1] = vals[0], vals[-1]
    return out


def rectangles(poly, ax, bx):
    """Decoupe une emprise a angles droits (L, T, U...) en grands rectangles [(x0, y0, x1, y1)] dans le repere (ax, bx).
    None si la forme n'est pas rectangulaire."""
    R = np.column_stack([ax, bx])
    ring = np.asarray(poly.exterior.coords) @ R
    d = np.diff(ring, axis=0)
    ln = np.hypot(d[:, 0], d[:, 1])
    ang = np.abs((np.degrees(np.arctan2(d[:, 1], d[:, 0])) + 45) % 90 - 45)
    if (ln * (ang < 22)).sum() < 0.85 * ln.sum():
        return None
    local = Polygon(ring, [np.asarray(h.coords) @ R for h in poly.interiors])
    pts = np.vstack([ring] + [np.asarray(h.coords) for h in local.interiors])
    xs, ys = _cluster(pts[:, 0], 0.9), _cluster(pts[:, 1], 0.9)
    nx, ny = len(xs) - 1, len(ys) - 1
    if nx < 1 or ny < 1 or nx > 24 or ny > 24:
        return None
    cx, cy = np.meshgrid((xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2, indexing="ij")
    inside = shapely.contains_xy(local, cx.ravel(), cy.ravel()).reshape(nx, ny)
    area = np.outer(np.diff(xs), np.diff(ys))
    todo, out = inside.copy(), []
    while todo.any() and len(out) < 8:
        best, score = None, 0.0
        for i in range(nx):
            col = np.ones(ny, bool)
            for j in range(i, nx):
                col &= inside[j]
                k = 0
                while k < ny:
                    if not col[k]:
                        k += 1
                        continue
                    m = k
                    while m < ny and col[m]:
                        m += 1
                    gain = area[i:j + 1, k:m][todo[i:j + 1, k:m]].sum()
                    total = gain + 1e-3 * area[i:j + 1, k:m].sum()
                    if gain > 0 and total > score:
                        best, score = (i, j + 1, k, m), total
                    k = m
        if best is None:
            break
        i, j, k, m = best
        todo[i:j, k:m] = False
        out.append((xs[i], ys[k], xs[j], ys[m]))
    out = [r for r in out if min(r[2] - r[0], r[3] - r[1]) > 0.8]
    return out or None


# ----------------------------------------------------------------------------- constructeur
class Maker:
    def __init__(self, terrain_h, highland):
        self.terrain_h = terrain_h
        self.highland = highland
        self.acc = None          # fonction materiau -> Acc (fournie par make_geometry)
        self.sign_cb = None      # texte -> (materiau, uv) d'une enseigne (fourni par make_geometry)
        self.lights = []         # fenetres (x, y, z) pour lights.txt (nuit)

    # -- primitives ----------------------------------------------------------
    def tri(self, mat, pts, uv, out):
        """Triangle ou quadrilatere oriente vers `out`."""
        V = np.asarray(pts, float)
        UV = np.asarray(uv, float)
        F = np.array([[0, 1, 2]] if len(V) == 3 else [[0, 1, 2], [0, 2, 3]])
        n = np.cross(V[1] - V[0], V[2] - V[0])
        if np.dot(n, out) < 0:
            F = F[:, [0, 2, 1]]
        self.acc(mat).add(V, UV, F)

    def box(self, mat, c, z0, ang, ha, hb, h, bottom=False):
        self.acc(mat).add(*ex3d.box(c[0], c[1], z0, ang, ha, hb, h, TW, bottom=bottom))

    def panel(self, p0, t, n, s, z, w, h, uv, off=0.05, mat=None):
        """Ouverture (fenetre / porte) plaquee sur la facade : centre a l'abscisse s, bas a la hauteur z."""
        u0, v0, u1, v1 = uv
        a = p0 + t * (s - w / 2) + n * off
        b = p0 + t * (s + w / 2) + n * off
        if h < 1.7:
            self.lights.append((float((a[0] + b[0]) / 2 + n[0] * 0.6), float((a[1] + b[1]) / 2 + n[1] * 0.6), float(z + h / 2)))
        self.tri(mat or (OPENINGS + "#d"), [[a[0], a[1], z], [b[0], b[1], z], [b[0], b[1], z + h], [a[0], a[1], z + h]],
                 [[u0, v0], [u1, v0], [u1, v1], [u0, v1]], [n[0], n[1], 0])

    def wall(self, mat, p0, p1, z0, z1, u0):
        t = p1 - p0
        ln = float(np.linalg.norm(t))
        n = np.array([t[1], -t[0], 0.0]) / max(ln, 1e-9)
        self.tri(mat, [[p0[0], p0[1], z0], [p1[0], p1[1], z0], [p1[0], p1[1], z1], [p0[0], p0[1], z1]],
                 [[u0 / TW, z0 / TW], [(u0 + ln) / TW, z0 / TW], [(u0 + ln) / TW, z1 / TW], [u0 / TW, z1 / TW]], n)

    def cap(self, mat, poly, z):
        rings = [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in poly.interiors]
        V = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        F = np.array(earcut.triangulate_float64(V.astype(np.float64), ends)).reshape(-1, 3)
        if not len(F):
            return
        V3 = np.column_stack([V, np.full(len(V), z)])
        tri = V3[F]
        down = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2] < 0
        F[down] = F[down][:, [0, 2, 1]]
        self.acc(mat).add(V3, V / TW, F)

    def slope(self, mat, pts, along, down, out, under):
        """Pan de toit : UV cale sur la pente (tuiles horizontales, ondes de tole dans le sens de la pente)."""
        P = np.asarray(pts, float)
        uv = np.column_stack([P @ along / TW, -(P @ down) / TW])
        self.tri(mat, P, uv, out)
        if under:                                   # dessous de l'avancee, visible depuis la rue
            self.tri("bois#d", P - [0, 0, 0.04], uv, -np.asarray(out, float))

    def stilts(self, poly, rings, front_hint, z0, bottom, stilt, ax):
        """Pilotis en bois, plancher, escalier : maison sur pilotis."""
        outer = rings[0]
        for ring in rings:
            for p0, p1 in zip(ring, np.roll(ring, -1, axis=0)):
                ln = float(np.linalg.norm(p1 - p0))
                nseg = max(1, int(math.ceil(ln / 2.3)))
                for k in range(nseg):
                    p = p0 + (p1 - p0) * k / nseg
                    gz = float(self.terrain_h(p[0], p[1]))
                    self.box("bois", p, min(gz, bottom + 0.3) - 0.2, 0.0, 0.07, 0.07, z0 - min(gz, bottom + 0.3) + 0.1)
        rr = poly.minimum_rotated_rectangle
        if rr.geom_type == "Polygon":
            c = np.array(rr.exterior.coords)[:4]
            e1, e2 = c[1] - c[0], c[2] - c[1]
            ang = math.atan2(e1[1], e1[0])
            ha, hb = float(np.linalg.norm(e1)) / 2, float(np.linalg.norm(e2)) / 2
            ctr = c.mean(0)
            self.box("bois", ctr, z0 - 0.16, ang, ha + 0.12, hb + 0.12, 0.16, bottom=True)        # plancher
        # escalier de 4 marches vers la route
        best, bn = None, -1e9
        for p0, p1 in zip(outer, np.roll(outer, -1, axis=0)):
            t = p1 - p0
            ln = float(np.linalg.norm(t))
            if ln < 1.2:
                continue
            n = np.array([t[1], -t[0]]) / ln
            sc = float(n @ front_hint) + 0.05 * ln
            if sc > bn:
                best, bn = ((p0 + p1) / 2, n, math.atan2(t[1], t[0])), sc
        if best is not None:
            mid, n, ang = best
            ns = 4
            for k in range(ns):
                pos = mid + n * (0.3 + 0.3 * k)
                gz = float(self.terrain_h(pos[0], pos[1]))
                top_k = z0 - 0.18 - (k + 1) * (stilt - 0.1) / (ns + 0.6)
                if top_k - gz > 0.05:
                    self.box("bois", pos, gz - 0.1, ang, 0.45, 0.14, top_k - gz + 0.1)

    def roof_shed(self, rect, ax, bx, top, mats, detail, rng, ov=0.35):
        """Toit a une seule pente (petites maisons en tole) : mur haut cote route ou cote cour, pignons en triangle."""
        wall, roof, trim = mats
        x0, y0, x1, y1 = rect
        P = lambda x, y: ax * x + bx * y
        rise = float(np.clip((y1 - y0) * 0.24, 0.35, 0.95))
        flip = rng.random() < 0.5
        lo_y, hi_y = (y1, y0) if flip else (y0, y1)
        s_ = 1.0 if not flip else -1.0
        a = P(x0 - ov, lo_y + (ov if not flip else -ov))
        b = P(x1 + ov, lo_y + (ov if not flip else -ov))
        c = P(x1 + ov, hi_y)
        d = P(x0 - ov, hi_y)
        zl, zh = top - 0.2, top + rise
        A_, B_, C_, D_ = [[a[0], a[1], zl], [b[0], b[1], zl], [c[0], c[1], zh], [d[0], d[1], zh]]
        down = np.array([-(bx[0] * s_), -(bx[1] * s_), 0.0]) * 1.0
        dn = np.array([bx[0] * (-s_), bx[1] * (-s_), -rise / max(abs(y1 - y0), 0.5)])
        dn = dn / np.linalg.norm(dn)
        outv = np.array([bx[0] * s_ * rise / max(abs(y1 - y0), 0.5) * -1, bx[1] * s_ * rise / max(abs(y1 - y0), 0.5) * -1, 1.0])
        self.slope(roof, [A_, B_, C_, D_], np.array([ax[0], ax[1], 0.0]), dn, outv, detail >= 1)
        # mur haut (cote haut) et pignons
        hp0, hp1 = P(x1, hi_y), P(x0, hi_y)
        n_hi = bx * (1.0 if hi_y == y1 else -1.0)
        for (px, py), (qx, qy), sx in (((x1, lo_y), (x1, hi_y), 1.0), ((x0, hi_y), (x0, lo_y), -1.0)):
            p, q = P(px, py), P(qx, qy)
            self.tri(wall, [[p[0], p[1], top], [q[0], q[1], top], [q[0], q[1], zh - 0.02]],
                     [[0, top / TW], [abs(y1 - y0) / TW, top / TW], [abs(y1 - y0) / TW, (top + rise) / TW]], [ax[0] * sx, ax[1] * sx, 0.0])
        e0, e1_ = P(x0, hi_y), P(x1, hi_y)
        self.tri(wall, [[e0[0], e0[1], top], [e1_[0], e1_[1], top], [e1_[0], e1_[1], zh - 0.02], [e0[0], e0[1], zh - 0.02]],
                 [[0, top / TW], [(x1 - x0) / TW, top / TW], [(x1 - x0) / TW, (top + rise) / TW], [0, (top + rise) / TW]], [n_hi[0], n_hi[1], 0.0])

    def roof_rect(self, rect, ax, bx, top, style, mats, detail, rng, gable_window, ov=0.45):
        wall, roof, trim = mats
        x0, y0, x1, y1 = rect
        if x1 - x0 >= y1 - y0:
            u, v = ax, bx
            ctr = ax * (x0 + x1) / 2 + bx * (y0 + y1) / 2
            la, lb = (x1 - x0) / 2, (y1 - y0) / 2
        else:
            u, v = bx, -ax
            ctr = ax * (x0 + x1) / 2 + bx * (y0 + y1) / 2
            la, lb = (y1 - y0) / 2, (x1 - x0) / 2
        pitch = 0.9 if roof.startswith("roof_tile") else (1.05 if roof in ("roof_thatch", "roof_leaf") else 0.46)
        rise = float(np.clip(lb * pitch, 0.5, 4.2))
        k = rise / lb
        U, V = np.array([u[0], u[1], 0.0]), np.array([v[0], v[1], 0.0])
        C = np.array([ctr[0], ctr[1], top])
        Z = np.array([0.0, 0.0, 1.0])
        ge = 0.3 if style == "gable" else ov
        ze = -ov * k
        under = detail >= 1
        hip = style == "hip"
        rl = max(la - lb * 0.9, 0.15) if hip else la + ge
        rM, rP = C - U * rl + Z * rise, C + U * rl + Z * rise
        for s in (1, -1):
            eM = C - U * (la + ge) + V * s * (lb + ov) + Z * ze
            eP = C + U * (la + ge) + V * s * (lb + ov) + Z * ze
            d = V * s * lb - Z * rise
            d = d / np.linalg.norm(d)
            self.slope(roof, [eM, eP, rP, rM], U, d, V * s * k + Z, under)
        for s in (1, -1):
            if hip:
                eM = C + U * s * (la + ge) - V * (lb + ov) + Z * ze
                eP = C + U * s * (la + ge) + V * (lb + ov) + Z * ze
                R = rP if s > 0 else rM
                d = U * s * (la + ge - rl) - Z * (rise - ze)
                d = d / np.linalg.norm(d)
                self.slope(roof, [eM, eP, R], V, d, U * s + Z, under)
            else:                                   # pignon en maconnerie
                a = C + U * s * la - V * lb
                b = C + U * s * la + V * lb
                t = C + U * s * la + Z * rise
                self.tri(wall, [a, b, t], [[0, top / TW], [2 * lb / TW, top / TW], [lb / TW, (top + rise) / TW]], U * s)
                if gable_window and rise > 1.5:
                    w = 0.7
                    p0 = (ctr + u * s * la) - v * s * lb
                    self.panel(p0, v * s, u * s, lb, top + rise * 0.16, w, w, OCULUS if rng.random() < 0.4 else SMALLWIN)
                if detail >= 2:                     # planche de rive
                    for sv in (1, -1):
                        e = C + U * s * (la + ge) + V * sv * (lb + ov) + Z * ze
                        r = C + U * s * (la + ge) + Z * rise
                        self.tri(trim + "#d", [e, r, r - Z * 0.2, e - Z * 0.2], [[0, 0], [1, 0], [1, 0.1], [0, 0.1]], U * s)
        ang = math.atan2(u[1], u[0])
        if detail >= 1:                             # faitiere
            self.box(("trim_brique" if roof == "roof_tile" else "trim_gris") + "#d", ctr, top + rise - 0.04, ang,
                     rl, 0.09, 0.14)
        if detail >= 2 and not hip and roof.startswith("roof_tile") and self.highland:
            for s in (1, -1):                       # epis de faitage des maisons des Hautes Terres
                self.box("bois#d", ctr + u * s * (la + ge - 0.08), top + rise, ang, 0.035, 0.035, 0.75)
        return ctr, u, v, la, lb, rise

    def dormer(self, ctr, u, v, s, lb, rise, top, along, mats):
        """Lucarne sur le pan `s` du toit."""
        wall, roof, _ = mats
        n = v * s
        d_front = lb * 0.66
        z_front = top + rise * (1 - d_front / lb)
        front = ctr + u * along + n * d_front
        hw, h = 0.55, 0.95
        d_back = max(lb * (1 - (z_front + h + 0.4 - top) / rise), 0.05)
        back = ctr + u * along + n * d_back
        U = np.array([u[0], u[1], 0.0])
        N = np.array([n[0], n[1], 0.0])
        Z = np.array([0.0, 0.0, 1.0])
        F = np.array([front[0], front[1], z_front])
        B = np.array([back[0], back[1], z_front])
        a, b = F - U * hw, F + U * hw
        self.tri("wall_white", [a, b, b + Z * h, a + Z * h], [[0, 0], [0.45, 0], [0.45, 0.4], [0, 0.4]], N)
        self.tri("wall_white", [a + Z * h, b + Z * h, F + Z * (h + 0.4)], [[0, 0], [0.45, 0], [0.22, 0.17]], N)
        self.panel(front - u * hw, u, n, hw, z_front + 0.1, 0.75, 0.8, SMALLWIN, 0.03)
        for sg in (1, -1):
            e0, e1 = F + U * sg * (hw + 0.15) + Z * (h - 0.08) + N * 0.15, B + U * sg * (hw + 0.15) + Z * (h - 0.08)
            r0, r1 = F + Z * (h + 0.4) + N * 0.15, B + Z * (h + 0.4)
            self.slope(roof, [e0, e1, r1, r0], N, U * sg - Z * 0.7, U * sg + Z, False)
            self.tri("wall_white", [F + U * sg * hw, B + U * sg * hw + Z * h, F + U * sg * hw + Z * h],
                     [[0, 0], [0.5, 0.4], [0, 0.4]], U * sg)

    def veranda(self, p0, t, n, ln, z0, bottom, levels, depth, mats):
        """Varangue malgache sur la facade cote route : dalle, piliers, balcon a garde-corps a chaque etage, auvent."""
        wall, roof, trim = mats
        ang = math.atan2(t[1], t[0])
        mid = p0 + t * ln / 2
        self.box("beton#d", mid + n * depth / 2, bottom, ang, ln / 2, depth / 2, z0 - bottom + 0.06)
        nb = max(2, int(round(ln / 2.6)) + 1)
        xs = np.linspace(0.18, ln - 0.18, nb)
        pillar = wall if wall == "wall_brick" and self.highland else trim
        H = levels * FH
        for s in xs:
            self.box(pillar + "#d", p0 + t * s + n * (depth - 0.15), z0, ang, 0.13, 0.13, H - 0.42)
        for s0, s1 in zip(xs[:-1], xs[1:]):          # petites arches sous les planchers
            for lv in range(1, levels + 1):
                zt = z0 + lv * FH - 0.3
                for s, sg in ((s0 + 0.13, 1), (s1 - 0.13, -1)):
                    a = p0 + t * s + n * (depth - 0.15)
                    b = p0 + t * (s + sg * 0.4) + n * (depth - 0.15)
                    for out in (n, -n):
                        self.tri(trim + "#d", [[a[0], a[1], zt], [b[0], b[1], zt], [a[0], a[1], zt - 0.4]],
                                 [[0, 0], [0.2, 0], [0, 0.2]], [out[0], out[1], 0])
        for lv in range(1, levels):
            z = z0 + lv * FH
            self.box(trim + "#d", mid + n * depth / 2, z - 0.18, ang, ln / 2 + 0.05, depth / 2 + 0.05, 0.18, bottom=True)
            rail = "bois" if wall != "wall_brick" else "trim_gris"
            edge = mid + n * (depth - 0.06)
            for hz in (0.5, 0.95):
                self.box(rail + "#d", edge, z + hz, ang, ln / 2, 0.03, 0.06)
            for s in np.arange(0.1, ln, 0.55):
                self.box(rail + "#d", p0 + t * s + n * (depth - 0.06), z, ang, 0.022, 0.022, 0.95)
        zt = z0 + H
        d3 = np.array([n[0], n[1], -0.22])
        d3 /= np.linalg.norm(d3)
        a, b = p0 - t * 0.2, p0 + t * (ln + 0.2)
        e = n * (depth + 0.3)
        self.slope(roof, [[a[0] + e[0], a[1] + e[1], zt - 0.3], [b[0] + e[0], b[1] + e[1], zt - 0.3],
                          [b[0], b[1], zt + 0.02], [a[0], a[1], zt + 0.02]],
                   np.array([t[0], t[1], 0.0]), d3, [n[0] * 0.22, n[1] * 0.22, 1.0], True)
        self.box(trim + "#d", mid + n * (depth - 0.15), zt - 0.52, ang, ln / 2 + 0.05, 0.1, 0.2, bottom=True)   # poutre

    # -- batiment complet ----------------------------------------------------
    def build(self, poly, tags, uid, detail, road_vec, clear=None):
        """poly : emprise reelle (m). road_vec : direction vers la route. clear(polygone) : la place devant est-elle libre ?"""
        rng = np.random.default_rng(abs(int(uid)) % (2 ** 63))
        poly = orient(poly, 1.0)
        if len(poly.exterior.coords) > 12:
            s = poly.simplify(0.15)
            if s.geom_type == "Polygon" and s.is_valid and not s.is_empty:
                poly = orient(s, 1.0)
        area = poly.area
        rings = [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in poly.interiors]
        pts = np.vstack(rings)
        hz = self.terrain_h(pts[:, 0], pts[:, 1])
        lo, hi = float(hz.min()), float(hz.max())
        bottom = lo - (0.6 if detail else 1.5)
        z0 = min((lo + hi) / 2, lo + 1.2) + 0.12            # plancher (soubassement sur les pentes)
        kind = kind_of(tags, area)
        shop_k = shop_kind(tags, rng) if kind in ("shop", "house", "hut") else None
        if shop_k is not None and kind != "shop":
            if area >= 18:
                kind = "shop"
            else:
                shop_k = None
        levels = levels_of(tags, area, kind, self.highland, rng)
        mats = style_of(tags, kind, self.highland, rng)
        wall, roof, trim = mats
        stilt = 0.0                                          # maison sur pilotis (bois / bambou), tres courante sur la cote
        if kind in ("house", "hut") and area < 95 and (wall in ("wall_wood", "wall_bamboo") and rng.random() < 0.85
                                                       or (not self.highland and rng.random() < 0.05)):
            stilt = float(rng.uniform(0.9, 1.7))
            z0 += stilt
        wall_up = None                                       # etage en crepi colore au-dessus d'un rez-de-chaussee en brique / parpaing
        fh = {"hut": 2.3, "hangar": 4.5 if area > 80 else 3.2, "church": float(np.clip(3.5 + area / 120, 4.2, 7.5))}.get(kind, FH)
        height = _float(tags.get("height"))
        ax, bx = _axes(poly)
        if height and not tags.get("building:levels"):
            fh = float(np.clip((height - 1.0) / levels, 2.2, 8.0))
        top = z0 + levels * fh
        if levels >= 2 and not stilt and wall in ("wall_brick", "wall_parpaing", "wall_terre") and kind in ("house", "shop") and rng.random() < 0.3:
            wall_up = str(rng.choice(PLASTERS))
            mats = (wall_up, roof, trim)

        if kind == "openroof":                              # halle / marche couvert : poteaux + toit
            for p in pts:
                self.box("bois", p, bottom, 0.0, 0.1, 0.1, top - bottom)
        else:
            cum = 0.0
            wb = (z0 - 0.15) if stilt else bottom
            for ring in rings:
                for p0, p1 in zip(ring, np.roll(ring, -1, axis=0)):
                    if wall_up:
                        self.wall(wall, p0, p1, wb, z0 + fh, cum)
                        self.wall(wall_up, p0, p1, z0 + fh, top, cum)
                    else:
                        self.wall(wall, p0, p1, wb, top, cum)
                    cum += float(np.linalg.norm(p1 - p0))
            if stilt:
                self.stilts(poly, rings, front_hint=road_vec, z0=z0, bottom=lo - 0.3, stilt=stilt, ax=ax)

        # facade principale : la plus longue parmi celles tournees vers la route
        outer = rings[0]
        front, best = 0, -1e9
        for i, (p0, p1) in enumerate(zip(outer, np.roll(outer, -1, axis=0))):
            t = p1 - p0
            ln = float(np.linalg.norm(t))
            if ln < 0.8:
                continue
            sc = (t[1] * road_vec[0] - t[0] * road_vec[1]) / ln + 0.12 * min(ln, 10)
            if sc > best:
                front, best = i, sc

        porch = None
        if kind == "house" and detail >= 1 and not stilt:
            p0, p1 = outer[front], outer[(front + 1) % len(outer)]
            ln = float(np.linalg.norm(p1 - p0))
            chance = 0.6 if levels >= 2 else 0.3
            if ln >= 4.2 and rng.random() < chance:
                t = (p1 - p0) / ln
                n = np.array([t[1], -t[0]])
                depth = float(rng.uniform(1.15, 1.5))
                zone = Polygon([p0 + n * 0.25, p1 + n * 0.25, p1 + n * (depth + 0.3), p0 + n * (depth + 0.3)])
                if not poly.buffer(-0.05).intersects(zone) and (clear is None or clear(zone)):
                    porch = (p0, t, n, ln, depth)

        # ouvertures
        shop_geom = None
        if kind != "openroof":
            win = WINDOWS[int(rng.integers(4))]
            french = FRENCH[int(rng.integers(4))]
            door = DOORS[int(rng.integers(4))]
            for ri, ring in enumerate(rings):
                for i, (p0, p1) in enumerate(zip(ring, np.roll(ring, -1, axis=0))):
                    t = p1 - p0
                    ln = float(np.linalg.norm(t))
                    is_front = ri == 0 and i == front
                    if ln < (0.9 if is_front else 1.7):
                        continue
                    t = t / ln
                    n = np.array([t[1], -t[0]])
                    step = {"school": 2.1, "shop": 2.6, "church": 3.2, "hangar": 6.0}.get(kind, 2.5)
                    nb = max(1, int((ln - 0.3) // step))
                    bay = ln / nb
                    shop_front = shop_k is not None and is_front and ln >= 3.6
                    for lv in range(levels):
                        zf = z0 + lv * fh
                        for j in range(nb):
                            s = (j + 0.5) * bay
                            if shop_front and lv == 0:                  # devanture vitree (vitrine garnie + porte) : un grand panneau
                                if j == 0:
                                    sw = min(ln - 0.5, 5.2)
                                    sh_ = min(fh - 0.12, 2.8)
                                    self.panel(p0, t, n, ln / 2, zf + 0.1, sw, sh_, cm.dev_cell(shop_k), off=0.045, mat="cm_devanture#d")
                                    shop_geom = (p0, t, n, ln, sw, zf, sh_)
                                continue
                            if lv == 0 and is_front and j == nb // 2:
                                if kind == "hangar":
                                    self.panel(p0, t, n, s, zf, min(3.2, ln - 0.3), min(3.2, fh - 0.3), SHOPFRONT)
                                elif kind == "church":
                                    self.panel(p0, t, n, s, zf, min(2.0, ln - 0.2), min(3.2, fh - 0.4), DOORS[0])
                                else:
                                    self.panel(p0, t, n, s, zf, min(1.15, ln - 0.15), min(2.25, fh - 0.25), door)
                                continue
                            if kind == "hut" and not (j == 0 and i % 2 == 0):
                                continue
                            if kind == "hangar":
                                w, h, z, uv = min(1.4, bay * 0.5), 0.8, zf + fh - 1.3, SMALLWIN
                            elif kind == "church":
                                w, h, z, uv = min(1.0, bay * 0.4), fh * 0.55, zf + fh * 0.25, ARCHWIN
                            elif kind == "shop" and lv == 0 and (is_front or ln > 5):
                                w, h, z, uv = bay * 0.82, 2.3, zf, SHOPFRONT
                            elif porch and is_front and lv >= 1 and j == nb // 2:
                                w, h, z, uv = min(1.15, bay * 0.7), 2.2, zf, french
                            elif kind == "hut":
                                w, h, z, uv = min(0.7, bay * 0.45), 0.7, zf + 1.0, SMALLWIN
                            else:
                                w, h, z, uv = min(1.1, bay * 0.62), 1.3, zf + 0.9, win
                            if w < 0.45:
                                continue
                            self.panel(p0, t, n, s, z, w, h, uv)
                            if detail >= 2 and uv is win and n[0] * road_vec[0] + n[1] * road_vec[1] > -0.2:   # appui / linteau (facades visibles)
                                m = p0 + t * s + n * 0.06
                                ang = math.atan2(t[1], t[0])
                                self.box(trim + "#d", m, z - 0.09, ang, w / 2 + 0.1, 0.09, 0.09, bottom=True)
                                self.box(trim + "#d", m, z + h, ang, w / 2 + 0.12, 0.07, 0.11, bottom=True)

        # commerce : enseigne, toile rayee, caisses / sacs / casiers devant la devanture (si la place devant est libre)
        if shop_geom is not None:
            p0, t, n, ln, sw, zf, sh_ = shop_geom
            dep = 1.5
            zone = Polygon([p0 + t * (ln / 2 - sw / 2) + n * 0.2, p0 + t * (ln / 2 + sw / 2) + n * 0.2,
                            p0 + t * (ln / 2 + sw / 2) + n * (dep + 0.6), p0 + t * (ln / 2 - sw / 2) + n * (dep + 0.6)])
            if self.sign_cb is not None:                    # enseigne peinte sur la bande du haut de la devanture
                emat, euv = self.sign_cb(SHOP_SIGN.get(shop_k, "BOUTIQUE"))
                self.panel(p0, t, n, ln / 2, zf + sh_ - 0.5, sw * 0.86, 0.42, euv, off=0.06, mat=emat + "#d")
            if (clear is None or clear(zone)) and not poly.buffer(-0.05).intersects(zone):
                ang_f = math.atan2(-t[1], -t[0])               # repere commerce.Frame : +b = sortie de facade
                fr = cm.Frame(*(p0 + t * (ln / 2)), zf, ang_f)
                P_ = cm.Parts()
                toile = cm.TOILE_BLEUE if rng.random() < 0.5 else cm.TOILE_ROUGE
                cm._awning(fr, 0, sw + 0.6, 0.05, dep, zf + sh_ - 0.05, zf + sh_ - 0.6, toile, P_)
                for sd in (-1, 1):
                    P_.add("bois", ex3d.box(*fr.at(sd * (sw / 2 + 0.2), dep - 0.05), zf, ang_f, 0.04, 0.04, sh_ - 0.62, 1.0))
                if detail >= 2:
                    cm.crate_stack(fr, -sw / 4, 0.95, rng, P_, cols=int(rng.integers(2, 4)), rows=2)
                    if rng.random() < 0.7:
                        cm.sacks(fr, sw / 4, 0.9, rng, P_, n=int(rng.integers(3, 6)))
                    if rng.random() < 0.5:
                        cm.soda_stack(fr, 0.0, 1.1, rng, P_, cols=2, rows=int(rng.integers(2, 4)))
                for m_, pl_ in P_.items():
                    self.acc(m_).add(*ex3d.merge(pl_))

        # soubassement, chainages entre etages, poteaux d'angle
        if detail >= 2 and kind not in ("openroof", "hut") and not stilt:
            for ring in rings:
                k = len(ring)
                for i in range(k):
                    p0, p1, prev = ring[i], ring[(i + 1) % k], ring[i - 1]
                    t = p1 - p0
                    ln = float(np.linalg.norm(t))
                    if ln < 0.6:
                        continue
                    ang = math.atan2(t[1], t[0])
                    mid = (p0 + p1) / 2
                    self.box("beton#d", mid, bottom, ang, ln / 2 + 0.05, 0.08, z0 + 0.14 - bottom)
                    for lv in range(1, levels + 1):
                        self.box(trim + "#d", mid, z0 + lv * fh - 0.16, ang, ln / 2 + 0.04, 0.055, 0.16, bottom=True)
                    a = p0 - prev
                    la = float(np.linalg.norm(a))
                    if la > 0.6 and abs(a[0] * t[1] - a[1] * t[0]) / (la * ln) > 0.5:
                        self.box((trim if trim != "trim_brique" else "trim_blanc") + "#d", p0, z0, ang, 0.11, 0.11, top - z0)

        # toit
        shape = str(tags.get("roof:shape", ""))
        rect_fill = area / max(poly.minimum_rotated_rectangle.area, 1e-6)
        flat = shape == "flat" or (not shape and kind in ("house", "shop") and area > 30 and levels >= 2 and not stilt and rng.random() < 0.14)
        rects = None
        if not flat:
            if rect_fill >= 0.87 and not poly.interiors:
                q = pts @ np.column_stack([ax, bx])
                rects = [(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())]
                if rect_fill < 0.99:                        # rectangle imparfait : meme surface, pas de toit qui deborde
                    x0, y0, x1, y1 = rects[0]
                    k = math.sqrt(rect_fill)
                    cx, cy, ha, hb = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * k, (y1 - y0) / 2 * k
                    rects = [(cx - ha, cy - hb, cx + ha, cy + hb)]
            else:
                rects = rectangles(poly, ax, bx)
        if rects:
            if kind != "openroof":
                self.cap("beton#d", poly, top - 0.02)       # plafond : aucun jour sous le toit
            if shape in ("hipped", "pyramidal"):
                style = "hip"
            elif shape == "gabled" or kind in ("church", "school", "hut"):
                style = "gable"
            elif kind in ("house", "hut") and area < 52 and len(rects) == 1 and roof.startswith("roof_tin") and rng.random() < 0.35:
                style = "shed"                                      # toit a une pente (petites maisons en tole)
            else:
                style = "hip" if rng.random() < 0.28 else "gable"
            main = None
            for r_i, r in enumerate(rects):
                if style == "shed":
                    self.roof_shed(r, ax, bx, top, mats, detail, rng)
                    main = ((ax * 0 + 0), ax, bx, 1.0, 1.0, 0.0)
                    break
                res = self.roof_rect(r, ax, bx, top + 0.01 * r_i, style, mats, detail, rng,
                                     gable_window=kind == "house" and detail >= 1, ov=0.25 if kind == "hut" else 0.45)
                main = main or res
            ctr, u, v, la, lb, rise = main
            if style == "shed":
                rise = 0.0
            if detail >= 1 and kind == "house" and style == "gable" and roof.startswith("roof_tile") and la >= 3.5 and lb >= 2.4 \
                    and rise > 2.0 and len(rects) == 1 and rng.random() < (0.45 if self.highland else 0.15):
                s = 1 if (v[0] * road_vec[0] + v[1] * road_vec[1]) >= 0 else -1
                for along in (-la * 0.42, la * 0.42):
                    self.dormer(ctr, u, v, s, lb, rise, top, along, mats)
            if detail >= 2 and kind == "house" and rise > 1.2 and rng.random() < 0.3:     # cheminee
                c = ctr + u * la * 0.5 + v * lb * 0.35
                zc = top + rise * 0.5
                self.box("wall_brick#d", c, zc, math.atan2(u[1], u[0]), 0.25, 0.25, rise * 0.5 + 0.55)
                self.box("trim_gris#d", c, zc + rise * 0.5 + 0.55, math.atan2(u[1], u[0]), 0.32, 0.32, 0.1)
            if kind == "church":
                self.steeple(poly, outer, front, z0, bottom, top + rise, mats, detail)
        else:                                               # toit-terrasse ou forme libre
            self.cap(roof if roof.startswith("roof_tin") else "beton", poly, top)
            for ring in rings:
                for p0, p1 in zip(ring, np.roll(ring, -1, axis=0)):
                    t = p1 - p0
                    ln = float(np.linalg.norm(t))
                    if ln > 0.3:
                        self.box(trim, (p0 + p1) / 2, top - 0.05, math.atan2(t[1], t[0]), ln / 2 + 0.05, 0.11,
                                 0.6 if flat else 0.3)
            if flat and kind in ("house", "shop") and detail >= 1:
                for p in outer[::2]:                                # poteaux d'attente du futur etage (maison inachevee)
                    self.box("beton#d", p, top, 0.0, 0.1, 0.1, 1.1)
                if rng.random() < 0.5:                              # citerne d'eau sur la dalle
                    c0 = np.asarray(poly.representative_point().coords[0])
                    self.box("roof_tin_blue#d", c0, top, 0.0, 0.45, 0.45, 0.9)

        if porch:
            p0, t, n, ln, depth = porch
            self.veranda(p0, t, n, ln, z0, bottom, levels, depth, mats)
            return zone
        return None

    def steeple(self, poly, outer, front, z0, bottom, roof_top, mats, detail):
        """Clocher au-dessus de l'entree des eglises."""
        wall, _, trim = mats
        p0, p1 = outer[front], outer[(front + 1) % len(outer)]
        t = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
        n = np.array([t[1], -t[0]])
        hw = float(np.clip(math.sqrt(poly.area) * 0.13, 0.9, 2.2))
        c = (p0 + p1) / 2 - n * (hw - 0.15)
        ang = math.atan2(t[1], t[0])
        zt = roof_top + 2.2
        self.box(wall, c, bottom, ang, hw, hw, zt - bottom)
        self.box(trim, c, zt, ang, hw + 0.15, hw + 0.15, 0.25, bottom=True)
        apex = np.array([c[0], c[1], zt + hw * 2.6])
        a = [c - t * hw + n * hw, c + t * hw + n * hw, c + t * hw - n * hw, c - t * hw - n * hw]
        for q0, q1 in zip(a, a[1:] + a[:1]):
            out = (q0 + q1) / 2 - c
            self.tri("roof_tile", [[q0[0], q0[1], zt + 0.25], [q1[0], q1[1], zt + 0.25], apex],
                     [[0, 0], [2 * hw / TW, 0], [hw / TW, 1.2]], [out[0], out[1], 0.4])
        for side, nn in ((n, t), (t, -n), (-t, n)):
            q = c + side * hw
            self.panel(q - nn * hw, nn, side, hw, zt - 1.8, hw * 0.8, 1.4, ARCHWIN)
        self.box("bois#d", c, apex[2] - 0.1, ang, 0.06, 0.06, 1.1)
        self.box("bois#d", c, apex[2] + 0.55, ang, 0.32, 0.05, 0.1)
