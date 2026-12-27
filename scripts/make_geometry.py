#!/usr/bin/env python3
"""Construit la geometrie (relief, route, maisons, villages, vegetation) par troncons de 2 km.
Sortie : work/tiles/tile_NN.json (maillages), tile_NN_trees.csv, work/manifest.json, work/route.csv.
Les maillages sont ensuite assembles et exportes par Blender (scripts/blender_build.py)."""
import argparse, json, math, os
import numpy as np
import shapely
import shapely.affinity
import mapbox_earcut as earcut
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
import atlas as atl
from PIL import Image
import extras as ex3d
import ponts
import houses as hs
import decor
import commerce as cm
import props as pr
import junctions as jc
import network
import water as eau_mod
from common import transformers, load_json, save_json

STEP = 5.0          # m entre deux stations le long de la route
TILE_ST = 400       # stations par troncon (2 km)
ROAD_HALF = 4.2     # demi-largeur de chaussee (8,4 m : RN1/RN2/RN7 reelles, deux voies + marge)
SHOULDER = 5.1      # fin de l'accotement (bord etroit, ~0,9 m)
W_MAX = 300.0       # demi-largeur du relief genere
OFFS_POS = [ROAD_HALF, ROAD_HALF + 0.3, SHOULDER, 6.4, 7.8, 9.3, 11, 15, 20, 27, 36, 48, 62, 80, 102, 130, 165, 210, 260, 300]
# metres par repetition de texture : plus petit = plus de pixels par metre = sol plus net de pres (ex-valeurs : 8, 6, 8, 7, 6, 5, 10, 3, 9).
# TILE_SCALE (env, defaut 1.0) les multiplie ; 1.6 redonne a peu pres l'ancien rendu.
_TS = float(os.environ.get("TILE_SCALE", "1.0"))
TEXM = {k: v * _TS for k, v in {"grass": 4.5, "laterite": 3.5, "rock": 4.5, "forest": 4.0, "paddy": 3.5, "mud": 3.0, "water": 10, "shoulder": 2.4, "falaise": 5.0}.items()}
KIND = {"road_main": "GND", "road_minor": "GND", "road_pave": "GND", "track": "GND", "road_gravel": "GND", "road_beton": "GND", "road_terre": "GND", "road_edge": "GND", "road_plain": "GND", "zebra": "DETAIL", "bordure": "DETAIL"}
for _m in TEXM:
    KIND[_m] = "GND"
KIND.update(cm.KIND_HINT)
KIND.update({"sac_charbon_rose": "SOLID", "sac_charbon_rouge": "SOLID", "sac_charbon_gris": "SOLID", "paille_sac": "DETAIL", "charbon_bois": "DETAIL", "trottoir": "GND", "beton": "SOLID", "pole": "SOLID", "borne": "SOLID", "fuel": "SOLID", "brique": "SOLID"})
SH, GR, LA, RO, FO, PA, MU, WA, CL = range(9)
CLS = {SH: "shoulder", GR: "grass", LA: "laterite", RO: "rock", FO: "forest", PA: "paddy", MU: "mud", WA: "water", CL: "falaise"}


def edge_profile(a):
    """Profil du bord de route (m, negatif = plus bas que la chaussee) en fonction de la distance a l'axe :
    petite levre de bitume (6 cm) a 3,5 m, accotement incline jusqu'a 5,5 m (-12 cm), puis retour progressif au terrain."""
    a = np.asarray(a, float)
    lip = -0.06 * np.clip((a - ROAD_HALF) / 0.3, 0, 1)
    slope_ = -0.06 * np.clip((a - ROAD_HALF - 0.3) / (SHOULDER - ROAD_HALF - 0.3), 0, 1)
    return (lip + slope_) * np.exp(-np.maximum(a - SHOULDER, 0) / 2.2)


def ditch_profile(a, depth=0.28):
    """Cunette de drainage a ~8 m de l'axe (comme sur la RN1)."""
    a = np.asarray(a, float)
    return depth * np.exp(-((a - 8.0) / 1.7) ** 2)


class Acc:
    def __init__(self):
        self.v, self.uv, self.f, self.n = [], [], [], 0

    def add(self, V, UV, F):
        V = np.asarray(V, float).reshape(-1, 3)
        UV = np.asarray(UV, float).reshape(-1, 2)
        F = np.asarray(F, np.int64).reshape(-1, 3)
        if len(F) == 0:
            return
        self.v.append(V)
        self.uv.append(UV)
        self.f.append(F + self.n)
        self.n += len(V)

    def finish(self):
        return np.vstack(self.v), np.vstack(self.uv), np.vstack(self.f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--max-trees", type=int, default=600000)
    ap.add_argument("--grass", type=float, default=1.0)
    ap.add_argument("--grass-cap", type=int, default=80000)
    ap.add_argument("--tree-cap", type=int, default=14000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--corridor", type=float, default=450, help="rayon OSM autour de la route : le relief couvre toutes les maisons")
    ap.add_argument("--villages", default="oui", choices=["oui", "non"], help="non = uniquement les batiments reels d'OSM")
    ap.add_argument("--house-detail", default="normal", choices=["leger", "normal", "ultra"])
    ap.add_argument("--fuel-km", type=float, default=12.0, help="une station-service environ tous les N km en plus de celles d'OpenStreetMap (0 = seulement OSM)")
    ap.add_argument("--pothole-depth", type=float, default=1.0, help="profondeur des nids-de-poule (1 = normal, 1.5 = tres profonds, 0 = aucun)")
    ap.add_argument("--pad", type=float, default=0, help="prolongement (m) de la route ET du sol avant le depart et apres l'arrivee : plus de bord de carte ni de falaise etiree derriere le bus (0 = aucun)")
    ap.add_argument("--far", type=float, default=2500, help="distance (m) du relief lointain visible (collines a l'horizon), sans arbres ni collision ; 0 = aucun")
    ap.add_argument("--terraces", default="oui", choices=["oui", "non"], help="rizieres en terrasses sur les pentes (relief en marches)")
    ap.add_argument("--props", default="normal", choices=["non", "leger", "normal", "dense"], help="PNJ, gendarmes, voitures gareess, camionnettes, tuk-tuk (ultra legers, une seule palette de couleurs)")
    ap.add_argument("--gend-km", type=float, default=8.0, help="un poste de gendarmerie environ tous les N km (0 = aucun)")
    a = ap.parse_args()
    W = a.work
    rng = np.random.default_rng(a.seed)
    road = load_json(f"{W}/road.json")
    osm = load_json(f"{W}/osm.json")
    if os.path.exists(f"{W}/osm_extra.json"):
        ex_ = load_json(f"{W}/osm_extra.json")
        osm["ways"] += ex_["ways"]
        osm["nodes"] += ex_["nodes"]
    D = np.load(f"{W}/dem.npz")
    fwd, inv = transformers()
    dem = D["dem"]
    west, north, ddx, ddy = float(D["west"]), float(D["north"]), float(D["dx"]), float(D["dy"])

    def dem_h(x, y):
        x = np.asarray(x, float)
        shp = x.shape
        lon, lat = inv.transform(x.ravel(), np.asarray(y, float).ravel())
        col = (np.asarray(lon) - west) / ddx - 0.5
        row = (north - np.asarray(lat)) / ddy - 0.5
        return map_coordinates(dem, [row, col], order=1, mode="nearest").reshape(shp)

    # ------------------------------------------------------------------ axe de la route
    P = np.array(road["pts"], float)
    # PROLONGEMENT : la route continue en ligne droite avant le depart et apres l'arrivee (sol, accotements, vegetation, relief identiques).
    # Sans ca, la bande de terrain s'arretait net au km 0 : falaise a la texture etiree juste derriere le bus.
    PADK = int(max(a.pad, 0) / STEP) if len(P) > 30 else 0
    if PADK > 0:
        d0_ = P[12] - P[0]
        d1_ = P[-1] - P[-13]
        d0_ /= max(float(np.hypot(*d0_)), 1e-9)
        d1_ /= max(float(np.hypot(*d1_)), 1e-9)
        P = np.vstack([P[0] - d0_ * STEP * np.arange(PADK, 0, -1)[:, None], P, P[-1] + d1_ * STEP * np.arange(1, PADK + 1)[:, None]])
        print(f"prolongement de la route : {PADK * STEP:g} m avant le depart et apres l'arrivee", flush=True)
    P = np.column_stack([gaussian_filter1d(P[:, 0], 2.0, mode="nearest"),
                         gaussian_filter1d(P[:, 1], 2.0, mode="nearest")])
    n = len(P)
    S = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.hypot(T[:, 0], T[:, 1]), 1e-9)[:, None]
    N = np.column_stack([-T[:, 1], T[:, 0]])
    heading = np.arctan2(T[:, 1], T[:, 0])
    curv = gaussian_filter1d(np.gradient(np.unwrap(heading), S), 3.0, mode="nearest")

    h0 = dem_h(P[:, 0], P[:, 1])
    ROADH = gaussian_filter1d(h0, 8, mode="nearest")
    mx = 0.09 * STEP
    for i in range(1, n):
        ROADH[i] = min(max(ROADH[i], ROADH[i - 1] - mx), ROADH[i - 1] + mx)
    for i in range(n - 2, -1, -1):
        ROADH[i] = min(max(ROADH[i], ROADH[i + 1] - mx), ROADH[i + 1] + mx)
    tree = cKDTree(P)
    ntile = (n - 1) // TILE_ST + 1

    CARVE = {"fn": None}
    TERR = {"on": a.terraces == "oui"}
    DITCH = {"f": None}      # 1 = cunette creusee, 0 = pas de cunette (rizieres, ponts)

    def terrain_h(x, y, carve=True):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        xr, yr = x.ravel(), y.ravel()
        d, i = tree.query(np.column_stack([xr, yr]))
        dh = dem_h(x, y).ravel()
        rh = ROADH[i]
        blend = np.clip(np.abs(dh - rh) * 1.6, 6, 45)
        t = np.clip((d - ROAD_HALF - 2.75) / blend, 0, 1)
        t = t * t * (3 - 2 * t)
        h = rh * (1 - t) + dh * t
        micro = 0.30 * np.sin(xr * 0.19 + 1.0) * np.sin(yr * 0.23 - 0.5) + 0.20 * np.sin(xr * 0.07 + yr * 0.05)
        h = h + micro * np.clip((d - 12) / 25, 0, 1)      # petites bosses naturelles loin de la route
        flat = np.clip(1.0 - np.abs(dh - rh) / 2.5, 0, 1)   # pas de cunette dans les talus de deblai/remblai
        fd = DITCH["f"][i] if DITCH["f"] is not None else 1.0
        h = h + edge_profile(d) - ditch_profile(d) * flat * fd
        if TERR["on"] and U_farm is not None:
            h = terraced(xr, yr, h, d, dh)
        if carve and CARVE["fn"] is not None:
            h = h - CARVE["fn"](xr, yr)
        return h.reshape(x.shape)

    def terraced(xr, yr, h, d, dh):
        """Rizieres en terrasses : sur les pentes dans les champs OSM, le sol devient une suite de PLATS (planches de riziere) separes
        par de petits talus. Contour = hauteur du terrain : les marches suivent naturellement les courbes de niveau."""
        far_ = d > 26.0
        cand = np.flatnonzero(far_ & (np.abs(d) < min(w_max, 172.0)))
        if not len(cand):
            return h
        ins = shapely.contains_xy(U_farm, xr[cand], yr[cand])
        cand = cand[ins]
        if not len(cand):
            return h
        e = 12.0
        gx = (dem_h(xr[cand] + e, yr[cand]) - dem_h(xr[cand] - e, yr[cand])) / (2 * e)
        gy = (dem_h(xr[cand], yr[cand] + e) - dem_h(xr[cand], yr[cand] - e)) / (2 * e)
        sl = np.hypot(gx, gy)                                   # pente (m/m)
        deg = np.degrees(np.arctan(sl))
        use = (deg > 3.0) & (deg < 20)
        if not use.any():
            return h
        c2 = cand[use]
        tread = 20.0                                             # largeur moyenne d'une planche (m), vue a l'echelle du maillage
        step = np.clip(sl[use] * tread, 0.8, 2.4)                # hauteur d'une marche
        hh = dh[c2]
        u = hh / step
        fr = u - np.floor(u)
        k = np.clip((fr - 0.62) / 0.38, 0, 1)                    # 62 % plat, 38 % talus (lisible avec le maillage)
        k = k * k * (3 - 2 * k)
        ht = step * (np.floor(u) + k)
        wgt = np.clip((d[c2] - 26.0) / 18.0, 0, 1) * np.clip((170.0 - d[c2]) / 30.0, 0, 1)              # fondu pres de la route
        h = h.copy()
        h[c2] = h[c2] + (ht - hh) * wgt
        return h

    def tile_of_xy(xy):
        _, i = tree.query(np.asarray(xy, float).reshape(-1, 2))
        return np.minimum(i // TILE_ST, ntile - 1)

    w_max = max(W_MAX, a.corridor + 60)
    offs_pos = OFFS_POS + [o for o in (360, 430, 520, 610, 710, 820, 940, 1060) if o <= w_max + 90]
    if TERR["on"]:      # terrasses : colonnes de relief tous les 7 m entre 20 et 170 m (sinon le maillage est trop grossier pour des marches)
        offs_pos = [o for o in offs_pos if o < 20 or o > 170] + [float(o) for o in range(20, 171, 7)]
        offs_pos = sorted(set(offs_pos))
    # collines lointaines : quelques colonnes de relief tres espacees (pas d'arbres, pas de collision) pour avoir un vrai horizon
    if a.far > offs_pos[-1] + 200:
        offs_pos += [o for o in (1300, 1650, 2050, 2500, 3000, 3600) if offs_pos[-1] < o <= a.far]
    corridor = LineString(P[::3]).buffer(w_max - 15, cap_style=2)
    shapely.prepare(corridor)

    # ------------------------------------------------------------------ occupation du sol OSM
    def poly_of(w):
        pts = w["pts"]
        if len(pts) < 4 or not np.allclose(pts[0], pts[-1]):
            return None
        try:
            p = Polygon(pts)
            if not p.is_valid:
                p = p.buffer(0)
            if p.is_empty:
                return None
            if p.geom_type == "MultiPolygon":
                p = max(p.geoms, key=lambda g: g.area)
            return p
        except Exception:  # noqa
            return None

    wood, farm, resid, water, rockp, bways, minor = [], [], [], [], [], [], []
    for w in osm["ways"]:
        t = w["tags"]
        if "building" in t:
            p = poly_of(w)
            if p is None and len(w["pts"]) >= 3:          # contour non ferme dans OSM : on le ferme au lieu de le perdre
                p = poly_of(dict(w, pts=list(w["pts"]) + [w["pts"][0]]))
            if p is not None and t.get("building") != "no":
                bways.append((p, t, w.get("id", len(bways))))
            continue
        if "waterway" in t and len(w["pts"]) >= 2:
            wd = {"river": 7, "canal": 4, "stream": 2.5}.get(t["waterway"], 1.5)
            water.append(LineString(w["pts"]).buffer(wd))
            continue
        if "highway" in t:
            minor.append(w)
            continue
        p = poly_of(w)
        if p is None:
            continue
        nat, lu = t.get("natural"), t.get("landuse")
        if nat in ("wood", "scrub", "heath") or lu == "forest":
            wood.append(p)
        elif lu in ("farmland", "paddy", "meadow", "orchard", "vineyard") or t.get("crop") == "rice" or nat == "wetland":
            farm.append(p)
        elif lu in ("residential", "commercial", "retail", "industrial"):
            resid.append(p)
        elif nat == "water" or lu in ("reservoir", "basin"):
            water.append(p)
        elif nat in ("bare_rock", "scree"):
            rockp.append(p)

    def union(lst):
        if not lst:
            return None
        u = unary_union(lst)
        shapely.prepare(u)
        return u

    U_wood, U_farm, U_resid, U_water, U_rock = map(union, (wood, farm, resid, water, rockp))

    def inside(U, x, y):
        x = np.asarray(x, float)
        if U is None:
            return np.zeros(x.shape, bool)
        return shapely.contains_xy(U, x.ravel(), np.asarray(y, float).ravel()).reshape(x.shape)

    acc = {}

    def A(mat):
        if mat not in acc:
            acc[mat] = Acc()
        return acc[mat]

    # ------------------------------------------------------------------ digues, rivieres, ponts
    def regrade(h, g=0.09):
        mx_ = g * STEP
        for i_ in range(1, len(h)):
            h[i_] = min(max(h[i_], h[i_ - 1] - mx_), h[i_ - 1] + mx_)
        for i_ in range(len(h) - 2, -1, -1):
            h[i_] = min(max(h[i_], h[i_ + 1] - mx_), h[i_ + 1] + mx_)

    wet = np.zeros(n, bool)
    for U_ in (U_farm, U_water):
        if U_ is not None:
            for off_ in (-14.0, 0.0, 14.0):
                q_ = P + N * off_
                wet |= shapely.contains_xy(U_, q_[:, 0], q_[:, 1])
    ROADH += gaussian_filter1d(wet.astype(float) * 1.7, 12, mode="nearest")   # digue : route surelevee dans les rizieres
    regrade(ROADH)
    print(f"digues : {int(wet.sum()) * STEP:.0f} m de route en rizieres / zones d'eau", flush=True)

    RIV = {"river": (7.0, 2.4), "canal": (4.0, 1.6), "stream": (2.5, 1.0), "drain": (1.5, 0.6)}
    rivers = []
    for w in osm["ways"]:
        wt = w["tags"].get("waterway")
        if wt in RIV and len(w["pts"]) >= 2:
            ln_ = LineString(w["pts"])
            if ln_.length > 4:
                rivers.append((ln_, RIV[wt][0], RIV[wt][1], wt))
    cp_, chw_, cdp_ = [], [], []
    for ln_, hw_, dp_, wt_ in rivers:
        for s_ in np.arange(0, ln_.length, 3.0):
            q_ = ln_.interpolate(s_)
            cp_.append((q_.x, q_.y))
            chw_.append(hw_)
            cdp_.append(dp_)
    bridges = []
    canaux = set()             # ponts sur canal : poutres beton (rivieres : treillis metallique)
    if cp_:
        cp_, chw_, cdp_ = np.array(cp_), np.array(chw_), np.array(cdp_)
        ctree_ = cKDTree(cp_)

        def carve_fn(xr, yr):
            d_, i_ = ctree_.query(np.column_stack([xr, yr]))
            u_ = np.clip((d_ - chw_[i_]) / 3.0, 0, 1)
            return cdp_[i_] * np.where(d_ <= chw_[i_], 1.0, 0.5 * (1 + np.cos(np.pi * u_)))
        CARVE["fn"] = carve_fn
        route_ls = LineString(P[::2])
        for ln_, hw_, dp_, wt_ in rivers:
            if hw_ < 4.0:
                continue
            it_ = route_ls.intersection(ln_)
            pts_ = [it_] if it_.geom_type == "Point" else list(getattr(it_, "geoms", []))
            for pt_ in pts_:
                if pt_.geom_type != "Point":
                    continue
                ic_ = int(tree.query([pt_.x, pt_.y])[1])
                half_ = int((hw_ + 6) / STEP) + 1
                i0_, i1_ = max(ic_ - half_, 0), min(ic_ + half_, n - 1)
                if i1_ - i0_ >= 4:
                    ROADH[i0_:i1_ + 1] = np.linspace(ROADH[i0_], ROADH[i1_], i1_ - i0_ + 1)
                    bridges.append((i0_, i1_))
                    if wt_ == "canal":
                        canaux.add(i0_)
    print(f"cours d'eau : {len(rivers)}, ponts : {len(bridges)}", flush=True)

    # ------------------------------------------------------------------ relief (bande le long de la route)
    fdit = np.ones(n)
    fdit[wet] = 0.0
    for i0_, i1_ in bridges:
        fdit[max(i0_ - 4, 0):i1_ + 5] = 0.0
    DITCH["f"] = gaussian_filter1d(fdit, 3.0, mode="nearest")
    offs = np.array([-o for o in offs_pos[::-1]] + offs_pos)
    m = len(offs)
    jskip = len(offs_pos) - 1
    OE = np.tile(offs, (n, 1))
    lim = np.where(np.abs(curv) > 1e-4, 0.8 / np.maximum(np.abs(curv), 1e-4), 1e9)
    lim = np.maximum(lim, 4.0)[:, None]
    left_inner = (curv > 0)[:, None]
    OE = np.where((OE > 0) & left_inner, np.minimum(OE, lim), OE)
    OE = np.where((OE < 0) & ~left_inner, np.maximum(OE, -lim), OE)
    X = P[:, 0:1] + N[:, 0:1] * OE
    Y = P[:, 1:2] + N[:, 1:2] * OE
    Z = terrain_h(X, Y)
    Z = np.where(np.abs(OE) <= SHOULDER + 0.01, ROADH[:, None] + edge_profile(np.abs(OE)), Z)
    for i0_, i1_ in bridges:      # sous le pont : vide jusqu'au lit (les stations d'extremite restent au niveau = berges)
        for i_ in range(i0_ + 1, i1_):
            near_ = np.abs(OE[i_]) <= 14.0
            Z[i_, near_] = np.minimum(terrain_h(X[i_, near_], Y[i_, near_]), ROADH[i_] - 3.8)
    Vall = np.stack([X, Y, Z], -1).reshape(-1, 3)

    ii, jj = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    v00 = ii * m + jj
    v10 = (ii + 1) * m + jj
    v11 = (ii + 1) * m + jj + 1
    v01 = ii * m + jj + 1
    keep = jj != jskip

    # ---- CORRECTIF « glissement de terrain sur la route » ------------------------------------------------
    # Dans les lacets (et partout ou la route repasse a cote d'elle-meme), la bande de relief de chaque station
    # s'etend sur 300 m de chaque cote, donc PAR-DESSUS l'autre branche de la route. Les grands quadrilateres du relief
    # (offsets 20 a 300 m) sont interpoles lineairement entre deux hauteurs differentes : ils recouvraient la chaussee de
    # l'autre branche (terrain brun/orange a aretes diagonales, vehicules et departs « dans la colline »).
    # On retire donc tout quadrilatere qui passe a moins de ROAD_HALF + 5 m de l'axe d'une AUTRE branche de la route
    # (station voisine a plus de FOREIGN_MIN_IDX stations de trace). Cette autre branche possede son propre relief fin
    # (offsets 3,5 a 11 m tous les ~3 m) qui couvre la zone retiree : pas de trou, plus de recouvrement.
    FOREIGN_MIN_IDX = 12                       # stations (60 m de trace) : au-dela, un segment voisin est une AUTRE branche
    FOREIGN_D = ROAD_HALF + 5.0                # couloir protege autour de l'axe de chaque branche (m)
    seg_buf_ = shapely.buffer(shapely.linestrings(np.stack([P[:-1], P[1:]], axis=1)), FOREIGN_D, quad_segs=2)
    seg_tree_ = shapely.STRtree(seg_buf_)
    cq_ = np.zeros((n - 1, m - 1), bool)       # quad (i, j) qui passe sur une autre branche de route
    for a0_ in range(0, n - 1, 600):
        a1_ = min(a0_ + 600, n - 1)
        qc_ = np.stack([np.stack([X[a0_:a1_, :-1], Y[a0_:a1_, :-1]], -1),
                        np.stack([X[a0_ + 1:a1_ + 1, :-1], Y[a0_ + 1:a1_ + 1, :-1]], -1),
                        np.stack([X[a0_ + 1:a1_ + 1, 1:], Y[a0_ + 1:a1_ + 1, 1:]], -1),
                        np.stack([X[a0_:a1_, 1:], Y[a0_:a1_, 1:]], -1)], axis=2).reshape(-1, 4, 2)
        polys_ = shapely.polygons(np.concatenate([qc_, qc_[:, :1]], axis=1))
        qi_, sj_ = seg_tree_.query(polys_, predicate="intersects")
        bad_ = np.abs(sj_ - (a0_ + qi_ // (m - 1))) > FOREIGN_MIN_IDX
        # Un quadrilatere dont tous les coins sont SOUS la chaussee de l'autre branche ne peut pas la recouvrir : on le garde
        # (villes, digues, rizieres : retirer ces quadrilateres laissait des TROUS dans le sol car la bande fine de l'autre branche ne fait que 11 m).
        zq_ = np.stack([Z[a0_:a1_, :-1], Z[a0_ + 1:a1_ + 1, :-1], Z[a0_ + 1:a1_ + 1, 1:], Z[a0_:a1_, 1:]], axis=2).reshape(-1, 4).max(1)
        bad_ &= zq_[qi_] > ROADH[np.minimum(sj_, n - 1)] + 0.25
        flat_ = np.zeros(len(polys_), bool)
        flat_[qi_[bad_]] = True
        cq_[a0_:a1_] = flat_.reshape(a1_ - a0_, m - 1)
    keep = keep & ~cq_
    if cq_.any():
        print(f"lacets / branches voisines : {int(cq_.any(axis=1).sum()) * STEP:.0f} m de route, {int(cq_.sum())} quadrilateres de relief retires", flush=True)
    cx = (X[:-1, :-1] + X[1:, :-1] + X[1:, 1:] + X[:-1, 1:]) / 4
    cy = (Y[:-1, :-1] + Y[1:, :-1] + Y[1:, 1:] + Y[:-1, 1:]) / 4
    offc = np.abs((OE[:-1, :-1] + OE[:-1, 1:]) / 2)
    V0 = np.stack([X[:-1, :-1], Y[:-1, :-1], Z[:-1, :-1]], -1)
    V1 = np.stack([X[1:, :-1], Y[1:, :-1], Z[1:, :-1]], -1)
    V2 = np.stack([X[1:, 1:], Y[1:, 1:], Z[1:, 1:]], -1)
    V3 = np.stack([X[:-1, 1:], Y[:-1, 1:], Z[:-1, 1:]], -1)
    nv = np.cross(V2 - V0, V3 - V1)
    nz = np.abs(nv[..., 2]) / np.maximum(np.linalg.norm(nv, axis=-1), 1e-9)
    slope = np.degrees(np.arccos(np.clip(nz, 0, 1)))
    qarea = 0.5 * np.linalg.norm(nv, axis=-1)

    noise = np.sin(cx * 0.011 + 1.3) * np.sin(cy * 0.0093 + 0.4) + 0.5 * np.sin(cx * 0.031 + cy * 0.027)
    cls = np.where(noise > -0.9, GR, LA)
    cls = np.where(inside(U_resid, cx, cy), LA, cls)
    cls = np.where((slope > 24) & (slope <= 36), FO, cls)
    cls = np.where(inside(U_wood, cx, cy), FO, cls)
    cls = np.where(inside(U_farm, cx, cy) & (slope < (30 if TERR["on"] else 14)), PA, cls)   # terrasses : planches ET petits talus restent verts
    cls = np.where(inside(U_rock, cx, cy) | (slope > 36), RO, cls)
    if TERR["on"]:
        cls = np.where(inside(U_farm, cx, cy) & (slope >= 30) & (slope <= 60) & (offc > 26) & ~inside(U_rock, cx, cy), LA, cls)   # vrais talus raides : terre rouge
    cls = np.where((offc > w_max) & (cls == RO) & ~inside(U_rock, cx, cy), np.where(slope > 30, FO, GR), cls)      # collines lointaines : vert / foret, pas de facettes grises
    zc_ = (Z[:-1, :-1] + Z[1:, :-1] + Z[1:, 1:] + Z[:-1, 1:]) / 4
    _, qi_ = tree.query(np.column_stack([cx.ravel(), cy.ravel()]))
    rel_ = zc_ - ROADH[qi_].reshape(cx.shape)
    cls = np.where((rel_ > 1.5) & (slope > 24) & (offc <= 80), CL, cls)     # talus de deblai : falaise de laterite rouge
    cls = np.where(inside(U_water, cx, cy), WA, cls)
    ponds_ = None                                            # etangs proches de la route, pris EN ENTIER
    if U_water is not None:
        band_ = shapely.LineString(P[:, :2]).buffer(135.0)
        sel_w = [g_ for g_ in network.parts(U_water) if g_.area < 4e5 and g_.intersects(band_)]
        if sel_w:
            ponds_ = shapely.union_all(sel_w)
            deep_ = ponds_.buffer(-6.0)                      # lit en boue au fond ; au bord : herbe (pas de dents hors berge)
            wa_ = (cls == WA) & inside(ponds_, cx, cy)
            cls = np.where(wa_, np.where(inside(deep_, cx, cy), MU, GR), cls)
    cls = np.where(offc <= SHOULDER, SH, cls)
    if ponds_ is not None:                                   # le fond de l'etang passe sous la surface de l'eau
        low_ = ponds_.buffer(-1.5)
        Vall[inside(low_, Vall[:, 0], Vall[:, 1]), 2] -= 0.6
    for code, name in CLS.items():
        sel = keep & (cls == code)
        if not sel.any():
            continue
        a_, b_, c_, d_ = v00[sel], v10[sel], v11[sel], v01[sel]
        F = np.concatenate([np.stack([a_, b_, c_], 1), np.stack([a_, c_, d_], 1)], 0)
        used, invx = np.unique(F.ravel(), return_inverse=True)
        Vm = Vall[used]
        A(name).add(Vm, Vm[:, :2] / TEXM[name], invx.reshape(-1, 3))

    # ------------------------------------------------------------------ chaussee principale
    cols = np.array([-ROAD_HALF, 0.0, ROAD_HALF])
    RX = P[:, 0:1] + N[:, 0:1] * cols
    RY = P[:, 1:2] + N[:, 1:2] * cols
    RZ = np.repeat(ROADH[:, None], 3, axis=1)
    RZ[:, 1] += 0.06                       # bombement de la chaussee (ecoulement de l'eau)
    RV = np.stack([RX, RY, RZ], -1).reshape(-1, 3)
    RUV = np.stack([np.tile([0.0, 0.5, 1.0], (n, 1)), np.repeat((S / 28.0)[:, None], 3, axis=1)], -1).reshape(-1, 2)
    ri, rj = np.meshgrid(np.arange(n - 1), np.arange(2), indexing="ij")
    q00, q10, q11, q01 = ri * 3 + rj, (ri + 1) * 3 + rj, (ri + 1) * 3 + rj + 1, ri * 3 + rj + 1
    RF = np.concatenate([np.stack([q00.ravel(), q10.ravel(), q11.ravel()], 1),
                         np.stack([q00.ravel(), q11.ravel(), q01.ravel()], 1)], 0)
    br_seg_ = np.zeros(n, bool)
    for i0_, i1_ in bridges:
        br_seg_[max(i0_ - 3, 0):i1_ + 4] = True
    ph_rng = np.random.default_rng(a.seed + 91)
    ph_noise = 0.5 + 0.5 * np.sin(S * 0.0071 + 1.3) * np.sin(S * 0.0023 + 0.4)      # zones de route degradee (nids-de-poule en grappes)
    # Tronçons tranchés : ~1/3 de la route est tres degradee (beaucoup de trous, en grappes), le reste est une belle route quasi lisse.
    _zn = 0.5 + 0.5 * np.sin(S * 0.0013 + 0.9) * np.sin(S * 0.00057 + 2.1) + 0.25 * (ph_noise - 0.5)
    _bad = np.clip((_zn - 0.52) / 0.08, 0, 1)                       # 0 = bonne route, 1 = route trouee
    ph_p = 0.004 + 0.62 * _bad
    pot = {}
    pdm_ = float(a.pothole_depth)
    for i_ in range(2, n - 3):
        if pdm_ <= 0 or br_seg_[i_] or ph_rng.random() > ph_p[i_]:
            continue
        lst_h = []
        for _ in range(int(ph_rng.choice([1, 2, 3, 4], p=[0.4, 0.3, 0.2, 0.1]))):
            big_ = ph_rng.random() < 0.12                                  # gros nid-de-poule : plus large et nettement plus profond
            pa_ = ph_rng.uniform(0.35, 0.95) * (1.35 if big_ else 1.0)
            pb_ = ph_rng.uniform(0.30, 0.75) * (1.25 if big_ else 1.0)
            dep_ = (ph_rng.uniform(0.07, 0.22) + (0.08 if big_ else 0.0)) * pdm_     # cuvette de 7 a 30 cm (avant : 4 a 14 cm)
            ext_ = 1.45 * max(pa_, pb_)                                    # zone qui contient la cuvette + le bord casse
            if ext_ > STEP / 2 - 0.25:
                k_ = (STEP / 2 - 0.25) / ext_
                pa_, pb_, ext_ = pa_ * k_, pb_ * k_, ext_ * k_
            u0_ = ph_rng.uniform(-ROAD_HALF + ext_ + 0.15, ROAD_HALF - ext_ - 0.15)
            t0_ = ph_rng.uniform(ext_ + 0.05, STEP - ext_ - 0.05)
            lst_h.append((u0_, t0_, pa_, pb_, ph_rng.uniform(0, 3.14), dep_, ph_rng.uniform(0, 6.28), ph_rng.uniform(0, 6.28), ext_,
                          dep_ > 0.11 and ph_rng.random() < 0.45))        # flaque d'eau dans les nids profonds
        pot[i_] = lst_h
    sidx_ = np.arange(n)
    ri_all_ = np.concatenate([ri.ravel(), ri.ravel()])
    RF = RF[~np.isin(ri_all_, list(pot.keys()))]            # ces troncons de chaussee sont refaits en maillage fin (cuvettes reelles)
    A("road_main").add(RV, RUV, RF)

    def road_at(sf_, u_):
        """Point de la chaussee a l'abscisse fractionnaire sf_ (stations) et au decalage lateral u_ : meme surface que le maillage grossier."""
        x_ = np.interp(sf_, sidx_, P[:, 0]) + np.interp(sf_, sidx_, N[:, 0]) * u_
        y_ = np.interp(sf_, sidx_, P[:, 1]) + np.interp(sf_, sidx_, N[:, 1]) * u_
        z_ = np.interp(sf_, sidx_, ROADH) + 0.06 * (1.0 - np.abs(u_) / ROAD_HALF)
        return x_, y_, z_

    def fan(mat_, cen_, ring_, scale_=5.0):
        Vf_ = np.vstack([cen_[None, :], ring_])
        kf_ = np.arange(len(ring_))
        Ff_ = np.stack([np.zeros(len(ring_), int), kf_ + 1, (kf_ + 1) % len(ring_) + 1], 1)
        A(mat_).add(Vf_, Vf_[:, :2] / scale_, Ff_)

    uu0_ = np.linspace(-ROAD_HALF, ROAD_HALF, 13)               # grille grossiere (contient l'axe u = 0 : raccord exact avec le maillage voisin)
    n_pot = 0
    for i_, lst_ in pot.items():
        ul_ = list(uu0_)
        tl_ = list(np.linspace(0, STEP, 6))
        for h_ in lst_:                                          # maillage FIN autour de chaque trou : parois raides et fond plat
            ul_ += list(np.linspace(h_[0] - h_[8], h_[0] + h_[8], 13))
            tl_ += list(np.linspace(h_[1] - h_[8], h_[1] + h_[8], 13))
        ul_ = np.unique(np.round(np.clip(ul_, -ROAD_HALF, ROAD_HALF), 4))
        tl_ = np.unique(np.round(np.clip(tl_, 0, STEP), 4))
        NU_, NT_ = len(ul_) - 1, len(tl_) - 1
        U2_, T2_ = np.meshgrid(ul_, tl_)                    # lignes = along, colonnes = across
        sf_ = i_ + T2_ / STEP
        gx_, gy_, gz_ = road_at(sf_, U2_)
        dd_ = np.zeros_like(gz_)                                  # creux (le plus profond l'emporte si deux trous se chevauchent)
        lp_ = np.zeros_like(gz_)                                  # bords en relief
        for (u0_, t0_, pa_, pb_, rot_, dep_, p1_, p2_, ext_, wat_) in lst_:
            du_, dt_ = U2_ - u0_, T2_ - t0_
            xr_ = (du_ * math.cos(rot_) + dt_ * math.sin(rot_)) / pa_
            yr_ = (-du_ * math.sin(rot_) + dt_ * math.cos(rot_)) / pb_
            ph_ = np.arctan2(yr_, xr_)
            rr_ = np.hypot(xr_, yr_) / (1.0 + 0.10 * np.sin(3 * ph_ + p1_) + 0.05 * np.sin(5 * ph_ + p2_))   # contour irregulier
            g_ = np.clip((1.0 - rr_) / 0.24, 0, 1)             # paroi raide sur les 24 % exterieurs, fond plat au milieu
            dd_ = np.maximum(dd_, dep_ * g_ * g_ * (3 - 2 * g_))
            lp_ = lp_ + 0.022 * np.exp(-((rr_ - 1.07) / 0.06) ** 2)   # bord d'asphalte casse en relief
        gz_ = gz_ - dd_ + lp_
        Vp_ = np.stack([gx_, gy_, gz_], -1).reshape(-1, 3)
        UVp_ = np.stack([(U2_ + ROAD_HALF) / (2 * ROAD_HALF), (S[i_] + T2_) / 28.0], -1).reshape(-1, 2)
        a0_, b0_ = np.meshgrid(np.arange(NT_), np.arange(NU_), indexing="ij")
        q00_, q10_ = a0_ * (NU_ + 1) + b0_, (a0_ + 1) * (NU_ + 1) + b0_
        q11_, q01_ = q10_ + 1, q00_ + 1
        Fp_ = np.concatenate([np.stack([q00_.ravel(), q10_.ravel(), q11_.ravel()], 1), np.stack([q00_.ravel(), q11_.ravel(), q01_.ravel()], 1)], 0)
        A("road_main").add(Vp_, UVp_, Fp_)
        for (u0_, t0_, pa_, pb_, rot_, dep_, p1_, p2_, ext_, wat_) in lst_:
            th_ = np.linspace(0, 2 * np.pi, 17)[:-1]
            irr_ = 1.0 + 0.10 * np.sin(3 * th_ + p1_) + 0.05 * np.sin(5 * th_ + p2_)
            cx_, cy_, cz_ = road_at(np.array([i_ + t0_ / STEP]), np.array([u0_]))

            def ring_(k_):
                lx_, ly_ = k_ * irr_ * pa_ * np.cos(th_), k_ * irr_ * pb_ * np.sin(th_)
                uu2_ = u0_ + lx_ * math.cos(rot_) - ly_ * math.sin(rot_)
                tt2_ = t0_ + lx_ * math.sin(rot_) + ly_ * math.cos(rot_)
                return road_at(i_ + tt2_ / STEP, uu2_)
            rx_, ry_, rz_ = ring_(0.72)                          # fond du trou : terre humide sombre
            fan("mud", np.array([cx_[0], cy_[0], cz_[0] - dep_ + 0.012]), np.stack([rx_, ry_, np.full_like(rx_, cz_[0] - dep_ + 0.012)], 1)[::-1])
            if wat_:                                             # flaque : surface plane a mi-profondeur
                wx_, wy_, wz_ = ring_(0.86)
                fan("water_surface", np.array([cx_[0], cy_[0], cz_[0] - 0.45 * dep_]), np.stack([wx_, wy_, np.full_like(wx_, cz_[0] - 0.45 * dep_)], 1)[::-1])
            n_pot += 1
    # terre / gravats / sable sur la chaussee (taches irregulieres) + bandes de terre qui coupent la route, avec cailloux
    KIND.setdefault("boulder", "SOLID")
    ph2_ = 0.5 + 0.5 * np.sin(S * 0.0043 + 4.0) * np.sin(S * 0.0131 + 0.7)
    pd_ = 0.012 + 0.10 * np.clip(ph2_ - 0.4, 0, 1) / 0.6
    n_dirt = n_cut = 0
    for i_ in range(2, n - 3):
        if br_seg_[i_] or i_ in pot:
            continue
        r_ = ph_rng.random()
        if r_ < 0.0035:                                      # bande de terre en travers (coulee de boue / eboulis)
            kind_ = "cut"
        elif r_ < pd_[i_]:
            kind_ = "blob"
        else:
            continue
        t0_ = ph_rng.uniform(0.5, STEP - 0.5)
        m_ = 16
        th_ = np.linspace(0, 2 * np.pi, m_ + 1)[:-1]
        nz_ = 1.0 + 0.30 * np.sin(th_ * 3 + ph_rng.uniform(0, 6)) + 0.18 * np.sin(th_ * 5 + ph_rng.uniform(0, 6))
        if kind_ == "cut":
            u0_, ax_, ay_ = 0.0, ph_rng.uniform(0.7, 1.7), ROAD_HALF * 1.02
        else:
            edge_ = ph_rng.random() < 0.6
            u0_ = ph_rng.choice([-1, 1]) * ph_rng.uniform(ROAD_HALF * 0.45, ROAD_HALF - 0.4) if edge_ else ph_rng.uniform(-ROAD_HALF + 1, ROAD_HALF - 1)
            ax_, ay_ = ph_rng.uniform(0.8, 3.0), ph_rng.uniform(0.6, 2.0)
        uu2_ = np.clip(u0_ + ay_ * nz_ * np.sin(th_), -ROAD_HALF - 0.2, ROAD_HALF + 0.2)
        tt2_ = i_ + (t0_ + ax_ * nz_ * np.cos(th_)) / STEP
        rx_, ry_, rz_ = road_at(tt2_, np.clip(uu2_, -ROAD_HALF, ROAD_HALF))
        cx_, cy_, cz_ = road_at(np.array([i_ + t0_ / STEP]), np.array([float(np.clip(u0_, -ROAD_HALF, ROAD_HALF))]))
        fan("laterite", np.array([cx_[0], cy_[0], cz_[0] + 0.02]), np.stack([rx_, ry_, rz_ + 0.016], 1))
        if kind_ == "cut":
            n_cut += 1
            for _ in range(int(ph_rng.integers(2, 6))):
                uq_ = float(ph_rng.uniform(-ROAD_HALF + 0.6, ROAD_HALF - 0.6))
                tq_ = i_ + float(t0_ + ph_rng.normal(0, 0.6)) / STEP
                qx_, qy_, qz_ = road_at(np.array([tq_]), np.array([uq_]))
                A("boulder").add(*ex3d.rock_mesh(float(qx_[0]), float(qy_[0]), float(qz_[0]) - 0.03, float(ph_rng.uniform(0.12, 0.38)), ph_rng, 7, 3))
        else:
            n_dirt += 1
    print(f"nids-de-poule : {n_pot}, taches de terre : {n_dirt}, bandes de terre : {n_cut}", flush=True)

    # ------------------------------------------------------------------ routes secondaires et pistes (OSM)
    WID = {"primary": 7, "secondary": 6, "tertiary": 5.5, "unclassified": 4.5, "residential": 4.5,
           "service": 3.5, "track": 3.5, "path": 1.6, "trunk": 7, "living_street": 4,
           "primary_link": 5.5, "secondary_link": 5, "tertiary_link": 4.5, "trunk_link": 6, "motorway_link": 6,
           "footway": 1.8, "pedestrian": 3.0, "cycleway": 1.6, "steps": 1.6, "pedestrian_way": 2.5}
    UNPAVED = {"unpaved", "dirt", "ground", "gravel", "sand", "earth", "mud", "grass", "compacted", "fine_gravel"}
    PAVES = {"paving_stones", "cobblestone", "sett", "unhewn_cobblestone", "paving_stones:30", "stone", "pavers"}
    minor_lines, minor_tight = [], []
    segs = []
    # noeuds de jonction : points partages par au moins 2 voies (entrees de ronds-points, carrefours) -> trottoirs interrompus, coins arrondis
    from collections import Counter
    from scipy.spatial import cKDTree as _KD
    _cnt = Counter()
    for w_ in minor:
        if w_["tags"].get("highway", "") in WID:
            for i_, q in enumerate(w_["pts"]):                       # degre du noeud : un bout de voie = 1 branche, un point interieur = 2
                _cnt[(round(float(q[0]), 1), round(float(q[1]), 1))] += 1 if i_ in (0, len(w_["pts"]) - 1) else 2
    _jn = np.array([k for k, v in _cnt.items() if v >= 3], float).reshape(-1, 2)      # 2 = simple suite de la meme route, pas un carrefour
    jn_tree = _KD(_jn) if len(_jn) else None
    _isl_done = set()

    def _is_rbt(w_):
        t_ = w_["tags"]
        hw_ = t_.get("highway", "")
        return t_.get("junction") in ("roundabout", "circular") or (len(w_["pts"]) >= 6 and tuple(w_["pts"][0]) == tuple(w_["pts"][-1]) and LineString(w_["pts"]).length < 420 and hw_ not in ("footway", "path", "steps", "pedestrian", "service", "track"))
    # ronds-points (ceux d'OSM + celui de la gare) : leur finition est faite par junctions.py
    # un rond-point OSM est souvent DECOUPE en plusieurs arcs : on les regroupe par noeuds communs et on ajuste UN cercle par groupe
    groups_ = []                                     # [noeuds, voies]
    for w_ in minor:
        if w_["tags"].get("highway", "") in WID and len(w_["pts"]) >= 2 and _is_rbt(w_):
            nodes_ = {(round(float(q[0]), 1), round(float(q[1]), 1)) for q in w_["pts"]}
            ways_ = [w_]
            for g_ in [g for g in groups_ if g[0] & nodes_]:
                nodes_ |= g_[0]
                ways_ += g_[1]
                groups_.remove(g_)
            groups_.append((nodes_, ways_))
    rbs, rb_of = [], {}
    for nodes_, ways_ in groups_:
        Q_ = np.array(sorted(nodes_), float)
        if len(Q_) < 5:
            continue
        sol_ = np.linalg.lstsq(np.c_[2 * Q_, np.ones(len(Q_))], (Q_ ** 2).sum(1), rcond=None)[0]     # cercle aux moindres carres
        c_ = sol_[:2]
        r_ = float(np.mean(np.hypot(*(Q_ - c_).T)))
        ang_ = np.sort(np.arctan2(*(Q_ - c_).T[::-1]))
        gap_ = float(np.max(np.diff(np.r_[ang_, ang_[0] + 2 * np.pi])))
        if not 6.0 < r_ < 70.0 or gap_ > math.radians(120):           # pas un anneau (arc seul) : on n'invente rien
            continue
        for w_ in ways_:
            rb_of[id(w_)] = (c_, r_)
        if not (road.get("gare_rb") and math.hypot(*(c_ - road["gare_rb"][:2])) < 70):
            wd_ = float(np.clip(0.35 * r_, max(WID[ways_[0]["tags"]["highway"]], 8.0), 11.0))
            rbs.append((c_, r_ + wd_ / 2, max(r_ - wd_ / 2, 2.0)))
    zones_ = [(c_, ro_ + jc.REACH) for c_, ro_, _ in rbs]
    if road.get("gare_rb"):
        zones_.append((np.array(road["gare_rb"][:2], float), 20.0 + jc.REACH))

    def near_rb(q_):
        m_ = np.zeros(len(q_), bool)
        for c_, r_ in zones_:
            m_ |= np.hypot(*(q_ - c_).T) < r_
        return m_
    arm_lines = [(P[:, :2].tolist(), 2 * ROAD_HALF)]
    _keep = set(map(tuple, _jn.tolist()))

    _rn = [q for w_ in minor if w_["tags"].get("highway", "") in WID and len(w_["pts"]) >= 2 and _is_rbt(w_) for q in w_["pts"]]
    rn_tree = _KD(np.array(_rn, float).reshape(-1, 2)) if _rn else None

    def tri_mesh(mat_, a_, b_, c_, z_):
        V_ = np.array([[a_[0], a_[1], z_], [b_[0], b_[1], z_], [c_[0], c_[1], z_]], float)
        cr_ = (b_[0] - a_[0]) * (c_[1] - a_[1]) - (b_[1] - a_[1]) * (c_[0] - a_[0])
        F_ = np.array([[0, 1, 2]] if cr_ > 0 else [[0, 2, 1]])
        A(mat_).add(V_, V_[:, :2] / 3.0, F_)
    _bc = np.array([[q_[0].centroid.x, q_[0].centroid.y] for q_ in bways], float).reshape(-1, 2)
    bc_tree = _KD(_bc) if len(_bc) else None

    def mark_strip(r_, nn_, z_, off_, wl_, on_, sd_):
        """Bande blanche (ligne) a decalage off_ (m) du centre ; on_ : echantillons ou elle existe."""
        n_ = len(r_)
        if n_ < 2 or not np.any(on_[:-1] & on_[1:]):
            return
        o_ = np.broadcast_to(np.asarray(off_, float), (n_,))
        a_ = r_ + nn_ * (o_ - wl_ / 2)[:, None]
        b_ = r_ + nn_ * (o_ + wl_ / 2)[:, None]
        V_ = np.stack([np.stack([a_[:, 0], a_[:, 1], z_ + 0.035], -1), np.stack([b_[:, 0], b_[:, 1], z_ + 0.035], -1)], 1).reshape(-1, 3)
        UV_ = np.stack([np.tile([0.0, 1.0], (n_, 1)), np.repeat((sd_ / 4.0)[:, None], 2, axis=1)], -1).reshape(-1, 2) * 0.5 + 0.25
        k_ = np.arange(n_ - 1)[on_[:-1] & on_[1:]]
        F_ = np.concatenate([np.stack([2 * k_, 2 * k_ + 2, 2 * k_ + 3], 1), np.stack([2 * k_, 2 * k_ + 3, 2 * k_ + 1], 1)], 0)
        A("ligne").add(V_, UV_, F_)
    for w in minor:
        t = w["tags"]
        hw = t.get("highway", "")
        if hw not in WID or len(w["pts"]) < 2:
            continue
        rbt = t.get("junction") in ("roundabout", "circular") or (len(w["pts"]) >= 6 and tuple(w["pts"][0]) == tuple(w["pts"][-1]) and LineString(w["pts"]).length < 420 and hw not in ("footway", "path", "steps", "pedestrian", "service", "track"))        # rond-point : anneau ferme, dessine large avec la belle texture de route
        if rbt and road.get("gare_rb"):                                # le rond-point de la gare est celui du modele 3D : pas de doublon
            cx_, cy_ = np.mean(np.array(w["pts"]), axis=0)
            if math.hypot(cx_ - road["gare_rb"][0], cy_ - road["gare_rb"][1]) < 70:
                continue
        big = hw in ("primary", "secondary", "tertiary", "trunk", "motorway", "primary_link", "secondary_link", "tertiary_link", "trunk_link", "motorway_link")
        pts_w = [tuple(q) for q in w["pts"]]
        if not rbt and len(pts_w) >= 3:                                # virages : vraies courbes (les noeuds de carrefour ne bougent pas)
            pts_w = jc.round_corners(pts_w, _keep)
        ln = LineString(pts_w)
        if ln.length < 1.5:                # les tres courts troncons OSM (entre un passage pieton et un carrefour) sont gardes : sinon la route est coupee
            continue
        step_ = 1.5 if (rbt or hw.endswith("_link")) else 2.0
        samp = np.array([ln.interpolate(s).coords[0] for s in np.arange(0, ln.length, step_)] + [ln.coords[-1]])
        dmain, _ = tree.query(samp)
        if (dmain < 10).mean() > 0.9:
            continue
        ok = shapely.contains_xy(corridor, samp[:, 0], samp[:, 1]) & (dmain > 1.0)
        sf_t = t.get("surface", "")
        if hw in ("track", "path"):
            mat = "track"
        elif sf_t in ("gravel", "fine_gravel", "compacted", "pebblestone"):
            mat = "road_gravel"                                  # cailloutis
        elif sf_t in ("concrete", "concrete:plates", "concrete:lanes"):
            mat = "road_beton"                                   # dalles de beton
        elif sf_t in UNPAVED:
            mat = "road_terre"                                   # terre rouge compactee
        else:
            mat = "road_minor"
        if mat == "road_minor" and (t.get("surface", "") in PAVES or hw in ("living_street", "pedestrian")):
            mat = "road_pave"                                    # rues pavees (villes, places)
        if hw in ("footway", "pedestrian", "cycleway", "steps") and t.get("surface", "") not in UNPAVED:
            mat = "trottoir"
        if big or rbt:
            mat = "road_main"                                          # routes importantes et ronds-points : meme belle texture que la route principale
        wd = WID[hw]
        rb_c, rb_r = None, 0.0
        if rbt:
            P_rb = np.array(w["pts"], float)
            rb_c = P_rb.mean(axis=0)
            rb_r = float(np.mean(np.hypot(P_rb[:, 0] - rb_c[0], P_rb[:, 1] - rb_c[1])))
            if id(w) in rb_of:
                rb_c, rb_r = rb_of[id(w)]                             # centre du cercle entier, pas celui de l'arc
            wd = max(wd, 8.0, min(11.0, 0.35 * rb_r))
        try:
            wd = float(str(t.get("width", "")).split()[0].replace(",", ".")) if t.get("width") else wd
        except ValueError:
            pass
        wd = float(np.clip(wd, 1.2, 14.0))
        run, run_d = [], []
        for pt, good, dm_ in list(zip(samp, ok, dmain)) + [(None, False, 0.0)]:
            if good:
                run.append(pt)
                run_d.append(dm_)
                continue
            if len(run) >= 2:
                r = np.array(run)
                dm_a = np.array(run_d)
                # evasement a l'embranchement : la route laterale s'elargit en arrondi vers la route principale (coins arrondis)
                dj_ = jn_tree.query(r)[0] if jn_tree is not None else np.full(len(r), 1e9)
                dm_a = np.minimum(dm_a, dj_ + ROAD_HALF)
                fl_ = np.clip((ROAD_HALF + 10.0 - dm_a) / 10.0, 0.0, 1.0) if (not rbt and hw not in ("footway", "path", "steps", "cycleway") and mat not in ("track", "road_terre")) else np.zeros(len(r))
                wv_ = wd + 7.0 * fl_ * fl_ * (3 - 2 * fl_)
                tg = np.gradient(r, axis=0)
                tg /= np.maximum(np.hypot(tg[:, 0], tg[:, 1]), 1e-9)[:, None]
                nn = np.column_stack([-tg[:, 1], tg[:, 0]])
                L = r[:, None, :] + nn[:, None, :] * (np.array([-0.5, 0.5])[None, :, None] * wv_[:, None, None])
                # hauteur : le MAX du relief sur toute la largeur (+ 0.3 m) et lissee le long de la route -> la chaussee ne passe plus sous le maillage
                # grossier du sol (trous / morceaux manquants) ; meme hauteur des deux bords : plus de dalle penchee.
                zc_ = np.maximum(terrain_h(r[:, 0], r[:, 1]), np.max(terrain_h(L[..., 0], L[..., 1]), axis=1))
                zc_ = np.maximum(gaussian_filter1d(zc_, 1.5, mode="nearest"), zc_ - 0.05) + 0.30
                if mat in ("track", "road_terre"):
                    zc_ = zc_ - 0.04                              # au croisement, le goudron passe par-dessus la terre
                if not rbt and wd >= 4.0 and hw not in ("footway", "path", "steps", "pedestrian", "cycleway"):
                    arm_lines.append((r.tolist(), wd))
                if not rbt or id(w) not in rb_of:
                    segs.append({"r": r, "wd": wd, "mat": mat, "z": zc_, "big": big, "rbt": False})
                minor_lines.append(LineString(r).buffer(wd / 2 + 1.5))
                minor_tight.append(LineString(r).buffer(wd / 2 + 0.15))
            run, run_d = [], []
    U_minor = union(minor_lines)

    # ------------------------------------------------------------------ reseau fusionne, ronds-points, trafic
    def in_town(Q):
        if bc_tree is None:
            return np.zeros(len(Q), bool)
        return np.array([len(v) >= 6 for v in bc_tree.query_ball_point(Q, 60.0)], bool)
    meshes_, side_poly, traffic_, net_h = network.build(segs, rbs, P, ROADH, ROAD_HALF, terrain_h, in_town)
    for mat_, kind_, V_, UV_, F_ in meshes_:
        key_ = mat_ if kind_ == KIND.get(mat_) or mat_ == "zebra" else mat_ + "#" + kind_.lower()
        KIND[key_] = kind_
        A(key_).add(V_, UV_, F_)
    for c_, ro_, ri_ in rbs:                                  # ilots d'entree et peinture des ronds-points
        for mat_, kind_, V_, UV_, F_ in jc.roundabout(c_, ro_, ri_, arm_lines, net_h, paint_only=True):
            key_ = mat_ if mat_ == "zebra" else mat_ + "#rb"
            KIND[key_] = "DETAIL"
            A(key_).add(V_, UV_, F_)
    with open(f"{W}/traffic.json", "w") as f_:
        json.dump([np.round(t_, 2).tolist() for t_ in traffic_], f_)
    print(f"reseau : {len(segs)} troncons fusionnes, {len(traffic_)} chemins de trafic secondaires", flush=True)

    # ---- COTES ET MARQUAGES DE LA ROUTE PRINCIPALE (suivent les virages) ----------------------------------
    sf_ = np.linspace(0, n - 1, 4 * (n - 1) + 1)              # 1 point tous les 1,25 m
    ix_ = np.arange(n)
    Pf = np.c_[np.interp(sf_, ix_, P[:, 0]), np.interp(sf_, ix_, P[:, 1])]
    Nf = np.c_[np.interp(sf_, ix_, N[:, 0]), np.interp(sf_, ix_, N[:, 1])]
    Zf, Sf, Cf = np.interp(sf_, ix_, ROADH), np.interp(sf_, ix_, S), np.interp(sf_, ix_, curv)
    brf = br_seg_[np.minimum(sf_[:-1].astype(int), n - 1)]
    shapely.prepare(side_poly)
    elim = np.maximum(np.where(np.abs(Cf) > 1e-4, 0.8 / np.maximum(np.abs(Cf), 1e-4), 1e9), ROAD_HALF + 0.3)
    for sg_ in (-1.0, 1.0):
        mouth = Pf + Nf * (sg_ * (ROAD_HALF + 0.35))
        open_ = shapely.contains_xy(side_poly, mouth[:, 0], mouth[:, 1])
        for c_, ro_, _ in rbs:
            open_ |= np.hypot(*(Pf - c_).T) < ro_ + 1.0
        ok_ = ~(open_[:-1] | open_[1:])
        inner_ = (Cf > 0) if sg_ > 0 else (Cf <= 0)
        offs_ = [ROAD_HALF - 0.06, ROAD_HALF + 0.35, SHOULDER, SHOULDER + 0.5]
        cols_ = []
        for o_ in offs_:
            oo_ = np.where(inner_, np.minimum(o_, elim), o_)
            z_ = Zf + (0.014 if o_ == offs_[0] else edge_profile(oo_) + 0.018)
            cols_.append((Pf + Nf * (sg_ * oo_)[:, None], z_, (o_ - offs_[0]) / (offs_[-1] - offs_[0])))
        for (a_, za_, ua_), (b_, zb_, ub_) in zip(cols_[:-1], cols_[1:]):
            for _, _, V_, UV_, F_ in network.strip("road_edge", a_, b_, za_, zb_, ua_, ub_, Sf / 5.6, ok_ & ~brf):
                A("road_edge").add(V_, UV_, F_)
        a_, b_ = Pf + Nf * (sg_ * (ROAD_HALF - 0.42)), Pf + Nf * (sg_ * (ROAD_HALF - 0.29))
        for _, _, V_, UV_, F_ in network.strip("ligne", a_, b_, Zf + 0.03, Zf + 0.03, 0.3, 0.7, Sf / 4.0, ok_):
            A("ligne").add(V_, UV_, F_)
    free_ = np.ones(len(Pf), bool)
    for c_, ro_, _ in rbs:
        free_ &= np.hypot(*(Pf - c_).T) > ro_ + 6.0
    a_, b_ = Pf - Nf * 0.065, Pf + Nf * 0.065
    for _, _, V_, UV_, F_ in network.strip("ligne", a_, b_, Zf + 0.095, Zf + 0.095, 0.3, 0.7, Sf / 4.0,
                                           free_[:-1] & ((Sf[:-1] % 9.0) < 3.5)):
        A("ligne").add(V_, UV_, F_)

    if road.get("gare_rb"):                        # celui de la gare est construit a l'export : on lui donne ses branches
        c_ = np.array(road["gare_rb"][:2], float)
        with open(f"{W}/rb_arms.json", "w") as f_:
            json.dump([(l_, w_) for l_, w_ in arm_lines if np.hypot(*(np.array(l_) - c_).T).min() < 60.0], f_)
    print(f"ronds-points finis : {len(rbs)} (+ gare : {bool(road.get('gare_rb'))})", flush=True)

    # ------------------------------------------------------------------ maisons
    highland = float(np.mean(ROADH)) > 900
    for wm in hs.WALL_MATS + hs.ROOF_MATS + hs.TRIM_MATS:
        KIND[wm] = "SOLID"
    KIND["bois"] = "SOLID"
    KIND[hs.OPENINGS] = "DETAIL"
    for m_ in hs.NEW_MATS + ["beton", "bois"]:
        KIND[m_ + "#d"] = "DETAIL"                 # decors de facade : visibles, sans collision
    maker = hs.Maker(terrain_h, highland)
    maker.acc = A
    NEAR_D, MID_D = {"leger": (35, 90), "normal": (60, 160), "ultra": (110, 300)}[a.house_detail]

    def toward_road(c):
        i_ = int(tree.query(c)[1])
        v_ = P[i_] - c
        d_ = float(np.hypot(*v_))
        return v_ / max(d_, 1e-6), d_

    def biggest(g_):
        if g_.geom_type == "Polygon":
            return g_
        parts_ = [x for x in getattr(g_, "geoms", []) if x.geom_type == "Polygon"]
        return max(parts_, key=lambda x: x.area) if parts_ else Polygon()

    def add_fence(c, ax, bx, ha, hb, to_road):
        """Mur de cloture en briques autour d'une maison (3 cotes + portail du cote de la route)."""
        c = np.asarray(c, float)
        cor = [c - ax * ha - bx * hb, c + ax * ha - bx * hb, c + ax * ha + bx * hb, c - ax * ha + bx * hb]
        hz_ = terrain_h(np.array([q[0] for q in cor]), np.array([q[1] for q in cor]))
        z0_ = float(hz_.min()) - 0.3
        sides = [(0, 1, -bx), (1, 2, ax), (2, 3, bx), (3, 0, -ax)]
        for i0f, i1f, outn in sides:
            p0f, p1f = cor[i0f], cor[i1f]
            ln_ = float(np.hypot(*(p1f - p0f)))
            ang_f = math.atan2(p1f[1] - p0f[1], p1f[0] - p0f[0])
            if float(np.dot(outn, to_road)) > 0.7:                     # cote de la route : portail de 3 m au milieu
                g_ = 1.5
                for sgn in (-1, 1):
                    a_f = (ln_ / 2 - g_) / 2
                    if a_f > 0.3:
                        mid_f = (p0f + p1f) / 2 + (p1f - p0f) / ln_ * sgn * (g_ + a_f)
                        A("brique").add(*ex3d.box(mid_f[0], mid_f[1], z0_, ang_f, a_f, 0.12, 1.9, 1.2))
            elif float(np.dot(outn, to_road)) > -0.7:
                mid_f = (p0f + p1f) / 2
                A("brique").add(*ex3d.box(mid_f[0], mid_f[1], z0_, ang_f, ln_ / 2, 0.12, 1.9, 1.2))
        for q_ in cor:
            A("brique").add(*ex3d.box(q_[0], q_[1], z0_, 0.0, 0.2, 0.2, 2.2, 1.2))

    # --- maisons modernes malgaches (modeles Blender) dans les villes
    TOWN_R = {"city": 650, "town": 450, "suburb": 320, "village": 220}
    towns = [(np.array(nd["pt"], float), TOWN_R[nd["tags"]["place"]], nd["tags"]["place"]) for nd in osm["nodes"]
             if nd["tags"].get("place") in TOWN_R]
    n_mod = 0

    def town_of(c):
        return next((t_ for t_ in towns if np.hypot(*(c - t_[0])) < t_[1]), None)

    def put_modern(name_, c, ang_, sa_=1.0, sb_=1.0):
        """Pose une maison moderne : c = centre de l'emprise, ang_ = axe de la facade. Renvoie l'emprise."""
        nonlocal n_mod
        a0, a1, b0, b1 = decor.bounds(name_)
        ax_ = np.array([math.cos(ang_), math.sin(ang_)])
        bx_ = np.array([-ax_[1], ax_[0]])
        o_ = c - ax_ * (a0 + a1) / 2 * sa_ - bx_ * (b0 + b1) / 2 * sb_
        cor_ = np.array([o_ + ax_ * a_ * sa_ + bx_ * b_ * sb_ for a_, b_ in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))])
        hz_ = terrain_h(cor_[:, 0], cor_[:, 1])
        z_ = min(float(hz_.min() + hz_.max()) / 2, float(hz_.min()) + 1.2) + 0.05
        for dm_, lst_ in decor.place(name_, o_[0], o_[1], z_, ang_, sa_, sb_).items():
            KIND[dm_] = decor.kind(dm_)
            A(dm_).add(*ex3d.merge(lst_))
        n_mod += 1
        return Polygon(cor_)

    def try_modern(p, tags, uid, to_road, dist):
        """Remplace une partie des maisons ordinaires des villes : meme emprise, facade cote route."""
        if not decor.available() or dist > 120 or not 55 <= p.area <= 210:
            return False
        if tags.get("amenity") or tags.get("building") not in (None, "yes", "house", "residential", "apartments", "commercial", "retail", "detached"):
            return False
        t_ = town_of(np.array([p.centroid.x, p.centroid.y]))
        if t_ is None:
            return False
        r_ = np.random.default_rng(abs(int(uid)) % (2 ** 63) + 99)
        if r_.random() > 0.35:
            return False
        rect_ = p.minimum_rotated_rectangle
        if rect_.geom_type != "Polygon" or p.area < 0.8 * rect_.area:
            return False
        q_ = np.array(rect_.exterior.coords)[:4]
        e1, e2 = q_[1] - q_[0], q_[2] - q_[1]
        l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
        u1, u2 = e1 / max(l1, 1e-6), e2 / max(l2, 1e-6)
        if abs(float(u1 @ to_road)) > abs(float(u2 @ to_road)):       # bx = profondeur, vers la route
            bx_, depth, width = u1, l1, l2
        else:
            bx_, depth, width = u2, l2, l1
        if bx_ @ to_road < 0:
            bx_ = -bx_
        names = decor.TOWN_HOUSES if t_[2] != "village" else decor.HOUSES
        fits = []
        for nm_ in names:
            a0, a1, b0, b1 = decor.bounds(nm_)
            sa_, sb_ = width / (a1 - a0), depth / (b1 - b0)
            if 0.75 <= sa_ <= 1.3 and 0.75 <= sb_ <= 1.3:
                fits.append((nm_, sa_, sb_))
        if not fits:
            return False
        nm_, sa_, sb_ = fits[int(r_.integers(len(fits)))]
        put_modern(nm_, q_.mean(0), math.atan2(bx_[1], bx_[0]) - math.pi / 2, sa_, sb_)
        return True

    house_centers = []
    occupied = []
    n_osm = n_trim = n_moved = n_bad = 0
    mainline = LineString(P[::2])
    road_zone = mainline.buffer(SHOULDER + 0.35)
    shapely.prepare(road_zone)
    all_polys = np.array([b_[0] for b_ in bways], dtype=object)
    all_tree = shapely.STRtree(all_polys) if len(bways) else None
    tight_tree = shapely.STRtree(np.array(minor_tight, dtype=object)) if minor_tight else None
    porches = []
    for bi_, (p, t, uid) in enumerate(bways):
        if p.area < 1.0:
            n_bad += 1                        # moins de 1 m2 : erreur de saisie, rien a construire
            continue
        # AUCUNE maison reelle n'est supprimee : si elle mord sur une route, on rogne la partie qui depasse, sinon on la recule.
        cuts = [road_zone] if road_zone.intersects(p) else []
        if tight_tree is not None:
            cuts += [minor_tight[k_] for k_ in tight_tree.query(p, predicate="intersects")]
        if cuts:
            rest = biggest(p.difference(unary_union(cuts)))
            if rest.area >= 0.6 * p.area:
                p = rest
                n_trim += 1
            elif road_zone.intersects(p):
                c_ = np.array([p.centroid.x, p.centroid.y])
                i_ = int(tree.query(c_)[1])
                side_ = 1.0 if (c_ - P[i_]) @ N[i_] >= 0 else -1.0
                pts_ = np.array(p.exterior.coords)
                push_ = SHOULDER + 0.6 - float(((pts_ - P[i_]) @ (N[i_] * side_)).min())
                v_ = N[i_] * side_ * max(push_, 0.0)
                p = shapely.affinity.translate(p, v_[0], v_[1])
                n_moved += 1
        c = p.centroid
        c_ = np.array([c.x, c.y])
        to_road, dist = toward_road(c_)
        detail = 2 if dist <= NEAR_D else (1 if dist <= MID_D else 0)

        def clear(zone, me=bi_):
            if road_zone.intersects(zone) or any(zone.intersects(q_) for q_ in porches):
                return False
            if tight_tree is not None and len(tight_tree.query(zone, predicate="intersects")):
                return False
            return not any(k_ != me for k_ in all_tree.query(zone, predicate="intersects"))

        porch = None if try_modern(p, t, uid, to_road, dist) else maker.build(p, t, uid, detail, to_road, clear)
        if porch is not None:
            porches.append(porch)
            occupied.append(porch.buffer(1.0))
        occupied.append(p.buffer(2.0))
        house_centers.append((c.x, c.y))
        n_osm += 1
    print(f"batiments OSM : {len(bways)} dans les donnees, {n_osm} construits ({n_trim} rognes au bord d'une route, "
          f"{n_moved} recules, {n_bad} inexploitables)", flush=True)

    def orient_faces_up(V_, F_):
        tri_ = V_[F_]
        nr_ = np.cross(tri_[:, 1] - tri_[:, 0], tri_[:, 2] - tri_[:, 0])
        F_ = F_.copy()
        F_[nr_[:, 2] < 0] = F_[nr_[:, 2] < 0][:, [0, 2, 1]]
        return F_

    # --- stations-service et abribus (OpenStreetMap)
    fuel_xy = []
    for w in osm["ways"]:
        if w["tags"].get("amenity") == "fuel" and len(w["pts"]) >= 3:
            fuel_xy.append(np.array(w["pts"]).mean(0))
    for nd in osm["nodes"]:
        if nd["tags"].get("amenity") == "fuel":
            fuel_xy.append(np.array(nd["pt"], float))
    placed_f = []

    STN_EDGE = 1.8                                    # m entre le bord de la chaussee et le bord de la bretelle (commerce.station)
    STN_OFF = ROAD_HALF + STN_EDGE                    # distance axe de la route -> origine locale de la station (collee a la route)

    pads = []

    def place_station(fx_, fy_, i_, dist_):
        """Station-service COLLEE A LA ROUTE (commerce.station) : bretelles en goudron (meme texture que la chaussee) qui raccordent
        le bord de la route a la piste, dalle sous l'auvent, pompes, boutique vitree, atelier, pylone de prix, murs."""
        sd_ = 1.0 if (np.array([fx_, fy_]) - P[i_]) @ N[i_] >= 0 else -1.0
        pos_ = P[i_] + N[i_] * sd_ * STN_OFF
        ang_s = float(heading[i_]) + (math.pi if sd_ > 0 else 0.0)      # le devant (+b) regarde la route, la boutique est derriere
        ax_s = np.array([math.cos(ang_s), math.sin(ang_s)])
        bx_s = np.array([-ax_s[1], ax_s[0]])
        gx_ = np.array([pos_ + ax_s * a_ + bx_s * b_ for a_ in (-18, 0, 18) for b_ in (-22, -11, -1)])
        zz_ = float(np.clip(terrain_h(gx_[:, 0], gx_[:, 1]).mean(), ROADH[i_] - 0.5, ROADH[i_] + 0.6)) + 0.03
        parts_, (fa0_, fa1_, fb0_, fb1_) = cm.station(pos_[0], pos_[1], zz_, ang_s, float(ROADH[i_]), rng, road_edge_b=STN_EDGE)
        for fm_, fp_ in parts_.items():
            KIND.setdefault(fm_, cm.KIND_HINT.get(fm_, "SOLID"))
            A(fm_).add(*ex3d.merge(fp_))
        cor_ = [pos_ + ax_s * a_ + bx_s * b_ for a_, b_ in ((fa0_, fb0_), (fa1_, fb0_), (fa1_, fb1_), (fa0_, fb1_))]
        occupied.append(Polygon(cor_).buffer(1.0))
        placed_f.append((fx_, fy_))
        pads.append(([(pos_ + ax_s * a_ + bx_s * b_).tolist() for a_, b_ in ((-18, -24.5), (18, -24.5), (18, 0), (-18, 0))], zz_))

    for fx_, fy_ in fuel_xy:
        if any(np.hypot(fx_ - a_, fy_ - b_) < 40 for a_, b_ in placed_f):
            continue
        d_, i_ = tree.query([fx_, fy_])
        if d_ > 90 or not shapely.contains_xy(corridor, fx_, fy_):
            continue
        place_station(fx_, fy_, int(i_), float(d_))
    n_osm_f = len(placed_f)

    # stations ajoutees automatiquement : une environ tous les --fuel-km km (la ou OpenStreetMap n'en a pas), sur un terrain plat,
    # loin des maisons, des ponts, des rivieres et des virages, du cote ou il y a de la place
    if a.fuel_km > 0:
        sp_f = max(int(a.fuel_km * 1000 / STEP), 40)
        occ_t = shapely.STRtree(occupied) if occupied else None
        have_ = [int(tree.query([x_, y_])[1]) for x_, y_ in placed_f]
        tgt_ = sp_f // 2
        while tgt_ < n - 12:
            if any(abs(tgt_ - h_) < sp_f * 0.55 for h_ in have_):
                tgt_ += sp_f
                continue
            best_ = None
            for dj_ in range(0, int(sp_f * 0.35), 2):
                for i_ in {tgt_ + dj_, tgt_ - dj_}:
                    if i_ < 8 or i_ >= n - 8 or br_seg_[max(i_ - 4, 0):i_ + 5].any() or np.abs(curv[max(i_ - 4, 0):i_ + 5]).max() > 0.004:
                        continue
                    for sd_c in (1.0, -1.0):
                        pc_ = P[i_] + N[i_] * sd_c * (STN_OFF + 11.5)
                        ac_ = float(heading[i_]) + (math.pi if sd_c > 0 else 0.0)
                        axc_ = np.array([math.cos(ac_), math.sin(ac_)])
                        bxc_ = np.array([-axc_[1], axc_[0]])
                        cc_ = [pc_ - axc_ * 22 - bxc_ * 13.5, pc_ + axc_ * 22 - bxc_ * 13.5, pc_ + axc_ * 22 + bxc_ * 13.5, pc_ - axc_ * 22 + bxc_ * 13.5]
                        if not all(shapely.contains_xy(corridor, q_[0], q_[1]) for q_ in cc_):
                            continue
                        poly_c = Polygon(cc_)
                        if occ_t is not None and len(occ_t.query(poly_c, predicate="intersects")) > 0:
                            continue
                        gxc_ = np.array([pc_ + axc_ * a_ + bxc_ * b_ for a_ in (-18, 0, 18) for b_ in (-12, 0, 12)])
                        hh_ = terrain_h(gxc_[:, 0], gxc_[:, 1])
                        h0_ = terrain_h(gxc_[:, 0], gxc_[:, 1], carve=False)
                        if np.max(h0_ - hh_) > 0.25:                 # lit de riviere : pas de station
                            continue
                        sc_ = float(hh_.max() - hh_.min()) + 0.004 * dj_
                        if sc_ < 1.6 and (best_ is None or sc_ < best_[0]):
                            best_ = (sc_, i_, pc_)
                if best_ is not None and dj_ >= 6:
                    break
            if best_ is not None:
                place_station(float(best_[2][0]), float(best_[2][1]), int(best_[1]), STN_OFF)
                have_.append(int(best_[1]))
            tgt_ += sp_f
    n_bus = 0
    for nd in osm["nodes"]:
        if nd["tags"].get("highway") == "bus_stop":
            d_, i_ = tree.query(nd["pt"])
            if d_ < 25:
                sd_ = 1.0 if (np.array(nd["pt"]) - P[i_]) @ N[i_] >= 0 else -1.0
                pos_ = P[i_] + N[i_] * sd_ * 8.0
                zz_ = float(terrain_h(pos_[0], pos_[1]))
                rf_, bd_ = ex3d.bus_shelter(pos_[0], pos_[1], zz_, float(heading[i_]))
                A("roof_tin").add(*rf_)
                A("pole").add(*bd_)
                n_bus += 1
    with open(f"{W}/pads.json", "w") as f_:
        json.dump(pads, f_)
    print(f"stations-service : {len(placed_f)} (OSM {n_osm_f}, ajoutees {len(placed_f) - n_osm_f}), abribus : {n_bus}", flush=True)

    # --- halle de marche couverte : une par ville, pres de la route (posee AVANT les maisons pour avoir son terrain)
    halles = []
    if decor.available():
        for ctr_, rad_, pl_ in towns:
            if pl_ == "village":
                continue
            ic_ = int(tree.query(ctr_)[1])
            if np.hypot(*(P[ic_] - ctr_)) > rad_:
                continue
            occ_h = shapely.STRtree(occupied) if occupied else None
            for dj_, sd_ in ((d_ * k_, s_) for k_ in range(0, 60, 2) for d_ in (1, -1) for s_ in (1.0, -1.0)):
                i_ = ic_ + dj_
                if i_ < 3 or i_ > n - 4:
                    continue
                q_ = P[i_] + N[i_] * sd_ * 15.0
                ang_ = float(heading[i_]) + (math.pi if sd_ > 0 else 0.0)
                zone_ = Point(q_[0], q_[1]).buffer(6.4)
                if not shapely.contains(corridor, zone_) or road_zone.intersects(zone_) or inside(U_water, q_[0], q_[1]) \
                        or (U_minor is not None and shapely.intersects(U_minor, zone_)) \
                        or (occ_h is not None and len(occ_h.query(zone_, predicate="intersects"))):
                    continue
                zz_ = terrain_h(q_[0] + np.array([-5.0, 0.0, 5.0]), q_[1] + np.array([-4.0, 0.0, 4.0]))
                if zz_.max() - zz_.min() > 0.9:
                    continue
                for dm_, lst_ in decor.place("halle", q_[0], q_[1], float(zz_.mean()), ang_).items():
                    KIND[dm_] = decor.kind(dm_)
                    A(dm_).add(*ex3d.merge(lst_))
                occupied.append(zone_)
                halles.append((float(q_[0]), float(q_[1])))
                break
    print(f"halles de marche : {len(halles)}", flush=True)

    # --- maisons modernes ajoutees au bord de la route dans les villes (avant les maisons de village, pour leur garder de la place)
    if a.villages == "oui" and decor.available():
        mrng = np.random.default_rng(a.seed + 77)
        QUOTA = {"city": 28, "town": 18, "suburb": 14, "village": 6}
        for ctr_, rad_, pl_ in towns:
            near_i = np.where(np.hypot(*(P - ctr_).T) < rad_)[0]
            if not len(near_i):
                continue
            made = 0
            occ_m = shapely.STRtree(occupied) if occupied else None
            added = []
            for i_ in mrng.permutation(near_i):
                if made >= QUOTA[pl_]:
                    break
                for sd_ in mrng.permutation([-1.0, 1.0]):
                    nm_ = str(mrng.choice(decor.TOWN_HOUSES if pl_ != "village" else decor.HOUSES))
                    a0, a1, b0, b1 = decor.bounds(nm_)
                    off_ = SHOULDER + 7.0 + (b1 - b0) / 2 + mrng.uniform(0.0, 5.0)
                    c_ = P[i_] + N[i_] * sd_ * off_
                    ang_ = float(heading[i_]) + (math.pi if sd_ > 0 else 0.0)
                    ax_ = np.array([math.cos(ang_), math.sin(ang_)])
                    bx_ = np.array([-ax_[1], ax_[0]])
                    zone_ = Polygon([c_ + ax_ * u_ + bx_ * v_ for u_, v_ in ((-5.6, -5.0), (5.6, -5.0), (5.6, 5.0), (-5.6, 5.0))])
                    if not shapely.contains(corridor, zone_) or road_zone.distance(zone_) < 4.0:
                        continue
                    if occ_m is not None and len(occ_m.query(zone_, predicate="intersects")):
                        continue
                    if any(zone_.intersects(q_) for q_ in added) or inside(U_water, c_[0], c_[1]) \
                            or (U_minor is not None and shapely.intersects(U_minor, zone_)):
                        continue
                    hh_ = terrain_h(*np.array(zone_.exterior.coords)[:4].T)
                    if hh_.max() - hh_.min() > 1.6:
                        continue
                    added.append(put_modern(nm_, c_, ang_).buffer(1.2))
                    house_centers.append((c_[0], c_[1]))
                    made += 1
                    break
            occupied += added
    occ_tree = shapely.STRtree(occupied) if occupied else None
    exist_xy = np.array(house_centers) if house_centers else np.zeros((0, 2))

    # --- villages : maisons manquantes ajoutees le long de la route et en grappes
    zones = []
    R_PL = {"city": 700, "town": 500, "suburb": 350, "village": 230, "hamlet": 120, "neighbourhood": 150}
    D_PL = {"city": 14, "town": 11, "suburb": 12, "village": 7, "hamlet": 4.5, "neighbourhood": 8}
    for nd in osm["nodes"]:
        pl = nd["tags"].get("place")
        if pl in R_PL:
            c = np.array(nd["pt"])
            d, _ = tree.query(c)
            if d < R_PL[pl] + 200:
                zones.append((Point(c).buffer(R_PL[pl]), D_PL[pl], c, R_PL[pl]))
    for p in resid:
        zones.append((p, 8, np.array([p.centroid.x, p.centroid.y]), math.sqrt(p.area / math.pi)))
    new_polys = []
    new_grid = {}
    n_new = 0
    real_sizes = []
    for p_, _t, _u in bways:
        if 16 <= p_.area <= 120:
            q_ = np.array(p_.minimum_rotated_rectangle.exterior.coords)[:3]
            l1_, l2_ = np.hypot(*(q_[1] - q_[0])), np.hypot(*(q_[2] - q_[1]))
            real_sizes.append((max(l1_, l2_) / 2, min(l1_, l2_) / 2))
    for geom, dens, ctr, rad in (zones if a.villages == "oui" else []):
        zone_town = dens >= 11
        g = geom.intersection(corridor)
        if g.is_empty:
            continue
        existing = int(shapely.contains_xy(geom, exist_xy[:, 0], exist_xy[:, 1]).sum()) if len(exist_xy) else 0
        need = int(max(0, dens * g.area / 1e4 * 0.9 - existing))
        need = min(need, 1500)
        if need == 0:
            continue
        zi = np.where(shapely.contains_xy(g, P[:, 0], P[:, 1]))[0]
        placed = 0
        for _ in range(need * 14):
            if placed >= need:
                break
            if len(zi) and rng.random() < 0.6:
                i = int(rng.choice(zi))
                side = rng.choice([-1, 1])
                c = P[i] + N[i] * side * rng.uniform(12.5, 26)
                ang = heading[i] + rng.normal(0, 0.1)
            else:
                c = ctr + rng.normal(0, rad * 0.45, 2)
                ang = rng.uniform(0, math.pi)
                if tree.query(c)[0] < 12.5:
                    continue
            if not shapely.contains_xy(g, c[0], c[1]):
                continue
            if len(real_sizes) >= 20:
                la, lb = real_sizes[int(rng.integers(len(real_sizes)))]
            else:
                la, lb = rng.uniform(2.8, 4.6), rng.uniform(2.1, 3.0)
            ax = np.array([math.cos(ang), math.sin(ang)])
            bx = np.array([-ax[1], ax[0]])
            ring = np.array([c - ax * la - bx * lb, c + ax * la - bx * lb, c + ax * la + bx * lb, c - ax * la + bx * lb])
            poly = Polygon(ring).buffer(1.5, join_style=2)
            if occ_tree is not None and len(occ_tree.query(poly, predicate="intersects")):
                continue
            gk_ = (int(c[0] // 40), int(c[1] // 40))
            near_new = [q_ for dx_ in (-1, 0, 1) for dy_ in (-1, 0, 1) for q_ in new_grid.get((gk_[0] + dx_, gk_[1] + dy_), ())]
            if near_new and shapely.intersects(poly, np.array(near_new, dtype=object)).any():
                continue
            if inside(U_water, c[0], c[1]) or (U_minor is not None and shapely.intersects(U_minor, poly)):
                continue
            hh = terrain_h(ring[:, 0], ring[:, 1])
            if hh.max() - hh.min() > 2.2:
                continue
            to_road, dist = toward_road(c)
            detail = 2 if dist <= NEAR_D else (1 if dist <= MID_D else 0)
            shape_ = Polygon(ring)
            if try_modern(shape_, {}, int(rng.integers(1, 2 ** 60)), to_road, dist):
                new_polys.append(poly)
                new_grid.setdefault(gk_, []).append(poly)
                house_centers.append((c[0], c[1]))
                placed += 1
                n_new += 1
                continue
            if rng.random() < (0.25 if highland or zone_town else 0.18):   # plan en L
                sg_ = 1 if rng.random() < 0.5 else -1
                wing = Polygon([c + ax * sg_ * a_ + bx * b_ for a_, b_ in ((la * 0.05, lb - 0.1), (la, lb - 0.1), (la, lb + 2.2), (la * 0.05, lb + 2.2))])
                u_ = biggest(shape_.union(wing))
                if (occ_tree is None or not len(occ_tree.query(wing.buffer(0.8), predicate="intersects"))) and not road_zone.intersects(wing):
                    shape_ = u_
                    poly = shape_.buffer(1.5, join_style=2)

            def clear(zone):
                if road_zone.intersects(zone) or (U_minor is not None and U_minor.intersects(zone)):
                    return False
                if occ_tree is not None and len(occ_tree.query(zone, predicate="intersects")):
                    return False
                return not any(zone.intersects(q_) for q_ in near_new)

            porch = maker.build(shape_, {}, int(rng.integers(1, 2 ** 60)), detail, to_road, clear)
            if porch is not None:
                poly = poly.union(porch.buffer(0.8))
            if rng.random() < 0.45:
                tr_ = P[int(tree.query(c)[1])] - c
                add_fence(c, ax, bx, la + 1.8, lb + 1.8, tr_ / max(float(np.hypot(*tr_)), 1e-6))
            new_polys.append(poly)
            new_grid.setdefault(gk_, []).append(poly)
            house_centers.append((c[0], c[1]))
            placed += 1
            n_new += 1
    print(f"maisons ajoutees (villages) : {n_new}", flush=True)
    print(f"maisons modernes (villes) : {n_mod}", flush=True)
    U_build = union(occupied + new_polys)

    # ------------------------------------------------------------------ equipements de route
    bp_ = np.array(house_centers) if house_centers else np.zeros((0, 2))
    near_ = np.zeros(n, int)
    if len(bp_):
        near_ = np.array([len(v) for v in cKDTree(bp_).query_ball_point(P, 45.0)])
    settle = near_ >= 3
    town = near_ >= 8
    for nd in osm["nodes"]:
        if nd["tags"].get("place") in ("city", "town", "suburb"):
            q_ = np.array(nd["pt"])
            town |= np.hypot(P[:, 0] - q_[0], P[:, 1] - q_[1]) < 350
    for i0_, i1_ in bridges:
        town[max(i0_ - 4, 0):i1_ + 5] = False
        settle[max(i0_ - 4, 0):i1_ + 5] = False

    def runs(mask, minlen):
        out_, i_ = [], 0
        while i_ < n:
            if mask[i_]:
                j_ = i_
                while j_ + 1 < n and mask[j_ + 1]:
                    j_ += 1
                if (j_ - i_) * STEP >= minlen:
                    out_.append((i_, j_))
                i_ = j_ + 1
            else:
                i_ += 1
        return out_

    def orient_faces(V_, F_, want):
        tri_ = V_[F_]
        nr_ = np.cross(tri_[:, 1] - tri_[:, 0], tri_[:, 2] - tri_[:, 0])
        flip_ = (nr_ * want).sum(1) < 0
        F_ = F_.copy()
        F_[flip_] = F_[flip_][:, [0, 2, 1]]
        return F_

    # trottoirs : bordure de 15 cm + trottoir, des deux cotes, dans les villes
    town_runs = runs(gaussian_filter1d(town.astype(float), 6) > 0.4, 80)
    for i0_, i1_ in town_runs:
        idx_ = np.arange(i0_, i1_ + 1)
        m_ = len(idx_)
        for sd_ in (-1, 1):
            Vs_ = np.zeros((m_ * 3, 3))
            UVs_ = np.zeros((m_ * 3, 2))
            for c_, (o_, dz_) in enumerate(((ROAD_HALF, 0.0), (ROAD_HALF, 0.15), (ROAD_HALF + 1.7, 0.15))):
                Vs_[c_::3, 0] = P[idx_, 0] + N[idx_, 0] * sd_ * o_
                Vs_[c_::3, 1] = P[idx_, 1] + N[idx_, 1] * sd_ * o_
                Vs_[c_::3, 2] = ROADH[idx_] + dz_
                UVs_[c_::3, 0] = S[idx_] / 3.2
                UVs_[c_::3, 1] = o_ / 3.2 + dz_
            k_ = np.arange(m_ - 1)
            for c_, want_top in ((0, False), (1, True)):
                q0_, q1_, q2_, q3_ = k_ * 3 + c_, (k_ + 1) * 3 + c_, (k_ + 1) * 3 + c_ + 1, k_ * 3 + c_ + 1
                F_ = np.concatenate([np.stack([q0_, q1_, q2_], 1), np.stack([q0_, q2_, q3_], 1)], 0)
                if want_top:
                    F_ = orient_faces(Vs_, F_, np.array([0.0, 0.0, 1.0]))
                else:
                    st_ = np.concatenate([k_, k_])
                    F_ = orient_faces(Vs_, F_, np.column_stack([-sd_ * N[st_, 0], -sd_ * N[st_, 1], np.zeros(len(st_))]))
                A("trottoir" if want_top else "bordure").add(Vs_, UVs_, F_)

    # poteaux electriques : lignes OSM (power=line/minor_line) + poteaux le long des villages sans ligne connue
    osm_poles = []
    for nd in osm["nodes"]:
        if nd["tags"].get("power") in ("pole", "tower"):
            osm_poles.append(nd["pt"])

    def add_pole_line(pts_):
        prev_ = None
        for k_, (px_, py_) in enumerate(pts_):
            if not shapely.contains_xy(corridor, px_, py_):
                prev_ = None
                continue
            a_, b_ = pts_[max(k_ - 1, 0)], pts_[min(k_ + 1, len(pts_) - 1)]
            ang_ = math.atan2(b_[1] - a_[1], b_[0] - a_[0])
            z_ = float(terrain_h(px_, py_))
            (V_, UV_, F_), heads_ = ex3d.pole(px_, py_, z_, ang_)
            A("pole").add(V_, UV_, F_)
            if prev_ is not None:
                dd_ = float(np.hypot(heads_[0][0] - prev_[0][0], heads_[0][1] - prev_[0][1]))
                if dd_ < 160:
                    for h0_, h1_ in zip(prev_, heads_):
                        A("cable").add(*ex3d.cable(h0_, h1_, 0.015 * dd_))
            prev_ = heads_
    n_line = 0
    for w in osm["ways"]:
        if w["tags"].get("power") in ("line", "minor_line") and len(w["pts"]) >= 2:
            add_pole_line([tuple(q) for q in w["pts"]])
            osm_poles.extend(w["pts"])
            n_line += 1
    pole_tree = cKDTree(np.array(osm_poles)) if osm_poles else None
    n_proc = 0
    for i0_, i1_ in runs(gaussian_filter1d(settle.astype(float), 8) > 0.4, 100):
        sd_ = 1 if rng.random() < 0.5 else -1
        pts_ = []
        for i_ in range(i0_, i1_ + 1, 8):
            q_ = P[i_] + N[i_] * sd_ * 7.2
            if pole_tree is None or pole_tree.query(q_)[0] > 30:
                pts_.append((float(q_[0]), float(q_[1])))
        if len(pts_) >= 2:
            add_pole_line(pts_)
            n_proc += len(pts_)
    for q_ in osm_poles:
        pass
    print(f"lignes electriques OSM : {n_line}, poteaux ajoutes dans les villages : {n_proc}", flush=True)

    # lampadaires (OSM + villes), bornes kilometriques, passages pietons
    lamps_ = []
    for nd in osm["nodes"]:
        if nd["tags"].get("highway") == "street_lamp":
            d_, i_ = tree.query(nd["pt"])
            if d_ < 20:
                lamps_.append((nd["pt"][0], nd["pt"][1], float(heading[i_]) + (math.pi / 2 if (np.array(nd["pt"]) - P[i_]) @ N[i_] < 0 else -math.pi / 2)))
    for i0_, i1_ in town_runs:
        for j_, i_ in enumerate(range(i0_, i1_ + 1, 8)):
            sd_ = 1 if j_ % 2 == 0 else -1
            q_ = P[i_] + N[i_] * sd_ * 4.9
            lamps_.append((q_[0], q_[1], float(heading[i_]) + (-math.pi / 2 if sd_ > 0 else math.pi / 2)))
    for lx_, ly_, la_ in lamps_:
        if shapely.contains_xy(corridor, lx_, ly_):
            A("pole").add(*ex3d.lamp(lx_, ly_, float(terrain_h(lx_, ly_)), la_))
    n_zeb = 0
    for nd in osm["nodes"]:
        if nd["tags"].get("highway") == "crossing":
            d_, i_ = tree.query(nd["pt"])
            if d_ < 8 and i_ > 2:
                for j_ in range(-3, 4):
                    q_ = P[i_] + N[i_] * j_ * 1.0
                    A("zebra").add(*ex3d.box(q_[0], q_[1], ROADH[i_] + 0.0, float(heading[i_]), 1.5, 0.25, 0.03, 1.0))
                n_zeb += 1
    print(f"lampadaires : {len(lamps_)}, passages pietons : {n_zeb}", flush=True)

    # ---- MODE NUIT SUPPRIME : plus de halos 3D (lumiere_nuit) ni de lights.txt. Ces plans additifs s'affichaient en gros blocs
    # noirs dans les villages. Aucune lumiere nocturne n'est generee.
    _L = []

    # --- bornes kilometriques (sommet rouge + code de la route, corps blanc + ville + km), panneaux de villes
    DEST = {"RN1": ("ANTANANARIVO", "TSIROANOMANDIDY"), "RN2": ("ANTANANARIVO", "MORAMANGA"), "RN7": ("ANTANANARIVO", "ANTSIRABE"), "RN4": ("ANTANANARIVO", "MAHAJANGA")}
    town_a, town_b = DEST.get(str(road["road"]).upper().replace(" ", ""), ("", ""))
    code_ = str(road["road"]).upper().replace(" ", "")
    km0_ = int(road["km_from"])
    borne_at = atl.Atlas("borne", 256, 512)
    n_bor = 0
    for km_ in range(1, int((S[-1] - 2 * PADK * STEP) / 1000) + 1):
        i_ = int(np.argmin(np.abs(S - (PADK * STEP + km_ * 1000))))
        q_ = P[i_] - N[i_] * 7.0
        mat_, uv_ = borne_at.add(lambda w_, h_, kk=km0_ + km_: atl.draw_borne(w_, h_, code_, town_a, kk, seed=kk))
        KIND[mat_] = "SOLID"
        A(mat_).add(*ex3d.borne_arch(q_[0], q_[1], float(terrain_h(q_[0], q_[1])), float(heading[i_]) + math.pi / 2,
                                     uv_, (uv_[0] + 0.01, uv_[1] + 0.01)))
        n_bor += 1
    sign_at = atl.Atlas("panneau", 512, 192)
    n_sig = 0

    def put_sign(i_, side_, text_, style_, sub_=""):
        nonlocal n_sig
        if i_ < 3 or i_ > n - 4:
            return
        q_ = P[i_] + N[i_] * side_ * 7.2
        if not shapely.contains_xy(corridor, q_[0], q_[1]):
            return
        z_ = float(terrain_h(q_[0], q_[1]))
        mat_, uv_ = sign_at.add(lambda w_, h_: atl.draw_panneau(w_, h_, text_, style_, sub_))
        KIND[mat_] = "SOLID"
        # face tournee vers le conducteur qui arrive (side -1 : sens du km croissant)
        ang_ = float(heading[i_]) + (math.pi / 2 if side_ < 0 else -math.pi / 2)
        name_, w_, h_, z0_ = ("plaque_dest", 2.8, 1.05, 1.6) if style_ == "dest" else ("plaque_ville", 2.4, 0.9, 1.45)
        for dm_, lst_ in decor.place(name_, q_[0], q_[1], z_, ang_).items():
            KIND[dm_] = decor.kind(dm_)
            A(dm_).add(*ex3d.merge(lst_))
        A(mat_).add(*decor.face(q_[0], q_[1], z_ + z0_, ang_, w_, h_, uv_))
        n_sig += 1
    PL_R = {"city": 220, "town": 180, "suburb": 150, "village": 140, "hamlet": 100}
    named = []
    for nd in osm["nodes"]:
        nm_ = nd["tags"].get("name")
        if nm_ and nd["tags"].get("place") in PL_R:
            d_, i_ = tree.query(nd["pt"])
            if d_ < 350 and nm_ not in [x_[0] for x_ in named]:
                named.append((nm_, int(i_), PL_R[nd["tags"]["place"]]))
    for nm_, i_, rr_ in named:
        k_ = int(rr_ / STEP)
        put_sign(i_ - k_, -1, nm_.upper(), "ville")          # arrivee dans le sens du km croissant (cote droit)
        put_sign(i_ + k_, 1, nm_.upper(), "ville")           # arrivee dans l'autre sens (cote gauche)
    if town_b:
        for km_ in range(0, int(S[-1] / 1000) + 1, 5):
            put_sign(int(np.argmin(np.abs(S - (km_ * 1000 + 400)))), -1, town_b, "dest", "→")
    # --- plaques d'entree de ville (Bank of Africa : BIENVENUE A / TONGASOA ETO / ville) et panneaux publicitaires
    pub_at = atl.Atlas("panneau_pub", 512, 256)
    ASSETS_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
    BOA_PATH = os.path.join(ASSETS_D, "pub_boa.jpg")
    AD_PATH = os.path.join(ASSETS_D, "pub_dynamic.jpg")
    n_pub = 0

    def put_board(i_, side_, mat_, uv_, face_):
        """Grand panneau (4,6 x 2,3 m). face_ = -1 : lu par le sens du km croissant, +1 : par l'autre sens."""
        nonlocal n_pub
        if i_ < 3 or i_ > n - 4:
            return
        q_ = P[i_] + N[i_] * side_ * 10.0
        if not shapely.contains_xy(corridor, q_[0], q_[1]):
            return
        if U_build is not None and shapely.intersects(U_build, Point(q_[0], q_[1]).buffer(3.0)):
            return
        z_ = float(terrain_h(q_[0], q_[1]))
        KIND[mat_] = "SOLID"
        ang_ = float(heading[i_]) + (math.pi / 2 if face_ < 0 else -math.pi / 2)
        for dm_, lst_ in decor.place("plaque_boa", q_[0], q_[1], z_, ang_).items():
            KIND[dm_] = decor.kind(dm_)
            A(dm_).add(*ex3d.merge(lst_))
        A(mat_).add(*decor.face(q_[0], q_[1], z_ + 1.5, ang_, 4.6, 2.3, uv_))
        n_pub += 1
    ad_cell = pub_at.add(lambda w_, h_: Image.open(AD_PATH).convert("RGB").resize((w_, h_))) if os.path.exists(AD_PATH) else None
    for nm_, i_, rr_ in named:
        if rr_ < 140:                       # villages, villes, grandes villes (pas les hameaux)
            continue
        k_ = int(rr_ / STEP)
        if os.path.exists(BOA_PATH):
            cell_ = pub_at.add(lambda w_, h_, tt=nm_.upper(): atl.draw_boa(w_, h_, tt, BOA_PATH))
        else:
            cell_ = pub_at.add(lambda w_, h_, tt=nm_.upper(): atl.draw_bienvenue(w_, h_, tt))
        put_board(i_ - k_ - int(30 / STEP), -1, *cell_, -1)
        put_board(i_ + k_ + int(30 / STEP), 1, *cell_, 1)
        if ad_cell is not None and rr_ >= 180:
            put_board(i_ - k_ - int(80 / STEP), 1, *ad_cell, -1)
            put_board(i_ + k_ + int(80 / STEP), -1, *ad_cell, 1)
    print(f"bornes : {n_bor}, panneaux : {n_sig}, plaques d'entree / pub : {n_pub}", flush=True)

    # --- marches de bord de route, cash points, sacs de charbon (villages) + marches OSM
    extra_fp = []
    ens_at = atl.Atlas("enseigne", 512, 128)
    n_stall = n_cash = n_sacks = 0

    def free_spot(x_, y_, r_=2.6):
        if not shapely.contains_xy(corridor, x_, y_):
            return False
        if tree.query([x_, y_])[0] < 7.0:
            return False
        if U_build is not None and shapely.intersects(U_build, Point(x_, y_).buffer(r_)):
            return False
        if inside(U_water, x_, y_):
            return False
        return not any(np.hypot(x_ - e_[0], y_ - e_[1]) < e_[2] + r_ for e_ in extra_fp)

    prop_sites = []                                    # (type, x, y, rayon) des commerces / etals : les PNJ et vehicules s'y rattachent

    def put(parts_, x_, y_, r_, tag=None):
        if tag:
            prop_sites.append((tag, float(x_), float(y_), float(r_), len(extra_fp)))
        for m_, plist_ in parts_.items():
            if m_ not in KIND:
                KIND[m_] = "DECOR" if m_ == "bache" else (decor.kind(m_) if m_.startswith("deco_") else "SOLID")
            A(m_).add(*ex3d.merge(plist_))
        extra_fp.append((x_, y_, r_))

    for i0_, i1_ in runs(gaussian_filter1d(settle.astype(float), 8) > 0.4, 100):
        i_ = i0_ + int(rng.integers(10, 30))
        while i_ < i1_:
            if rng.random() < 0.65:
                sd_ = 1 if rng.random() < 0.5 else -1
                k_ = int(rng.integers(2, 6))
                made = 0
                for j_ in range(k_):
                    ii_ = min(i_ + j_ * 1, n - 2)          # un etal tous les ~5 m (stations)
                    q_ = P[ii_] + N[ii_] * sd_ * 8.6
                    ang_ = float(heading[ii_]) + (math.pi if sd_ > 0 else 0.0)
                    if free_spot(q_[0], q_[1], 1.6):
                        z_ = float(terrain_h(q_[0], q_[1]))
                        put(cm.stall_pro(q_[0], q_[1], z_, ang_, rng, kind=("charbon" if rng.random() < 0.3 else None)), q_[0], q_[1], 1.9, tag="stall")
                        n_stall += 1
                        made += 1
                if made:
                    q_ = P[min(i_ + k_ + 2, n - 2)] + N[min(i_ + k_ + 2, n - 2)] * sd_ * 8.0
                    ang_ = float(heading[min(i_ + k_ + 2, n - 2)]) + (math.pi if sd_ > 0 else 0.0)
                    if rng.random() < 0.55 and free_spot(q_[0], q_[1], 1.2):
                        put(ex3d.kiosk(q_[0], q_[1], float(terrain_h(q_[0], q_[1])), ang_), q_[0], q_[1], 1.2)
                        n_cash += 1
                    q2_ = P[max(i_ - 4, 0)] + N[max(i_ - 4, 0)] * sd_ * 8.0
                    if rng.random() < 0.4 and free_spot(q2_[0], q2_[1], 2.0):
                        put(ex3d.sack_pile(q2_[0], q2_[1], float(terrain_h(q2_[0], q2_[1])), float(heading[max(i_ - 4, 0)]), rng,
                                           int(rng.integers(4, 8))), q2_[0], q2_[1], 2.0, tag="sacks")
                        n_sacks += 1
            if rng.random() < 0.4:                     # epicerie / grossiste / hotely / pharmacie... avec vitrines garnies et enseigne
                sd_ = 1 if rng.random() < 0.5 else -1
                ish_ = min(i_ + int(rng.integers(8, 20)), n - 2)
                q_ = P[ish_] + N[ish_] * sd_ * 11.0
                if free_spot(q_[0], q_[1], 4.6):
                    # (texte d'enseigne, type d'etablissement) : kind = case de l'atlas cm_devanture (0 epicerie, 1 bazar, 2 pharmacie, 3 boulangerie, 5 quincaillerie, 6 mobile money)
                    txt_, kind_ = [("EPICERIE", 0), ("EPICERIE", 0), ("EPICERIE", 0), ("BOUTIQUE", 1), ("PHARMACIE", 2), ("BOULANGERIE", 3),
                                   ("QUINCAILLERIE", 5), ("MOBILE MONEY", 6), ("GROSSISTE", "G"), ("HOTELY", "H"), ("BAR", 1)][int(rng.integers(11))]
                    emat_, euv_ = ens_at.add(lambda w_, h_, tt=txt_: atl.draw_panneau(w_, h_, tt, "shop"))
                    KIND[emat_] = "SOLID"
                    ang_c_ = float(heading[ish_]) + (math.pi if sd_ > 0 else 0.0)
                    z_c_ = float(terrain_h(q_[0], q_[1]))
                    if kind_ == "G":
                        put(cm.grossiste(q_[0], q_[1], z_c_, ang_c_, rng, emat_, euv_), q_[0], q_[1], 7.5, tag="gros")
                    elif kind_ == "H":
                        put(cm.hotely(q_[0], q_[1], z_c_, ang_c_, rng, emat_, euv_), q_[0], q_[1], 6.0, tag="shop")
                    else:
                        put(cm.epicerie(q_[0], q_[1], z_c_, ang_c_, rng, emat_, euv_, kind=kind_), q_[0], q_[1], 4.6, tag="shop")
                    n_stall += 1
            i_ += int(rng.integers(30, 70))             # un groupe tous les 150-350 m
    for x_, y_ in halles:                              # halles deja posees (terrain reserve avant les maisons)
        extra_fp.append((x_, y_, 6.2))
        prop_sites.append(("mkt", x_, y_, 6.2, len(extra_fp) - 1))
    # marches / cash points / commerces references par OpenStreetMap
    for nd in osm["nodes"]:
        t_ = nd["tags"]
        pt_ = np.array(nd["pt"], float)
        d_, i_ = tree.query(pt_)
        if not shapely.contains_xy(corridor, pt_[0], pt_[1]):
            continue
        ang_ = float(heading[i_]) + (math.pi if (pt_ - P[i_]) @ N[i_] > 0 else 0.0)
        if t_.get("amenity") in ("atm", "bank", "money_transfer") or "mobile" in str(t_.get("shop", "")):
            if free_spot(pt_[0], pt_[1], 1.2):
                put(ex3d.kiosk(pt_[0], pt_[1], float(terrain_h(pt_[0], pt_[1])), ang_), pt_[0], pt_[1], 1.2)
                n_cash += 1
        elif t_.get("amenity") == "marketplace":
            for gx_ in range(-3, 4):
                for gy_ in range(-2, 3):
                    q_ = pt_ + np.array([gx_ * 4.2, gy_ * 4.2]) + rng.normal(0, 0.3, 2)
                    if free_spot(q_[0], q_[1], 1.8):
                        put(cm.stall_pro(q_[0], q_[1], float(terrain_h(q_[0], q_[1])), float(heading[i_]) + (0 if rng.random() < 0.5 else math.pi),
                                         rng, kind=("charbon" if rng.random() < 0.2 else None)), q_[0], q_[1], 1.9, tag="mkt")
                        n_stall += 1
        elif "shop" in t_ and tree.query(pt_)[0] > 8.0:
            if free_spot(pt_[0], pt_[1], 1.6):
                put(cm.stall_pro(pt_[0], pt_[1], float(terrain_h(pt_[0], pt_[1])), ang_, rng, kind=("charbon" if rng.random() < 0.2 else None)), pt_[0], pt_[1], 1.9, tag="mkt")
                n_stall += 1
    for w_ in osm["ways"]:                                  # marches cartographies comme une surface
        if w_["tags"].get("amenity") != "marketplace":
            continue
        mp_ = poly_of(w_)
        if mp_ is None:
            continue
        i_ = int(tree.query([mp_.centroid.x, mp_.centroid.y])[1])
        x0_, y0_, x1_, y1_ = mp_.bounds
        made_ = 0
        for gx_ in np.arange(x0_ + 2.0, x1_, 4.2):
            for gy_ in np.arange(y0_ + 2.0, y1_, 4.2):
                q_ = np.array([gx_, gy_]) + rng.normal(0, 0.3, 2)
                if made_ < 250 and shapely.contains_xy(mp_, q_[0], q_[1]) and free_spot(q_[0], q_[1], 1.8):
                    put(cm.stall_pro(q_[0], q_[1], float(terrain_h(q_[0], q_[1])), float(heading[i_]) + (0 if rng.random() < 0.5 else math.pi),
                                     rng, kind=("charbon" if rng.random() < 0.2 else None)), q_[0], q_[1], 1.9, tag="mkt")
                    n_stall += 1
                    made_ += 1
    print(f"etals : {n_stall}, cash points : {n_cash}, piles de sacs : {n_sacks}", flush=True)

    # --- PNJ, gendarmes, voitures gareess, camionnettes, tuk-tuk : modeles ULTRA legers (une seule palette de couleurs, voir props.py)
    LVL = {"non": 0.0, "leger": 0.5, "normal": 1.0, "dense": 1.8}[a.props]
    if LVL > 0 and pr.available():
        prng = np.random.default_rng(a.seed + 4242)              # flux aleatoire a part : le reste de la carte ne change pas
        pr.save_palette(f"{W}/tex")
        KIND[pr.PAL] = "DECOR"                                   # personnes et carrosseries : visibles, SANS collision
        KIND[pr.PAL_COL] = "SOLID"                               # poste de gendarmerie
        km_len = (n * STEP) / 1000.0
        cap_npc, cap_veh = int(LVL * 16 * km_len) + 6, int(LVL * 6 * km_len) + 3
        cnt = {"npc": 0, "veh": 0, "gend": 0, "post": 0}
        plog = []

        def emit(mat_, mesh_):
            A(mat_).add(*mesh_)

        def free_for(x_, y_, own_=None, r_=0.4, min_axis=5.5):
            if tree.query([x_, y_])[0] < min_axis or not shapely.contains_xy(corridor, x_, y_):
                return False
            if U_build is not None and shapely.intersects(U_build, Point(x_, y_).buffer(r_)):
                return False
            if inside(U_water, x_, y_):
                return False
            for k_, e_ in enumerate(extra_fp):
                if k_ != own_ and np.hypot(x_ - e_[0], y_ - e_[1]) < e_[2] * 0.9 + r_:
                    return False
            return True

        def toward_road_ang(x_, y_):
            i_ = int(tree.query([x_, y_])[1])
            return math.atan2(P[i_, 1] - y_, P[i_, 0] - x_), i_

        def add_person(x_, y_, ang_, name_=None, own_=None):
            if cnt["npc"] >= cap_npc or not free_for(x_, y_, own_):
                return False
            nm_ = name_ or pr.person_name(prng, ["homme_gris", "femme", "homme_rouge", "ouvrier", "homme_ps1", "femme", "homme_gris"])
            emit(pr.PAL, pr.place(nm_, x_, y_, float(terrain_h(x_, y_)), ang_))
            cnt["npc"] += 1
            plog.append(f"{nm_} {x_:.1f} {y_:.1f} {ang_:.2f}")
            return True

        def add_vehicle(name_, x_, y_, ang_, own_=None):
            if cnt["veh"] >= cap_veh:
                return False
            L_, Wd_ = pr.size(name_)[0], pr.size(name_)[1]
            c_, s_ = math.cos(ang_), math.sin(ang_)
            cor_ = [(x_ + c_ * da_ - s_ * db_, y_ + s_ * da_ + c_ * db_) for da_, db_ in ((-L_ / 2, -Wd_ / 2), (L_ / 2, -Wd_ / 2), (L_ / 2, Wd_ / 2), (-L_ / 2, Wd_ / 2))]
            rect_ = Polygon(cor_)
            if not shapely.contains(corridor, rect_) or (U_build is not None and shapely.intersects(U_build, rect_.buffer(0.3))):
                return False
            if any(tree.query([cx_, cy_])[0] < 5.2 for cx_, cy_ in cor_) or inside(U_water, x_, y_):
                return False
            for k_, e_ in enumerate(extra_fp):
                if k_ != own_ and np.hypot(x_ - e_[0], y_ - e_[1]) < e_[2] + max(L_, Wd_) / 2 - 0.5:
                    return False
            pr.add_vehicle(lambda m_, mesh_: emit(m_, mesh_), name_, x_, y_, ang_, terrain_h)
            extra_fp.append((x_, y_, max(L_, Wd_) / 2))
            cnt["veh"] += 1
            plog.append(f"{name_} {x_:.1f} {y_:.1f} {ang_:.2f}")
            return True

        def side_spot(i_, sd_, off_):
            return P[i_] + N[i_] * sd_ * off_

        # 1) clients devant les etals / commerces / sacs de charbon, camionnettes devant les grossistes, tuk-tuk pres des marches
        done_tk = 0
        for tag_, sx_, sy_, sr_, own_ in prop_sites:
            ang_r_, i_r_ = toward_road_ang(sx_, sy_)
            vx_, vy_ = math.cos(ang_r_), math.sin(ang_r_)
            if tag_ in ("stall", "mkt") and prng.random() < (0.5 if tag_ == "stall" else 0.3) * LVL:
                for _k in range(int(prng.integers(1, 3))):
                    if tag_ == "stall":
                        d_, l_ = float(prng.uniform(2.3, 3.2)), float(prng.uniform(-1.3, 1.3))
                        px_, py_ = sx_ + vx_ * d_ - vy_ * l_, sy_ + vy_ * d_ + vx_ * l_
                        add_person(px_, py_, ang_r_ + math.pi + float(prng.normal(0, 0.5)) if prng.random() < 0.5 else ang_r_ + math.pi, own_=own_)
                    else:
                        t_ = float(prng.uniform(0, 2 * math.pi))
                        add_person(sx_ + 2.4 * math.cos(t_), sy_ + 2.4 * math.sin(t_), t_ + math.pi, own_=own_)
            elif tag_ == "shop" and prng.random() < 0.6 * LVL:
                for _k in range(int(prng.integers(1, 3))):
                    d_, l_ = float(prng.uniform(4.6, 5.4)), float(prng.uniform(-2.0, 2.0))
                    add_person(sx_ + vx_ * d_ - vy_ * l_, sy_ + vy_ * d_ + vx_ * l_, ang_r_ + math.pi + float(prng.normal(0, 0.6)), own_=own_)
            elif tag_ == "sacks" and prng.random() < 0.7 * LVL:
                add_person(sx_ + vx_ * 1.9, sy_ + vy_ * 1.9, ang_r_ + math.pi, own_=own_)
            elif tag_ == "gros":
                sd_g_ = 1 if (np.array([sx_, sy_]) - P[i_r_]) @ N[i_r_] > 0 else -1
                for _k in range(int(prng.integers(1, 3))):
                    if prng.random() < 0.85 * min(LVL, 1.3):
                        nm_ = ["sprinter_2019", "iveco", "sprinter_2005", "iveco", "sprinter_2019"][int(prng.integers(5))]
                        al_ = float(prng.uniform(-6.5, 6.5))
                        j_ = int(np.clip(i_r_ + round(al_ / STEP), 0, n - 2))
                        q_ = side_spot(j_, sd_g_, 7.3 + float(prng.uniform(0, 0.4)))
                        add_vehicle(nm_, q_[0], q_[1], float(heading[j_]) + (math.pi if sd_g_ > 0 else 0.0), own_=own_)
                if prng.random() < 0.3 * LVL:                       # un soudeur qui travaille devant le depot
                    add_person(sx_ + vx_ * 4.2, sy_ + vy_ * 4.2 + 3.0, ang_r_, name_="soudeur", own_=own_)
            if tag_ in ("stall", "mkt") and done_tk < cap_veh and prng.random() < 0.18 * LVL:
                sd_t_ = 1 if (np.array([sx_, sy_]) - P[i_r_]) @ N[i_r_] > 0 else -1
                q_ = side_spot(i_r_, sd_t_, 6.9)
                if add_vehicle("tuktuk", q_[0], q_[1], float(heading[i_r_]) + (math.pi if sd_t_ > 0 else 0.0)):
                    done_tk += 1

        # 2) dans les villages : voitures / taxis-brousse gareess en bord de route, passants sur l'accotement
        for i0_, i1_ in runs(gaussian_filter1d(settle.astype(float), 8) > 0.4, 100):
            i_ = i0_ + int(prng.integers(4, 20))
            while i_ < i1_ - 2:
                sd_ = 1 if prng.random() < 0.5 else -1
                if prng.random() < 0.55 * LVL:
                    nm_ = str(prng.choice(["renault4", "renault4", "tuktuk", "tuktuk", "sprinter_2005", "sprinter_2019", "voiture_panne", "iveco"]))
                    q_ = side_spot(i_, sd_, 7.2)
                    add_vehicle(nm_, q_[0], q_[1], float(heading[i_]) + (math.pi if sd_ > 0 else 0.0))
                i_ += int(prng.integers(22, 55))
            i_ = i0_ + int(prng.integers(2, 12))
            while i_ < i1_ - 2:
                if prng.random() < 0.6 * LVL:
                    sd_ = 1 if prng.random() < 0.5 else -1
                    fw_ = float(heading[i_]) + (0.0 if prng.random() < 0.5 else math.pi)
                    for k_ in range(int(prng.integers(1, 4))):
                        j_ = min(i_ + k_, n - 2)
                        q_ = side_spot(j_, sd_, float(prng.uniform(5.7, 6.5)))
                        add_person(q_[0], q_[1], fw_ + float(prng.normal(0, 0.15)))
                i_ += int(prng.integers(7, 18))

        # 3) postes de gendarmerie : batiment + enseigne + drapeau, barriere rayee en bordure, cones, 2 gendarmes qui regardent passer les vehicules
        if a.gend_km > 0:
            km_ = float(prng.uniform(0.4, 0.9)) * a.gend_km
            while km_ * 1000.0 < (n - 20) * STEP:
                base_ = int(km_ * 1000.0 / STEP)
                placed_ = False
                for dj_ in sorted(range(-45, 46), key=lambda v_: abs(v_)):
                    j_ = base_ + dj_
                    if not (15 < j_ < n - 15) or placed_:
                        continue
                    for sd_ in ((1, -1) if prng.random() < 0.5 else (-1, 1)):
                        q_ = side_spot(j_, sd_, 12.4)
                        if not free_spot(q_[0], q_[1], 5.2):
                            continue
                        ang_c_ = float(heading[j_]) + (math.pi if sd_ > 0 else 0.0)
                        emat_, euv_ = ens_at.add(lambda w_, h_: atl.draw_panneau(w_, h_, "GENDARMERIE", "gend", "NATIONALE"))
                        KIND[emat_] = "SOLID"
                        put(pr.gendarmerie(q_[0], q_[1], float(terrain_h(q_[0], q_[1])), ang_c_, prng, emat_, euv_, terrain_h), q_[0], q_[1], 6.2)
                        b_ = side_spot(j_, sd_, 6.1)
                        for m_, plist_ in pr.checkpoint_items(b_[0], b_[1], float(heading[j_]), terrain_h, prng, sd_).items():
                            for mesh_ in plist_:
                                emit(m_, mesh_)
                        face_ = float(heading[j_]) - sd_ * math.pi / 2                # les gendarmes regardent la route
                        for off_ in (-1.4, 1.2):
                            g_ = side_spot(j_, sd_, 7.0) + np.array([math.cos(heading[j_]), math.sin(heading[j_])]) * off_
                            emit(pr.PAL, pr.place("gendarme", g_[0], g_[1], float(terrain_h(g_[0], g_[1])), face_))
                            cnt["gend"] += 1
                            plog.append(f"gendarme {g_[0]:.1f} {g_[1]:.1f} {face_:.2f}")
                        cnt["post"] += 1
                        placed_ = True
                        break
                km_ += float(prng.uniform(0.75, 1.25)) * a.gend_km
        with open(f"{W}/props_placements.txt", "w") as f_:
            f_.write("# type x y angle (repere de la carte, avant du modele = angle) - PNJ / gendarmes / vehicules deja integres a la geometrie\n")
            f_.write("\n".join(plog) + "\n")
        tri_ = sum(1 for _ in plog)
        print(f"props : {cnt['npc']} passants/clients, {cnt['gend']} gendarmes dans {cnt['post']} postes, {cnt['veh']} vehicules (plafonds {cap_npc} / {cap_veh})", flush=True)
    atl_pages = borne_at.save(f"{W}/tex") + sign_at.save(f"{W}/tex") + ens_at.save(f"{W}/tex") + pub_at.save(f"{W}/tex")
    U_build = union(occupied + new_polys + [Point(a_, b_).buffer(c_ + 0.5) for a_, b_, c_ in extra_fp])

    # ponts : modeles Blender (treillis metallique pour les longs, poutres beton pour les courts) avec piles
    KIND["acier_pont"] = KIND["beton_pont"] = "SOLID"
    n_tr = 0
    for i0_, i1_ in bridges:
        parts_, tr_ = ponts.build(P, ROADH, i0_, i1_, lambda x_, y_: float(terrain_h(x_, y_)),
                                 metal=i0_ not in canaux and not bool(in_town(P[(i0_ + i1_) // 2][None, :2])[0]))
        n_tr += tr_
        for mat_, V_, UV_, F_ in parts_:
            A(mat_).add(V_, UV_, F_)
    print(f"ponts modelises : {n_tr} en treillis, {len(bridges) - n_tr} en poutres beton", flush=True)
    for i0_, i1_ in bridges:                                   # details de pont : bordure interieure, joints de dilatation, culees
        for i_ in range(i0_, i1_):
            mp_ = (P[i_] + P[i_ + 1]) / 2
            ang_ = math.atan2(P[i_ + 1, 1] - P[i_, 1], P[i_ + 1, 0] - P[i_, 0])
            hm_ = float(min(ROADH[i_], ROADH[i_ + 1]))
            for sd_ in (-1, 1):
                c_ = mp_ + N[i_] * sd_ * (ROAD_HALF + 0.12)
                A("beton").add(*ex3d.box(c_[0], c_[1], hm_ - 0.02, ang_, 2.6, 0.22, 0.2, 2.0))          # bordure de trottoir (chasse-roues)
            if i_ == i0_ or i_ == i1_ - 1 or (i_ - i0_) % 3 == 0:                                   # joint de dilatation (bande sombre en travers)
                jp_ = P[i_] if (i_ == i0_ or (i_ - i0_) % 3 == 0) else P[i_ + 1]
                A("plaque_egout").add(*ex3d.box(jp_[0], jp_[1], hm_ + 0.062, ang_, 0.06, ROAD_HALF, 0.012, 1.0))
        for ie_, sg_ in ((i0_, -1.0), (i1_, 1.0)):                                                      # culees : murs de soutenement aux deux extremites
            e_ = P[ie_]
            ge_ = math.atan2(P[min(ie_ + 1, n - 1), 1] - P[max(ie_ - 1, 0), 1], P[min(ie_ + 1, n - 1), 0] - P[max(ie_ - 1, 0), 0])
            c_ = e_ + np.array([math.cos(ge_), math.sin(ge_)]) * sg_ * 0.6
            zg_ = float(terrain_h(c_[0], c_[1], carve=False)) - 0.6
            hh_ = float(ROADH[ie_]) - 0.05 - zg_
            if hh_ > 0.3:
                A("beton").add(*ex3d.box(c_[0], c_[1], zg_, ge_ + math.pi / 2, ROAD_HALF + 1.0, 0.6, hh_, 3.0))
    water_, cuts_ = eau_mod.build(U_water, rivers, P[:, :2], ROADH, ROAD_HALF, terrain_h, corridor, U_minor)
    for mat_, _, V_, UV_, F_ in water_:
        KIND[mat_] = "DECOR"
        A(mat_).add(V_, UV_, F_)
    with open(f"{W}/water_cut.json", "w") as f_:
        json.dump(cuts_, f_)
    print(f"surfaces d'eau a niveau : {sum(1 for m_ in water_ if m_[0] == 'water')}", flush=True)

    # ------------------------------------------------------------------ details de bord de route
    # rochers 3D, plaques d'egout / grilles, petites marches en beton, arches sous les ponts
    KIND.setdefault("boulder", "SOLID")
    KIND.setdefault("plaque_egout", "DECOR")
    br_mask = np.zeros(n, bool)
    for i0_, i1_ in bridges:
        br_mask[max(i0_ - 4, 0):i1_ + 5] = True

    def spot_ok(x_, y_, r_=1.0):
        if not shapely.contains_xy(corridor, x_, y_):
            return False
        if U_build is not None and shapely.intersects(U_build, Point(x_, y_).buffer(r_)):
            return False
        return not bool(inside(U_water, x_, y_))
    n_rock = n_plq = n_mar = 0
    for i_ in range(4, n - 4, 4):                                   # rochers : petits groupes, plus nombreux en zone rocheuse
        if br_mask[i_]:
            continue
        sd_ = 1 if rng.random() < 0.5 else -1
        cc_ = P[i_] + N[i_] * sd_ * rng.uniform(6.5, 16.0)
        p_ = 0.10 + (0.35 if bool(inside(U_rock, cc_[0], cc_[1])) else 0.0)
        if settle[i_]:
            p_ *= 0.3
        if rng.random() > p_:
            continue
        for _ in range(int(rng.integers(2, 6))):
            x_, y_ = cc_[0] + rng.normal(0, 2.2), cc_[1] + rng.normal(0, 2.2)
            r_ = float(np.clip(rng.lognormal(-0.55, 0.5), 0.25, 1.6))
            if tree.query([x_, y_])[0] < 6.0 or not spot_ok(x_, y_, r_):
                continue
            A("boulder").add(*ex3d.rock_mesh(x_, y_, float(terrain_h(x_, y_)), r_, rng))
            n_rock += 1
    for i_ in range(6, n - 6, 8):                                   # plaques d'egout (milieu de voie) + grilles de caniveau (bord)
        if not town[i_] or br_mask[i_]:
            continue
        ang_ = float(heading[i_])
        q_ = P[i_] + N[i_] * float(rng.choice([-1.9, 0.0, 1.9]))
        A("plaque_egout").add(*ex3d.cylinder(q_[0], q_[1], float(ROADH[i_]) - 0.005, 0.05, 0.38, 0.38, 14))
        g_ = P[i_] + N[i_] * (3.0 if rng.random() < 0.5 else -3.0)
        A("plaque_egout").add(*ex3d.box(g_[0], g_[1], float(ROADH[i_]) - 0.02, ang_, 0.45, 0.22, 0.07, 1.0))
        n_plq += 1
    for i_ in range(8, n - 8, 12):                                  # petites marches en beton au bord de la route (villages)
        if not settle[i_] or br_mask[i_] or rng.random() > 0.45:
            continue
        sd_ = 1 if rng.random() < 0.5 else -1
        b_ = P[i_] + N[i_] * sd_ * 5.8
        if tree.query([b_[0], b_[1]])[0] < 4.6 or not spot_ok(b_[0], b_[1], 1.8):
            continue
        zg_ = float(terrain_h(b_[0], b_[1]))
        for k_ in range(3):
            c_ = b_ + N[i_] * sd_ * (0.17 + 0.34 * k_)
            A("beton").add(*ex3d.box(c_[0], c_[1], zg_ - 0.1, float(heading[i_]), 0.9, 0.17, 0.1 + 0.17 * (k_ + 1), 2.0))
        extra_fp.append((b_[0], b_[1], 1.8))
        n_mar += 1
    # ---- objets OSM supplementaires : murs, cloetures, glissieres, rochers, bornes, tours, reservoirs, monuments
    BAR = {"wall": (1.7, "wall_white", 0.12), "retaining_wall": (1.3, "beton", 0.2), "city_wall": (2.5, "wall_brick", 0.3),
           "fence": (1.25, "pole", 0.03), "guard_rail": (0.75, "pole", 0.06), "handrail": (1.0, "pole", 0.04),
           "gate": (1.2, "pole", 0.04), "kerb": (0.12, "beton", 0.1), "hedge": (1.2, "forest_hedge", 0.4)}
    KIND.setdefault("forest_hedge", "SOLID")
    n_bar = n_orock = n_man = 0
    for w in osm["ways"]:
        bt_ = w["tags"].get("barrier")
        if bt_ not in BAR or len(w["pts"]) < 2 or n_bar > 8000:
            continue
        hb_, mb_, tb_ = BAR[bt_]
        ln_ = LineString(w["pts"])
        if ln_.length < 1.0:
            continue
        smp_ = [ln_.interpolate(d_).coords[0] for d_ in np.arange(0, ln_.length, 2.4)] + [ln_.coords[-1]]
        for q0_, q1_ in zip(smp_[:-1], smp_[1:]):
            dx_, dy_ = q1_[0] - q0_[0], q1_[1] - q0_[1]
            ll_ = math.hypot(dx_, dy_)
            if ll_ < 0.3:
                continue
            mx_, my_ = (q0_[0] + q1_[0]) / 2, (q0_[1] + q1_[1]) / 2
            if not shapely.contains_xy(corridor, mx_, my_) or tree.query([mx_, my_])[0] < ROAD_HALF + 0.6 or bool(inside(U_water, mx_, my_)):
                continue
            zb_ = float(terrain_h(mx_, my_))
            A(mb_).add(*ex3d.box(mx_, my_, zb_ - 0.05, math.atan2(dy_, dx_), ll_ / 2 + 0.05, tb_, hb_, 2.0))
            n_bar += 1
    for nd in osm["nodes"]:
        t_ = nd["tags"]
        x_, y_ = nd["pt"]
        if not shapely.contains_xy(corridor, x_, y_) or tree.query([x_, y_])[0] < ROAD_HALF + 0.8:
            continue
        z_ = float(terrain_h(x_, y_))
        if t_.get("natural") in ("rock", "stone"):
            A("boulder").add(*ex3d.rock_mesh(x_, y_, z_ - 0.1, float(np.clip(rng.lognormal(0.0, 0.4), 0.5, 2.2)), rng))
            n_orock += 1
        elif t_.get("barrier") in ("bollard", "block", "lift_gate", "stile", "post"):
            A("beton").add(*ex3d.cylinder(x_, y_, z_, 0.9, 0.1, 0.1, 8))
            n_man += 1
        elif t_.get("highway") == "milestone" or t_.get("historic") in ("memorial", "monument", "wayside_cross", "wayside_shrine", "boundary_stone"):
            A("beton").add(*ex3d.box(x_, y_, z_, float(rng.uniform(0, 3.14)), 0.3, 0.25, 1.2, 1.0))
            n_man += 1
        elif t_.get("man_made") in ("tower", "mast", "chimney", "water_tower", "storage_tank", "silo", "water_tank", "flagpole", "street_cabinet", "pumping_station", "water_well"):
            mm_ = t_["man_made"]
            h_, r_ = {"tower": (18, 0.8), "mast": (25, 0.25), "chimney": (25, 1.0), "water_tower": (14, 2.6), "storage_tank": (6, 3.5),
                      "silo": (14, 3.0), "water_tank": (4, 1.5), "flagpole": (9, 0.08), "street_cabinet": (1.5, 0.5),
                      "pumping_station": (3, 1.6), "water_well": (0.9, 0.6)}[mm_]
            A("pole" if mm_ in ("mast", "flagpole") else "beton").add(*ex3d.cylinder(x_, y_, z_, h_, r_, r_ * (0.7 if mm_ in ("tower", "chimney") else 1.0), 12))
            n_man += 1
    print(f"OSM en plus : barrieres {n_bar}, rochers {n_orock}, structures {n_man}", flush=True)
    print(f"rochers : {n_rock}, plaques d'egout : {n_plq}, marches : {n_mar}, ponts : {len(bridges)}", flush=True)

    # ------------------------------------------------------------------ vegetation
    # especes : 0 eucalyptus, 1 arbre rond (manguier...), 2 pin, 3 ravinala, 4 buisson, 5 herbe, 6 riz (rizieres)
    def species_for(z, size):
        r = rng.random(size)
        zz = np.asarray(z)
        out = np.empty(size, int)
        hi, mid = zz > 1100, (zz <= 1100) & (zz >= 400)
        for mask, probs in ((hi, [0.45, 0.2, 0.3, 0.05]), (mid, [0.3, 0.4, 0.1, 0.2]), (~hi & ~mid, [0.15, 0.45, 0.1, 0.3])):
            if mask.any():
                out[mask] = rng.choice(4, size=int(mask.sum()), p=probs)
        return out

    trees = []

    # ------------------------------------------------------------------ rizieres : parcelles irregulieres et diguettes
    PW, PH, PFAR, PMAX = 22.0, 16.0, 95.0, 9000
    dikes, flooded = [], []
    if U_farm is not None:
        def corner(i_, j_):                                  # sommets decales : parcelles irregulieres, bords partages
            h_ = np.sin(np.stack([i_ * 12.9898 + j_ * 78.233, i_ * 39.346 + j_ * 11.135], -1)) * 43758.5453
            h_ = h_ - np.floor(h_) - 0.5
            return np.stack([(i_ + 0.5 * (j_ % 3) / 3.0) * PW, j_ * PH], -1) + h_ * (7.0, 5.0)
        # candidates : uniquement les cases dans la bande le long de la route (PAS tout le rectangle englobant : des millions)
        d_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]
        q_ = np.arange(0, d_[-1], 8.0)
        Pq_ = np.c_[np.interp(q_, d_, P[:, 0]), np.interp(q_, d_, P[:, 1])]
        tq_ = np.gradient(Pq_, axis=0)
        tq_ /= np.maximum(np.hypot(*tq_.T), 1e-9)[:, None]
        lat_ = np.arange(-PFAR, PFAR + 1.0, 8.0)
        S_ = (Pq_[:, None, :] + np.c_[-tq_[:, 1], tq_[:, 0]][:, None, :] * lat_[None, :, None]).reshape(-1, 2)
        IJ_ = np.unique(np.floor(S_ / (PW, PH)).astype(np.int64), axis=0)
        I_, J_ = IJ_[:, 0], IJ_[:, 1]
        for U_ in (U_farm, U_build, U_water, U_minor):
            if U_ is not None:
                shapely.prepare(U_)
        Q4 = np.stack([corner(I_, J_), corner(I_ + 1, J_), corner(I_ + 1, J_ + 1), corner(I_, J_ + 1)], -2).reshape(-1, 4, 2)
        C_ = Q4.mean(1)
        ok_ = (tree.query(C_)[0] < PFAR) & inside(U_farm, C_[:, 0], C_[:, 1])
        for k_ in range(4):                                  # parcelle entiere hors route, maisons et eau
            X_ = Q4[:, k_]
            ok_ &= (tree.query(X_)[0] > SHOULDER + 2.5) & ~inside(U_build, X_[:, 0], X_[:, 1]) & ~inside(U_water, X_[:, 0], X_[:, 1])
        if road.get("gare_xy"):                              # aucune riziere dans la gare ni autour
            ok_ &= np.hypot(*(Q4.mean(1) - np.array(road["gare_xy"][:2], float)).T) > 420.0
        Q4 = Q4[ok_]
        polys_ = shapely.polygons(Q4)
        clear_ = np.ones(len(Q4), bool)
        for U_ in (U_minor, U_build, U_water):
            if U_ is not None and len(Q4):
                clear_ &= ~shapely.intersects(U_, polys_)
        Q4 = Q4[clear_]
        if len(Q4) > PMAX:                                   # plafond memoire / telephone : les plus proches de la route
            Q4 = Q4[np.sort(np.argsort(tree.query(Q4.mean(1))[0])[:PMAX])]
        t_ = np.linspace(0, 1, 4)
        uu_, vv_ = np.meshgrid(t_, t_)
        uu_, vv_ = uu_.ravel()[None, :, None], vv_.ravel()[None, :, None]
        G_ = ((1 - uu_) * (1 - vv_) * Q4[:, None, 0] + uu_ * (1 - vv_) * Q4[:, None, 1]
              + uu_ * vv_ * Q4[:, None, 2] + (1 - uu_) * vv_ * Q4[:, None, 3])
        Z_ = terrain_h(G_[..., 0].ravel(), G_[..., 1].ravel()).reshape(len(Q4), 16) if len(Q4) else np.zeros((0, 16))
        flat_ = np.ptp(Z_, axis=1) < 1.4 if len(Q4) else np.zeros(0, bool)    # pas de riziere inondee sur une pente
        Q4, G_, Z_ = Q4[flat_], G_[flat_], Z_[flat_]
        state = rng.choice(3, len(Q4), p=[0.45, 0.25, 0.30])                  # 0 riz haut, 1 riz jeune, 2 en eau
        a_ = (np.arange(3)[None, :] + 4 * np.arange(3)[:, None]).ravel()
        cell_ = np.concatenate([np.stack([a_, a_ + 1, a_ + 5], 1), np.stack([a_, a_ + 5, a_ + 4], 1)])
        for code_, mat_ in enumerate(("paddy", "paddy_jeune", "paddy_eau")):
            sel_ = np.where(state == code_)[0]
            if not len(sel_):
                continue
            V_ = np.c_[G_[sel_].reshape(-1, 2), Z_[sel_].ravel() + 0.10]
            F_ = (cell_[None, :, :] + 16 * np.arange(len(sel_))[:, None, None]).reshape(-1, 3)
            F_ = orient_faces(V_, F_, np.array([0.0, 0.0, 1.0]))
            KIND[mat_] = "DECOR"
            A(mat_).add(V_, V_[:, :2] / (6.5 if mat_ == "paddy_eau" else 3.6), F_)
        flooded = [shapely.Polygon(q_) for q_ in Q4[state == 2]]
        # diguettes : une levee de terre sur chaque bord de parcelle (une seule fois par bord partage)
        E_ = np.concatenate([Q4[:, [k_, (k_ + 1) % 4]] for k_ in range(4)]) if len(Q4) else np.zeros((0, 2, 2))
        if len(E_):
            _, first_ = np.unique(np.round(E_.mean(1), 1), axis=0, return_index=True)
            E_ = E_[first_]
            dikes = list(shapely.linestrings(E_))
            f_ = np.linspace(0, 1, 4)
            L_ = E_[:, None, 0] + (E_[:, None, 1] - E_[:, None, 0]) * f_[None, :, None]
            d_ = E_[:, 1] - E_[:, 0]
            len_ = np.hypot(*d_.T)
            nn_ = np.c_[-d_[:, 1], d_[:, 0]] / np.maximum(len_, 1e-6)[:, None]
            base_ = terrain_h(L_[..., 0].ravel(), L_[..., 1].ravel()).reshape(len(E_), 4)
            prof_ = ((-0.55, -0.02), (-0.22, 0.34), (0.22, 0.34), (0.55, -0.02))
            V_ = np.stack([np.concatenate([L_ + nn_[:, None, :] * o_, (base_ + h_)[..., None]], -1) for o_, h_ in prof_], 2)
            UV_ = np.stack([np.stack([np.full((len(E_), 4), u_), f_[None, :] * len_[:, None] / 2.0], -1) for u_ in (0.0, 0.3, 0.7, 1.0)], 2)
            b_ = (np.arange(3)[None, :] + 4 * np.arange(3)[:, None]).ravel()
            one_ = np.concatenate([np.stack([b_, b_ + 4, b_ + 5], 1), np.stack([b_, b_ + 5, b_ + 1], 1)])
            V_ = V_.reshape(-1, 3)
            F_ = (one_[None, :, :] + 16 * np.arange(len(E_))[:, None, None]).reshape(-1, 3)
            F_ = orient_faces(V_, F_, np.array([0.0, 0.0, 1.0]))
            KIND["diguette"] = "DECOR"
            A("diguette").add(V_, UV_.reshape(-1, 2), F_)
        print(f"rizieres : {len(Q4)} parcelles ({len(flooded)} en eau), {len(dikes)} diguettes", flush=True)
    dike_tree = shapely.STRtree(dikes) if dikes else None
    water_tree = shapely.STRtree(flooded) if flooded else None

    def push(x, y, sp, sc, minoff=SHOULDER + 1.0):
        x = np.asarray(x)
        if len(x) == 0:
            return
        keepm = shapely.contains_xy(corridor, x, y) & ~inside(U_build, x, y) & ~inside(U_water, x, y)
        dq_, iq_ = tree.query(np.column_stack([x, y]))
        keepm &= dq_ > minoff
        keepm &= ~((np.asarray(sp) == 5) & town[iq_] & (dq_ < ROAD_HALF + 4.5))      # pas d'herbe sur / contre les trottoirs en beton
        if CARVE["fn"] is not None:
            keepm &= CARVE["fn"](x, y) < 0.05
        if U_minor is not None:
            keepm &= ~shapely.intersects_xy(U_minor, x, y)
        sp_ = np.asarray(sp)
        if dike_tree is not None and len(x):                 # ni touffe ni arbre a travers une diguette ; peu de riz dans l'eau
            pts_ = shapely.points(x, np.asarray(y))
            keepm[dike_tree.query(pts_, predicate="dwithin", distance=0.7)[0]] = False
            if water_tree is not None:
                hit_ = water_tree.query(pts_, predicate="intersects")[0]
                keepm[hit_[(sp_[hit_] != 6) | (rng.random(len(hit_)) > 0.12)]] = False
        x, y, sp, sc = x[keepm], y[keepm], np.asarray(sp)[keepm], np.asarray(sc)[keepm]
        z = terrain_h(x, y) if len(x) else np.zeros(0)
        trees.append(np.column_stack([sp, x, y, z, sc, rng.uniform(0, 6.283, len(x))]))

    TREE_D = {FO: 1 / 28, GR: 1 / 420, LA: 1 / 1400}
    BUSH_D = {FO: 1 / 60, GR: 1 / 180, LA: 1 / 600, CL: 1 / 250, RO: 1 / 900}
    # touffes d'herbe par m2 : (jusqu'a 15 m de la route, jusqu'a 60 m, au-dela)
    GRASS_D = {SH: (0.6, 0.0, 0.0), GR: (1.7, 0.7, 0.08), PA: (1.2, 0.90, 0.30), FO: (0.9, 0.6, 0.2), LA: (0.5, 0.20, 0.03),
               CL: (0.15, 0.10, 0.03), RO: (0.03, 0.03, 0.01), MU: (0.3, 0.1, 0.01)}
    veg_rows = []
    gcap = int(a.grass_cap * a.grass)
    for t_ in range(ntile):
        r0_, r1_ = t_ * TILE_ST, min((t_ + 1) * TILE_ST, n - 1)
        if r1_ <= r0_:
            continue
        sl_ = slice(r0_, r1_)
        cls_t, off_t, area_t, keep_t = cls[sl_], offc[sl_], qarea[sl_], keep[sl_] & (offc[sl_] <= w_max)
        Q_ = [arr[sl_].reshape(-1, 3) for arr in (V0, V1, V2, V3)]
        # centres des cases (sert aux taches de foret et au bruit de touffes)
        cxc_ = (Q_[0][:, 0] + Q_[1][:, 0] + Q_[2][:, 0] + Q_[3][:, 0]).reshape(cls_t.shape) / 4.0
        cyc_ = (Q_[0][:, 1] + Q_[1][:, 1] + Q_[2][:, 1] + Q_[3][:, 1]).reshape(cls_t.shape) / 4.0
        # bruit de touffes (echelle ~5 a 12 m) : l'herbe et les buissons poussent par PLAQUES avec des vides entre elles, comme sur une
        # vraie route de campagne (ETS2) ; sans ca, un tapis regulier de touffes identiques a l'air artificiel
        pn_ = 0.5 + 0.5 * (np.sin(cxc_ / 9.0 + 1.7) * np.sin(cyc_ / 11.0 + 0.4) + 0.6 * np.sin(cxc_ / 4.3 - cyc_ / 5.1 + 0.9)) / 1.6
        patch_ = 0.50 + 1.00 * np.clip(pn_, 0.0, 1.0)
        for kindv in ("t", "b", "g"):
            dq = np.zeros(cls_t.shape)
            if kindv == "g":
                for code, (d1_, d2_, d3_) in GRASS_D.items():
                    dq = np.where(cls_t == code, np.where(off_t <= 15, d1_, np.where(off_t <= 60, d2_, d3_)), dq)
                dq = dq * np.where(off_t <= 6.0, 0.9 + 0.2 * pn_, patch_)      # pres de la route : herbe reguliere, sans trous
            else:
                for code, dv in (TREE_D if kindv == "t" else BUSH_D).items():
                    dq = np.where(cls_t == code, dv, dq)
                if kindv == "b":
                    # buissons de bord de route : en groupes serres dans les 12 premiers metres (haies, ronces, touffes hautes), plus rares ensuite
                    near_ = {GR: 1 / 16.0, LA: 1 / 28.0, SH: 1 / 40.0, CL: 1 / 110.0, MU: 1 / 90.0, PA: 1 / 400.0}
                    nb_ = np.zeros(cls_t.shape)
                    for code, dv in near_.items():
                        nb_ = np.where(cls_t == code, dv, nb_)
                    nb_ = np.where(off_t <= 12, nb_ * np.clip(patch_ * patch_ * 1.3, 0.1, 2.6), np.where(off_t <= 35, nb_ * 0.12, 0.0))
                    dq = np.maximum(dq, nb_)
            if kindv == "t":
                # taches de foret : le bruit lisse (grandes ondes) donne des zones de foret DENSE (arbres serres, des 3 m du bord de
                # la route), des zones de foret CLAIRE (arbres espaces) et des clairieres ; les forets OSM (FO) restent denses
                cxq_ = (Q_[0][:, 0] + Q_[1][:, 0] + Q_[2][:, 0] + Q_[3][:, 0]).reshape(cls_t.shape) / 4.0
                cyq_ = (Q_[0][:, 1] + Q_[1][:, 1] + Q_[2][:, 1] + Q_[3][:, 1]).reshape(cls_t.shape) / 4.0
                nz_ = (0.5 * np.sin(cxq_ / 410.0 + 1.3) * np.sin(cyq_ / 360.0 + 0.7)
                       + 0.3 * np.sin(cxq_ / 170.0 + cyq_ / 230.0 + 2.1) + 0.2 * np.sin(cxq_ / 75.0 - cyq_ / 95.0))
                dense_ = nz_ > 0.28
                light_ = (nz_ > -0.08) & ~dense_
                green_ = (cls_t == GR) | (cls_t == LA)
                dq = np.where(green_ & dense_, np.where(cls_t == GR, 1 / 28.0, 1 / 55.0),
                              np.where(green_ & light_, np.where(cls_t == GR, 1 / 160.0, 1 / 300.0), dq))
            cnt = rng.poisson(area_t * dq * keep_t).ravel()
            rep_ = np.repeat(np.arange(len(cnt)), cnt)
            if not len(rep_):
                continue
            u, v = rng.random(len(rep_)), rng.random(len(rep_))
            q0, q1, q2, q3 = (q[rep_] for q in Q_)
            pxy = ((1 - u)[:, None] * (1 - v)[:, None] * q0 + u[:, None] * (1 - v)[:, None] * q1
                   + u[:, None] * v[:, None] * q2 + (1 - u)[:, None] * v[:, None] * q3)
            mark = len(trees)
            if kindv == "b":
                push(pxy[:, 0], pxy[:, 1], np.full(len(rep_), 4), rng.uniform(0.7, 1.5, len(rep_)))
            elif kindv == "g":
                push(pxy[:, 0], pxy[:, 1], np.where(cls_t.ravel()[rep_] == PA, 6, 5), rng.uniform(0.6, 1.3, len(rep_)), minoff=ROAD_HALF + 0.6)   # espece 6 = riz (rizieres)   # herbe a ~0,5 m du bord de la chaussee
            else:
                push(pxy[:, 0], pxy[:, 1], species_for(pxy[:, 2], len(rep_)), rng.uniform(0.75, 1.4, len(rep_)))
            got = np.vstack(trees[mark:]) if len(trees) > mark else np.zeros((0, 6))
            del trees[mark:]
            if kindv == "g" and len(got) > gcap:        # priorite aux touffes les plus proches de la route
                dist_ = tree.query(got[:, 1:3])[0] + rng.uniform(0, 4, len(got))
                got = got[np.argsort(dist_)[:gcap]]
            elif kindv == "t" and len(got) > a.tree_cap:
                got = got[rng.choice(len(got), a.tree_cap, replace=False)]
            elif kindv == "b" and len(got) > 2 * a.tree_cap:
                got = got[rng.choice(len(got), 2 * a.tree_cap, replace=False)]
            veg_rows.append(got)
    # FRANGE D'HERBE CONTINUE au bord de la chaussee (comme sur ETS2) : deux bandes de touffes serrees, de 0,6 a 1,5 m puis de 1,5 a 3 m du bord
    # de l'asphalte, des DEUX cotes et sur TOUTE la route, sans trous (positions tirees le long de chaque pas de route, pas dans le bruit de plaques).
    # Ce sont les touffes les plus proches de la route : le jeu les garde en premier (tri par distance dans trees.txt).
    Tg_ = np.zeros_like(P)
    Tg_[:-1] = P[1:] - P[:-1]
    Tg_[-1] = Tg_[-2]
    Tg_ = Tg_ / np.maximum(np.linalg.norm(Tg_, axis=1, keepdims=True), 1e-6)
    for side in (-1, 1):
        for (o0_, o1_, sp_step) in ((1.5, 2.6, 0.55), (2.6, 4.5, 0.7)):
            reps_ = max(1, int(round(STEP / sp_step)))
            ii_ = np.repeat(np.arange(n - 1), reps_)
            if not len(ii_):
                continue
            u_ = rng.random(len(ii_)) * STEP
            off_ = ROAD_HALF + rng.uniform(o0_, o1_, len(ii_))
            xy = P[ii_] + Tg_[ii_] * u_[:, None] + N[ii_] * (side * off_)[:, None]
            push(xy[:, 0], xy[:, 1], np.full(len(ii_), 5), rng.uniform(0.9, 1.5, len(ii_)), minoff=ROAD_HALF + 1.2)
    # alignements d'arbres le long de la route
    for side in (-1, 1):
        ii_ = np.arange(int(rng.integers(0, 5)), n, 3)
        ok = np.sin(S[ii_] * 0.004 + side * 2.0) > -0.35
        ii_ = ii_[ok & (rng.random(len(ii_)) < 0.62)]
        off = rng.uniform(5.5, 12.0, len(ii_))          # alignement irregulier : pas une file au cordeau
        xy = P[ii_] + N[ii_] * (side * off)[:, None]
        sp = rng.choice([0, 1, 3], size=len(ii_), p=[0.55, 0.35, 0.10])
        push(xy[:, 0], xy[:, 1], sp, rng.uniform(0.9, 1.5, len(ii_)))
    # arbres fruitiers autour des maisons, arbres isoles OSM
    if house_centers:
        hc = np.array(house_centers)
        pick = rng.random(len(hc)) < 0.4
        ang = rng.uniform(0, 6.283, pick.sum())
        rr = rng.uniform(5, 9, pick.sum())
        push(hc[pick, 0] + rr * np.cos(ang), hc[pick, 1] + rr * np.sin(ang),
             np.ones(pick.sum(), int), rng.uniform(0.8, 1.2, pick.sum()))
    tn = [nd["pt"] for nd in osm["nodes"] if nd["tags"].get("natural") == "tree"]
    if tn:
        tn = np.array(tn)
        push(tn[:, 0], tn[:, 1], np.ones(len(tn), int), rng.uniform(0.9, 1.3, len(tn)))
    TR = np.vstack(veg_rows + trees) if (veg_rows or trees) else np.zeros((0, 6))
    print(f"arbres : {len(TR)}", flush=True)

    # ------------------------------------------------------------------ decoupage en troncons et ecriture
    os.makedirs(f"{W}/tiles", exist_ok=True)
    tiles_meta = []
    fin = {mat: ac.finish() for mat, ac in acc.items()}
    ftile = {}
    for mat, (V, UV, F) in fin.items():
        cen = V[F].mean(1)[:, :2]
        ftile[mat] = tile_of_xy(cen)
    ttile = tile_of_xy(TR[:, 1:3]) if len(TR) else np.zeros(0, int)
    for t in range(ntile):
        s0 = t * TILE_ST
        origin = P[s0]
        meshes = {}
        for mat, (V, UV, F) in fin.items():
            fs = F[ftile[mat] == t]
            if not len(fs):
                continue
            used, invx = np.unique(fs.ravel(), return_inverse=True)
            Vt = V[used].copy()
            Vt[:, 0] -= origin[0]
            Vt[:, 1] -= origin[1]
            meshes[mat] = {"kind": KIND.get(mat, "DECOR"),
                           "v": np.round(Vt, 3).ravel().tolist(),
                           "uv": np.round(UV[used], 4).ravel().tolist(),
                           "f": invx.astype(int).tolist()}
            if "#" in mat:
                meshes[mat]["alias"] = mat.split("#")[0]
        save_json(f"{W}/tiles/tile_{t:02d}.json", meshes)
        tr = TR[ttile == t] if len(TR) else TR
        with open(f"{W}/tiles/tile_{t:02d}_trees.csv", "w") as f:
            f.write("species,x,y,z,scale,rot\n")
            for r in tr:
                f.write(f"{int(r[0])},{r[1] - origin[0]:.1f},{r[2] - origin[1]:.1f},{r[3]:.1f},{r[4]:.2f},{r[5]:.2f}\n")
        tiles_meta.append({"index": t, "origin_xy": [round(float(origin[0]), 2), round(float(origin[1]), 2)],
                           "station_from": s0, "station_to": min(s0 + TILE_ST, n - 1),
                           "trees": int(len(tr)), "materials": sorted(meshes.keys())})
    with open(f"{W}/lights.csv", "w") as f:
        f.write("type,x,y,z\n")
        for ty_, lx, ly, lz in _L:
            f.write(f"{ty_},{lx:.2f},{ly:.2f},{lz:.2f}\n")
    with open(f"{W}/route.csv", "w") as f:
        f.write("x,y,z,km\n")
        for i in range(n):
            f.write(f"{P[i, 0]:.2f},{P[i, 1]:.2f},{ROADH[i] + 0.0:.2f},{(S[i] - PADK * STEP) / 1000:.3f}\n")
    save_json(f"{W}/manifest.json", {
        "road": road["road"], "km_from": road["km_from"], "km_to": road["km_to"],
        "origin_latlon": road["origin"], "step_m": STEP, "stations": n, "pad_stations": PADK,
        "tile_length_m": TILE_ST * STEP, "tiles": tiles_meta,
        "kinds": KIND})
    print(f"termine : {ntile} troncons", flush=True)


if __name__ == "__main__":
    main()
