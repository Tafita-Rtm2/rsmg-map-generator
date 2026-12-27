#!/usr/bin/env python3
"""Exporte la carte au format RSMG du jeu (celui que charge deja Simulator MG, comme les cartes automatiques) :

  RSMG/maps/<nom>.map.txt                         descripteur
  RSMG/maps/<nom>/preview.png, spawnpoints.txt, rsmg_stops.txt
  RSMG/maps/<nom>/textures/<tag>.png
  RSMG/maps/<nom>/tiles/<nom>/part_cNN_KK.3ds     geometrie (sols = objets _gencol_, murs/toits = objets pleins)
  RSMG/maps/<nom>/tiles/<nom>/cNN/trees.txt       arbres (T/P), buissons (B), herbe (G)
  RSMG/maps/<nom>/tiles/<nom>/aivehicles/Car1.txt + objets Car1_NNN (chemins de trafic, une voie par sens)

Repere : le jeu (x, y haut, z) devient en 3DS (x, -z, y) ; ici x = est, y = nord, z = altitude (= repere 3DS)."""
import json, math, os, re, struct, subprocess, zipfile
import numpy as np
from PIL import Image, ImageDraw

W = "work"
ROOT = "rsmg_out"
DIST = "dist"
MAX_VERTS = 60000        # par objet 3DS (limite 65535)
MAX_OBJ_TRIS = 60000     # triangles par objet 3DS (limite 65535)
MAX_FACES = 20000        # par morceau avant regroupement
MAX_TRIS_FILE = 120000   # par fichier .3ds
MAX_TREES = 10**9        # arbres (T/P) sur toute la carte
MAX_UNDER = 10**9       # buissons + herbe sur toute la carte (herbe dense au bord des routes)

KEY = {"grass": "herbe", "laterite": "laterite", "rock": "roche", "forest": "sol_foret", "paddy": "riziere",
       "mud": "boue", "water": "eau", "shoulder": "bord", "road_main": "route", "road_minor": "route_sec", "road_edge": "bord_route", "paddy_eau": "sol_riz_humide", "paddy_jeune": "sol_riz_jeune", "diguette": "diguette", "bordure": "bordure", "road_plain": "route_unie", "zebra": "passage",
       "track": "piste", "wall_white": "mur_blanc", "wall_ochre": "mur_ocre", "wall_pink": "mur_rose",
       "wall_brick": "mur_brique", "wall_green": "mur_vert", "roof_tile": "toit_tuile", "roof_tin": "toit_tole",
       "wall_terre": "mur_terre", "roof_thatch": "toit_chaume", "roof_leaf": "toit_feuille", "roof_tin_red": "toit_tole_rouge", "roof_tin_green": "toit_tole_verte", "roof_tin_blue": "toit_tole_bleue", "wall_blue": "mur_bleu", "wall_yellow": "mur_jaune", "wall_parpaing": "mur_parpaing", "wall_wood": "mur_bois", "wall_bamboo": "mur_bambou", "road_pave": "pave", "roof_tile_grey": "toit_tuile_grise", "roof_tin_rust": "toit_tole_rouillee",
       "trim_gris": "beton_gris", "trim_jaune": "beton_jaune", "trim_blanc": "beton_blanc", "trim_brique": "beton_rouge"}
# Profils de qualite (memoire GPU des textures, ce qui limite les telephones Android) : TEX_QUALITY = low | medium | high
QUALITY = os.environ.get("TEX_QUALITY", "medium").lower()
COMPRESS = os.environ.get("TEX_COMPRESS", "1") != "0"      # PNG indexes ultra compresses (carte ~200-300 Mo au lieu de ~800)
import texture_tiers as _tt
_G = _tt.TIER_GROUND
GSIZE = _G.get(QUALITY, _G["medium"])
TIERS = [t for t in os.environ.get("TEX_TIERS", "").split(",") if t.strip()]
ROAD_SIZE = _tt.TIER_ROAD.get(QUALITY, (1024, 4096))
TEXSIZE = {"road_main": ROAD_SIZE, "road_edge": (384, 1536), "paddy_eau": (1024, 1024), "paddy_jeune": (1024, 1024), "diguette": (384, 768), "bordure": (1024, 256), "road_plain": (1024, 1024),
           "road_minor": (512, 512), "road_pave": (512, 512), "track": (512, 512), "road_gravel": (512, 512), "road_beton": (512, 512), "road_terre": (512, 512), "deco_marche": (1024, 1024), "deco_maison": (1024, 1024), "cable": (16, 16), "ligne": (16, 16), "water_surface": (256, 256), "pole": (512, 512), "beton": (512, 512), "acier_pont": (1024, 1024), "beton_pont": (1024, 1024), "bois": (512, 512), "trottoir": (512, 512)}
for _k, _v in GSIZE.items():
    TEXSIZE[_k] = (_v, _v)
GROUND = {"grass", "laterite", "rock", "forest", "paddy", "mud", "shoulder", "falaise", "water"}
# Collision au sol seulement dans un couloir autour de la route (m de chaque cote). Au-dela, le relief reste VISIBLE (objets _fake_decor)
# mais sans collision : le jeu n'indexe plus les millions de triangles de sol inutiles (memoire, chargement). 0 = tout le sol (ancien comportement).
COLLISION_M = float(os.environ.get("COLLISION_M", "60"))
# FAR = relief lointain visible mais sans collision. Il ne doit PAS s'appeler `_fake_` : le jeu traite ces objets comme des halos de
# lampadaire (melange additif, opacite = nuit), donc le relief au-dela du couloir etait INVISIBLE le jour (bande etroite + falaises etirees).
# `_nocol_` = pas de collision, rendu normal.
PREFIX = {"GND": "_gencol_ground", "SOLID": "solid", "DECOR": "_nocol_decor", "DETAIL": "_nocol_detail", "FAR": "_nocol_far"}


# ----------------------------------------------------------------------------- ecriture 3DS
def chunk(cid, body):
    return struct.pack("<HI", cid, 6 + len(body)) + body


def cstr(s):
    return s.encode("latin-1", "replace") + b"\0"


def color_chunk(cid, rgb):
    return chunk(cid, chunk(0x0011, bytes(rgb)))


def material_chunk(name, tex):
    b = chunk(0xA000, cstr(name)) + color_chunk(0xA010, (127, 127, 127)) + color_chunk(0xA020, (255, 255, 255)) \
        + color_chunk(0xA030, (0, 0, 0))
    if tex:
        b += chunk(0xA200, chunk(0x0030, struct.pack("<H", 100)) + chunk(0xA300, cstr(tex)))
    return chunk(0xAFFF, b)


def object_chunk(name, V, UV, F, fmat, mat_names):
    n, m = len(V), len(F)
    assert n <= 65535 and m <= 65535, name
    mesh = chunk(0x4110, struct.pack("<H", n) + V.astype("<f4").tobytes())
    fb = struct.pack("<H", m) + np.column_stack([F, np.zeros(m, int)]).astype("<u2").tobytes()
    for mi, mn in enumerate(mat_names):
        idx = np.where(fmat == mi)[0]
        if len(idx):
            fb += chunk(0x4130, cstr(mn) + struct.pack("<H", len(idx)) + idx.astype("<u2").tobytes())
    mesh += chunk(0x4120, fb)
    if UV is not None:
        mesh += chunk(0x4140, struct.pack("<H", n) + UV.astype("<f4").tobytes())
    return chunk(0x4000, cstr(name) + chunk(0x4100, mesh))


def write3ds(mats, objects):
    edit = chunk(0x3D3E, struct.pack("<I", 3))
    for mname in mats:
        edit += material_chunk(mname, mname + ".png")
    for o in objects:
        edit += object_chunk(*o)
    return chunk(0x4D4D, chunk(0x0002, struct.pack("<I", 3)) + chunk(0x3D3D, edit))


# ----------------------------------------------------------------------------- outils
def pieces(V, UV, F):
    for s in range(0, len(F), MAX_FACES):
        fs = F[s:s + MAX_FACES]
        used, inv = np.unique(fs.ravel(), return_inverse=True)
        yield V[used], UV[used], inv.reshape(-1, 3)


def main():
    man = json.load(open(f"{W}/manifest.json"))
    osm = json.load(open(f"{W}/osm.json"))
    R = np.loadtxt(f"{W}/route.csv", delimiter=",", skiprows=1)      # x, y, z, km
    ox, oy = R[0, 0], R[0, 1]
    name = re.sub(r"[^a-z0-9_-]+", "_", f"{man['road']}_km{man['km_from']:g}-{man['km_to']:g}".lower()).strip("_")
    base = f"{ROOT}/RSMG/maps"
    tiles_dir = f"{base}/{name}/tiles/{name}"
    os.makedirs(f"{base}/{name}/textures", exist_ok=True)
    os.makedirs(tiles_dir, exist_ok=True)
    rng = np.random.default_rng(5)
    GARE = None
    if os.environ.get("GARE", "oui") != "non":
        try:
            import gare as _gare
            _gxy = None
            try:
                _gxy = json.load(open(f"{W}/road.json")).get("gare_xy")
            except Exception:
                pass
            if _gare.available() and _gxy:
                _rb = None
                try:
                    _g = json.load(open(f"{W}/road.json")).get("gare_rb")
                    if _g:
                        _rb = (float(_g[0]), float(_g[1]), float(_g[2]))
                except Exception:
                    pass
                if not _rb:
                    print("ATTENTION: road.json sans rond-point OSM (ancien cache ?) -> la gare ne sera PAS collee au rond-point. Relance avec un autre km_to.")
                GARE = _gare.Gare(R, ox, oy, float(os.environ.get("GARE_ROT", "0") or 0), (float(_gxy[0]), float(_gxy[1])), _rb)
                if os.path.exists(f"{W}/rb_arms.json"):
                    GARE.arms = json.load(open(f"{W}/rb_arms.json"))
                print(f"gare routiere Parkazy posee {'sur le rond-point OSM' if _rb else 'a cote de la route'} (point {GARE.iq}, cap {math.degrees(math.atan2(GARE.h[0], GARE.h[1])):.0f} deg, "
                      f"{'miroir' if GARE.mirror else 'sans miroir'}, decalage z {GARE.dz:+.1f} m)", flush=True)
            elif _gare.available():
                print("gare routiere ignoree : la route ne part pas de la gare (km_from > 0 ou pas de route gare->RN)", flush=True)
        except Exception as _e:  # noqa
            print("gare routiere ignoree :", _e, flush=True)

    n = len(R)
    PAD = int(man.get("pad_stations", 0))          # stations de prolongement avant le depart et apres l'arrivee (scenerie seulement)
    T = np.gradient(R[:, :2], axis=0)
    T /= np.maximum(np.hypot(T[:, 0], T[:, 1]), 1e-9)[:, None]
    RIGHT = np.column_stack([T[:, 1], -T[:, 0]])
    used_mats = set()
    traffic_no = 0
    traffic_objs = []          # tous les chemins de trafic : ecrits dans un seul fichier, lu des le depart
    trees_all = []
    for t in man["tiles"]:
        ti = t["index"]
        tx, ty = t["origin_xy"]
        data = json.load(open(f"{W}/tiles/tile_{ti:02d}.json"))
        if GARE is not None:
            ncl = GARE.clip_tile(data, tx - ox, ty - oy)
            if ncl:
                print(f"troncon {ti}: {ncl} triangles generes retires sous la gare", flush=True)
        if GARE is not None and ti == man["tiles"][0]["index"]:
            import fill as _fill
            import shapely
            ground, low = [], []
            for t2 in man["tiles"]:
                d2_ = data if t2["index"] == ti else json.load(open(f"{W}/tiles/tile_{t2['index']:02d}.json"))
                off = np.array([t2["origin_xy"][0] - tx, t2["origin_xy"][1] - ty, 0.0])
                for m_, d_ in d2_.items():
                    if not d_.get("f"):
                        continue
                    T_ = np.array(d_["v"], float).reshape(-1, 3)[np.array(d_["f"], int).reshape(-1, 3)] + off
                    if d_["kind"] in ("GND", "FAR") or "water" in m_ or m_.startswith("eau"):
                        ground.append(T_)
                    elif m_.startswith("mur_"):
                        low.append(T_[T_[:, :, 2] == T_[:, :, 2].min(1, keepdims=True)])
            # sols reellement presents dans la gare (modele sans sa jupe, sans les toits) puis rond-point et bas-cotes
            shift = np.array([tx - ox, ty - oy, 0.0])
            for _n, V_, _uv, F_, _fm, _names in GARE.parts:
                T_ = V_[F_]
                T_ = T_[(T_[:, :, 2].min(1) > GARE.z0 - 9.3) & (T_[:, :, 2].max(1) < GARE.z0 + 3.0)]
                ground.append(T_ - shift)
            import mapbox_earcut as _ec
            for geom in (GARE.rbpoly, GARE.island, GARE.shoulder, GARE.fill):
                for g_ in getattr(geom, "geoms", [geom]):
                    if g_.is_empty or g_.geom_type != "Polygon":
                        continue
                    rings = [np.array(g_.exterior.coords)[:-1]] + [np.array(r_.coords)[:-1] for r_ in g_.interiors]
                    P_ = np.vstack(rings)
                    F_ = _ec.triangulate_float64(P_, np.cumsum([len(r_) for r_ in rings]).astype(np.uint32)).reshape(-1, 3).astype(int)
                    ground.append(np.c_[P_, GARE.height(P_)][F_] - shift)
            x0, y0, x1, y1 = np.array(GARE.mask_poly.bounds) - (tx - ox, ty - oy, tx - ox, ty - oy)
            res = _fill.void_mesh(np.vstack(ground), np.vstack(low) if low else np.zeros((0, 3)),
                                  (x0 - 400, y0 - 400, x1 + 400, y1 + 400))
            if res is not None:
                V_, F_ = res
                data["grass#vide"] = {"kind": "GND", "alias": "grass", "v": np.round(V_, 3).ravel().tolist(),
                                      "uv": np.round(V_[:, :2] / 4.0, 4).ravel().tolist(), "f": F_.ravel().tolist()}
                print(f"troncon {ti}: vides combles autour de la gare, {len(F_)} triangles", flush=True)
        if COLLISION_M > 0:
            from scipy.spatial import cKDTree
            if "_rtree" not in globals():
                seg = []                                            # route densifiee (un point tous les ~3 m) dans le repere des sommets
                for a_, b_ in zip(R[:-1, :2], R[1:, :2]):
                    k_ = max(1, int(np.hypot(*(b_ - a_)) // 3))
                    seg.append(a_ + (b_ - a_) * (np.arange(k_)[:, None] / k_))
                globals()["_rtree"] = cKDTree(np.vstack(seg + [R[-1:, :2]]) - np.array([ox, oy]))
            nfar = 0
            for mat in [m_ for m_, d_ in data.items() if d_["kind"] in ("GND", "SOLID")]:   # murs lointains : sol sans collision aussi
                d = data[mat]
                V_ = np.array(d["v"], float).reshape(-1, 3)
                F_ = np.array(d["f"], int).reshape(-1, 3)
                cen = V_[F_].mean(axis=1)[:, :2] + np.array([tx - ox, ty - oy])
                far_ = _rtree.query(cen)[0] > COLLISION_M
                if far_.any():
                    nfar += int(far_.sum())
                    d2 = dict(d); d2["kind"] = "FAR"; d2["alias"] = d.get("alias", mat)
                    d2["f"] = F_[far_].ravel().tolist()
                    data[mat + "#far"] = d2
                    d["f"] = F_[~far_].ravel().tolist()
            print(f"troncon {ti}: collision au sol dans {COLLISION_M:g} m de la route ({nfar} triangles lointains sans collision)", flush=True)
        if GARE is not None and ti == man["tiles"][0]["index"]:
            print(f"troncon {ti}: rond-point et jonctions de la gare, {GARE.inject(data, tx - ox, ty - oy)} triangles", flush=True)
        import declutter as _dc
        import shapely as _sh
        import shapely.affinity
        pads_ = json.load(open(f"{W}/pads.json")) if os.path.exists(f"{W}/pads.json") else []
        keep_ = _sh.affinity.translate(GARE.island, -(tx - ox), -(ty - oy)) if GARE is not None and GARE.rbc is not None else None
        wc_path = f"{W}/water_cut.json"
        water_cut_ = json.load(open(wc_path)) if os.path.exists(wc_path) else ()
        if GARE is not None and ti == man["tiles"][0]["index"]:
            shift_ = (ox, oy)
            gmask_ = _sh.affinity.translate(GARE.mask_poly, *shift_)
            # 1. aucune petite route OSM a travers la cour de la gare (l'anneau et ses entrees restent)
            inner_ = gmask_ if GARE.rbc is None else gmask_.difference(_sh.Point(*(GARE.rbc + shift_)).buffer(45.0))
            for k_, d_ in data.items():
                if not k_.startswith("gare:") and (d_.get("alias") or k_.split("#")[0]) == "road_plain" and d_.get("f"):
                    V_ = np.array(d_["v"], float).reshape(-1, 3)
                    F_ = np.array(d_["f"], int).reshape(-1, 3)
                    c_ = V_[F_].mean(1)[:, :2] + (tx, ty)
                    d_["f"] = F_[~_sh.contains_xy(inner_, c_[:, 0], c_[:, 1])].ravel().tolist()
            # 2. pres de la gare, le sol n'est decoupe que la ou il reste vraiment de l'eau (sinon : vide)
            tris_ = [np.array(d_["v"], float).reshape(-1, 3)[np.array(d_["f"], int).reshape(-1, 3), :2] + (tx, ty)
                     for k_, d_ in data.items()
                     if (d_.get("alias") or k_.split("#")[0]) in ("water", "water_surface") and d_.get("f")]
            wet_ = _sh.Polygon()
            if tris_:
                t_ = np.vstack(tris_)
                wet_ = _sh.union_all(_sh.polygons(np.concatenate([t_, t_[:, :1]], 1)), grid_size=0.01)
            zone_ = gmask_.buffer(80.0)
            rings_ = []
            for r_ in water_cut_:
                p_ = _sh.make_valid(_sh.Polygon(r_))
                for g_ in (p_.difference(zone_), p_.intersection(zone_).intersection(wet_.buffer(0.3))):
                    rings_ += [np.array(q_.exterior.coords).tolist() for q_ in _sh.get_parts(g_)
                               if q_.geom_type == "Polygon" and q_.area > 0.5]
            water_cut_ = rings_
        g_ = json.load(open(f"{W}/road.json")).get("gare_rb") if os.path.exists(f"{W}/road.json") else None
        ncut_ = _dc.clean(data, (tx, ty), R[:, :2], 4.2, pads_, keep_, water_cut_,
                          (float(g_[0]), float(g_[1]), float(g_[2]) + 32.0) if g_ and len(g_) > 2 else None)
        print(f"troncon {ti}: {ncut_} triangles retires de la chaussee et des stations", flush=True)
        objects, vcount = [], 0          # objets en cours
        cur_parts, cur_v, cur_f = [], 0, 0
        out_objs = []
        counters = {"GND": 0, "SOLID": 0, "DECOR": 0, "DETAIL": 0, "FAR": 0}

        def flush_obj(kind):
            nonlocal cur_parts, cur_v, cur_f
            if not cur_parts:
                return
            mats = sorted({p[0] for p in cur_parts})
            V = np.vstack([p[1] for p in cur_parts])
            UV = np.vstack([p[2] for p in cur_parts])
            offs = np.cumsum([0] + [len(p[1]) for p in cur_parts])
            F = np.vstack([p[3] + offs[i] for i, p in enumerate(cur_parts)])
            fm = np.concatenate([np.full(len(p[3]), mats.index(p[0])) for p in cur_parts])
            nm = f"{PREFIX[kind]}{counters[kind]}"
            counters[kind] += 1
            out_objs.append((nm, V, UV, F, fm, mats))
            cur_parts, cur_v, cur_f = [], 0, 0

        for kind in ("GND", "SOLID", "DECOR", "DETAIL", "FAR"):
            for mat, d in data.items():
                if d["kind"] != kind:
                    continue
                V = np.array(d["v"], float).reshape(-1, 3)
                V[:, 0] += tx - ox
                V[:, 1] += ty - oy
                UV = np.array(d["uv"], float).reshape(-1, 2)
                # V en 'haut = 1' tel quel : le jeu relit 1 - V (sinon textes et logos sont a l'envers)
                F = np.array(d["f"], int).reshape(-1, 3)
                mat = d.get("alias", mat)
                key = KEY.get(mat, mat)
                used_mats.add((mat, key))
                for pv, puv, pf in pieces(V, UV, F):
                    if cur_v + len(pv) > MAX_VERTS or cur_f + len(pf) > MAX_OBJ_TRIS:
                        flush_obj(kind)
                    cur_parts.append((key, pv, puv, pf))
                    cur_v += len(pv)
                    cur_f += len(pf)
            flush_obj(kind)

        # trafic : une voie par sens (conduite a droite), points tous les 10 m, objets Car1_NNN
        s0, s1 = t["station_from"], t["station_to"]
        idx = np.arange(s0, min(s1 + 1, n))
        if len(idx) >= 4:
            for lane, order in ((1.75, 1), (-1.75, -1)):
                ii = idx if order == 1 else idx[::-1]
                pts = R[ii, :2] + RIGHT[ii] * lane * 1.2
                if GARE is not None:
                    pts = GARE.lane(pts - (ox, oy)) + (ox, oy)
                z = R[ii, 2] + 0.1
                VV = np.column_stack([pts[:, 0] - ox, pts[:, 1] - oy, z])
                k = np.arange(len(VV) - 1)
                FF = np.column_stack([k, k + 1, k + 1])
                traffic_no += 1
                first = out_objs[0][5][0] if out_objs else "route"
                traffic_objs.append((f"Car1_{traffic_no:03d}", VV, None, FF, np.zeros(len(FF), int), [first]))

        if ti == man["tiles"][0]["index"] and os.path.exists(f"{W}/traffic.json"):
            for path_ in json.load(open(f"{W}/traffic.json")):          # routes secondaires et ronds-points
                VV = np.array(path_, float) - (ox, oy, 0.0)
                k = np.arange(len(VV) - 1)
                FF = np.column_stack([k, k + 1, k + 1])
                traffic_no += 1
                first = out_objs[0][5][0] if out_objs else "route"
                traffic_objs.append((f"Car1_{traffic_no:03d}", VV, None, FF, np.zeros(len(FF), int), [first]))

        # regroupement en fichiers part_cNN_KK.3ds
        fileno, cur, tris = 0, [], 0
        def write_file():
            nonlocal fileno, cur, tris
            if not cur:
                return
            mats = []
            for o in cur:
                for mn in o[5]:
                    if mn not in mats:
                        mats.append(mn)
            fixed = []
            for (nm, V, UV, F, fm, mn) in cur:
                fixed.append((nm, V, UV, F, fm, mn))
            with open(f"{tiles_dir}/part_c{ti:02d}_{fileno:02d}.3ds", "wb") as f:
                f.write(write3ds(mats, fixed))
            fileno += 1
            cur, tris = [], 0
        for o in out_objs:
            if tris + len(o[3]) > MAX_TRIS_FILE:
                write_file()
            cur.append(o)
            tris += len(o[3])
        write_file()

        # vegetation du troncon (x y z classe taille pick) ; repere jeu : x, y haut, z = -nord
        rows = []
        p = f"{W}/tiles/tile_{ti:02d}_trees.csv"
        if os.path.exists(p):
            arr = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
            for sp, x, y, z, sc, rot in arr:
                if GARE is not None and bool(GARE.inside(x + tx - ox, y + ty - oy, 0.0)):
                    continue                                     # pas d'arbre dans la gare
                rows.append((int(sp), x + tx - ox, z, -(y + ty - oy), sc))
        trees_all.append((ti, rows))
        print(f"troncon {ti}: {fileno} fichier(s) 3DS, {len(rows)} vegetaux", flush=True)

    if GARE is not None:
        gobjs, gtex = GARE.objects()
        gmats = sorted({m for o in gobjs for m in o[5]})
        gt = man["tiles"][0]["index"]
        gsplit = []
        for o in gobjs:
            nm_, V_, UV_, F_, fm_, ms_ = o
            if len(F_) <= MAX_FACES and len(V_) <= 65000:
                gsplit.append(o)
                continue
            for s0 in range(0, len(F_), MAX_FACES):
                fs = F_[s0:s0 + MAX_FACES]
                used, inv_ = np.unique(fs.ravel(), return_inverse=True)
                gsplit.append((f"{nm_}_{s0 // MAX_FACES}", V_[used], UV_[used], inv_.reshape(-1, 3), fm_[s0:s0 + MAX_FACES], ms_))
        gobjs = gsplit
        with open(f"{tiles_dir}/part_c{gt:02d}_90.3ds", "wb") as f:
            f.write(write3ds(gmats, gobjs))
        import shutil
        for mn, src in gtex.items():
            shutil.copyfile(src, f"{base}/{name}/textures/{mn}.png")
        print(f"gare routiere : {sum(len(o[3]) for o in gobjs)} triangles, {len(gtex)} textures", flush=True)

    # plafonds de vegetation sur toute la carte, puis ecriture par troncon
    flat = [(ti, r) for ti, rows in trees_all for r in rows]
    big = [i for i, (_, r) in enumerate(flat) if r[0] in (0, 1, 2, 3)]
    small = [i for i, (_, r) in enumerate(flat) if r[0] in (4, 5, 6)]
    keep = set(rng.permutation(big)[:MAX_TREES].tolist()) | set(rng.permutation(small)[:MAX_UNDER].tolist())
    per = {ti: [] for ti, _ in trees_all}
    for i, (ti, r) in enumerate(flat):
        if i not in keep:
            continue
        sp, x, y, z, sc = r
        size = 0.35 + 0.65 * float(np.clip((sc - 0.6) / 0.9, 0, 1))   # arbres un peu plus grands
        if sp == 0:
            cls, pick = "T", rng.uniform(0.0, 0.3)
        elif sp == 1:
            cls, pick = "T", rng.uniform(0.4, 0.7)
        elif sp == 2:
            cls, pick = "P", rng.uniform(0, 1)
        elif sp == 3:
            cls, pick = "T", rng.uniform(0.8, 1.0)
        elif sp == 4:
            cls, pick = "B", rng.uniform(0, 1)
        elif sp == 6:
            cls, pick = "G", 1.0                 # riz : le jeu choisit une touffe « riz_* » (pick = 1.0)
        else:
            cls, pick = "G", rng.uniform(0, 0.99)
        per[ti].append(f"{x:.2f} {y:.2f} {z:.2f} {cls} {size:.2f} {pick:.2f}")
    # ORDRE DES POINTS : le jeu ne lit que le DEBUT de chaque trees.txt (quota par troncon). Avant, les points etaient dans l'ordre de
    # creation : les ~270 premiers arbres tombaient dans les 350 premiers metres du troncon, le reste de la route restait vide.
    # Maintenant : par classe, on prend d'abord un point par case de 60 m, puis un 2e par case, etc. (au hasard dans chaque case),
    # donc n'importe quel debut de fichier est reparti sur toute la longueur du troncon.
    # HERBE : le jeu garde un nombre limite de touffes par zone de 250 m (les PREMIERES du fichier). Avant, l'ordre etait aleatoire
    # par case de 60 m : les touffes retenues etaient reparties jusqu'a 60 m de la route, donc peu d'herbe au bord de la chaussee
    # et beaucoup trop loin. Maintenant l'herbe est classee par distance a la route (les plus proches d'abord).
    from scipy.spatial import cKDTree
    _gtree = cKDTree(np.column_stack([R[:, 0] - ox, -(R[:, 1] - oy)]))

    def spread(lines):
        by = {}
        for ln in lines:
            x_, _y, z_, c_ = ln.split()[:4]
            by.setdefault(c_, []).append((int(float(x_) // 60), int(float(z_) // 60), ln))
        out = []
        for c_, items in by.items():
            seen = {}
            keyed = []
            if c_ == "G":
                pts_ = np.array([[float(l.split()[0]), float(l.split()[2])] for _, _, l in items])
                d_ = _gtree.query(pts_)[0]
                keyed = [(float(d_[j]) + rng.uniform(0, 4.0), items[j][2]) for j in range(len(items))]
            else:
              for ix, iz, ln in [items[j] for j in rng.permutation(len(items))]:
                n_ = seen.get((ix, iz), 0)
                seen[(ix, iz)] = n_ + 1
                keyed.append((n_ + rng.uniform(0, 0.99), ln))
            keyed.sort(key=lambda t: t[0])
            out.append([ln for _, ln in keyed])
        res = []                                    # classes melangees (le jeu compte chaque classe a part)
        for i in range(max((len(o) for o in out), default=0)):
            for o in out:
                if i < len(o):
                    res.append(o[i])
        return res
    for ti in per:
        per[ti] = spread(per[ti])
    for ti, lines in per.items():
        os.makedirs(f"{tiles_dir}/c{ti:02d}", exist_ok=True)
        with open(f"{tiles_dir}/c{ti:02d}/trees.txt", "w") as f:
            f.write("# x y z classe taille pick  (P pin 3D, T arbre, B buisson, G herbe) - genere par rsmg-map-generator\n")
            f.write("\n".join(lines) + "\n")

    # trafic
    # Fichier hors tuiles (pas de "part_cNN") : en mode tuiles le jeu ne lit les chemins que dans les fichiers charges au depart.
    if traffic_objs:
        mats = list(dict.fromkeys(m for o in traffic_objs for m in o[5]))
        with open(f"{tiles_dir}/part_traffic.3ds", "wb") as f:
            f.write(write3ds(mats, traffic_objs))
    os.makedirs(f"{tiles_dir}/aivehicles", exist_ok=True)
    open(f"{tiles_dir}/aivehicles/Car1.txt", "w").write(
        "[automatic_setup]\nenabled=1\nreverse=0\nloop=0\n\n[from_3d]\nreadFrom3D=1\nprefix=Car1\nmaxPathsToCheck=999\n\n"
        "[defaults]\nisSpawner=1\nisBusSpawner=0\nspawnInterval=9\nspeedMultiplier=1\n")

    # depart et arrets (repere jeu : x, z = -nord ; cap en degres, 0 = vers +Z)
    def game_pos(i, lane=1.75):
        p = R[i, :2] + RIGHT[i] * lane
        return p[0] - ox, -(p[1] - oy), R[i, 2]

    def heading(i):
        j = min(i + 1, n - 1)
        i0 = max(j - 1, 0)
        dx, dz = R[j, 0] - R[i0, 0], -(R[j, 1] - R[i0, 1])
        return math.degrees(math.atan2(dx, dz))
    i0 = min(10 + PAD, n - 1)
    x, z, y = game_pos(i0)
    hd0 = heading(i0)
    if GARE is not None:
        x, y, z, hd0 = GARE.spawn()
        y -= 0.5
    open(f"{base}/{name}/spawnpoints.txt", "w").write(
        f"# Point de depart de la carte {name}\nDepart {x:.2f} {y + 0.5:.2f} {z:.2f} {hd0:.1f}\n")
    stops = [(f"Debut {man['road']}" if GARE is None else "Gare routiere Parkazy", i0)]
    tree = None
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(R[:, :2])
    except Exception:  # noqa
        pass
    seen = set()
    # ARRETS : de VRAIS arrets de bus OpenStreetMap (highway=bus_stop / amenity=bus_station) a moins de BUS_D m de la route.
    # Avant, seuls les centres de villages (place=*) etaient pris, jusqu'a 350 m de la route : l'arret se retrouvait « a cote »
    # de la ou le village est vraiment, sur un point de la route sans rapport avec lui. Les villages ne sont gardes que s'ils
    # touchent la route (PLACE_D), et chaque arret est ramene sur la station de route la plus proche (voie de droite).
    BUS_D, PLACE_D, MIN_GAP = 35.0, 120.0, 30          # m, m, stations (30 stations = 150 m entre deux arrets)
    cand = []
    if tree is not None:
        for nd in osm["nodes"]:
            tg = nd["tags"]
            is_bus = tg.get("highway") == "bus_stop" or tg.get("amenity") == "bus_station"
            is_place = tg.get("place") in ("city", "town", "village", "hamlet", "suburb", "neighbourhood")
            if not (is_bus or is_place):
                continue
            d, i = tree.query(nd["pt"])
            if not (PAD + 5 < i < n - PAD - 5):
                continue
            if is_bus and d <= BUS_D:
                cand.append((0, int(i), tg.get("name") or f"Arret km {float(man['km_from']) + R[int(i), 3]:.1f}"))
            elif is_place and d <= PLACE_D and tg.get("name"):
                cand.append((1, int(i), tg["name"]))
    taken = [i0]
    for prio, i, nm in sorted(cand, key=lambda c: (c[0], c[1])):
        if nm in seen or any(abs(i - j) < MIN_GAP for j in taken):
            continue
        seen.add(nm)
        taken.append(i)
        stops.append((nm, i))
    stops.append((f"Fin km {man['km_to']:g}", n - PAD - 6))
    # UN POINT DE DEPART TOUS LES 2 A 4,5 KM (espacement variable), du point 0 a la fin : poses exactement sur la voie de droite de la route principale
    # (position = point de l'axe + 1,75 m, cap = sens de la route), proposes dans le choix du depart de la carte.
    km_arr = R[:, 3]
    k_ = float(rng.uniform(1.5, 3.5))                 # espacement VARIABLE (2 a 4,5 km), pas toujours 3 km
    while k_ < km_arr[n - PAD - 1] - 0.3:
        j_ = int(np.argmin(np.abs(km_arr - k_)))
        if PAD + 5 < j_ < n - PAD - 6:
            stops.append((f"Depart km {float(man['km_from']) + k_:.1f}", j_))
        k_ += float(rng.uniform(2.0, 4.5))
    stops.sort(key=lambda s: s[1])
    with open(f"{base}/{name}/rsmg_stops.txt", "w") as f:
        f.write("# Arrets de bus de la carte : nom, x, z, cap, cote (D/G), options\n")
        for nm, i in stops:
            x, z, _ = game_pos(i)
            hd = heading(i)
            if GARE is not None and nm == "Gare routiere Parkazy":
                x, _, z, hd = GARE.spawn()
            f.write(f"{nm.replace(',', ' ')}, {x:.2f}, {z:.2f}, {hd:.1f}, D, depart\n")

    # Verification : relit les fichiers .3ds comme le jeu et compte les triangles de ROUTE par troncon.
    # Une carte sans route detectee gele le jeu : on l'ecrit dans road_check.txt (dans le zip) et dans le journal.
    try:
        import check_roads as _cr
        _cr.report(f"{tiles_dir}", f"{base}/{name}/road_check.txt")
    except Exception as _e:
        print("verification des routes impossible :", _e, flush=True)

    # textures (PNG, tailles raisonnables pour un telephone)
    _tex_mem = [0.0]
    for mat, key in sorted(used_mats):
        src = f"{W}/tex/{mat}.jpg"
        if not os.path.exists(src):
            src = f"{W}/tex/{mat}.png"                      # palette des PNJ / vehicules (props_pal) : PNG sans perte
        if not os.path.exists(src):
            continue
        im = Image.open(src)
        if mat == "props_pal":
            im.save(f"{base}/{name}/textures/{key}.png", optimize=True)
            _tex_mem[0] += im.size[0] * im.size[1] * 4 * 4 / 3 / 1048576.0
            continue
        im = im.convert("RGB")
        if mat.startswith(("borne_", "panneau_", "jovena_", "cm_", "cashpoint", "sac_charbon", "marchandise", "bache")):
            if max(im.size) > 1024:
                im.thumbnail((1024, 1024), Image.LANCZOS)
        else:
            im = im.resize(TEXSIZE.get(mat, (1024, 1024) if mat in GROUND else (512, 512)), Image.LANCZOS)
        if COMPRESS and im.size[0] * im.size[1] >= 256 * 256:
            # compression maximale : palette 256 couleurs adaptative + tramage (PNG indexe, 3 a 4 fois plus petit, lisible partout)
            im = im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG).convert("P")
        im.save(f"{base}/{name}/textures/{key}.png", optimize=True)
        _tex_mem[0] += im.size[0] * im.size[1] * 4 * 4 / 3 / 1048576.0       # RGBA + mipmaps

    # (mode nuit supprime : ni textures_nuit/ ni lights.txt)

    if TIERS:
        man = _tt.write_tiers(W, f"{base}/{name}", used_mats, None, QUALITY, TIERS, GROUND, 512)
        for t_, v_ in man["tiers"].items():
            print(f"[palier {t_}] dossier {v_['dir']} : ~{v_['gpu_mb_estimate']} Mo GPU", flush=True)
    print(f"[qualite {QUALITY}] memoire textures estimee en GPU : {_tex_mem[0]:.0f} Mo" + ("  (>250 Mo : lourd pour les petits telephones, utiliser quality=low)" if _tex_mem[0] > 250 else ""), flush=True)

    # placements des PNJ / vehicules (texte : type x y angle) : deja integres a la geometrie, fournis pour un affichage par instances cote jeu
    if os.path.exists(f"{W}/props_placements.txt"):
        open(f"{base}/{name}/props_placements.txt", "w").write(open(f"{W}/props_placements.txt").read())

    # apercu : belle image et texte de la destination (scripts/apercu.py)
    import apercu
    r_ = json.load(open(f"{W}/road.json"))
    apercu.make(f"{base}/{name}/preview.png", r_.get("road", "RN"), r_.get("km_from", 0), r_.get("km_to", 0), [s_ for s_, _ in stops])
    open(f"{base}/{name}.map.txt", "w").write(f"[map]\nbaseDir={name}\nmodelsDir={name}\ntextures=textures\npreview=preview.png\n")

    # gare : collisions des rampes / routes eloignees, depart dans la cour, textures affinees (scripts/fix_gare.py)
    try:
        import fix_gare
        fix_gare.main(f"{base}/{name}")
    except Exception as e:  # noqa
        print("retouche de la gare ignoree :", e, flush=True)
    # Index du decor livre AVEC la carte (dossier scenery_idx) : le telephone ne lit plus tous les trees.txt au premier lancement
    # (long chargement du decor, memoire Java saturee). Sans effet bloquant : si la fabrication echoue, le jeu construit l'index lui-meme.
    try:
        import sys as _sys
        _bake = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "bake_scenery_index.py")
        subprocess.run([_sys.executable, _bake, f"{base}/{name}"], check=True)
    except Exception as _e:
        print("index du decor non fabrique (le jeu le construira lui-meme) :", _e, flush=True)

    # archive UNIQUE : les fichiers de la carte sont directement a la racine du zip
    # (<nom>.map.txt + dossier <nom>/), sans dossier RSMG/maps/ ni zip imbrique.
    os.makedirs(DIST, exist_ok=True)
    zp = f"{DIST}/{name}_RSMG.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rt, _, files in os.walk(base):
            for fn in sorted(files):
                full = os.path.join(rt, fn)
                z.write(full, os.path.relpath(full, base))
    for fn in sorted(os.listdir(DIST)):
        print(fn, round(os.path.getsize(f"{DIST}/{fn}") / 1e6, 2), "Mo")


if __name__ == "__main__":
    main()
