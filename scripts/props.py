"""PNJ, gendarmes, voitures, camionnettes et tuk-tuk ULTRA LEGERS (maillages fabriques par tools/props_bake.py + tools/props_pack.py).

Principe anti-alourdissement :
  * UNE seule texture pour tout (assets/props/palette.png, 256 x 256 = quelques Ko) : chaque triangle est plaque sur UNE case de couleur ;
  * modeles de 200 a 800 triangles, sommets soudes quand deux triangles voisins ont la meme couleur ;
  * les personnes n'ont AUCUNE collision ; un vehicule n'a qu'une boite simple, cachee dans la carrosserie (pas de collision par piece) ;
  * budgets (nombre de PNJ / vehicules) par option `props` : leger / normal / dense.
Toutes les fonctions renvoient (V, UV, F) dans le repere de la carte (x = est, y = nord, z = altitude), avant du modele = direction `ang`.
Materiaux : PAL (sans collision) et PAL_COL (alias de PAL, collision pleine) -> meme fichier texture `props_pal.png`."""
import json, math, os
import numpy as np
from PIL import Image

PAL = "props_pal"
PAL_COL = "props_pal#col"
HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "..", "assets", "props")
_DATA = {}
_CACHE = {}

PEOPLE = ["homme_gris", "femme", "homme_rouge", "ouvrier", "homme_ps1"]
PEOPLE_VARIANTS = {"homme_gris": 3, "femme": 3, "homme_rouge": 3, "ouvrier": 1, "homme_ps1": 3}
CARS = ["renault4", "voiture_panne", "sprinter_2019", "iveco"]


def _load():
    if _DATA:
        return
    z = np.load(os.path.join(DIR, "props.npz"))
    _DATA["z"] = z
    _DATA["meta"] = json.load(open(os.path.join(DIR, "props.json")))


def available():
    return os.path.exists(os.path.join(DIR, "props.npz")) and os.path.exists(os.path.join(DIR, "palette.png"))


def save_palette(outdir):
    """Ecrit la texture unique des PNJ / vehicules (PNG sans perte ; export_rsmg la lit telle quelle)."""
    os.makedirs(outdir, exist_ok=True)
    Image.open(os.path.join(DIR, "palette.png")).convert("RGB").save(os.path.join(outdir, PAL + ".png"), optimize=True)


def cell_uv(cell):
    _load()
    m = _DATA["meta"]
    per = m["atlas"] // m["cell"]
    y, x = divmod(int(cell), per)
    u = (x * m["cell"] + m["cell"] / 2) / m["atlas"]
    v = 1.0 - (y * m["cell"] + m["cell"] / 2) / m["atlas"]
    return u, v


def named_uv(name):
    _load()
    return cell_uv(_DATA["meta"]["named"][name])


def asset(name):
    """-> (V metres z haut avant +x, UV, F) avec sommets soudes par (position, couleur)."""
    if name in _CACHE:
        return _CACHE[name]
    _load()
    z = _DATA["z"]
    V = z[name + "__V"].astype(float) / 100.0
    F = z[name + "__F"].astype(int)
    cell = z[name + "__cell"].astype(int)
    key, Vo, UVo, Fo = {}, [], [], []
    for f, c in zip(F, cell):
        tri = []
        for vi in f:
            k = (int(vi), int(c))
            if k not in key:
                key[k] = len(Vo)
                Vo.append(V[vi])
                UVo.append(cell_uv(c))
            tri.append(key[k])
        Fo.append(tri)
    _CACHE[name] = (np.array(Vo), np.array(UVo), np.array(Fo))
    return _CACHE[name]


def size(name):
    _load()
    return _DATA["meta"]["assets"][name]["size"]


def tris(name):
    _load()
    return _DATA["meta"]["assets"][name]["tris"]


def place(name, x, y, z, ang, scale=1.0, tilt=None):
    """Instance d'un modele. tilt = (a, b) : pente le long de l'avant (a) et en travers (b), pour poser un vehicule sur un sol incline."""
    V, UV, F = asset(name)
    c, s = math.cos(ang), math.sin(ang)
    X, Y, Z = V[:, 0] * scale, V[:, 1] * scale, V[:, 2] * scale
    W = np.column_stack([x + c * X - s * Y, y + s * X + c * Y, z + Z + (0 if tilt is None else tilt[0] * X + tilt[1] * Y)])
    return W, UV.copy(), F.copy()


def col_box(name, x, y, z, ang, tilt=None, inset=0.16):
    """UNE boite de collision cachee dans la carrosserie (pas de collision par piece)."""
    L, Wd, H = size(name)[0], size(name)[1], size(name)[2]
    ha, hb = L / 2 - 0.22, Wd / 2 - inset
    h0, h1 = 0.30, max(0.8, H * 0.8)
    u, v = named_uv("noir")
    c, s = math.cos(ang), math.sin(ang)
    loc = np.array([[-ha, -hb], [ha, -hb], [ha, hb], [-ha, hb]])
    V = []
    for zz in (h0, h1):
        for a_, b_ in loc:
            V.append([a_, b_, zz])
    V = np.array(V)
    F = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 5, 6], [4, 6, 7], [0, 2, 1], [0, 3, 2]])
    W = np.column_stack([x + c * V[:, 0] - s * V[:, 1], y + s * V[:, 0] + c * V[:, 1],
                         z + V[:, 2] + (0 if tilt is None else tilt[0] * V[:, 0] + tilt[1] * V[:, 1])])
    return W, np.tile([u, v], (len(W), 1)), F


def ground_tilt(name, x, y, ang, hfun):
    """Pose un vehicule sur le sol : plan ajuste sur 6 points sous la caisse, souleve pour qu'aucune roue ne s'enfonce. -> (z0, (a, b))."""
    L, Wd = size(name)[0], size(name)[1]
    c, s = math.cos(ang), math.sin(ang)
    pts = [(fa * L * 0.36, fb * Wd * 0.38) for fa in (-1, 0, 1) for fb in (-1, 1)]
    P = np.array([(x + c * a_ - s * b_, y + s * a_ + c * b_) for a_, b_ in pts])
    H = np.array([float(hfun(px, py)) for px, py in P])
    A = np.column_stack([[p[0] for p in pts], [p[1] for p in pts], np.ones(len(pts))])
    coef = np.linalg.lstsq(A, H, rcond=None)[0]
    a, b = float(np.clip(coef[0], -0.25, 0.25)), float(np.clip(coef[1], -0.18, 0.18))
    z0 = float(np.max(H - (a * A[:, 0] + b * A[:, 1]))) - 0.02
    return z0, (a, b)


def person_name(rng, pool=None):
    base = PEOPLE[int(rng.integers(len(PEOPLE)))] if pool is None else pool[int(rng.integers(len(pool)))]
    k = int(rng.integers(0, PEOPLE_VARIANTS.get(base, 0) + 1))
    return base if k == 0 else f"{base}#{k}"


def add_vehicle(put_fn, name, x, y, ang, hfun):
    """Visuel sans collision + boite de collision unique ; put_fn(mat, (V, UV, F))."""
    z0, tilt = ground_tilt(name, x, y, ang, hfun)
    put_fn(PAL, place(name, x, y, z0, ang, tilt=tilt))
    put_fn(PAL_COL, col_box(name, x, y, z0, ang, tilt=tilt))


# ----------------------------------------------------------------------------- poste de gendarmerie
def _flat_quad(p0, p1, p2, p3, cell):
    import extras as ex3d
    u, v = named_uv(cell)
    return ex3d.quad2(p0, p1, p2, p3, uv=((u, v),) * 4)


def gendarmerie(x, y, z, ang, rng, sign_mat, sign_uv, hfun):
    """Poste de gendarmerie de bord de route : petit batiment 6,4 x 4,6 m (murs et toit du generateur), enseigne bleue GENDARMERIE,
    mat + drapeau malgache, barriere rayee rouge/blanche posee EN BORDURE (ne ferme pas la route), 3 cones, 2 gendarmes devant.
    Repere : a le long de la route, b = vers la route (face avant). -> {materiau: [(V, UV, F)]}."""
    import commerce as cm
    import extras as ex3d
    fr = cm.Frame(x, y, z, ang)
    P = cm.Parts()
    P.add("wall_white", ex3d.box(*fr.at(0, 0), z, ang, 3.2, 2.3, 3.0, 3.0))
    P.add("roof_tin_blue", ex3d.box(*fr.at(0, 0.3), z + 3.0, ang, 3.5, 2.9, 0.16, 2.4))
    P.add("beton", ex3d.box(*fr.at(0, 2.3), z, ang, 3.22, 0.05, 0.16, 1.0))
    for sa in (-1, 1):
        P.add("beton", ex3d.box(*fr.at(sa * 3.22, 2.3), z, ang, 0.1, 0.1, 3.0, 1.0))
    cm._facade_panel(fr, -1.9, 1.0, 2.33, 1.0, 1.1, cm.OUV_WIN[int(rng.integers(0, 4))], P, mat=cm.OUV)
    cm._facade_panel(fr, 1.9, 1.0, 2.33, 1.0, 1.1, cm.OUV_WIN[int(rng.integers(0, 4))], P, mat=cm.OUV)
    cm._facade_panel(fr, 0.0, 1.0, 2.33, 0.0, 2.0, cm.OUV_DOOR[int(rng.integers(0, 4))], P, mat=cm.OUV)
    P.add(sign_mat, ex3d.skin_box(*fr.at(0, 2.4), z + 2.45, ang, 1.7, 0.04, 0.5, big=sign_uv, plain=(sign_uv[0] + 0.01, sign_uv[1] + 0.01)))
    # mat + drapeau malgache (blanc a gauche, rouge au-dessus de vert a droite)
    mx, my = fr.at(-3.9, 3.0)
    zh = float(hfun(mx, my))
    P.add("pole", ex3d.cylinder(mx, my, zh, 5.0, 0.04, 0.04, 6))
    dx, dy = fr.ax * 1.2, fr.ax * 0.0
    zt = zh + 4.95
    a0 = np.array([mx, my, zt]); a1 = np.array([mx + dx[0] * 0.4, my + dx[1] * 0.4, zt]); a2 = np.array([mx + dx[0], my + dx[1], zt])
    h = 0.4
    dz = np.array([0, 0, -h]); dz2 = np.array([0, 0, -h / 2])
    P.setdefault(PAL, []).append(_flat_quad(a0, a1, a1 + dz, a0 + dz, "blanc"))
    P.setdefault(PAL, []).append(_flat_quad(a1, a2, a2 + dz2, a1 + dz2, "rouge"))
    P.setdefault(PAL, []).append(_flat_quad(a1 + dz2, a2 + dz2, a2 + dz, a1 + dz, "vert"))
    return P


def checkpoint_items(fr_x, fr_y, ang, hfun, rng, sd=1):
    """Barriere rayee en bordure + cones : (V, UV, F) en deux materiaux, rien sur la chaussee."""
    import extras as ex3d
    out = {PAL: [], PAL_COL: []}
    c, s = math.cos(ang), math.sin(ang)
    # barriere : 8 elements 0,6 m alternes rouge / blanc, a 5,6 m de l'axe (dehors de l'accotement), hauteur 0,9
    # le long de la route (direction ang)
    z = float(hfun(fr_x, fr_y))
    for k in range(8):
        cx, cy = fr_x + c * (k * 0.6 - 2.1), fr_y + s * (k * 0.6 - 2.1)
        u, v = named_uv("rouge" if k % 2 == 0 else "blanc")
        V, UV, F = ex3d.box(cx, cy, z + 0.78, ang, 0.3, 0.04, 0.1, 1.0)
        out[PAL].append((V, np.tile([u, v], (len(V), 1)), F))
    for sg in (-2.1, 2.1):
        px, py = fr_x + c * sg, fr_y + s * sg
        u, v = named_uv("blanc")
        V, UV, F = ex3d.cylinder(px, py, float(hfun(px, py)), 0.88, 0.04, 0.04, 6)
        out[PAL].append((V, np.tile([u, v], (len(V), 1)), F))
    for k in range(3):
        lat = -sd * 0.9                                                   # cote route
        px, py = fr_x + c * (k * 1.6 - 1.6) - s * lat, fr_y + s * (k * 1.6 - 1.6) + c * lat
        u, v = named_uv("orange")
        V, UV, F = ex3d.cylinder(px, py, float(hfun(px, py)), 0.5, 0.18, 0.03, 6)
        out[PAL].append((V, np.tile([u, v], (len(V), 1)), F))
    return out
