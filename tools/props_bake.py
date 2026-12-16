#!/usr/bin/env python3
"""Outil HORS LIGNE : transforme les modeles bruts (assets/raw) en maillages ultra legers (assets/props/props.npz).

Pour chaque modele : nuage de points colore de la surface -> voxels (coque exterieure seulement : plus d'interieur, de sieges,
de moteur) -> maillage lisse -> reduction quadrique a N triangles -> couleur par triangle (plat, style PS1) -> palette PARTAGEE.
Tous les modeles se partagent UNE seule petite texture (palette 256x256) : zero texture par modele, memoire quasi nulle.
Repere de sortie : z haut, avant du modele = +x, pose au sol (z = 0), centre sur l'empreinte au sol, metres.

Usage : python tools/props_bake.py [--only nom,nom] [--preview dossier]"""
import argparse, colorsys, glob, json, os, sys, zipfile, tempfile
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(__file__))
from props_load import load_points

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "assets", "raw")
OUT = os.path.join(ROOT, "assets", "props")

# nom : fichier, axe haut du modele brut, taille voulue (m), axe de la taille, triangles vises, pas de voxel (m), categorie
SPECS = {
    "gendarme":   dict(src="counter_terrorist.glb", up="y", size=1.78, dim="h", tris=420, pitch=0.014, cat="gendarme"),
    "homme_gris": dict(src="person__4_.glb", up="y", size=1.74, dim="h", tris=260, pitch=0.016, cat="pnj"),
    "femme":      dict(src="realistic_women.glb", up="y", size=1.62, dim="h", tris=260, pitch=0.016, cat="pnj"),
    "homme_rouge": dict(src="rodrick_heffley.glb", up="y", size=1.72, dim="h", tris=240, pitch=0.016, cat="pnj", arms_down=True),
    "ouvrier":    dict(src="worker_taking_a_walk/scene.gltf", up="y", size=1.75, dim="h", tris=260, pitch=0.016, cat="pnj"),
    "homme_ps1":  dict(src="male_character_ps1-style.glb", up="-z", size=1.72, dim="h", tris=200, pitch=0.016, cat="pnj"),
    "soudeur":    dict(src="009_male_worker_welder_02.glb", up="y", size=1.78, dim="h", tris=420, pitch=0.018, cat="pnj_atelier", opening=1),
    "tuktuk":     dict(src="tuk_tuk_rikshaw.glb", up="y", size=2.75, dim="l", tris=520, pitch=0.03, cat="vehicule", flip=True),
    "sprinter_2005": dict(src="2005_mercedes-benz_sprinter/scene.gltf", up="y", size=5.9, dim="l", tris=820, pitch=0.05, cat="vehicule"),
    "sprinter_2019": dict(src="2019_mercedes-benz_sprinter/scene.gltf", up="y", size=5.9, dim="l", tris=820, pitch=0.05, cat="vehicule", flip=True),
    "iveco":      dict(src="iveco_daily_van_2014.glb", up="y", size=6.4, dim="l", tris=820, pitch=0.05, cat="vehicule"),
    "renault4":   dict(src="renault_4_gtl/scene.gltf", up="y", size=3.65, dim="l", tris=620, pitch=0.04, cat="vehicule"),
    "voiture_panne": dict(src="app_trnio_plus_test_voiture_arnaud.glb", up="y", size=4.1, dim="l", tris=700, pitch=0.04, cat="vehicule", crop_ground=True, flip=True),
}


def find_src(rel):
    p = os.path.join(RAW, rel)
    if os.path.exists(p):
        return p
    d = os.path.join(tempfile.gettempdir(), "rsmg_raw")
    base = rel.split("/")[0]
    if os.path.exists(os.path.join(RAW, base + ".zip")):
        if not os.path.exists(os.path.join(d, base)):
            zipfile.ZipFile(os.path.join(RAW, base + ".zip")).extractall(os.path.join(d, base))
        return os.path.join(d, rel)
    raise FileNotFoundError(rel)


def to_zup(P, up):
    """Remet les points en z haut (glTF : y haut ; l'avant d'un modele glTF regarde +z -> devient -y)."""
    if up == "y":
        return np.column_stack([P[:, 0], -P[:, 2], P[:, 1]])
    if up == "-z":
        return np.column_stack([P[:, 0], P[:, 1], -P[:, 2]])
    return P.copy()


def align_yaw(P, zmin=0.4):
    """Vehicule pose en diagonale (scan photo) : grand axe horizontal ramene sur x."""
    body = P[P[:, 2] > P[:, 2].min() + zmin][:, :2]
    cov = np.cov((body - body.mean(0)).T)
    w, v = np.linalg.eigh(cov)
    ax = v[:, 1]
    ang = np.arctan2(ax[1], ax[0])
    c, s = np.cos(-ang), np.sin(-ang)
    Q = P.copy()
    Q[:, :2] = P[:, :2] @ np.array([[c, s], [-s, c]])
    return Q


def lower_arms(P, H, deg=72):
    """T-pose -> bras le long du corps (rotation douce autour des epaules), en repere z haut."""
    P = P.copy()
    z0 = P[:, 2].min()
    sh_z = z0 + 0.82 * H
    cx = np.median(P[:, 0])
    for sgn in (-1, 1):
        sel = (sgn * (P[:, 0] - cx) > 0.11 * H) & (P[:, 2] > z0 + 0.55 * H) & (P[:, 2] < z0 + 0.95 * H)
        w = np.clip((sgn * (P[:, 0] - cx) - 0.11 * H) / (0.08 * H), 0, 1) * sel
        ang = np.radians(deg) * w
        piv = np.array([cx + sgn * 0.11 * H, np.median(P[:, 1]), sh_z])
        d = P - piv
        c, s = np.cos(-sgn * ang), np.sin(-sgn * ang)
        nx = d[:, 0] * c - d[:, 2] * s
        nz = d[:, 0] * s + d[:, 2] * c
        P[:, 0] = np.where(w > 0, piv[0] + nx, P[:, 0])
        P[:, 2] = np.where(w > 0, piv[2] + nz, P[:, 2])
    return P


def face_forward(P, H, cat):
    """Ramene l'avant du modele sur +x. Personnes : axe le plus mince du torse, sens donne par les pointes de pieds. Vehicules : axe le plus long."""
    P = P.copy()
    P[:, :2] -= np.median(P[:, :2], axis=0)
    if cat == "vehicule":
        ext = P.max(0) - P.min(0)
        if ext[1] > ext[0]:
            P[:, :2] = np.column_stack([P[:, 1], -P[:, 0]])
        return P
    z0 = P[:, 2].min()
    torso = P[(P[:, 2] > z0 + 0.55 * H) & (P[:, 2] < z0 + 0.8 * H)]
    if len(torso) < 50:
        torso = P
    cov = np.cov((torso[:, :2] - torso[:, :2].mean(0)).T)
    w, v = np.linalg.eigh(cov)
    fwd = v[:, 0]                                         # axe de plus faible variance = avant / arriere
    feet = P[P[:, 2] < z0 + 0.06 * H][:, :2]
    body = torso[:, :2].mean(0)
    if len(feet) and (feet.mean(0) - body) @ fwd < 0:
        fwd = -fwd
    ang = np.arctan2(fwd[1], fwd[0])
    c, s = np.cos(-ang), np.sin(-ang)
    xy = P[:, :2] @ np.array([[c, s], [-s, c]])
    P[:, :2] = xy
    return P


def bake(name, sp, rng):
    path = find_src(sp["src"])
    n_pts = 900000 if sp["cat"] == "vehicule" else 500000
    P, C, meshes = load_points(path, n_pts)
    P = to_zup(P, sp["up"])
    if sp["cat"] == "vehicule":
        P = align_yaw(P)
    z0 = P[:, 2].min()
    if sp.get("crop_ground"):                                 # scan photo : on enleve le disque de sol autour de la voiture
        body = P[P[:, 2] > z0 + 0.5]
        lo, hi = np.percentile(body[:, :2], 0.5, axis=0) - 0.15, np.percentile(body[:, :2], 99.5, axis=0) + 0.15
        keep = (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1])
        P, C = P[keep], C[keep]
    ext = P.max(0) - P.min(0)
    horiz = max(ext[0], ext[1])
    H = ext[2]
    scale = sp["size"] / (H if sp["dim"] == "h" else horiz)
    P = (P - np.array([0, 0, P[:, 2].min()])) * scale
    H = (P[:, 2].max() - P[:, 2].min())
    if sp.get("arms_down"):
        P = lower_arms(P, H, 72 if sp["arms_down"] is True else sp["arms_down"])
    P = face_forward(P, H, sp["cat"])
    if sp.get("flip"):
        P[:, :2] = -P[:, :2]
    P[:, 2] -= P[:, 2].min()
    # voxels : coque -> fermeture -> remplissage
    pitch = sp["pitch"]
    mn = P.min(0) - 3 * pitch
    mx = P.max(0) + 3 * pitch
    dim = np.ceil((mx - mn) / pitch).astype(int) + 1
    occ = np.zeros(dim, bool)
    ij = np.floor((P - mn) / pitch).astype(int)
    occ[ij[:, 0], ij[:, 1], ij[:, 2]] = True
    occ = ndimage.binary_closing(occ, iterations=2 if sp["cat"] == "vehicule" else 1)
    occ = ndimage.binary_fill_holes(occ)
    if sp.get("opening"):                                     # enleve les fils / tuyaux fins
        occ = ndimage.binary_opening(occ, iterations=sp["opening"])
    from skimage import measure
    fld = ndimage.gaussian_filter(occ.astype(float), 0.8)
    V, F, _, _ = measure.marching_cubes(fld, 0.5)
    V = V * pitch + mn
    import trimesh
    m = trimesh.Trimesh(V, F, process=True)
    import fast_simplification as fs
    Vs, Fs = fs.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32), target_count=sp["tris"], agg=7)
    m = trimesh.Trimesh(Vs, Fs, process=True)
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    # couleur plate par triangle : moyenne des points de surface les plus proches du centre du triangle
    tree = cKDTree(P)
    cen = m.triangles_center
    d, ii = tree.query(cen, k=8)
    col = C[ii].mean(1)
    # pose au sol + centre
    V = np.asarray(m.vertices)
    cx = (V[:, :2].max(0) + V[:, :2].min(0)) / 2
    V[:, :2] -= cx
    V[:, 2] -= V[:, 2].min()
    return V.astype(np.float32), np.asarray(m.faces, np.int32), col.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=os.path.join(OUT, "baked_raw.npz"))
    a = ap.parse_args()
    only = [s for s in a.only.split(",") if s]
    os.makedirs(OUT, exist_ok=True)
    res = {}
    rng = np.random.default_rng(1)
    for name, sp in SPECS.items():
        if only and name not in only:
            continue
        V, F, col = bake(name, sp, rng)
        res[name] = dict(V=V, F=F, col=col, spec=sp)
        ext = V.max(0) - V.min(0)
        print(f"{name:14s} {len(F):5d} triangles {len(V):5d} sommets  taille {ext.round(2)}", flush=True)
    np.savez_compressed(a.out, **{f"{k}__V": v["V"] for k, v in res.items()}, **{f"{k}__F": v["F"] for k, v in res.items()},
                        **{f"{k}__col": v["col"] for k, v in res.items()})
    print("ecrit", a.out)


if __name__ == "__main__":
    main()
