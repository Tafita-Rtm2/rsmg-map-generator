#!/usr/bin/env python3
"""Outil HORS LIGNE : transforme les modeles bruts (assets/raw) en maillages ultra legers (assets/props/props.npz).

Pour chaque modele : nuage de points colore de la surface -> voxels (coque exterieure seulement : plus d'interieur, de sieges,
de moteur) -> maillage lisse -> reduction quadrique a N triangles -> depliage UV (xatlas) -> TEXTURE CUITE depuis les couleurs du modele d'origine
(visages, vetements, vitres, plaques) dans une petite case (96 px personne / 160 px vehicule). props_pack.py range toutes les cases dans
UN SEUL atlas 1024 x 512 (256 couleurs, quelques dizaines de Ko) : une seule texture en memoire pour tous les PNJ et vehicules.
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
    "gendarme":   dict(src="counter_terrorist.glb", up="y", size=1.78, dim="h", tris=520, pitch=0.014, cat="gendarme", arms_down=0, tex=128),
    "homme_gris": dict(src="person__4_.glb", up="y", size=1.74, dim="h", tris=340, pitch=0.016, cat="pnj"),
    "femme":      dict(src="realistic_women.glb", up="y", size=1.62, dim="h", tris=340, pitch=0.016, cat="pnj"),
    "homme_rouge": dict(src="rodrick_heffley.glb", up="y", size=1.72, dim="h", tris=320, pitch=0.016, cat="pnj", arms_down=True),
    "ouvrier":    dict(src="worker_taking_a_walk/scene.gltf", up="y", size=1.75, dim="h", tris=340, pitch=0.016, cat="pnj"),
    "homme_ps1":  dict(src="male_character_ps1-style.glb", up="-z", size=1.72, dim="h", tris=280, pitch=0.016, cat="pnj"),
    "soudeur":    dict(src="009_male_worker_welder_02.glb", up="y", size=1.78, dim="h", tris=520, pitch=0.018, cat="pnj_atelier", opening=1),
    "tuktuk":     dict(src="tuk_tuk_rikshaw.glb", up="y", size=2.75, dim="l", tris=700, pitch=0.03, cat="vehicule", flip=True),
    "sprinter_2005": dict(src="2005_mercedes-benz_sprinter/scene.gltf", up="y", size=5.9, dim="l", tris=1100, pitch=0.05, cat="vehicule"),
    "sprinter_2019": dict(src="2019_mercedes-benz_sprinter/scene.gltf", up="y", size=5.9, dim="l", tris=1100, pitch=0.05, cat="vehicule", flip=True),
    "iveco":      dict(src="iveco_daily_van_2014.glb", up="y", size=6.4, dim="l", tris=1100, pitch=0.05, cat="vehicule"),
    "renault4":   dict(src="renault_4_gtl/scene.gltf", up="y", size=3.65, dim="l", tris=1000, pitch=0.04, cat="vehicule"),
    "voiture_panne": dict(src="app_trnio_plus_test_voiture_arnaud.glb", up="y", size=4.1, dim="l", tris=1000, pitch=0.04, cat="vehicule", crop_ground=True, flip=True),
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


def bake_texture(Vm, Fm, P, C, res, inside, radius=0.08, k=300):
    """Deplie le maillage (xatlas) et cuit une texture res x res depuis le nuage de points colore (P, C) du modele d'origine.
    -> V (sommets dedoubles aux coutures), F, UV (0..1, case locale), tex (res,res,3) uint8, zmap (res,res) hauteur 3D de chaque texel."""
    import xatlas
    vm, idx, uv = xatlas.parametrize(np.ascontiguousarray(Vm, np.float32), np.ascontiguousarray(Fm, np.uint32))
    V = Vm[vm]
    F = idx.reshape(-1, 3).astype(np.int32)
    tree = cKDTree(P)
    ctr = Vm.mean(0)
    pos = np.zeros((res * res, 3))
    nrm = np.zeros((res * res, 3))
    cov = np.zeros(res * res, bool)
    # trame par triangle (centres de texels), coordonnees barycentriques -> position 3D
    px = uv * res
    for f in F:
        n3 = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        ln = np.linalg.norm(n3)
        if ln < 1e-12:
            continue
        n3 /= ln
        cen = V[f].mean(0)
        io, ii_ = inside(cen[None] + n3[None] * 0.06)[0], inside(cen[None] - n3[None] * 0.06)[0]
        if io and not ii_:
            n3 = -n3                                   # sens sortant (le point un peu devant la face doit etre dehors)
        elif io == ii_ and np.dot(n3, cen - ctr) < 0:
            n3 = -n3                                   # ambigu (coque mince) : on prend le sens qui s'eloigne du centre du modele
        a, b, c = px[f]
        x0, x1 = int(np.floor(min(a[0], b[0], c[0]))), int(np.ceil(max(a[0], b[0], c[0])))
        y0, y1 = int(np.floor(min(a[1], b[1], c[1]))), int(np.ceil(max(a[1], b[1], c[1])))
        xs, ys = np.meshgrid(np.arange(max(x0, 0), min(x1, res - 1) + 1) + 0.5, np.arange(max(y0, 0), min(y1, res - 1) + 1) + 0.5)
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-9:
            continue
        l0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
        l1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
        l2 = 1 - l0 - l1
        ok = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
        if not ok.any():
            continue
        X, Y = (xs[ok] - 0.5).astype(int), (ys[ok] - 0.5).astype(int)
        p3 = l0[ok, None] * V[f[0]] + l1[ok, None] * V[f[1]] + l2[ok, None] * V[f[2]]
        flat = Y * res + X
        pos[flat] = p3
        nrm[flat] = n3
        cov[flat] = True
    # couleur = COUCHE EXTERIEURE autour du texel : parmi les points du modele d'origine a moins de `radius`, ceux qui sont les plus
    # en avant le long de la normale sortante (tole / peau / vitre), pas la doublure, le chassis ou l'interieur qui sont derriere.
    pc, nc = pos[cov], nrm[cov]
    # lancer de rayon depuis l'exterieur : on part loin devant le texel et on avance vers l'interieur jusqu'au premier point du modele
    # d'origine (= la peau visible), meme quand le maillage simplifie est enfonce sous la tole.
    col = np.zeros((len(pc), 3))
    done = np.zeros(len(pc), bool)
    t = radius
    step = 0.012
    while t > -0.06 and not done.all():
        q = pc[~done] + nc[~done] * t
        d, i1 = tree.query(q, k=1, distance_upper_bound=0.022)
        hit = np.isfinite(d)
        if hit.any():
            idx = np.where(~done)[0][hit]
            # moyenne locale autour du point touche (anti-bruit)
            _, nn = tree.query(P[i1[hit]], k=6)
            col[idx] = C[nn].mean(1)
            done[idx] = True
        t -= step
    far = ~done
    if far.any():
        d2, i2 = tree.query(pc[far], k=1)
        col[far] = C[i2]
    tex = np.zeros((res * res, 3))
    tex[cov] = col
    zm = np.zeros(res * res)
    zm[cov] = pos[cov, 2]
    cov2 = cov.reshape(res, res)
    # marge : chaque texel vide prend la couleur du texel rempli le plus proche (plus de saignement entre les plaques aux mipmaps)
    _, (iy, ix) = ndimage.distance_transform_edt(~cov2, return_indices=True)
    tex = tex.reshape(res, res, 3)[iy, ix]
    zm = zm.reshape(res, res)[iy, ix]
    return V.astype(np.float32), F, uv.astype(np.float32), np.clip(tex, 0, 255).astype(np.uint8), zm.astype(np.float32)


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
    # couche exterieure seulement pour la texture : les points a plus de `depth` m sous la surface (sieges, moteur, interieur vu a travers
    # les vitres) ne servent pas a colorier la coque
    dist_in = ndimage.distance_transform_edt(occ) * pitch
    d_pt = dist_in[ij[:, 0], ij[:, 1], ij[:, 2]]
    keep_out = d_pt <= sp.get("skin_depth", 0.07 if sp["cat"] == "vehicule" else 0.035)
    if keep_out.sum() < 5000:
        keep_out[:] = True
    P_tex, C_tex = P[keep_out].copy(), C[keep_out]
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
    # pose au sol + centre (le meme decalage est applique au nuage de points d'origine)
    V = np.asarray(m.vertices)
    cx = (V[:, :2].max(0) + V[:, :2].min(0)) / 2
    zlo = V[:, 2].min()
    V[:, :2] -= cx
    V[:, 2] -= zlo
    P_tex[:, :2] -= cx
    P_tex[:, 2] -= zlo
    res = sp.get("tex", 160 if sp["cat"] == "vehicule" else 96)

    def inside(pts):                                   # pts dans le repere final (apres decalage cx / zlo) -> occupe ?
        q = pts.copy()
        q[:, :2] += cx
        q[:, 2] += zlo
        g = np.floor((q - mn) / pitch).astype(int)
        g = np.clip(g, 0, np.array(occ.shape) - 1)
        return occ[g[:, 0], g[:, 1], g[:, 2]]

    V2, F2, UV, tex, zmap = bake_texture(V, np.asarray(m.faces, np.int32), P_tex, C_tex, res, inside,
                                         radius=0.40 if sp["cat"] == "vehicule" else 0.12)
    return V2, F2, UV, tex, zmap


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
        V, F, UV, tex, zmap = bake(name, sp, rng)
        res[name] = dict(V=V, F=F, UV=UV, tex=tex, zmap=zmap, spec=sp)
        ext = V.max(0) - V.min(0)
        print(f"{name:14s} {len(F):5d} triangles {len(V):5d} sommets  taille {ext.round(2)}  texture {tex.shape[0]} px", flush=True)
    out = {}
    for k, v in res.items():
        out[f"{k}__V"], out[f"{k}__F"], out[f"{k}__UV"], out[f"{k}__tex"], out[f"{k}__zmap"] = v["V"], v["F"], v["UV"], v["tex"], v["zmap"]
    np.savez_compressed(a.out, **out)
    print("ecrit", a.out)


if __name__ == "__main__":
    main()
