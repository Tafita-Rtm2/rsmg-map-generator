"""Bouche les vides du sol autour de la gare : derriere le point de depart, la bande de relief s'arrete net (rien sous les maisons OSM).
Une grille d'herbe est posee UNIQUEMENT dans les mailles qui ne sont pas entierement couvertes par un sol, un peu SOUS le sol voisin
(aucun scintillement), et jamais plus haut que le pied d'une maison."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

PX = 1.5            # resolution du test de couverture (m)
SUB = 4             # maille = SUB pixels = 6 m
DROP = 0.25         # la nappe passe 25 cm sous le sol voisin


def void_mesh(ground, bases, bbox):
    """ground : (N, 3, 3) triangles de sol ; bases : (M, 3) pieds des batiments ; bbox : (x0, y0, x1, y1). -> (V, F) ou None."""
    x0, y0, x1, y1 = bbox
    cell = PX * SUB
    nx, ny = int((x1 - x0) // cell), int((y1 - y0) // cell)
    T = ground[(ground[:, :, 0].max(1) > x0) & (ground[:, :, 0].min(1) < x1)
               & (ground[:, :, 1].max(1) > y0) & (ground[:, :, 1].min(1) < y1)]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    T = T[np.abs(n[:, 2]) > 0.5 * np.linalg.norm(n, axis=1)]           # un mur vertical ne couvre rien
    if not len(T) or nx < 1 or ny < 1:
        return None
    im = Image.new("1", (nx * SUB, ny * SUB), 0)
    dr = ImageDraw.Draw(im)
    for t in (T[:, :, :2] - (x0, y0)) / PX - 0.5:
        dr.polygon([tuple(p) for p in t], fill=1, outline=1)
    cov = np.array(im).reshape(ny, SUB, nx, SUB).all(axis=(1, 3))        # [j (y), i (x)]
    jj, ii = np.where(~cov)
    if not len(jj):
        return None
    pts = T.reshape(-1, 3)
    pt = cKDTree(pts[:, :2])
    gx, gy = np.meshgrid(x0 + np.arange(nx + 1) * cell, y0 + np.arange(ny + 1) * cell)
    Q = np.c_[gx.ravel(), gy.ravel()]
    d, k = pt.query(Q, k=min(12, len(pts)))
    w = 1.0 / np.maximum(d, 1.0) ** 2
    z = (pts[k, 2] * w).sum(1) / w.sum(1)
    near = d[:, 0] < cell * 1.5                                          # au bord du sol existant : passe dessous
    z[near] = np.where(d[near] < cell * 1.5, pts[k[near], 2], np.inf).min(1)
    if len(bases):
        bt = cKDTree(bases[:, :2])
        for q, near_ids in enumerate(bt.query_ball_point(Q, 14.0)):      # sous les maisons : le sol arrive a leur pied
            if near_ids:
                low = float(bases[near_ids, 2].min()) + 0.3
                z[q] = low if d[q, 0] > cell * 1.5 else min(z[q], low)
    z -= DROP
    a = jj * (nx + 1) + ii
    F = np.concatenate([np.c_[a, a + 1, a + nx + 2], np.c_[a, a + nx + 2, a + nx + 1]])
    used, inv = np.unique(F, return_inverse=True)
    return np.c_[Q[used], z[used]], inv.reshape(-1, 3)
