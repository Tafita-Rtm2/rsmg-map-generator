"""Eau : surfaces A NIVEAU (elles ne suivent plus les bosses du sol), berges en terre, sol decoupe dessous."""
import numpy as np
import shapely
from shapely.geometry import LineString
from scipy.spatial import cKDTree
import network


def build(polys, rivers, road, roadh, half, terrain_h, corridor, minor):
    """polys : plans d'eau OSM ; rivers : [(ligne, demi-largeur, ...)]. -> (maillages, contours a decouper dans le sol)."""
    line = LineString(road)
    geoms = []
    if polys is not None:
        geoms.append(polys.intersection(line.buffer(420.0, 4)))
    for r in rivers:
        geoms.append(r[0].buffer(r[1] + 0.8, 4).intersection(corridor))
    if not geoms:
        return [], []
    w = shapely.union_all(geoms).buffer(2.0, 6).buffer(-2.0, 6).simplify(0.8)
    if minor is not None:
        w = w.difference(minor)
    parts = [p for p in network.parts(w) if p.area > 12.0]
    if not parts:
        return [], []
    w = shapely.union_all(parts)

    # niveau : hauteur des rives, fortement lissee (une eau est plate, avec au plus une pente douce et reguliere)
    rings = [shapely.get_coordinates(shapely.segmentize(r, 6.0)) for p in parts for r in [p.exterior, *p.interiors]]
    B = np.vstack(rings)
    bt = cKDTree(B)
    h = terrain_h(B[:, 0], B[:, 1], carve=False)
    k = min(48, len(B))
    near = bt.query(B, k=k)[1].reshape(len(B), k)
    lev = np.percentile(h[near], 30, axis=1) - 0.45
    for _ in range(3):
        lev = lev[near].mean(1)
    road_s = np.r_[0, np.cumsum(np.hypot(*np.diff(road, axis=0).T))]
    q = np.arange(0, road_s[-1], 4.0)
    M = np.c_[np.interp(q, road_s, road[:, 0]), np.interp(q, road_s, road[:, 1])]
    mz = np.interp(q, road_s, roadh)
    mt = cKDTree(M)

    def level(Q):
        Q = np.asarray(Q, float)
        n = min(12, len(B))
        d, i = bt.query(Q, k=n)
        d, i = d.reshape(len(Q), n), i.reshape(len(Q), n)
        wt = 1.0 / (d + 6.0) ** 2
        z = (lev[i] * wt).sum(1) / wt.sum(1)
        dm, j = mt.query(Q)
        return np.where(dm < half + 14.0, np.minimum(z, mz[j] - 0.8), z)     # jamais au niveau de la chaussee

    out = network.surface("water", w, level, 0.0, 9.0, size=12.0)
    keep_off = line.buffer(half + 0.3)
    for p in parts:                                              # berges : du bord de l'eau jusqu'au sol naturel
        for rg in [p.exterior, *p.interiors]:
            R = shapely.get_coordinates(shapely.segmentize(rg, 3.0))
            if len(R) < 4:
                continue
            _, nn = network.normals(R)
            probe = R + nn * 0.6
            sign = -1.0 if shapely.contains_xy(p, probe[:, 0], probe[:, 1]).mean() > 0.5 else 1.0     # vers la terre
            nn = nn * sign
            A, C, D = R - nn * 0.7, R + nn * 0.9, R + nn * 3.2
            za = level(A) - 0.25
            zc = level(C) + 0.28
            zd = terrain_h(D[:, 0], D[:, 1], carve=False) + 0.03
            zc = np.minimum(zc, np.maximum(zd, level(C) + 0.12))
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(R, axis=0).T))] / 2.0
            mid = (R[:-1] + R[1:]) / 2
            on = ~shapely.contains_xy(keep_off, mid[:, 0], mid[:, 1])
            out += network.strip("diguette", A, C, za, zc, 0.5, 0.25, s, on)
            out += network.strip("diguette", C, D, zc, zd, 0.25, 0.0, s, on)
    cut = w.buffer(1.6, 4).difference(line.buffer(half + 5.0))
    return out, [np.round(shapely.get_coordinates(p.exterior), 2).tolist() for p in _cells(cut)]


def _cells(g):
    from declutter import _cells as cells
    return cells(g, 40.0)
