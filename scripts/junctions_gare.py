"""Finition des ronds-points et des virages (style ETS2) : angles arrondis, trottoirs courbes, ilots separateurs a chaque entree,
ligne « cedez le passage » en pointilles, triangles au sol et passages pietons. Reperes (x = est, y = nord). Conduite a droite.
Chaque fonction rend une liste de (matiere, genre, V, UV, F) ; aucun de ces decors n'a de collision (le bus ne s'accroche pas)."""
import math
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
import mapbox_earcut as earcut

FILLET = 9.0        # rayon des angles entre une route et l'anneau (m)
REACH = 18.0        # longueur traitee sur chaque branche (m)


def round_corners(pts, keep=(), radius=45.0):
    """Remplace chaque angle d'une polyligne par une courbe reguliere ; les noeuds de carrefour (keep) restent en place."""
    P = np.asarray(pts, float)
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        u, v = a - b, c - b
        lu, lv = np.hypot(*u), np.hypot(*v)
        if lu < 1e-6 or lv < 1e-6 or (round(float(b[0]), 1), round(float(b[1]), 1)) in keep:
            out.append(b)
            continue
        turn = math.pi - math.acos(float(np.clip(np.dot(u, v) / (lu * lv), -1, 1)))
        t = min(radius * math.tan(min(turn, 2.6) / 2), 0.48 * lu, 0.48 * lv)
        if t < 0.3:
            out.append(b)
            continue
        p0, p2 = b + u / lu * t, b + v / lv * t
        for s in np.linspace(0, 1, 4 + int(turn * 8)):
            out.append((1 - s) ** 2 * p0 + 2 * s * (1 - s) * b + s ** 2 * p2)
    out.append(P[-1])
    res = [out[0]]
    for q in out[1:]:
        if np.hypot(*(q - res[-1])) > 0.05:
            res.append(q)
    return [tuple(map(float, q)) for q in res]


def _surface(mat, geom, height, lift, scale=4.0):
    V, F, base = [], [], 0
    if geom.is_empty:
        return []
    x0, y0, x1, y1 = geom.bounds
    for x in np.arange(x0, x1, 3.0):                       # petits morceaux : la surface suit le relief
        for y in np.arange(y0, y1, 3.0):
            piece = geom.intersection(shapely.box(x, y, x + 3.0, y + 3.0))
            for g in getattr(piece, "geoms", [piece]):
                if g.geom_type != "Polygon" or g.area < 0.02:
                    continue
                rings = [np.array(g.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in g.interiors]
                P = np.vstack(rings)
                t = earcut.triangulate_float64(P, np.cumsum([len(r) for r in rings]).astype(np.uint32)).reshape(-1, 3).astype(int)
                if not len(t):
                    continue
                e1, e2 = P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]
                cw = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] < 0
                t[cw] = t[cw][:, ::-1]
                V.append(P)
                F.append(t + base)
                base += len(P)
    if not V:
        return []
    P, F = np.vstack(V), np.vstack(F)
    return [(mat, "DETAIL", np.c_[P, height(P) + lift], P / scale, F)]


def _kerb(line, height, lo, hi):
    out = []
    for g in getattr(line, "geoms", [line]):
        if g.is_empty or g.geom_type not in ("LineString", "LinearRing") or g.length < 0.5:
            continue
        P = shapely.get_coordinates(shapely.segmentize(g, 1.0))
        n, z = len(P), height(P)
        V = np.vstack([np.c_[P, z + lo], np.c_[P, z + hi]])
        F = []
        for i in range(n - 1):
            q = [[i, i + 1, n + i + 1], [i, n + i + 1, n + i]]
            F += q + [f[::-1] for f in q]
        out.append(("beton", "DETAIL", V, np.c_[np.tile(np.arange(n) / 3.0, 2), np.repeat([0.0, 0.2], n)], np.array(F)))
    return out


def roundabout(c, r_out, r_in, arms, height, paint_only=False, avoid=None):
    """arms : liste de (polyligne N x 2, largeur) passant par ou arrivant a l'anneau de centre c."""
    c = np.asarray(c, float)
    centre = shapely.points(*c)
    disk = centre.buffer(r_out, 48)
    ring = disk.difference(centre.buffer(r_in, 48))
    legs = []                                              # (point d'entree, direction vers l'exterieur, largeur, axe)
    for pts, wd in arms:
        P = np.asarray(pts, float)
        if len(P) < 2:
            continue
        line = LineString(P)
        out = line.difference(centre.buffer(r_out, 48)).intersection(centre.buffer(r_out + REACH + 6, 48))
        for g in getattr(out, "geoms", [out]):
            if g.is_empty or g.geom_type != "LineString" or g.length < 6.0:
                continue
            Q = np.array(g.coords)
            d = np.hypot(*(Q - c).T)
            if d[0] > d[-1]:
                Q, d = Q[::-1], d[::-1]
            if d[0] > r_out + 4.0:                          # ne touche pas l'anneau
                continue
            axis = LineString(Q)
            far = np.array(axis.interpolate(min(12.0, axis.length)).coords[0])
            u = (far - Q[0]) / max(np.hypot(*(far - Q[0])), 1e-6)
            if any(np.hypot(*(Q[0] - l[0])) < 6.0 and np.dot(u, l[1]) > 0.9 for l in legs):
                continue
            legs.append((Q[0], u, float(wd), LineString(np.vstack([Q[0] - u * 4.0, Q]))))
    if not legs:
        return []
    roads = shapely.union_all([l[3].buffer(l[2] / 2, cap_style=2) for l in legs])
    near = centre.buffer(r_out + REACH, 48)
    body = shapely.union_all([disk, roads]).intersection(near)
    smooth = body.buffer(FILLET, 16).buffer(-FILLET, 16).intersection(near)
    hole = centre.buffer(r_in, 48)
    # anneau + angles d'une seule piece, au-dessus des bouts de routes OSM qui debordent sur l'anneau
    top = shapely.union_all([smooth.difference(body), smooth.intersection(centre.buffer(r_out + 4.0, 48))]).difference(hole)
    meshes = _surface("road_main", top, height, 0.035, 8.0)
    walk = smooth.buffer(2.0, 16).difference(smooth).intersection(centre.buffer(r_out + REACH - 2.0, 48)).difference(roads)
    if avoid is not None:                                   # jamais de trottoir ni de bordure en travers d'une chaussee
        walk = walk.difference(avoid)
    meshes += _surface("trottoir", walk, height, 0.12, 3.0)
    edge = smooth.exterior if smooth.geom_type == "Polygon" else max(smooth.geoms, key=lambda g: g.area).exterior
    meshes += _kerb(edge.intersection(centre.buffer(r_out + REACH - 2.0, 48)).difference(roads.buffer(0.05) if avoid is None else shapely.union_all([roads, avoid]).buffer(0.05)),
                    height, 0.0, 0.16)
    if paint_only:                                          # la surface, les bords et l'anneau viennent de network.py
        meshes = []
    paint = []
    for p0, u, wd, _ in legs:
        n = np.array([-u[1], u[0]])                        # gauche en regardant vers l'exterieur = voie ENTRANTE (conduite a droite)
        at = lambda s, o: tuple(p0 + u * s + n * o)
        half = wd / 2
        isl = 0.0
        if wd >= 6.0:
            isl = min(0.8, wd * 0.1)                     # ilots separateurs fins : ils ne mangent pas l'entree
            tear = Polygon([at(1.6, -isl * 0.7), at(2.4, -isl), at(7.0, -0.12), at(7.0, 0.12), at(2.4, isl), at(1.6, isl * 0.7)])
            meshes += _surface("beton", tear, height, 0.16, 2.0)
            meshes += _kerb(tear.exterior, height, 0.0, 0.16)
        for o in np.arange(isl + 0.3, half - 0.3, 1.0):     # « cedez le passage » : pointilles au bord de l'anneau
            paint.append(Polygon([at(0.5, o), at(0.5, min(o + 0.6, half)), at(0.85, min(o + 0.6, half)), at(0.85, o)]))
        m = (isl + half) / 2
        paint.append(Polygon([at(4.8, m - 0.6), at(4.8, m + 0.6), at(3.0, m)]))
        for o in np.arange(-half + 0.45, half - 0.4, 0.95):  # passage pieton
            paint.append(Polygon([at(10.5, o), at(10.5, o + 0.5), at(13.0, o + 0.5), at(13.0, o)]))
    for r in (r_out - 0.45,):                              # rive exterieure en pointilles, interieure continue
        circ = centre.buffer(r, 64).exterior
        dashes = shapely.union_all([shapely.line_interpolate_point(circ, t).buffer(0.75) for t in np.arange(0, circ.length, 3.2)])
        paint.append(circ.buffer(0.07).intersection(dashes))
    paint.append(centre.buffer(r_in + 0.45, 64).exterior.buffer(0.08))
    for g in paint:
        meshes += _surface("ligne", g, height, 0.07, 1.0)
    return meshes
