"""Nettoyage final d'un troncon : rien ne passe sur la chaussee (trottoirs, bordures, bas-cotes), pas d'herbe
sur les stations-service, plus aucune ligne blanche (seuls les passages pietons, matiere « zebra », restent)."""
import numpy as np
import shapely
import mapbox_earcut as earcut

GROUND = ("paddy_eau", "paddy_jeune", "diguette", "paddy", "grass", "laterite", "forest", "paddy", "mud", "shoulder", "rock", "falaise", "track", "road_terre")


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _cells(geom, size=40.0):
    """Decoupe une grande surface en petits morceaux (calculs rapides)."""
    out = []
    for g in getattr(geom, "geoms", [geom]):
        if g.is_empty or g.geom_type != "Polygon":
            continue
        x0, y0, x1, y1 = g.bounds
        if max(x1 - x0, y1 - y0) <= size:
            out.append(g)
            continue
        if x1 - x0 >= y1 - y0:
            m = (x0 + x1) / 2
            halves = (shapely.box(x0, y0, m, y1), shapely.box(m, y0, x1, y1))
        else:
            m = (y0 + y1) / 2
            halves = (shapely.box(x0, y0, x1, m), shapely.box(x0, m, x1, y1))
        for h in halves:
            out += _cells(g.intersection(h), size)
    return out


def _cut(d, cells, tree, zmax=None):
    V = np.array(d["v"], float).reshape(-1, 3)
    F = np.array(d["f"], int).reshape(-1, 3)
    UV = np.array(d["uv"], float).reshape(-1, 2)
    T = V[F]
    a2 = np.abs(_cross(T[:, 1, :2] - T[:, 0, :2], T[:, 2, :2] - T[:, 0, :2])) / 2
    drop = np.zeros(len(F), bool)
    newV, newUV, newF, base = [], [], [], len(V)
    flat = np.where(a2 < 1e-3)[0]                              # faces verticales (bordures)
    if len(flat):
        hit = tree.query(shapely.points(T[flat, :, :2].mean(1)), predicate="intersects")[0]
        drop[flat[hit]] = True
    idx = np.where(a2 >= 1e-3)[0]
    if len(idx):
        polys = shapely.polygons(np.concatenate([T[idx][:, :, :2], T[idx][:, :1, :2]], 1))
        pi, ci = tree.query(polys, predicate="intersects")
        near = {}
        for p, c in zip(pi, ci):
            near.setdefault(p, []).append(cells[c])
        for p, cs in near.items():
            i = idx[p]
            if zmax is not None and T[i, :, 2].min() > zmax:
                continue
            tri = polys[p]
            rest = tri.difference(shapely.union_all(cs))
            if rest.area > a2[i] - 1e-4:
                continue
            drop[i] = True
            P0 = T[i, 0, :2]
            M = np.c_[T[i, 1, :2] - P0, T[i, 2, :2] - P0]
            up = _cross(M[:, 0], M[:, 1]) > 0
            for g in getattr(rest, "geoms", [rest]):
                if g.geom_type != "Polygon" or g.area < 0.01:
                    continue
                rings = [np.array(g.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in g.interiors]
                P = np.vstack(rings)
                t = earcut.triangulate_float64(P, np.cumsum([len(r) for r in rings]).astype(np.uint32)).reshape(-1, 3).astype(int)
                if not len(t):
                    continue
                e1, e2 = P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]
                wrong = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] > 0) != up
                t[wrong] = t[wrong][:, ::-1]
                w = np.linalg.solve(M, (P - P0).T).T
                w = np.c_[1 - w.sum(1), w]
                newV.append(np.c_[P, w @ T[i, :, 2]])
                newUV.append(w @ UV[F[i]])
                newF.append(t + base)
                base += len(P)
    if drop.any():
        F = F[~drop]
        if newF:
            V, UV, F = np.vstack([V] + newV), np.vstack([UV] + newUV), np.vstack([F] + newF)
            d["v"], d["uv"] = np.round(V, 3).ravel().tolist(), np.round(UV, 4).ravel().tolist()
        d["f"] = F.ravel().tolist()
    return int(drop.sum())


def clean(data, origin, main_xy, half, pads=(), keep=None, water=(), no_walk=None):
    """data : maillages du troncon (repere local). pads : [(contour monde, z)] des stations. keep : surface locale a preserver."""
    for k in [k for k, d in data.items() if not k.startswith("gare:") and (d.get("alias") or k.split("#")[0]) == "ligne"]:
        del data[k]
    ox, oy = origin
    # seulement la partie de la route principale qui traverse ce troncon (sinon 200 km recalcules a chaque troncon)
    bb = np.array([[np.min(d["v"][0::3]), np.min(d["v"][1::3]), np.max(d["v"][0::3]), np.max(d["v"][1::3])]
                   for d in data.values() if d.get("v")])
    xy = main_xy - (ox, oy)
    near = np.ones(len(xy), bool)
    if len(bb):
        near = ((xy[:, 0] > bb[:, 0].min() - 100) & (xy[:, 0] < bb[:, 2].max() + 100)
                & (xy[:, 1] > bb[:, 1].min() - 100) & (xy[:, 1] < bb[:, 3].max() + 100))
    idx = np.where(near)[0]
    road = [shapely.LineString(xy[r]).buffer(half - 0.06, cap_style=2)
            for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(r) > 1]
    for k, d in data.items():
        base = d.get("alias") or k.split("#")[0]
        if k != "road_main" and base.startswith("road_") and base != "road_edge" and d.get("f"):
            T = np.array(d["v"], float).reshape(-1, 3)[np.array(d["f"], int).reshape(-1, 3), :2]
            a = np.abs(_cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]))
            T = T[a > 0.02]
            road += list(shapely.polygons(np.concatenate([T, T[:, :1]], 1)))
    carriage = shapely.union_all(road, grid_size=0.01).buffer(-0.04)
    if no_walk is not None:                                     # rond-point de la gare : aucun trottoir autour
        c_ = shapely.points(no_walk[0] - ox, no_walk[1] - oy).buffer(no_walk[2])
        cs = _cells(c_)
        t_ = shapely.STRtree(cs)
        for k, d in data.items():
            if d.get("f") and not k.startswith("gare:") and (d.get("alias") or k.split("#")[0]) in ("trottoir", "bordure"):
                _cut(d, cs, t_)
    if keep is not None:
        carriage = carriage.difference(keep)
    cells = _cells(carriage)
    tree = shapely.STRtree(cells)
    n = 0
    for k, d in data.items():
        base = d.get("alias") or k.split("#")[0]
        kerb = base == "bordure" or (base == "beton" and k in ("beton#detail", "beton#rb"))
        if d.get("f") and not k.startswith("gare:") and (base in ("trottoir", "road_edge") or kerb):      # la gare reste telle quelle
            n += _cut(d, cells, tree)
    if water:                                                   # sol decoupe sous les plans d'eau (il les percait)
        ws = [shapely.Polygon(np.array(r) - (ox, oy)) for r in water]
        pts = [np.array(d["v"]).reshape(-1, 3)[:, :2] for d in data.values() if d.get("f")]
        if pts:
            lo, hi = np.min([p.min(0) for p in pts], 0), np.max([p.max(0) for p in pts], 0)
            ws = [p for p in ws if p.bounds[2] > lo[0] and p.bounds[0] < hi[0] and p.bounds[3] > lo[1] and p.bounds[1] < hi[1]]
        if ws:
            t = shapely.STRtree(ws)
            for k, d in data.items():
                if d.get("f") and not k.startswith("gare:") and (d.get("alias") or k.split("#")[0]) in GROUND and not k.startswith("diguette"):
                    n += _cut(d, ws, t)
    for ring, z in pads:
        cs = _cells(shapely.Polygon(np.array(ring) - (ox, oy)))
        t = shapely.STRtree(cs)
        for k, d in data.items():
            if d.get("f") and (d.get("alias") or k.split("#")[0]) in GROUND:
                n += _cut(d, cs, t, zmax=z + 0.6)
    return n
