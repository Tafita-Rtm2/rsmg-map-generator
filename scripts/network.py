"""Reseau routier secondaire d'un seul tenant : toutes les routes OSM sont fusionnees en UNE surface (angles arrondis,
aucun ruban superpose), avec ronds-points, bas-cotes, trottoirs, marquages et chemins de trafic. Conduite a droite."""
import math
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from scipy.spatial import cKDTree
import mapbox_earcut as earcut
import junctions as jc

PAVED = ("road_main", "road_minor", "road_beton")
FILLET = 7.0


def parts(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 0.05]


def pieces(g, size=3.0):
    """Decoupe recursive en morceaux <= size m, pour que la surface suive le relief."""
    for p in parts(g):
        x0, y0, x1, y1 = p.bounds
        if max(x1 - x0, y1 - y0) <= size:
            yield p
            continue
        if x1 - x0 >= y1 - y0:
            m = (x0 + x1) / 2
            boxes = (shapely.box(x0, y0, m, y1), shapely.box(m, y0, x1, y1))
        else:
            m = (y0 + y1) / 2
            boxes = (shapely.box(x0, y0, x1, m), shapely.box(x0, m, x1, y1))
        for b in boxes:
            yield from pieces(p.intersection(b), size)


def surface(mat, geom, height, lift, scale, kind="GND"):
    V, F, base = [], [], 0
    for g in pieces(geom):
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
    return [(mat, kind, np.c_[P, height(P) + lift], P / scale, F)]


def strip(mat, a, b, za, zb, u0, u1, v, on, kind="GND"):
    """Bande entre les polylignes a et b (N x 2) ; on : segments conserves. Faces tournees vers le haut."""
    n = len(a)
    k = np.arange(n - 1)[on]
    if not len(k):
        return []
    V = np.empty((2 * n, 3))
    V[0::2], V[1::2] = np.c_[a, za], np.c_[b, zb]
    UV = np.empty((2 * n, 2))
    UV[0::2], UV[1::2] = np.c_[np.full(n, u0), v], np.c_[np.full(n, u1), v]
    F = np.concatenate([np.stack([2 * k, 2 * k + 1, 2 * k + 3], 1), np.stack([2 * k, 2 * k + 3, 2 * k + 2], 1)])
    e1, e2 = V[F[:, 1], :2] - V[F[:, 0], :2], V[F[:, 2], :2] - V[F[:, 0], :2]
    cw = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] < 0
    F[cw] = F[cw][:, ::-1]
    return [(mat, kind, V, UV, F)]


def densify(P, step):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    q = np.linspace(0, s[-1], max(int(s[-1] / step) + 1, 2))
    return np.c_[np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])], q


def normals(P):
    t = np.gradient(P, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    return t, np.c_[-t[:, 1], t[:, 0]]          # tangente, normale a gauche


def build(segs, rbs, main, mainz, half, terrain_h, in_town):
    """segs : liste de dict(r, wd, mat, z, big, rbt) ; rbs : (centre, r_ext, r_int). -> (maillages, surface goudronnee, trafic)."""
    out = []
    M, ms = densify(main, 2.0)
    Mz = np.interp(ms, np.r_[0, np.cumsum(np.hypot(*np.diff(main, axis=0).T))], mainz)
    mtree = cKDTree(M)
    main_poly = LineString(main).buffer(half, cap_style=2)
    samples = [densify(s["r"], 2.0) for s in segs]
    S_xy = np.vstack([q for q, _ in samples]) if segs else M
    S_z = np.concatenate([np.interp(sq, np.r_[0, np.cumsum(np.hypot(*np.diff(s["r"], axis=0).T))], s["z"])
                          for s, (_, sq) in zip(segs, samples)]) if segs else Mz
    stree = cKDTree(S_xy)
    rbz = [float(np.mean(terrain_h(*(c + ro * np.c_[np.cos(np.arange(24) / 3.82), np.sin(np.arange(24) / 3.82)]).T))) + 0.30
           for c, ro, _ in rbs]

    def height(Q):
        Q = np.asarray(Q, float)
        k = min(8, len(S_xy))
        d, i = stree.query(Q, k=k)
        d, i = d.reshape(len(Q), k), i.reshape(len(Q), k)
        w = 1.0 / (d + 1.0) ** 3
        h = (S_z[i] * w).sum(1) / w.sum(1)
        for (c, ro, _), z in zip(rbs, rbz):                # rond-point : plateau, raccord sur 18 m
            t = np.clip((np.hypot(*(Q - c).T) - ro - 2.0) / 18.0, 0, 1)
            h = z + (h - z) * t
        h = np.maximum(h, terrain_h(Q[:, 0], Q[:, 1]) + 0.07)
        dm, j = mtree.query(Q)
        t = np.clip((dm - half) / 12.0, 0, 1)              # au bord de la route principale : meme hauteur qu'elle
        return Mz[j] + (h - Mz[j]) * t

    def lines(mats):
        g = [LineString(s["r"]).buffer(s["wd"] / 2, quad_segs=6) for s in segs if s["mat"] in mats and not s["rbt"]]
        return shapely.union_all(g) if g else Polygon()

    disks = shapely.union_all([shapely.points(*c).buffer(ro, 64) for c, ro, _ in rbs]) if rbs else Polygon()
    holes = shapely.union_all([shapely.points(*c).buffer(ri, 64) for c, _, ri in rbs]) if rbs else Polygon()
    body = shapely.union_all([lines(PAVED), disks, main_poly])
    smooth = body.buffer(FILLET, 12).buffer(-FILLET, 12).difference(holes).simplify(0.04)
    side = smooth.difference(main_poly.buffer(-0.02, cap_style=2))
    ring = disks.difference(holes)
    out += surface("road_plain", side.difference(ring), height, 0.0, 4.2)

    for (c, ro, ri), z in zip(rbs, rbz):                   # anneau : les traces de roues tournent avec le rond-point
        n = max(int(2 * math.pi * ro / 1.5), 32)
        a = np.linspace(0, 2 * math.pi, n + 1)
        cs = np.c_[np.cos(a), np.sin(a)]
        A, B = c + cs * ro, c + cs * ri
        out += strip("road_main", A, B, height(A) + 0.004, height(B) + 0.004, 1.0, 0.0, a * ro / 28.0, np.ones(n, bool))
        if ri >= 3.5:
            isl = shapely.points(*c).buffer(ri, 64)
            out += surface("trottoir", isl.difference(isl.buffer(-0.7)), height, 0.16, 3.0)
            out += surface("grass", isl.buffer(-0.7), height, 0.20, 4.0)
            out += jc._kerb(isl.exterior, height, 0.0, 0.16)
        else:
            out += surface("road_plain", shapely.points(*c).buffer(ri, 32), height, 0.004, 4.2)

    taken = smooth
    for mats, mat, lift in ((("road_pave",), "road_pave", -0.01), (("road_gravel",), "road_gravel", -0.02),
                            (("road_terre",), "road_terre", -0.03), (("track",), "track", -0.04), (("trottoir",), "trottoir", -0.01)):
        g = lines(mats)
        if g.is_empty:
            continue
        g = g.buffer(3.0, 8).buffer(-3.0, 8).difference(taken).simplify(0.04)
        out += surface(mat, g, height, lift, 5.0)
        taken = shapely.union_all([taken, g])

    # ---- bords : sable et herbe a la campagne, trottoir et bordure en ville -----------------------------
    shapely.prepare(taken)
    for poly in parts(smooth):
        poly = orient(poly, 1.0)
        for rg in [poly.exterior] + list(poly.interiors):
            if rg.length < 6:
                continue
            P = shapely.get_coordinates(shapely.segmentize(rg, 1.5))
            t = np.roll(P[:-1], -1, 0) - np.roll(P[:-1], 1, 0)
            t = np.vstack([t, t[:1]])
            t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
            nout = np.c_[t[:, 1], -t[:, 0]]
            mid = (P[:-1] + P[1:]) / 2
            free = mtree.query(mid)[0] > half + 0.5                       # le bord de la route principale a sa propre bande
            for c, _, ri in rbs:
                free &= np.hypot(*(mid - c).T) > ri + 0.5                 # pas de bas-cote dans l'ilot central
            town = in_town(mid)
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
            h = height(P)
            drop = np.maximum(h - terrain_h(*(P + nout * 1.4).T), 0.0)
            E = P + nout * (1.4 + np.minimum(1.5 * drop, 3.0))[:, None]        # talus : plus large quand le sol est plus bas
            ok = free & ~shapely.contains_xy(taken, *((E[:-1] + E[1:]) / 2).T)
            out += strip("road_edge", P, E, h + 0.012, np.minimum(h - 0.10, terrain_h(E[:, 0], E[:, 1]) + 0.03), 0.0, 1.0, s / 5.6, ok & ~town)
            T = P + nout * 1.8
            out += strip("trottoir", P, T, h + 0.14, h + 0.14, 0.0, 1.0, s / 3.0, ok & town)
            out += strip("beton", P, P + nout * 0.02, h - 0.02, h + 0.14, 0.0, 0.2, s / 3.0, ok & town, "DETAIL")

    # ---- marquages des routes secondaires --------------------------------------------------------------
    nodes = [s["r"][e] for s in segs for e in (0, -1)]

    def near_rb(Q, extra):
        m = np.zeros(len(Q), bool)
        for c, ro, _ in rbs:
            m |= np.hypot(*(Q - c).T) < ro + extra
        return m

    def line(P, off, w, on_s=None, dash=None):
        _, nn = normals(P)
        A, B = P + nn * (off - w / 2), P + nn * (off + w / 2)
        h = height(P) + 0.03
        return strip("ligne", A, B, h, h, 0.3, 0.7, on_s[0], on_s[1], "DETAIL")

    all_ribbons = shapely.STRtree([LineString(s["r"]).buffer(s["wd"] / 2) for s in segs]) if segs else None
    for si, s in enumerate(segs):
        if s["rbt"] or s["mat"] not in PAVED or s["wd"] < 4.5:
            continue
        P, q = densify(s["r"], 1.0)
        mid = (P[:-1] + P[1:]) / 2
        on = (mtree.query(mid)[0] > half + 9.0) & ~near_rb(mid, 14.0)
        hit = all_ribbons.query(shapely.points(mid), predicate="dwithin", distance=1.0)
        on[hit[0][hit[1] != si]] = False                      # pas de ligne a travers un carrefour
        v = q / 4.0
        out += line(P, 0.0, 0.13, (v, on & ((q[:-1] % 8.0) < 3.5)))
        if s["big"]:
            for o in (s["wd"] / 2 - 0.3, -(s["wd"] / 2 - 0.3)):
                out += line(P, o, 0.12, (v, on))

    # ---- entrees sur la route principale : cedez le passage, ilot, hachures, passage pieton ------------
    done = []
    for s in segs:
        if s["rbt"] or s["mat"] not in PAVED or s["wd"] < 4.5:
            continue
        for r in (s["r"], s["r"][::-1]):
            P, q = densify(r, 0.5)
            d = mtree.query(P)[0]
            if d[0] > half + 2.0 or d.max() < half + 16.0:
                continue
            i = int(np.argmax(d > half + 0.3))
            p0 = P[i]
            j = min(i + 24, len(P) - 1)
            u = (P[j] - p0) / max(np.hypot(*(P[j] - p0)), 1e-6)
            if d[j] - d[i] < 7.0 or near_rb(p0[None], 16.0)[0] or any(np.hypot(*(p0 - x)) < 8 for x in done):
                continue
            done.append(p0)
            n = np.array([-u[1], u[0]])                       # voie entrante = a gauche en s'eloignant
            at = lambda a, o: tuple(p0 + u * a + n * o)
            h2 = s["wd"] / 2
            paint = [Polygon([at(1.0, o), at(1.0, min(o + 0.6, h2 - 0.2)), at(1.35, min(o + 0.6, h2 - 0.2)), at(1.35, o)])
                     for o in np.arange(0.25, h2 - 0.5, 1.0)]
            paint.append(Polygon([at(5.0, h2 / 2 - 0.55), at(5.0, h2 / 2 + 0.55), at(3.1, h2 / 2)]))
            if s["wd"] >= 5.5 and len(q) and q[-1] > 26:
                tear = Polygon([at(2.2, -0.75), at(3.0, -1.05), at(10.0, -0.12), at(10.0, 0.12), at(3.0, 1.05), at(2.2, 0.75)])
                out += surface("beton", tear, height, 0.12, 2.0)
                out += jc._kerb(tear.exterior, height, 0.0, 0.12)
                wedge = Polygon([at(10.3, -0.12), at(17.0, -0.55), at(17.0, 0.55), at(10.3, 0.12)])
                stripes = shapely.union_all([Polygon([at(a, -0.8), at(a + 0.45, -0.8), at(a + 1.25, 0.8), at(a + 0.8, 0.8)])
                                             for a in np.arange(9.8, 17.0, 1.2)])
                paint += [wedge.intersection(stripes), wedge.exterior.buffer(0.06)]
            if in_town(p0[None])[0]:
                paint += [Polygon([at(7.0, o), at(7.0, o + 0.45), at(9.4, o + 0.45), at(9.4, o)])
                          for o in np.arange(-h2 + 0.35, h2 - 0.5, 0.95) if abs(o + 0.22) > 1.2]
            for g in paint:
                out += surface("ligne", g, height, 0.035, 1.0, "DETAIL")

    # ---- trafic : une voie par sens sur les routes goudronnees, sens anti-horaire sur les ronds-points ---
    traffic = []
    for c, ro, ri in rbs:
        a = np.linspace(0, 2 * math.pi * 0.97, max(int(2 * math.pi * ro / 3), 16))
        Q = c + (ro + ri) / 2 * np.c_[np.cos(a), np.sin(a)]
        traffic.append(np.c_[Q, height(Q) + 0.1])
    longest = sorted((s for s in segs if not s["rbt"] and s["mat"] in PAVED and s["wd"] >= 4.5),
                     key=lambda s: -LineString(s["r"]).length)
    for s in longest[:60]:
        if LineString(s["r"]).length < 60:
            continue
        for r in (s["r"], s["r"][::-1]):
            P, _ = densify(r, 4.0)
            _, nn = normals(P)
            Q = P - nn * (s["wd"] / 4)                        # a droite du sens de marche
            Q = Q[(mtree.query(Q)[0] > half + 1.0) & ~near_rb(Q, 1.0)]
            if len(Q) >= 6:
                traffic.append(np.c_[Q, height(Q) + 0.1])
    return out, side, traffic, height
