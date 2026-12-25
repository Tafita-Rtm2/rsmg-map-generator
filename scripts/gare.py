"""Gare routiere Parkazy (Antananarivo) : modele decoupe (assets/gare) pose au km 0 de la carte.

- le modele est pose a l'endroit REEL de la gare (point de la route le plus proche de la gare) : sa route principale suit la route de la carte,
  la gare est du bon cote de la route (le modele de l'editeur est en miroir : il est retourne si la gare est a gauche de la route),
  son rond-point d'entree est derriere ; le sol et les batiments generes a l'interieur de son emprise sont retires ;
- le point de depart (et le premier arret « Gare routiere Parkazy ») est dans la cour de la gare, cap vers la sortie ;
- les objets _gencol_ / _transparent_ gardent leur nom : collisions et transparence comme dans l'editeur.
Repere du modele : x = est, y = nord, z = haut (m). Repere de sortie : celui des tuiles (x, y = nord, z), origine au point 0 de la route."""
import glob, math, os, struct
import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Polygon

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "gare")
A0 = (5408.0, 110.0)           # sortie nord du rond-point (ancien repere, garde pour la compatibilite)
CUT_X, CUT_Y = 5404.0, 135.0   # tout ce qui est a l'ouest de la route du modele (cote fleuve), au nord du rond-point, est retire
Q_M = (5418.0, 211.0)          # axe de la route du modele, a hauteur du centre de la gare (mesure sur le modele)
RB_M = (5412.5, 78.7)          # centre du rond-point du modele (ilot) ; sa route part vers le nord du modele
RB_Z = 694.2                   # altitude de la chaussee du rond-point dans le modele
F_M = (9.0, 225.0)             # sens de la route du modele a cet endroit (vers le nord du modele, un peu vers l'est)
SPAWN_Z = 691.6                # altitude du sol de la cour au point de depart (modele)
SPAWN = (5546.0, 145.0)        # cour de la gare
SPAWN_DIR = (-1.0, 0.0)        # vers le rond-point (ouest du modele)
BBOX = (5146.0, 46.0, 5692.0, 371.0)
PREFIX = "gare_"
ROAD_HALF = 4.2          # demi-chaussee du generateur
BEND_IN, BEND_OUT = 14.0, 45.0   # pliage total jusqu'a 14 m de l'axe, nul au-dela de 45 m
# axe de la route du modele, du nord jusqu'au rond-point (releve sur la vue de dessus)
AXIS_M = [(5427, 371), (5421, 338), (5417, 298), (5416, 271), (5416.7, 211), (5416, 171), (5415, 144), (5413, 111), (5412.5, 79), (5412.5, 46)]


def available():
    return os.path.isfile(os.path.join(DIR, "part_00.3ds"))


def read3ds(path):
    b = open(path, "rb").read()
    mats, objs = [], []

    def walk(o, end, ctx):
        while o < end:
            cid, ln = struct.unpack_from("<HI", b, o)
            body = o + 6
            if cid in (0x4D4D, 0x3D3D):
                walk(body, o + ln, ctx)
            elif cid == 0xAFFF:
                z = body + 6
                mats.append(b[z:b.index(b"\0", z)].decode("latin-1"))
            elif cid == 0x4000:
                z = b.index(b"\0", body)
                ctx = {"name": b[body:z].decode("latin-1"), "V": None, "UV": None, "F": None, "grp": []}
                walk(z + 1, o + ln, ctx)
                objs.append(ctx)
            elif cid == 0x4100:
                walk(body, o + ln, ctx)
            elif cid == 0x4110:
                n = struct.unpack_from("<H", b, body)[0]
                ctx["V"] = np.frombuffer(b, "<f4", n * 3, body + 2).reshape(-1, 3).astype(float)
            elif cid == 0x4140:
                n = struct.unpack_from("<H", b, body)[0]
                ctx["UV"] = np.frombuffer(b, "<f4", n * 2, body + 2).reshape(-1, 2).astype(float)
            elif cid == 0x4120:
                m = struct.unpack_from("<H", b, body)[0]
                ctx["F"] = np.frombuffer(b, "<u2", m * 4, body + 2).reshape(-1, 4)[:, :3].astype(int)
                p = body + 2 + m * 8
                while p < o + ln:
                    c2, l2 = struct.unpack_from("<HI", b, p)
                    if c2 == 0x4130:
                        z2 = b.index(b"\0", p + 6)
                        k = struct.unpack_from("<H", b, z2 + 1)[0]
                        ctx["grp"].append((b[p + 6:z2].decode("latin-1"), np.frombuffer(b, "<u2", k, z2 + 3).astype(int)))
                    p += l2
            o += ln
    walk(0, len(b), None)
    return mats, objs


def _resample(P, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]
    t = np.linspace(0, d[-1], int(d[-1] / step) + 2)
    return np.stack([np.interp(t, d, P[:, i]) for i in range(P.shape[1])], 1)


def _subdivide(T, fm, tree, lmax=6.0):
    """Coupe en 4 / 2 les grands triangles proches de la route (memes milieux sur les aretes communes), pour qu'ils puissent plier."""
    done, dfm = [], []
    while len(T):
        e = np.linalg.norm(np.roll(T[:, :, :2], -1, axis=1) - T[:, :, :2], axis=2)
        d, _ = tree.query(T[:, :, :2].mean(1))
        big = (e.max(1) > lmax) & (d - e.max(1) < BEND_OUT)
        done.append(T[~big])
        dfm.append(fm[~big])
        T, fm, e = T[big], fm[big], e[big]
        if not len(T):
            break
        k = e.argmax(1)                                   # on coupe l'arete la plus longue
        r = np.arange(len(T))
        a, b, c = T[r, k], T[r, (k + 1) % 3], T[r, (k + 2) % 3]
        m = (a + b) / 2
        T = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
        fm = np.concatenate([fm, fm])
    return np.concatenate(done), np.concatenate(dfm)


def _outside_pieces(f, V, UV, mask):
    """Partie d'un triangle (indices f dans V/UV) situee HORS du masque, re-triangulee. Altitude et UV interpoles (barycentriques).
    -> liste de (V, UV, F locaux) ; l'orientation des triangles d'origine est conservee."""
    import mapbox_earcut as earcut
    A, B, C = V[f[0]], V[f[1]], V[f[2]]
    uA, uB, uC = UV[f[0]], UV[f[1]], UV[f[2]]
    tri = Polygon([A[:2], B[:2], C[:2]])
    if not tri.is_valid or tri.area < 1e-9:
        return []
    ab, ac = B[:2] - A[:2], C[:2] - A[:2]
    orient = 1.0 if (ab[0] * ac[1] - ab[1] * ac[0]) > 0 else -1.0
    rest = tri.difference(mask)
    if rest.is_empty:
        return []
    geoms = list(rest.geoms) if hasattr(rest, "geoms") else [rest]
    M = np.array([[B[0] - A[0], C[0] - A[0]], [B[1] - A[1], C[1] - A[1]]])
    Minv = np.linalg.inv(M)
    out = []
    for g in geoms:
        if g.geom_type != "Polygon" or g.area < 1e-4:
            continue
        rings = [np.array(g.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in g.interiors]
        pts = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = earcut.triangulate_float64(pts, ends).reshape(-1, 3).astype(np.int64)
        if not len(idx):
            continue
        lam = (Minv @ (pts - A[:2]).T).T                                    # coordonnees barycentriques (l1 sur B, l2 sur C)
        l1, l2 = lam[:, 0:1], lam[:, 1:2]
        zz = A[2] + l1[:, 0] * (B[2] - A[2]) + l2[:, 0] * (C[2] - A[2])
        uv = uA + l1 * (uB - uA) + l2 * (uC - uA)
        W = np.column_stack([pts[:, 0], pts[:, 1], zz])
        t = W[idx]
        e1, e2 = t[:, 1, :2] - t[:, 0, :2], t[:, 2, :2] - t[:, 0, :2]
        sg = np.sign(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        flip = sg * orient < 0
        idx[flip] = idx[flip][:, [0, 2, 1]]
        out.append((W, uv, idx))
    return out


class Gare:
    def __init__(self, R, ox, oy, rot_deg=0.0, gare_xy=None, rb=None):
        """R : route (x, y, z, km) ; gare_xy : position REELLE de la gare (meme repere que R). Sortie dans le repere tuile (origine = R[0])."""
        R = np.asarray(R, float)
        d = np.cumsum(np.r_[0, np.hypot(*np.diff(R[:, :2], axis=0).T)])
        iq = 0
        self.qm = np.array(Q_M, float)
        if rb is not None:
            # CALAGE SUR LE ROND-POINT OSM : le centre du rond-point du modele est pose sur celui d'OSM (rb = x, y, rayon, repere de R),
            # et la route du modele part dans la direction de la route de la carte qui quitte ce rond-point.
            c = np.array(rb[:2], float)
            cand = np.where(d < 1800.0)[0]
            iq = int(cand[np.argmin(np.hypot(R[cand, 0] - c[0], R[cand, 1] - c[1]))])
            # la route du modele part du rond-point VERS LA GARE : c'est-a-dire en arriere sur la route de la carte (d'ou l'on vient),
            # sinon vers le point de la gare si le rond-point est au tout debut de la route.
            back = [k for k in range(iq, -1, -1) if math.hypot(R[k, 0] - c[0], R[k, 1] - c[1]) >= float(rb[2]) + 45.0]
            if back:
                h = R[back[0], :2] - c
            elif gare_xy is not None:
                h = np.array(gare_xy, float) - c
            else:
                far = [k for k in range(iq, len(R)) if math.hypot(R[k, 0] - c[0], R[k, 1] - c[1]) >= float(rb[2]) + 45.0]
                h = c - R[far[0], :2] if far else np.array([0.0, 1.0])
            origin = c
            self.qm = np.array(RB_M, float)
            ref = R[iq, :2]
        else:
            if gare_xy is not None:                              # point de la route juste en face de la gare (dans les 800 premiers m)
                cand = np.where(d < 800.0)[0]
                iq = int(cand[np.argmin(np.hypot(R[cand, 0] - gare_xy[0], R[cand, 1] - gare_xy[1]))])
            j = int(np.searchsorted(d, d[iq] + 120.0))
            j = min(max(j, iq + 1), len(R) - 1)
            h = R[j, :2] - R[iq, :2]
            origin = R[iq, :2]
            ref = R[iq, :2]
        h = h / max(np.hypot(*h), 1e-9)
        a = math.radians(rot_deg)
        h = np.array([h[0] * math.cos(a) - h[1] * math.sin(a), h[0] * math.sin(a) + h[1] * math.cos(a)])
        self.h, self.r = h, np.array([h[1], -h[0]])              # avant (sens de la route), droite
        # le modele de l'editeur est en miroir nord-sud : sa gare est a DROITE de sa route. Si la vraie gare est a GAUCHE de la route de la
        # carte, on retourne le modele (et l'ordre des sommets des triangles, pour que les faces restent visibles).
        self.mirror = False
        if gare_xy is not None:
            cross = h[0] * (gare_xy[1] - origin[1]) - h[1] * (gare_xy[0] - origin[0])
            self.mirror = bool(cross > 0)
        self.sg = -1.0 if self.mirror else 1.0
        self.f_m = np.array(F_M, float) / math.hypot(*F_M)
        self.s_m = np.array([self.f_m[1], -self.f_m[0]])
        self.Qw = origin - R[0, :2]
        self.iq = iq
        self.z0 = float(R[iq, 2])
        self.tmin = None                                         # altitude la plus basse du sol genere retire sous la gare
        self.objs, self.mats = [], []
        for f in sorted(glob.glob(os.path.join(DIR, "part_*.3ds"))):
            ms, os_ = read3ds(f)
            for o in os_:
                if o["V"] is None or o["F"] is None:
                    continue
                self.objs.append(o)
        # moitie du modele qui n'existe pas en vrai (cote fleuve) : retiree. Dans le modele, la gare est a l'EST de la route (x > ~5404) ;
        # a l'ouest (champ vert + structure ronde) il n'y a que l'Ikopa et la digue.
        for o in self.objs:
            c_ = o["V"][o["F"]].mean(1)
            o["keep"] = ~((c_[:, 0] < CUT_X) & (c_[:, 1] > CUT_Y))
        allv = np.vstack([o["V"] for o in self.objs])
        near = (np.hypot(allv[:, 0] - self.qm[0], allv[:, 1] - self.qm[1]) < 30) & (allv[:, 2] > 693.0) & (allv[:, 2] < 695.5)
        zA = float(np.median(allv[near, 2])) if near.any() else RB_Z
        self.dz = self.z0 - zA
        self.edge_bottom = None
        self._anchor(R, allv)
        self._weld()

    # modele -> tuile
    def xy(self, p):
        p = np.asarray(p, float)
        u, v = p[..., 0] - self.qm[0], p[..., 1] - self.qm[1]
        a_ = (u * self.s_m[0] + v * self.s_m[1]) * self.sg      # distance a droite de l'axe de la route (miroir : a gauche)
        b_ = u * self.f_m[0] + v * self.f_m[1]                  # distance le long de la route
        return np.stack([self.Qw[0] + a_ * self.r[0] + b_ * self.h[0], self.Qw[1] + a_ * self.r[1] + b_ * self.h[1]], -1)

    # tuile -> modele
    def inv(self, q):
        q = np.asarray(q, float)
        wx, wy = q[..., 0] - self.Qw[0], q[..., 1] - self.Qw[1]
        a_ = (wx * self.r[0] + wy * self.r[1]) * self.sg
        b_ = wx * self.h[0] + wy * self.h[1]
        return np.stack([self.qm[0] + a_ * self.s_m[0] + b_ * self.f_m[0], self.qm[1] + a_ * self.s_m[1] + b_ * self.f_m[1]], -1)

    # ------------------------------------------------------------------ soudure sur la route de la carte
    def _anchor(self, R, allv):
        """Pour chaque point de l'axe de la route DU MODELE : decalage (x, y, z) vers la route DE LA CARTE."""
        ax = _resample(np.array(AXIS_M, float), 4.0)
        rl = _resample(np.c_[R[:, 0] - R[0, 0], R[:, 1] - R[0, 1], R[:, 2]], 2.0)
        self.route = rl
        from scipy.spatial import cKDTree
        tr, tv = cKDTree(rl[:, :2]), cKDTree(allv[:, :2])
        P = self.xy(ax)
        d, j = tr.query(P)
        zm = np.array([np.median([allv[i, 2] for i in tv.query_ball_point(q, 8.0) if 690 < allv[i, 2] < 697] or [RB_Z]) for q in ax])
        delta = np.c_[rl[j, :2] - P, rl[j, 2] - (zm + self.dz)]
        ok = d < 20.0                                           # au-dela, ce n'est pas la meme route : on ne tord rien
        if ok.any():
            k = np.arange(len(ax))
            delta = np.stack([np.interp(k, k[ok], delta[ok, i]) for i in range(3)], 1)
            pad = np.pad(delta, ((4, 4), (0, 0)), mode="edge")
            delta = np.stack([np.convolve(pad[:, i], np.ones(9) / 9, "valid") for i in range(3)], 1)
        else:
            delta[:] = 0
            print("gare : la route de la carte ne passe pas devant le modele, pas de soudure", flush=True)
        self.axis, self.delta, self.atree = ax, delta, cKDTree(ax)
        print(f"gare : soudure sur la route, {int(ok.sum())}/{len(ax)} points, ecart corrige max {np.abs(delta[:, :2]).max():.1f} m", flush=True)

    def warp(self, V):
        """Modele (N x 3) -> carte. Rigide loin de la route (batiments intacts), plie sur la route de la carte pres d'elle."""
        V = np.asarray(V, float)
        d, j = self.atree.query(V[:, :2])
        w = np.clip((BEND_OUT - d) / (BEND_OUT - BEND_IN), 0.0, 1.0)
        out = np.c_[self.xy(V[:, :2]), V[:, 2] + self.dz]
        return out + self.delta[j] * w[:, None]

    def _weld(self):
        """Deforme le modele, puis decoupe exactement ce qui recouvre la chaussee de la carte (la route du generateur gagne toujours)."""
        corr = LineString(self.route[:, :2]).buffer(ROAD_HALF, cap_style=2)
        shapely.prepare(corr)
        self.parts, ground = [], []
        from scipy.spatial import cKDTree
        fine = _resample(self.route, 0.25)
        fine_tree = cKDTree(fine[:, :2])
        low = self.z0 - 9.4
        for o in self.objs:
            if o["name"].endswith(("gnd010", "mat010")) or not o["grp"]:
                continue
            fm = np.zeros(len(o["F"]), int)
            names = []
            for gi, (mn, idx) in enumerate(o["grp"]):
                names.append(mn)
                fm[idx] = gi
            F, fm = o["F"][o["keep"]], fm[o["keep"]]
            if not len(F):
                continue
            T = np.concatenate([o["V"][F], o["UV"][F]], axis=2)          # M x 3 sommets x (x, y, z, u, v)
            T, fm = _subdivide(T, fm, self.atree)
            P = T[:, :, :3].reshape(-1, 3).copy()
            skirt = P[:, 2] < 678
            W = self.warp(P)
            W[skirt, 2] = low
            V, UV = W, T[:, :, 3:].reshape(-1, 2)
            F = np.arange(len(V)).reshape(-1, 3)
            tri = V[F]
            e1, e2 = tri[:, 1, :2] - tri[:, 0, :2], tri[:, 2, :2] - tri[:, 0, :2]
            area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
            polys = shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1))
            hit = shapely.intersects(corr, polys)
            drop = np.zeros(len(F), bool)
            newV, newUV, newF, newfm = [], [], [], []
            base = len(V)
            zr = self.route[:, 2]
            for k in np.where(hit)[0]:
                c = tri[k].mean(0)
                road_z = zr[np.argmin(np.hypot(self.route[:, 0] - c[0], self.route[:, 1] - c[1]))]
                if tri[k][:, 2].min() > road_z + 4.5:                    # auvent / pont au-dessus de la route : garde
                    continue
                drop[k] = True
                if area[k] < 0.05:                                       # mur en travers de la chaussee : retire
                    continue
                for pv, puv, pf in _outside_pieces(F[k], V, UV, corr):
                    newF.append(pf + base)
                    newV.append(pv)
                    newUV.append(puv)
                    newfm += [fm[k]] * len(pf)
                    base += len(pv)
            F, fm = F[~drop], fm[~drop]
            if newF:
                V, UV = np.vstack([V] + newV), np.vstack([UV] + newUV)
                F, fm = np.vstack([F] + newF), np.concatenate([fm, newfm]).astype(int)
            if not len(F):
                continue
            # accotement au niveau exact de la chaussee (aucune marche), raccord progressif sur 4 m
            dist, j = fine_tree.query(V[:, :2])
            gap = fine[j, 2] - V[:, 2]
            w = np.clip((ROAD_HALF + 4.0 - dist) / 3.9, 0.0, 1.0) * (np.abs(gap) < 1.2)
            V[:, 2] += gap * w
            used, inv = np.unique(F.ravel(), return_inverse=True)
            V, UV, F = V[used], UV[used], inv.reshape(-1, 3)
            # sommets identiques fusionnes (limite de 65000 sommets par objet)
            _, first, back = np.unique(np.round(np.c_[V, UV], 4), axis=0, return_index=True, return_inverse=True)
            V, UV, F = V[first], UV[first], back.reshape(-1)[F]
            self.parts.append((o["name"], V, UV, F, fm, names))
            g = V[F]
            g = g[g[:, :, 2].min(1) >= 678 + self.dz]
            pg = shapely.polygons(np.concatenate([g[:, :, :2], g[:, :1, :2]], axis=1))
            ground.extend(pg[shapely.area(pg) > 0.5])
        cover = shapely.union_all(shapely.buffer(np.array(ground, dtype=object), 0.15, join_style="mitre"))
        geoms = getattr(cover, "geoms", [cover])
        cover = shapely.union_all([Polygon(g.exterior, [r for r in g.interiors if Polygon(r).area > 4.0]) for g in geoms])   # seuls les tout petits trous sont bouches
        self.mask_poly = shapely.buffer(cover, -0.12, join_style="mitre").difference(corr)
        shapely.prepare(self.mask_poly)

    def inside(self, x, y, margin=1.5):
        x = np.asarray(x, float)
        return shapely.contains_xy(self.mask_poly, x.ravel(), np.asarray(y, float).ravel()).reshape(x.shape)

    def clip_tile(self, data, dx, dy):
        """Coupe le sol genere exactement au contour de la gare. La chaussee de la carte n'est jamais touchee."""
        mt = shapely.affinity.translate(self.mask_poly, -dx, -dy)
        shapely.prepare(mt)
        xmin, ymin, xmax, ymax = mt.bounds
        n = 0
        for mat, d in data.items():
            if not isinstance(d, dict) or "f" not in d or "v" not in d:
                continue
            V = np.array(d["v"], float).reshape(-1, 3)
            F = np.array(d["f"], int).reshape(-1, 3)
            if not len(F):
                continue
            tri = V[F]
            ci = np.where((tri[:, :, 0].max(1) >= xmin) & (tri[:, :, 0].min(1) <= xmax)
                          & (tri[:, :, 1].max(1) >= ymin) & (tri[:, :, 1].min(1) <= ymax))[0]
            if not len(ci):
                continue
            drop = np.zeros(len(F), bool)
            if d.get("kind") != "GND":
                c = tri[ci].mean(1)
                drop[ci] = shapely.contains_xy(mt, c[:, 0], c[:, 1])
                if drop.any():
                    d["f"] = F[~drop].ravel().tolist()
                    n += int(drop.sum())
                continue
            UV = np.array(d["uv"], float).reshape(-1, 2)
            xy = tri[ci][:, :, :2]
            polys = shapely.polygons(np.concatenate([xy, xy[:, :1]], axis=1))
            hit = shapely.intersects(mt, polys)
            if not hit.any():
                continue
            full = shapely.contains(mt, polys)
            drop[ci[hit]] = True
            newV, newUV, newF = [], [], []
            base = len(V)
            for k in ci[hit & ~full]:
                for pv, puv, pf in _outside_pieces(F[k], V, UV, mt):
                    newF.append(pf + base)
                    newV.append(pv)
                    newUV.append(puv)
                    base += len(pv)
            keep = F[~drop]
            if newF:
                V, UV = np.vstack([V] + newV), np.vstack([UV] + newUV)
                keep = np.vstack([keep] + newF)
            zz = tri[ci[full]][:, :, 2]
            if len(zz):
                self.tmin = float(zz.min()) if self.tmin is None else min(self.tmin, float(zz.min()))
            d["v"] = np.round(V, 4).ravel().tolist()
            d["uv"] = np.round(UV, 5).ravel().tolist()
            d["f"] = keep.astype(int).ravel().tolist()
            n += int(hit.sum())
        return n

    def objects(self):
        """-> liste (nom, V, UV, F, fm, mats) pour write3ds, et liste des textures (nom de matiere -> fichier source)."""
        out, tex = [], {}
        # fond de la jupe : 9 m sous la route, ou 2 m sous le sol genere le plus bas retire sous la gare (la plate-forme ne flotte plus au-dessus du relief)
        bottom = self.z0 - 9.4
        if self.tmin is not None:
            bottom = min(bottom, self.tmin - 2.0)
        for name, V, UV, F, fm, mns in self.parts:
            V, F = V.copy(), F.copy()
            isk = V[:, 2] <= self.z0 - 9.3
            V[isk, 2] = bottom
            if self.mirror:
                F = F[:, ::-1].copy()
            names = [PREFIX + m for m in mns]
            for m in mns:
                tex[PREFIX + m] = os.path.join(DIR, m + ".png")
            # murs de la jupe : la photo y etait etiree en bandes verticales multicolores ; chaque face prend la couleur du bord haut
            sk = isk[F].any(1)
            k = int(sk.sum())
            if k and len(V) + 3 * k < 65000:
                idx = np.where(sk)[0]
                Fs = F[idx]
                top = Fs[np.arange(k), np.argmax(V[Fs, 2], 1)]
                newV = V[Fs.ravel()]
                newUV = np.repeat(UV[top], 3, axis=0)
                F[idx] = len(V) + np.arange(3 * k).reshape(k, 3)
                V = np.vstack([V, newV])
                UV = np.vstack([UV, newUV])
            out.append((name, V, UV, F, fm, names))
        try:
            veh = self.vehicles()
        except Exception as e:  # noqa
            print("vehicules de la gare ignores :", e, flush=True)
            veh = None
        if veh is not None:
            out.append(("_nocol_gare_vehicules", *veh, [PREFIX + "props_pal"]))
            tex[PREFIX + "props_pal"] = os.path.join(os.path.dirname(DIR), "props", "palette.png")
            off = np.cumsum([0] + [len(b[0]) for b in self.boxes])
            bF = np.vstack([b[2] + off[i] for i, b in enumerate(self.boxes)])
            out.append(("solid_gare_vehicules", np.vstack([b[0] for b in self.boxes]), np.vstack([b[1] for b in self.boxes]),
                        bF, np.zeros(len(bF), int), [PREFIX + "props_pal"]))
        return out, tex

    def vehicles(self, seed=11):
        """Sprinters (surtout), Iveco et voitures garees en rangees dans la cour (visuel seul, SANS collision). -> (V, UV, F, fm) ou None."""
        sys_path = os.path.dirname(os.path.abspath(__file__))
        import sys
        if sys_path not in sys.path:
            sys.path.insert(0, sys_path)
        import props as pr
        if not pr.available():
            return None
        rng = np.random.default_rng(seed)
        allv = np.vstack([o["V"] for o in self.objs])
        ground = allv[(allv[:, 2] > 690.0) & (allv[:, 2] < 692.5)][:, :2]
        high = allv[allv[:, 2] > 694.5][:, :2]
        from scipy.spatial import cKDTree
        tg, th = cKDTree(ground), cKDTree(high) if len(high) else None
        Vs, Us, Fs = [], [], []
        self.boxes = []
        n = 0
        for yy in np.arange(176.0, 300.0, 9.0):                       # rangees dans le sens de la route du modele (nord), nez vers le nord
            for xx in np.arange(5468.0, 5664.0, 4.2):
                x, y = xx + rng.uniform(-0.4, 0.4), yy + rng.uniform(-0.8, 0.8)
                if np.hypot(x - SPAWN[0], y - SPAWN[1]) < 20.0 or (abs(y - SPAWN[1]) < 7.0 and x < SPAWN[0] + 3):
                    continue
                if rng.random() > 0.22:                                 # laisse des vides : les cars partent et arrivent
                    continue
                if tg.query([x, y])[0] > 9.0 or (th is not None and th.query([x, y])[0] < 5.5):
                    continue
                nm = rng.choice(["sprinter_2019", "sprinter_2019", "sprinter_2019", "sprinter_2019", "iveco", "voiture_panne", "renault4"])
                ang_m = math.pi / 2 + rng.normal(0, 0.05) + (math.pi if rng.random() < 0.15 else 0.0)
                q = self.xy(np.array([x, y]))
                d = self.xy(np.array([x + math.cos(ang_m), y + math.sin(ang_m)])) - q
                V, UV, F = pr.place(nm, float(q[0]), float(q[1]), SPAWN_Z + self.dz, math.atan2(d[1], d[0]))
                Fs.append(F + sum(len(v) for v in Vs))
                Vs.append(V)
                Us.append(UV)
                self.boxes.append(pr.col_box(nm, float(q[0]), float(q[1]), SPAWN_Z + self.dz, math.atan2(d[1], d[0])))
                n += 1
        if not Vs:
            return None
        print(f"gare routiere : {n} vehicules gares", flush=True)
        F = np.vstack(Fs)
        return np.vstack(Vs), np.vstack(Us), F, np.zeros(len(F), int)

    def spawn(self):
        """-> (x, y_haut, z_jeu, cap) du point de depart dans la cour ; repere jeu : x, z = -nord, cap 0 = vers +z."""
        q = self.xy(SPAWN)
        d = self.xy((SPAWN[0] + SPAWN_DIR[0], SPAWN[1] + SPAWN_DIR[1])) - q
        cap = math.degrees(math.atan2(d[0], -d[1]))
        return float(q[0]), float(SPAWN_Z + self.dz + 0.5), float(-q[1]), cap
