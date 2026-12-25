"""Gare routiere Parkazy (Antananarivo) GENEREE PAR CODE, collee a la route de la carte.

Avant : un modele 3D decoupe (assets/gare) etait pose en bloc sur la carte. Sa route ne coincidait jamais avec la route OSM generee
(chaussee coupee, marches, trous), et il effacait la route sous lui.
Maintenant : la gare est construite A PARTIR DE LA ROUTE DE LA CARTE (route.csv) :
- la chaussee principale n'est JAMAIS retiree ni modifiee ; les trottoirs et les aprons d'entree partent exactement des sommets du bord
  de chaussee (meme station, meme hauteur) : aucune fente, aucune marche ;
- la cour est plane, a la hauteur de la route (suit son profil en long), entouree de murs pleins (collision), avec deux portails ;
- le sol, les maisons et les arbres generes dans l'emprise de la gare sont retires, une jupe de beton cache la coupure ;
- tout est en geometrie du generateur (memes matieres : road_main, road_beton, trottoir, murs, tole...) : memes textures que le reste.

Repere de sortie : celui des tuiles (x est, y nord, z altitude), origine au point 0 de la route.
Repere de la gare : u = le long de la route (sens de marche), v = vers la gare (cote gauche ou droit de la route), z = altitude."""
import math
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

import extras as ex3d

ROAD_HALF = 4.2          # demi-chaussee (= make_geometry.ROAD_HALF)
KERB = 0.15              # hauteur du trottoir / de la cour au-dessus de la chaussee
SIDEWALK = 5.5           # largeur du trottoir devant la gare
GATE_W = 18.0            # largeur des portails
FLARE = 14.0             # demi-largeur de l'apron d'entree au bord de la route
DEPTH = 100.0            # profondeur de la cour (de la rue au mur du fond)
MIN_ST = 24              # stations minimum (~120 m) : en dessous, les portails et les allees se chevauchent
STEP_MAX_DEV = 3.0       # ecart maximal de la route a sa corde sur l'emprise de la gare
PREFIX = "gare_"

# type de maillage par matiere (memes categories que make_geometry / export_rsmg)
KIND = {"road_main": "GND", "road_beton": "GND", "trottoir": "GND", "ligne": "DETAIL",
        "wall_white": "SOLID", "wall_ochre": "SOLID", "wall_pink": "SOLID", "wall_green": "SOLID", "wall_brick": "SOLID",
        "roof_tin": "SOLID", "roof_tin_red": "SOLID", "roof_tin_blue": "SOLID", "beton": "SOLID", "pole": "SOLID", "bois": "SOLID",
        "props_pal#col": "SOLID"}
BOOTH_WALLS = ["wall_green", "wall_ochre", "wall_pink", "wall_white", "wall_brick"]
BOOTH_ROOFS = ["roof_tin", "roof_tin_red", "roof_tin_blue"]


def available():
    return True


class _Mesh:
    """Accumulateur de maillages par matiere."""

    def __init__(self):
        self.d = {}

    def add(self, mat, V, UV, F):
        V = np.asarray(V, float).reshape(-1, 3)
        F = np.asarray(F, np.int64).reshape(-1, 3)
        if not len(F):
            return
        UV = np.asarray(UV, float).reshape(-1, 2)
        self.d.setdefault(mat, []).append((V, UV, F))

    def box(self, mat, cx, cy, z0, ang, ha, hb, h, tile=2.0, bottom=False):
        self.add(mat, *ex3d.box(cx, cy, z0, ang, ha, hb, h, tile, bottom))

    def cyl(self, mat, x, y, z0, h, r0, r1=None, seg=8):
        self.add(mat, *ex3d.cylinder(x, y, z0, h, r0, r1 if r1 is not None else r0, seg))

    def merged(self, mat):
        parts = self.d.get(mat, [])
        if not parts:
            return None
        off = np.cumsum([0] + [len(p[0]) for p in parts])
        return (np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts]),
                np.vstack([p[2] + off[i] for i, p in enumerate(parts)]))


def _up(V, F):
    """Oriente les triangles pour que leur normale regarde vers le haut (sols)."""
    tri = V[F]
    nz = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    F = F.copy()
    F[nz < 0] = F[nz < 0][:, [0, 2, 1]]
    return F


class Gare:
    def __init__(self, R, ox, oy, rot_deg=0.0, gare_xy=None, rb=None):
        """R : route (x, y, z, km) en coordonnees absolues ; gare_xy = position reelle de la gare ; rb = (x, y, rayon) du rond-point OSM voisin.
        Leve une exception si la route ne permet pas de poser la gare (l'export continue alors sans gare)."""
        R = np.asarray(R, float)
        n = len(R)
        if n < 20:
            raise RuntimeError("route trop courte pour la gare")
        o = R[0, :2].copy()
        self.o = o
        Rl = R[:, :2] - o                                                  # repere de sortie
        self.Rl, self.Rz = Rl, R[:, 2].copy()
        T = np.gradient(Rl, axis=0)
        T /= np.maximum(np.hypot(T[:, 0], T[:, 1]), 1e-9)[:, None]
        self.NL = np.column_stack([-T[:, 1], T[:, 0]])                     # normale gauche (comme make_geometry.N)
        d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Rl, axis=0).T))])
        self.d = d
        self.rb = None
        iq = 0
        i_lo, i_hi = 1, n - 2
        clear = 60.0
        before = after = None
        if rb is not None:
            c = np.array(rb[:2], float) - o
            rr = float(rb[2])
            self.rb = (c, rr)
            dist = np.hypot(Rl[:, 0] - c[0], Rl[:, 1] - c[1])
            cand = np.where(d < 2500.0)[0]
            iq = int(cand[np.argmin(dist[cand])])
            clear = rr + 55.0
            bk = [k for k in range(iq, -1, -1) if dist[k] >= clear]
            fw = [k for k in range(iq, n) if dist[k] >= clear]
            before = bk[0] if bk else None                                  # derniere station avant le rond-point, hors de son emprise
            after = fw[0] if fw else None
        self.iq = iq
        win = None
        if rb is None:
            win = self._window(1, min(n - 2, int(450.0 / max(d[-1] / (n - 1), 1e-6))))
        else:
            wb = self._window(1, before) if before is not None and before > 12 else None
            if wb is not None and wb[1] - wb[0] >= MIN_ST:
                win = wb
            else:
                wa = self._window(after, min(n - 2, after + 110)) if after is not None else None
                cands = [w for w in (wb, wa) if w is not None]
                win = max(cands, key=lambda w: w[1] - w[0]) if cands else None
        if win is None or win[1] - win[0] < MIN_ST:
            raise RuntimeError("pas assez de route droite pour poser la gare")
        self.ia, self.ib = win
        ia, ib = win
        self.imid = (ia + ib) // 2
        # ---- repere de la gare : u le long de la corde, v vers le cote de la gare
        e_u = Rl[ib] - Rl[ia]
        L = float(np.hypot(*e_u))
        e_u /= L
        e_l = np.array([-e_u[1], e_u[0]])
        side = 1.0
        if gare_xy is not None:
            g = np.array(gare_xy, float) - o
            lat = float(np.dot(g - Rl[self.imid], e_l))
            if abs(lat) > 25.0:
                side = 1.0 if lat > 0 else -1.0
        if abs(((rot_deg % 360.0) + 360.0) % 360.0 - 180.0) < 90.0:      # GARE_ROT ~ 180 : gare de l'autre cote
            side = -side
        self.side = side
        self.mirror = side < 0                                              # (compat : affichage dans export_rsmg)
        self.dz = 0.0
        self.O = Rl[ia].copy()
        self.eu = e_u
        self.ev = e_l * side
        self.L = L
        sl = slice(ia, ib + 1)
        P = Rl[sl] - self.O
        self.su = P @ self.eu                                               # u de chaque station
        self.sv = P @ self.ev                                               # v de l'axe de la route a chaque station
        self.sz = self._smooth(self.Rz[sl])
        self.h = e_u                                                        # (compat) sens de la route
        self.V0 = float(self.sv.max()) + ROAD_HALF + SIDEWALK               # ligne du mur de facade
        self.D = DEPTH
        gA = max(24.0, 0.17 * L)
        self.gates = [gA, L - gA]
        self.tmin = None
        self.edge_pts = []                                                  # points du terrain coupe (repere de sortie)
        self._build_geometry()

    # ------------------------------------------------------------------ choix de l'emprise
    def _window(self, lo, hi):
        """Plus long troncon DROIT [ia, ib] (>= 22 stations si possible, <= 48) de la route entre les stations lo et hi, le plus pres de hi."""
        Rl = self.Rl
        if lo is None or hi is None or hi - lo < MIN_ST:
            return None
        best = None
        for max_dev, ln in [(d_, l_) for d_ in (STEP_MAX_DEV, 7.0) for l_ in range(48, MIN_ST - 1, -2)]:
            for k in range(0, max(hi - lo - ln, 0) + 1, 2):
                ib = hi - k
                ia = ib - ln
                if ia < lo:
                    break
                a, b = Rl[ia], Rl[ib]
                ch = b - a
                nn = float(np.hypot(*ch))
                if nn < 10:
                    continue
                dev = np.abs((Rl[ia:ib + 1] - a) @ np.array([-ch[1], ch[0]]) / nn).max()
                if dev <= max_dev:
                    best = (ia, ib)
                    break
            if best is not None:
                break
        return best

    @staticmethod
    def _smooth(z, k=5):
        if len(z) < k:
            return z.copy()
        pad = np.pad(z, k // 2, mode="edge")
        return np.convolve(pad, np.ones(k) / k, mode="valid")

    # ------------------------------------------------------------------ outils de repere
    def xy(self, u, v):
        u = np.asarray(u, float)
        v = np.asarray(v, float)
        return np.stack([self.O[0] + self.eu[0] * u + self.ev[0] * v, self.O[1] + self.eu[1] * u + self.ev[1] * v], -1)

    def zl(self, u):
        """Altitude de la cour (profil en long de la route + trottoir)."""
        return np.interp(np.asarray(u, float), self.su, self.sz) + KERB

    def ang_u(self):
        return math.atan2(self.eu[1], self.eu[0])

    def ang_v(self, sgn=1.0):
        return math.atan2(self.ev[1] * sgn, self.ev[0] * sgn)

    # ------------------------------------------------------------------ geometrie
    def _build_geometry(self):
        M = _Mesh()
        self.M = M
        L, V0, D = self.L, self.V0, self.D
        gA, gB = self.gates
        gM = 0.5 * (gA + gB)
        self.bays = []                                                      # (u, v, direction vers le nez +1/-1 en v) pour les vehicules
        self.layout = {"L1": (0.0, 9.0), "R1": (9.0, 20.0), "R2": (20.0, 31.0), "L2": (31.0, 40.0),
                       "R3": (40.0, 51.0), "R4": (51.0, 62.0), "L3": (62.0, 71.0), "PED": (71.0, D)}
        ly = self.layout

        def slab(mat, u0, u1, v0, v1, uvf, zoff=0.0, maxu=10.0):
            if u1 - u0 < 1e-3 or v1 - v0 < 1e-3:
                return
            nu = max(1, int(math.ceil((u1 - u0) / maxu)))
            us = np.linspace(u0, u1, nu + 1)
            us = np.union1d(us, self.su[(self.su > u0) & (self.su < u1)])
            nu = len(us) - 1
            V, UV = [], []
            for u in us:
                for v in (v0, v1):
                    p = self.xy(u, v)
                    V.append([p[0], p[1], float(self.zl(u)) + zoff])
                    UV.append(uvf(u, v))
            F = []
            for i in range(nu):
                a, b, c, d_ = 2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2
                F += [[a, b, c], [a, c, d_]]
            V = np.array(V)
            M.add(mat, V, UV, _up(V, np.array(F)))

        # materiaux de sol : asphalte (allees, memes textures que la route), dalles de beton (places de bus), trottoir (zone voyageurs)
        def uv_aisle_u(vb):             # allee le long de u : travers = v (8,4 m par texture), longueur = u (28 m)
            return lambda u, v: ((v - vb) / 8.4, u / 28.0)

        def uv_aisle_v(ub):             # allee le long de v
            return lambda u, v: ((u - ub) / 8.4, v / 28.0)

        def uv_world(tile):
            return lambda u, v: (u / tile, v / tile)

        W = lambda k: (V0 + ly[k][0], V0 + ly[k][1])  # noqa
        # allees longitudinales L1, L2, L3 sur toute la longueur
        for k in ("L1", "L2", "L3"):
            a, b = W(k)
            slab("road_main", 0.0, L, a, b, uv_aisle_u(a))
        # connecteurs (le long de v) entre les allees : aux deux portails et au milieu
        conn_w = 5.0
        for gu in (gA, gM, gB):
            for k0, k1 in (("L1", "R2"), ("L2", "R4")):
                a = V0 + ly[k0][1] if k0 == "L1" else V0 + ly["L2"][1]
                b = V0 + ly[k1][1]
                slab("road_main", gu - conn_w, gu + conn_w, a, b, uv_aisle_v(gu - conn_w))
        # blocs de places de bus entre les connecteurs
        edges = [0.0, gA - conn_w, gA + conn_w, gM - conn_w, gM + conn_w, gB - conn_w, gB + conn_w, L]
        blocks = [(edges[0], edges[1]), (edges[2], edges[3]), (edges[4], edges[5]), (edges[6], edges[7])]
        bay_w_target = 4.0
        self.block_bays = []
        for (b0, b1) in blocks:
            if b1 - b0 < 6.0:
                continue
            nb = max(1, int(round((b1 - b0) / bay_w_target)))
            bw = (b1 - b0) / nb
            for rows, (ka, kb) in ((("R1", "R2"), ("R1", "R2")), (("R3", "R4"), ("R3", "R4"))):
                va, vb_ = V0 + ly[ka][0], V0 + ly[kb][1]
                slab("road_beton", b0, b1, va, vb_, uv_world(6.0))
            for j in range(nb):
                uc = b0 + (j + 0.5) * bw
                self.bays.append((uc, V0 + 0.5 * (ly["R1"][0] + ly["R1"][1]), -1))     # R1 : nez vers L1 (v decroissant)
                self.bays.append((uc, V0 + 0.5 * (ly["R2"][0] + ly["R2"][1]), +1))     # R2 : nez vers L2 (v croissant)
                self.bays.append((uc, V0 + 0.5 * (ly["R3"][0] + ly["R3"][1]), -1))     # R3 : nez vers L2
                self.bays.append((uc, V0 + 0.5 * (ly["R4"][0] + ly["R4"][1]), +1))     # R4 : nez vers L3
            self.block_bays.append((b0, b1, nb, bw))
        # zone voyageurs (trottoir)
        a, b = W("PED")
        slab("trottoir", 0.0, L, a, b, uv_world(3.0))

        # ---- marquages (ruban de peinture 3,5 cm au-dessus du sol)
        def line_u(v, u0, u1, w=0.14):
            nu = max(1, int(math.ceil((u1 - u0) / 8.0)))
            us = np.linspace(u0, u1, nu + 1)
            V, F = [], []
            for u in us:
                for vv in (v - w / 2, v + w / 2):
                    p = self.xy(u, vv)
                    V.append([p[0], p[1], float(self.zl(u)) + 0.035])
            for i in range(nu):
                F += [[2 * i, 2 * i + 1, 2 * i + 3], [2 * i, 2 * i + 3, 2 * i + 2]]
            V = np.array(V)
            M.add("ligne", V, np.tile([0.5, 0.5], (len(V), 1)), _up(V, np.array(F)))

        def line_v(u, v0, v1, w=0.12):
            p = [self.xy(u - w / 2, v0), self.xy(u + w / 2, v0), self.xy(u + w / 2, v1), self.xy(u - w / 2, v1)]
            z = float(self.zl(u)) + 0.035
            V = np.array([[q[0], q[1], z] for q in p])
            M.add("ligne", V, np.tile([0.5, 0.5], (4, 1)), _up(V, np.array([[0, 1, 2], [0, 2, 3]])))

        for k in ("L1", "L2", "L3"):
            a, b = W(k)
            line_u(a, 0.0, L)
            line_u(b, 0.0, L)
        for (b0, b1, nb, bw) in self.block_bays:
            for j in range(nb + 1):
                u = b0 + j * bw
                for k0, k1 in (("R1", "R2"), ("R3", "R4")):
                    line_v(min(max(u, b0 + 0.06), b1 - 0.06), V0 + ly[k0][0], V0 + ly[k1][1])
        for gu in (gA, gM, gB):                                             # axe en pointilles des connecteurs
            for k0, k1 in (("L1", "R2"), ("L2", "R4")):
                a = V0 + ly[k0][1] if k0 == "L1" else V0 + ly["L2"][1]
                b = V0 + ly[k1][1]
                t = a + 1.0
                while t + 2.0 < b:
                    line_v(gu, t, t + 2.0, 0.12)
                    t += 5.0

        # ---- trottoirs, bordures et aprons d'entree : partent EXACTEMENT du bord de chaussee (station par station)
        ia, ib = self.ia, self.ib
        idx = np.arange(ia, ib + 1)
        E = self.Rl[idx] + self.NL[idx] * (self.side * ROAD_HALF)           # bord de chaussee cote gare (= sommets du maillage de route)
        zr = self.Rz[idx]                                                   # hauteur de la route a ce bord (make_geometry : ROADH)
        zy = self.zl(self.su)
        Fp = np.stack([self.xy(self.su[k], V0) for k in range(len(idx))])   # ligne du mur de facade
        gate_of = lambda u: min(abs(u - g) for g in self.gates) <= FLARE      # noqa
        mid_u = 0.5 * (self.su[:-1] + self.su[1:])
        is_gate = np.array([gate_of(u) for u in mid_u])
        S = self.d[idx]
        for k in range(len(idx) - 1):
            e0, e1, f0, f1 = E[k], E[k + 1], Fp[k], Fp[k + 1]
            if is_gate[k]:
                V = np.array([[e0[0], e0[1], zr[k]], [e1[0], e1[1], zr[k + 1]], [f1[0], f1[1], zy[k + 1]], [f0[0], f0[1], zy[k]]])
                w0, w1 = float(np.hypot(*(f0 - e0))), float(np.hypot(*(f1 - e1)))
                UV = np.array([[0, S[k] / 28.0], [0, S[k + 1] / 28.0], [w1 / 8.4, S[k + 1] / 28.0], [w0 / 8.4, S[k] / 28.0]])
                M.add("road_main", V, UV, _up(V, np.array([[0, 1, 2], [0, 2, 3]])))
            else:
                # dessus du trottoir (a hauteur de la cour) + face de bordure (de la chaussee jusqu'au trottoir)
                V = np.array([[e0[0], e0[1], zy[k]], [e1[0], e1[1], zy[k + 1]], [f1[0], f1[1], zy[k + 1]], [f0[0], f0[1], zy[k]]])
                UV = V[:, :2] / 3.0
                M.add("trottoir", V, UV, _up(V, np.array([[0, 1, 2], [0, 2, 3]])))
                V = np.array([[e0[0], e0[1], zr[k]], [e1[0], e1[1], zr[k + 1]], [e1[0], e1[1], zy[k + 1]], [e0[0], e0[1], zy[k]]])
                UV = np.array([[S[k] / 3.0, 0.0], [S[k + 1] / 3.0, 0.0], [S[k + 1] / 3.0, 0.05], [S[k] / 3.0, 0.05]])
                nrm = -self.side * self.NL[idx[k]]                                              # la face regarde vers la route
                Fk = np.array([[0, 1, 2], [0, 2, 3]])
                tri = V[Fk]
                nn_ = np.cross(tri[0, 1] - tri[0, 0], tri[0, 2] - tri[0, 0])
                if nn_[0] * nrm[0] + nn_[1] * nrm[1] < 0:
                    Fk = Fk[:, ::-1]
                M.add("trottoir", V, UV, Fk)
        # petits flancs triangulaires (coupe du trottoir) aux transitions trottoir / apron et aux deux bouts de l'emprise
        sw = ~is_gate
        flanks = []                                                          # (station, direction vers laquelle regarde le flanc)
        if sw[0]:
            flanks.append((0, -1))
        if sw[-1]:
            flanks.append((len(idx) - 1, +1))
        for j in range(1, len(idx) - 1):
            if sw[j - 1] and not sw[j]:
                flanks.append((j, +1))
            elif not sw[j - 1] and sw[j]:
                flanks.append((j, -1))
        for k, direction in flanks:
            V = np.array([[E[k][0], E[k][1], zr[k]], [E[k][0], E[k][1], zy[k]], [Fp[k][0], Fp[k][1], zy[k]]])
            Fk = np.array([[0, 1, 2]])
            nn_ = np.cross(V[1] - V[0], V[2] - V[0])
            if nn_[0] * self.eu[0] * direction + nn_[1] * self.eu[1] * direction < 0:
                Fk = Fk[:, ::-1]
            M.add("trottoir", V, np.tile([0.5, 0.02], (3, 1)), Fk)

        # ---- murs : facade basse, flancs et fond hauts ; piliers tous les ~6 m ; portails
        def wall(u0, v0, u1, v1, h, thick, mat, tile=3.0):
            ln = math.hypot(u1 - u0, v1 - v0)
            ns = max(1, int(math.ceil(ln / 6.0)))
            for s in range(ns):
                a0, b0_ = u0 + (u1 - u0) * s / ns, v0 + (v1 - v0) * s / ns
                a1, b1_ = u0 + (u1 - u0) * (s + 1) / ns, v0 + (v1 - v0) * (s + 1) / ns
                p, q = self.xy(a0, b0_), self.xy(a1, b1_)
                mu = 0.5 * (a0 + a1)
                z0 = float(self.zl(mu)) - 0.4
                ang = math.atan2(q[1] - p[1], q[0] - p[0])
                M.box(mat, 0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]), z0, ang, 0.5 * math.hypot(*(q - p)), thick / 2, h + 0.4, tile)

        def pillar(u, v, h, w=0.22):
            p = self.xy(u, v)
            M.box("beton", p[0], p[1], float(self.zl(u)) - 0.4, self.ang_u(), w, w, h + 0.4, 2.0)

        gw = GATE_W / 2.0
        front = [(0.0, gA - gw), (gA + gw, gB - gw), (gB + gw, L)]
        for (a, b) in front:
            if b - a > 0.5:
                wall(a, V0, b, V0, 1.3, 0.3, "wall_white")
                n = max(1, int((b - a) // 6.0))
                for j in range(n + 1):
                    pillar(a + (b - a) * j / n, V0, 1.6)
        wall(0.0, V0, 0.0, V0 + D, 2.5, 0.3, "wall_ochre")
        wall(L, V0, L, V0 + D, 2.5, 0.3, "wall_ochre")
        wall(0.0, V0 + D, L, V0 + D, 2.5, 0.3, "wall_white")
        for u in np.arange(0.0, L + 0.1, 6.0):
            pillar(float(u), V0 + D, 2.8)
        for v in np.arange(V0, V0 + D + 0.1, 6.0):
            pillar(0.0, float(v), 2.8)
            pillar(L, float(v), 2.8)
        # portails : deux piliers et un linteau (gabarit 4,2 m) au-dessus de chaque entree
        for g in self.gates:
            for s in (-1, 1):
                p = self.xy(g + s * (gw + 0.5), V0)
                M.box("beton", p[0], p[1], float(self.zl(g)) - 0.4, self.ang_u(), 0.55, 0.55, 5.4, 2.0)
            p = self.xy(g, V0)
            M.box("wall_ochre", p[0], p[1], float(self.zl(g)) + 4.2, self.ang_u(), gw + 1.05, 0.45, 1.1, 3.0)
            M.box("beton", p[0], p[1], float(self.zl(g)) + 5.3, self.ang_u(), gw + 1.25, 0.6, 0.18, 2.0)

        # ---- jupe de beton sous les murs (cache la coupure du sol) : sera descendue jusqu'au sol retire dans inject()
        self.skirt_edges = [((-0.15, V0), (-0.15, V0 + D + 0.15)), ((-0.15, V0 + D + 0.15), (L + 0.15, V0 + D + 0.15)),
                            ((L + 0.15, V0 + D + 0.15), (L + 0.15, V0))]

        # ---- zone voyageurs : guichets colores, grand batiment, abris, sanitaires, lampadaires
        rng = np.random.default_rng(42)
        vb = V0 + ly["PED"][0]
        au = self.ang_u()
        ped0, ped1 = vb, V0 + D
        # guichets (cabines des cooperatives) le long de la gare, face aux places
        nbooth = max(3, int((L - 40.0) // 9.0))
        u0 = 0.5 * (L - (nbooth - 1) * 9.0)
        for j in range(nbooth):
            u = u0 + j * 9.0
            p = self.xy(u, ped0 + 4.0)
            z = float(self.zl(u))
            M.box(BOOTH_WALLS[j % len(BOOTH_WALLS)], p[0], p[1], z, au, 1.7, 1.4, 2.7, 2.0)
            M.box(BOOTH_ROOFS[j % len(BOOTH_ROOFS)], p[0], p[1], z + 2.7, au, 2.05, 1.75, 0.14, 3.0)
            pw = self.xy(u, ped0 + 4.0 - 1.42)                               # fenetre du guichet (face aux places)
            M.box("pole", pw[0], pw[1], z + 1.0, au, 0.7, 0.03, 0.85, 1.0)
            pd = self.xy(u + 1.0, ped0 + 4.0 + 1.42)
            M.box("pole", pd[0], pd[1], z + 0.0, au, 0.45, 0.03, 2.0, 1.0)
        # grand batiment : salle d'attente et bureaux
        hu = 0.5 * L
        hl = min(24.0, 0.2 * L)
        hv0, hv1 = ped0 + 14.0, ped0 + 25.0
        pc = self.xy(hu, 0.5 * (hv0 + hv1))
        z = float(self.zl(hu))
        M.box("wall_white", pc[0], pc[1], z - 0.2, au, hl, 0.5 * (hv1 - hv0), 4.6, 3.0)
        M.box("beton", pc[0], pc[1], z + 4.4, au, hl + 0.7, 0.5 * (hv1 - hv0) + 0.7, 0.3, 3.0)
        for j in range(-int(hl // 5), int(hl // 5) + 1):                    # fenetres en facade (cote places) et deux portes
            pw = self.xy(hu + j * 5.0 + 2.5, hv0 - 0.02)
            if abs(j * 5.0 + 2.5) < 1.5:
                continue
            M.box("pole", pw[0], pw[1], z + 1.2, au, 1.1, 0.03, 1.5, 1.0)
        for s in (-1, 1):
            pd = self.xy(hu + s * 7.0, hv0 - 0.02)
            M.box("pole", pd[0], pd[1], z, au, 1.0, 0.04, 2.3, 1.0)
        # auvent devant le batiment (tole sur poteaux)
        pa = self.xy(hu, hv0 - 2.2)
        M.box("roof_tin", pa[0], pa[1], z + 3.4, au, hl + 0.5, 2.4, 0.12, 3.0)
        for s in np.arange(-hl + 1.0, hl, 6.0):
            for dv in (-4.4, -0.2):
                pp = self.xy(hu + s, hv0 + dv)
                M.box("pole", pp[0], pp[1], z, au, 0.09, 0.09, 3.4, 1.0)
        # sanitaires et abris d'attente
        pt = self.xy(L - 16.0, ped0 + 20.0)
        zt = float(self.zl(L - 16.0))
        M.box("wall_brick", pt[0], pt[1], zt - 0.2, au, 4.5, 3.0, 3.0, 2.5)
        M.box("roof_tin", pt[0], pt[1], zt + 2.8, au, 4.9, 3.4, 0.12, 3.0)
        pd = self.xy(L - 16.0, ped0 + 20.0 - 3.02)
        M.box("pole", pd[0], pd[1], zt, au, 0.5, 0.03, 2.0, 1.0)
        for uu in (0.2 * L, 0.8 * L):
            ps = self.xy(uu, ped0 + 11.0)
            zs = float(self.zl(uu))
            M.box("roof_tin", ps[0], ps[1], zs + 2.9, au, 5.0, 2.5, 0.12, 3.0)
            for sa in (-4.4, 0.0, 4.4):
                for sb in (-2.2, 2.2):
                    pp = self.xy(uu + sa, ped0 + 11.0 + sb)
                    M.box("pole", pp[0], pp[1], zs, au, 0.08, 0.08, 2.9, 1.0)
            for sa in (-3.0, 0.0, 3.0):
                pbn = self.xy(uu + sa, ped0 + 11.0 + 1.6)
                M.box("bois", pbn[0], pbn[1], zs + 0.4, au, 1.0, 0.2, 0.07, 1.0)
        # lampadaires : le long de la facade (cote cour) et de la zone voyageurs
        lamp_pos = []
        for u in np.arange(14.0, L - 10.0, 30.0):
            if min(abs(u - g) for g in self.gates) < gw + 3:
                continue
            lamp_pos.append((u, V0 + 0.9, +1))
            lamp_pos.append((u + 15.0 if u + 15.0 < L - 8 else u - 15.0, ped0 + 0.9, -1))
        for (u, v, s) in lamp_pos:
            p = self.xy(u, v)
            M.add("pole", *ex3d.lamp(p[0], p[1], float(self.zl(u)), self.ang_v(s), 6.5))

    # ------------------------------------------------------------------ emprise a deblayer
    def _mask(self):
        if getattr(self, "_mask_poly", None) is not None:
            return self._mask_poly
        L, V0, D = self.L, self.V0, self.D
        idx = np.arange(self.ia, self.ib + 1)
        E = self.Rl[idx] + self.NL[idx] * (self.side * (ROAD_HALF + 0.012))
        Fp = np.stack([self.xy(self.su[k], V0 - 0.1) for k in range(len(idx))])
        strip = Polygon(np.vstack([E, Fp[::-1]])).buffer(0)
        yard = Polygon([tuple(self.xy(-0.2, V0 - 0.2)), tuple(self.xy(L + 0.2, V0 - 0.2)),
                        tuple(self.xy(L + 0.2, V0 + D + 0.2)), tuple(self.xy(-0.2, V0 + D + 0.2))])
        corr = LineString(self.Rl[max(self.ia - 3, 0):min(self.ib + 4, len(self.Rl))]).buffer(ROAD_HALF + 0.005, cap_style=2)
        m = unary_union([strip, yard]).difference(corr)
        shapely.prepare(m)
        self._mask_poly = m
        return m

    def inside(self, x, y, margin=1.5):
        x = np.asarray(x, float)
        return shapely.contains_xy(self._mask(), x.ravel(), np.asarray(y, float).ravel()).reshape(x.shape)

    def clip_tile(self, data, dx, dy):
        """Deblaie l'emprise de la gare dans les donnees d'un troncon (dx, dy = decalage tuile -> repere de sortie).
        - SOL (kind GND) : les triangles sont DECOUPES exactement sur le contour de l'emprise (sommets du contour ajoutes, altitude et UV
          interpoles) : pas de trou autour de la gare, pas de morceau de relief qui depasse dans la cour ;
        - maisons, props, details : un triangle dont le centre est dans l'emprise est retire.
        La chaussee (a moins de 4,17 m de l'axe de la route) n'est jamais touchee. Retourne le nombre de triangles retires ou decoupes."""
        import shapely.affinity as _aff
        mt = _aff.translate(self._mask(), -dx, -dy)                         # emprise dans le repere du troncon
        shapely.prepare(mt)
        xmin, ymin, xmax, ymax = mt.bounds
        n = 0
        for mat, d in list(data.items()):
            if not isinstance(d, dict) or "f" not in d or "v" not in d:
                continue
            V = np.array(d["v"], float).reshape(-1, 3)
            F = np.array(d["f"], int).reshape(-1, 3)
            if not len(F):
                continue
            tri = V[F]
            near = ((tri[:, :, 0].max(1) >= xmin) & (tri[:, :, 0].min(1) <= xmax) & (tri[:, :, 1].max(1) >= ymin) & (tri[:, :, 1].min(1) <= ymax))
            if not near.any():
                continue
            ci = np.where(near)[0]
            c = tri[ci].mean(1)
            if d.get("kind") != "GND":
                ins = np.zeros(len(F), bool)
                ins[ci] = shapely.contains_xy(mt, c[:, 0], c[:, 1])
                if ins.any():
                    n += int(ins.sum())
                    d["f"] = F[~ins].ravel().tolist()
                continue
            UV = np.array(d["uv"], float).reshape(-1, 2)
            xy = tri[ci][:, :, :2]
            polys = shapely.polygons(np.concatenate([xy, xy[:, :1]], axis=1))
            hit = shapely.intersects(mt, polys)
            if not hit.any():
                continue
            full = shapely.contains(mt, polys)
            drop = np.zeros(len(F), bool)
            drop[ci[hit]] = True                                            # tout triangle touche par l'emprise est remplace par ses morceaux exterieurs
            zz_ = tri[ci[full]][:, :, 2]
            if len(zz_):
                self.tmin = float(zz_.min()) if self.tmin is None else min(self.tmin, float(zz_.min()))
            newV, newUV, newF = [], [], []
            base = len(V)
            for k in np.where(hit & ~full)[0]:
                t = int(ci[k])
                pcs = _outside_pieces(F[t], V, UV, mt)
                for (pv, puv, pf) in pcs:
                    newF.append(pf + base + sum(len(x) for x in newV))
                    newV.append(pv)
                    newUV.append(puv)
                    self.edge_pts.extend((pv + np.array([dx, dy, 0.0])).tolist())
            n += int(hit.sum())
            keep = F[~drop]
            if newV:
                V = np.vstack([V] + newV)
                UV = np.vstack([UV] + newUV)
                keep = np.vstack([keep] + newF)
            d["v"] = np.round(V, 4).ravel().tolist()
            d["uv"] = np.round(UV, 5).ravel().tolist()
            d["f"] = keep.astype(int).ravel().tolist()
        return n

    # ------------------------------------------------------------------ injection dans les donnees d'un troncon
    def covers_tile(self, t):
        return int(t["station_from"]) <= self.imid <= int(t["station_to"])

    def _skirt(self):
        """Murs de beton verticaux sous le bord de la cour, jusqu'au sol le plus bas retire (aucune fente, la gare ne flotte pas)."""
        zmin = float(self.zl(self.su).min())
        bottom = zmin - 3.0
        if self.tmin is not None:
            bottom = min(bottom, self.tmin - 1.0)
        bottom = max(bottom, zmin - 12.0)
        V, UV, F = [], [], []
        E_ = np.array(self.edge_pts, float).reshape(-1, 3)

        def top_at(p_, z_):
            if not len(E_):
                return z_
            near = np.hypot(E_[:, 0] - p_[0], E_[:, 1] - p_[1]) < 6.0
            return max(z_, min(float(E_[near, 2].max()) + 0.2, z_ + 12.0)) if near.any() else z_

        for (a, b) in self.skirt_edges:
            nseg = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / 8.0)))
            for s in range(nseg):
                u0, v0 = a[0] + (b[0] - a[0]) * s / nseg, a[1] + (b[1] - a[1]) * s / nseg
                u1, v1 = a[0] + (b[0] - a[0]) * (s + 1) / nseg, a[1] + (b[1] - a[1]) * (s + 1) / nseg
                p, q = self.xy(u0, v0), self.xy(u1, v1)
                zt0, zt1 = top_at(p, float(self.zl(u0))), top_at(q, float(self.zl(u1)))
                k = len(V)
                V += [[p[0], p[1], bottom], [q[0], q[1], bottom], [q[0], q[1], zt1], [p[0], p[1], zt0]]
                UV += [[0, 0], [1, 0], [1, 1], [0, 1]]
                F += [[k, k + 1, k + 2], [k, k + 2, k + 3], [k, k + 2, k + 1], [k, k + 3, k + 2]]      # double face : visible des deux cotes
        return np.array(V), np.array(UV), np.array(F)

    def inject(self, data, dx, dy):
        """Ajoute les maillages de la gare aux donnees d'un troncon (coordonnees locales du troncon). Chaque matiere devient une entree
        « gare:<matiere> » dont l'alias est la matiere du generateur : memes textures, meme chaine d'export."""
        M = self.M
        try:
            self._veh = self.vehicles()
        except Exception as e:  # noqa
            self._veh = None
            print("vehicules de la gare ignores :", e, flush=True)
        sk = self._skirt()
        tot = 0
        items = {m: M.merged(m) for m in M.d}
        items["beton"] = _cat(items.get("beton"), sk)
        for mat, mesh in items.items():
            if mesh is None:
                continue
            V, UV, F = mesh
            V = V.copy()
            V[:, 0] -= dx
            V[:, 1] -= dy
            data[PREFIX.rstrip("_") + ":" + mat] = {"kind": KIND.get(mat, "SOLID"), "alias": mat.split("#")[0], "v": np.round(V, 3).ravel().tolist(),
                                                   "uv": np.round(UV, 4).ravel().tolist(), "f": F.astype(int).ravel().tolist()}
            tot += len(F)
        return tot

    # ------------------------------------------------------------------ vehicules (visuel seul) et depart
    def objects(self):
        """-> (liste (nom, V, UV, F, fm, mats) pour write3ds, dict matiere -> fichier texture). Seuls les vehicules garés sont ici :
        le reste de la gare passe par inject()."""
        out, tex = [], {}
        veh = getattr(self, "_veh", None)
        if veh is not None:
            import os
            out.append(("_nocol_gare_vehicules", *veh, [PREFIX + "props_pal"]))
            tex[PREFIX + "props_pal"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "props", "palette.png")
        return out, tex

    def vehicles(self, seed=11):
        """Sprinters (surtout), Iveco et vieilles voitures dans les places de bus (visuel seul, SANS collision). -> (V, UV, F, fm) ou None."""
        import os, sys
        sp = os.path.dirname(os.path.abspath(__file__))
        if sp not in sys.path:
            sys.path.insert(0, sp)
        import props as pr
        if not pr.available():
            return None
        rng = np.random.default_rng(seed)
        su, sv = self.spawn_uv()
        Vs, Us, Fs = [], [], []
        n = 0
        for (u, v, s) in self.bays:
            if rng.random() > 0.17:
                continue
            if abs(u - su) < 9.0 and abs(v - sv) < 9.0:
                continue
            nm = str(rng.choice(["sprinter_2019", "sprinter_2019", "sprinter_2019", "sprinter_2019", "iveco", "iveco", "voiture_panne", "renault4"]))
            Lm = pr.size(nm)[0]
            depth_c = (-1.0 * s) * 0.0
            # le vehicule est colle au fond de la place (queue au bord arriere), nez vers l'allee
            vv = v - s * (5.5 - 0.5 * Lm - 0.3)
            uu = u + float(rng.uniform(-0.25, 0.25))
            q = self.xy(uu, vv)
            dirv = self.ev * s
            ang = math.atan2(dirv[1], dirv[0]) + float(rng.normal(0, 0.03))
            V, UV, F = pr.place(nm, float(q[0]), float(q[1]), float(self.zl(uu)) + 0.02, ang)
            Fs.append(F + sum(len(x) for x in Vs))
            Vs.append(V)
            Us.append(UV)
            cv, cuv, cf = pr.col_box(nm, float(q[0]), float(q[1]), float(self.zl(uu)) + 0.02, ang)
            self.M.add(pr.PAL_COL, cv, cuv, cf)                           # boite de collision cachee dans le vehicule
            n += 1
        if not Vs:
            return None
        print(f"gare routiere : {n} vehicules gares", flush=True)
        F = np.vstack(Fs)
        return np.vstack(Vs), np.vstack(Us), F, np.zeros(len(F), int)

    def spawn_uv(self):
        gB = self.gates[1]
        v_right = self.V0 + 4.5 - self.side * 2.2                          # voie de droite de l'allee de facade (sens de marche +u)
        return gB - 30.0, v_right

    def spawn(self):
        """-> (x, y_haut, z_jeu, cap) du point de depart : allee de facade, cap vers le portail de sortie (sens de la route)."""
        u, v = self.spawn_uv()
        q = self.xy(u, v)
        q2 = self.xy(u + 1.0, v)
        d = q2 - q
        cap = math.degrees(math.atan2(d[0], -d[1]))
        return float(q[0]), float(self.zl(u)) + 0.5, float(-q[1]), cap


def _cat(a, b):
    if a is None:
        return (b[0], b[1], b[2]) if len(b[0]) else None
    if not len(b[0]):
        return a
    return (np.vstack([a[0], b[0]]), np.vstack([a[1], b[1]]), np.vstack([a[2], b[2] + len(a[0])]))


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
