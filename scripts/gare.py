"""Gare routiere Parkazy (Antananarivo) : modele decoupe (assets/gare) pose au km 0 de la carte.

- le modele est pose a l'endroit REEL de la gare (point de la route le plus proche de la gare) : sa route principale suit la route de la carte,
  la gare est du bon cote de la route (le modele de l'editeur est en miroir : il est retourne si la gare est a gauche de la route),
  son rond-point d'entree est derriere ; le sol et les batiments generes a l'interieur de son emprise sont retires ;
- le point de depart (et le premier arret « Gare routiere Parkazy ») est dans la cour de la gare, cap vers la sortie ;
- les objets _gencol_ / _transparent_ gardent leur nom : collisions et transparence comme dans l'editeur.
Repere du modele : x = est, y = nord, z = haut (m). Repere de sortie : celui des tuiles (x, y = nord, z), origine au point 0 de la route."""
import glob, math, os, struct
import numpy as np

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
        self.mask = self._coverage()
        allv = np.vstack([o["V"] for o in self.objs])
        near = (np.hypot(allv[:, 0] - self.qm[0], allv[:, 1] - self.qm[1]) < 30) & (allv[:, 2] > 693.0) & (allv[:, 2] < 695.5)
        zA = float(np.median(allv[near, 2])) if (near.any() and rb is not None) else (RB_Z if rb is not None else (float(np.median(allv[near, 2])) if near.any() else RB_Z))
        self.dz = self.z0 - zA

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

    def _coverage(self):
        """Masque (1 m par pixel) de ce que le modele couvre VRAIMENT (sol, routes, batiments) : le sol genere n'est retire qu'a cet endroit,
        sinon l'emprise rectangulaire (546 x 325 m) laissait un grand trou blanc ou le modele est vide."""
        from PIL import Image, ImageDraw
        from scipy.ndimage import binary_dilation, binary_fill_holes
        x0, y0, x1, y1 = BBOX
        W, H = int(x1 - x0) + 1, int(y1 - y0) + 1
        im = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(im)
        for o in self.objs:
            if o["name"].endswith(("gnd010", "mat010")):
                continue
            V, F = o["V"], o["F"][o["keep"]]
            if not len(F):
                continue
            P = V[F]
            P = P[P[:, :, 2].min(1) >= 678]
            for tri in P:
                dr.polygon([(float(q[0] - x0), float(q[1] - y0)) for q in tri], fill=255)
        m = np.array(im) > 0
        m = binary_fill_holes(binary_dilation(m, iterations=2))
        return m                                                  # indice [y, x]

    def inside(self, x, y, margin=1.5):
        m = self.inv(np.stack([np.asarray(x, float), np.asarray(y, float)], -1))
        x0, y0, x1, y1 = BBOX
        ix = np.floor(m[..., 0] - x0).astype(int)
        iy = np.floor(m[..., 1] - y0).astype(int)
        ok = (ix >= 0) & (ix < self.mask.shape[1]) & (iy >= 0) & (iy < self.mask.shape[0])
        out = np.zeros(ok.shape, bool)
        out[ok] = self.mask[iy[ok], ix[ok]]
        return out

    def clip_tile(self, data, dx, dy):
        """Retire des donnees d'un troncon les triangles generes dont le centre est dans l'emprise de la gare (dx, dy = decalage tuile -> repere sortie)."""
        n = 0
        for mat, d in data.items():
            if not isinstance(d, dict) or "f" not in d or "v" not in d:
                continue
            V = np.array(d["v"], float).reshape(-1, 3)
            F = np.array(d["f"], int).reshape(-1, 3)
            if not len(F):
                continue
            c = V[F].mean(1)
            ins = self.inside(c[:, 0] + dx, c[:, 1] + dy)
            if ins.any():
                zz_ = V[F[ins]][:, :, 2]
                self.tmin = float(zz_.min()) if self.tmin is None else min(self.tmin, float(zz_.min()))
                n += int(ins.sum())
                d["f"] = F[~ins].ravel().tolist()
        return n

    def objects(self):
        """-> liste (nom, V, UV, F, fm, mats) pour write3ds, et liste des textures (nom de matiere -> fichier source)."""
        out, tex = [], {}
        # fond de la jupe : 9 m sous la route, ou 2 m sous le sol genere le plus bas retire sous la gare (la plate-forme ne flotte plus au-dessus du relief)
        bottom = self.z0 - 9.4
        if self.tmin is not None:
            bottom = min(bottom, self.tmin - 2.0)
        for o in self.objs:
            if o["name"].endswith(("gnd010", "mat010")):
                continue                                         # bloc de la photo satellite de reference (sert seulement dans l'editeur)
            V0 = o["V"]
            xy = self.xy(V0[:, :2])
            zz = np.where(V0[:, 2] < 678, bottom - self.dz, V0[:, 2])
            V = np.column_stack([xy[:, 0], xy[:, 1], zz + self.dz])
            F = o["F"].copy()
            if self.mirror:
                F = F[:, ::-1].copy()
            UV = o["UV"]
            fm = np.zeros(len(F), int)
            names = []
            for gi, (mn, idx) in enumerate(o["grp"]):
                nm = PREFIX + mn
                names.append(nm)
                fm[idx] = gi
                tex[nm] = os.path.join(DIR, mn + ".png")
            if not names:
                continue
            F, fm = F[o["keep"]], fm[o["keep"]]
            if not len(F):
                continue
            # murs de la jupe : la photo y etait etiree en bandes verticales multicolores ; chaque face prend la couleur du bord haut
            sk = (V0[F if not self.mirror else F[:, ::-1]][:, :, 2] < 678).any(1) if UV is not None else np.zeros(len(F), bool)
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
            out.append((o["name"], V, UV, F, fm, names))
        try:
            veh = self.vehicles()
        except Exception as e:  # noqa
            print("vehicules de la gare ignores :", e, flush=True)
            veh = None
        if veh is not None:
            out.append(("_nocol_gare_vehicules", *veh, [PREFIX + "props_pal"]))
            tex[PREFIX + "props_pal"] = os.path.join(os.path.dirname(DIR), "props", "palette.png")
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
