"""Gare routiere Parkazy (Antananarivo) : modele decoupe (assets/gare) pose au km 0 de la carte.

- le modele est tourne pour que sa route principale (vers le nord du modele) suive le sens de depart de la route de la carte,
  son rond-point d'entree est derriere le point 0 et la gare a cote ; le sol et les batiments generes a l'interieur de son emprise sont retires ;
- le point de depart (et le premier arret « Gare routiere Parkazy ») est dans la cour de la gare, cap vers la sortie ;
- les objets _gencol_ / _transparent_ gardent leur nom : collisions et transparence comme dans l'editeur.
Repere du modele : x = est, y = nord, z = haut (m). Repere de sortie : celui des tuiles (x, y = nord, z), origine au point 0 de la route."""
import glob, math, os, struct
import numpy as np

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "gare")
A0 = (5408.0, 110.0)           # sortie nord du rond-point : le point 0 de la route tombe ici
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
    def __init__(self, R, ox, oy, rot_deg=0.0):
        """R : route (x, y, z, km) ; sortie dans le repere tuile (origine = R[0])."""
        d = np.cumsum(np.r_[0, np.hypot(*np.diff(R[:, :2], axis=0).T)])
        j = int(np.searchsorted(d, 80.0))
        j = min(max(j, 1), len(R) - 1)
        h = R[j, :2] - R[0, :2]
        h = h / max(np.hypot(*h), 1e-9)
        a = math.radians(rot_deg)
        h = np.array([h[0] * math.cos(a) - h[1] * math.sin(a), h[0] * math.sin(a) + h[1] * math.cos(a)])
        self.h, self.r = h, np.array([h[1], -h[0]])              # avant (nord du modele), droite (est du modele)
        self.z0 = float(R[0, 2])
        self.objs, self.mats = [], []
        for f in sorted(glob.glob(os.path.join(DIR, "part_*.3ds"))):
            ms, os_ = read3ds(f)
            for o in os_:
                if o["V"] is None or o["F"] is None:
                    continue
                self.objs.append(o)
        allv = np.vstack([o["V"] for o in self.objs])
        near = (np.hypot(allv[:, 0] - A0[0], allv[:, 1] - A0[1]) < 15) & (allv[:, 2] > 600)
        zA = float(np.median(allv[near, 2])) if near.any() else float(np.median(allv[allv[:, 2] > 600, 2]))
        self.dz = self.z0 - zA

    # modele -> tuile
    def xy(self, p):
        p = np.asarray(p, float)
        u, v = p[..., 0] - A0[0], p[..., 1] - A0[1]
        return np.stack([u * self.r[0] + v * self.h[0], u * self.r[1] + v * self.h[1]], -1)

    # tuile -> modele
    def inv(self, q):
        q = np.asarray(q, float)
        u = q[..., 0] * self.r[0] + q[..., 1] * self.r[1]
        v = q[..., 0] * self.h[0] + q[..., 1] * self.h[1]
        return np.stack([u + A0[0], v + A0[1]], -1)

    def inside(self, x, y, margin=1.5):
        m = self.inv(np.stack([np.asarray(x, float), np.asarray(y, float)], -1))
        x0, y0, x1, y1 = BBOX
        return (m[..., 0] > x0 + margin) & (m[..., 0] < x1 - margin) & (m[..., 1] > y0 + margin) & (m[..., 1] < y1 - margin)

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
                n += int(ins.sum())
                d["f"] = F[~ins].ravel().tolist()
        return n

    def objects(self):
        """-> liste (nom, V, UV, F, fm, mats) pour write3ds, et liste des textures (nom de matiere -> fichier source)."""
        out, tex = [], {}
        for o in self.objs:
            V = o["V"].copy()
            xy = self.xy(V[:, :2])
            zz = np.where(V[:, 2] < 600, 684.0, V[:, 2])      # jupe du modele (z 0..690) ramenee a ~8 m sous le sol : pas de bloc de 690 m sous la carte
            V = np.column_stack([xy[:, 0], xy[:, 1], zz + self.dz])
            fm = np.zeros(len(o["F"]), int)
            names = []
            for gi, (mn, idx) in enumerate(o["grp"]):
                nm = PREFIX + mn
                names.append(nm)
                fm[idx] = gi
                tex[nm] = os.path.join(DIR, mn + ".png")
            if not names:
                continue
            out.append((o["name"], V, o["UV"], o["F"], fm, names))
        return out, tex

    def spawn(self):
        """-> (x, y_haut, z_jeu, cap) du point de depart dans la cour ; repere jeu : x, z = -nord, cap 0 = vers +z."""
        q = self.xy(SPAWN)
        d = self.xy((SPAWN[0] + SPAWN_DIR[0], SPAWN[1] + SPAWN_DIR[1])) - q
        cap = math.degrees(math.atan2(d[0], -d[1]))
        return float(q[0]), float(self.z0 + 0.5), float(-q[1]), cap
