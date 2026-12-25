"""Retouche d'une carte deja exportee (appelee a la fin d'export_rsmg.py, ou a la main) :
  python3 scripts/fix_gare.py <dossier_de_la_carte>
1. les routes eloignees de la route principale (_nocol_far) retrouvent leur collision, ainsi que le sol autour de la gare ;
2. les surfaces roulantes de la gare passent en objets _gencol_ground_ (meme nom que la route, qui elle a des collisions) ;
3. le point de depart est pose dans la cour, au niveau des vehicules gares, cap vers la sortie ;
4. les textures de la gare (512 px, floues) passent en 2048 px avec du grain rendu par Blender (assets/blender)."""
import collections, glob, math, os, sys
import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gare import read3ds
from export_rsmg import write3ds

ROADS = {"route", "route_unie", "bord_route", "piste", "road_terre", "trottoir", "road_main", "road_minor"}
MAXF = 20000


def load(path):
    mats, objs = read3ds(path)
    out = []
    for o in objs:
        names = [g[0] for g in o["grp"]]
        fm = np.zeros(len(o["F"]), int)
        for i, (_, idx) in enumerate(o["grp"]):
            fm[idx] = i
        uv = o["UV"] if o["UV"] is not None else None
        out.append([o["name"], o["V"], uv, o["F"], fm, names])
    return mats, out


def subset(name, o, mask):
    _, V, UV, F, fm, names = o
    used, inv = np.unique(F[mask].ravel(), return_inverse=True)
    return [name, V[used], None if UV is None else UV[used], inv.reshape(-1, 3), fm[mask], names]


def normals_z(o):
    T = o[1][o[3]]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    return n[:, 2] / (np.linalg.norm(n, axis=1) + 1e-12)


def fix_collisions(files, centre):
    k = 0
    stats = collections.Counter()
    for path in files:
        mats, objs = load(path)
        res, changed = [], False
        for o in objs:
            name, V, UV, F, fm, names = o
            if name.startswith("_nocol_far"):
                c = V[F].mean(1)
                road = np.isin(np.array(names)[fm], list(ROADS))
                ground = (np.hypot(c[:, 0] - centre[0], c[:, 1] - centre[1]) < 350) & (np.abs(normals_z(o)) > 0.6) & \
                    np.isin(np.array(names)[fm], ["herbe", "laterite", "boue"])
                m = road | ground
                if m.any():
                    stats["routes_et_sol_redevenus_solides"] += int(m.sum())
                    res.append(subset(f"_gencol_ground_f{k}", o, m))
                    k += 1
                    changed = True
                    if (~m).any():
                        res.append(subset(name, o, ~m))
                    continue
            elif name.startswith(("_gencol_gnd", "_gencol_mat")) and any(n.startswith("gare_") for n in names):
                m = normals_z(o) > 0.6
                if m.any():
                    stats["surfaces_roulantes_gare"] += int(m.sum())
                    res.append(subset(f"_gencol_ground_g{k}", o, m))
                    k += 1
                    changed = True
                    if (~m).any():
                        res.append(subset(name, o, ~m))
                    continue
            res.append(o)
        if changed:
            allm = list(mats)
            for o in res:
                allm += [n for n in o[5] if n not in allm]
            open(path, "wb").write(write3ds(allm, [tuple(o) for o in res]))
    return stats


# ---------------------------------------------------------------- depart dans la cour
def grid(files, centre, R=170):
    N = 2 * R
    floor = collections.defaultdict(list)          # (i, j) -> [(z, matiere)]
    wall = collections.defaultdict(list)           # (i, j) -> [(zmin, zmax)]
    cars = []
    x0, y0 = centre[0] - R, centre[1] - R
    for path in files:
        for o in load(path)[1]:
            name, V, UV, F, fm, names = o
            if "gare_vehicules" in name:
                cars.append(V)
                continue
            if not (name.startswith(("_gencol", "solid"))):
                continue
            T = V[F]
            keep = np.abs(T[:, :, :2].mean(1) - centre[:2]).max(1) < R + 30
            nz = normals_z(o)
            for t in np.where(keep)[0]:
                A, B, C = T[t]
                if abs(nz[t]) < 0.35:              # mur : echantillonne le long des aretes
                    for p, q in ((A, B), (B, C), (C, A)):
                        for s in np.linspace(0, 1, int(np.hypot(*(q - p)[:2]) * 2) + 2):
                            P = p + (q - p) * s
                            key = (int(P[0] - x0), int(P[1] - y0))
                            wall[key].append((T[t][:, 2].min(), T[t][:, 2].max()))
                    continue
                if nz[t] < 0:
                    continue
                lo = np.maximum(np.floor(T[t][:, :2].min(0) - (x0, y0)), 0).astype(int)
                hi = np.minimum(np.ceil(T[t][:, :2].max(0) - (x0, y0)), N).astype(int)
                if (hi <= lo).any():
                    continue
                X, Y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
                px, py = X + x0 + 0.5, Y + y0 + 0.5
                d = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1])
                if abs(d) < 1e-9:
                    continue
                l1 = ((B[1] - C[1]) * (px - C[0]) + (C[0] - B[0]) * (py - C[1])) / d
                l2 = ((C[1] - A[1]) * (px - C[0]) + (A[0] - C[0]) * (py - C[1])) / d
                l3 = 1 - l1 - l2
                ins = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
                z = l1 * A[2] + l2 * B[2] + l3 * C[2]
                for i, j, h in zip(X[ins], Y[ins], z[ins]):
                    floor[(int(i), int(j))].append((float(h), names[fm[t]]))
    return floor, wall, (np.vstack(cars) if cars else None), (x0, y0)


def find_spawn(files, centre):
    floor, wall, cars, (x0, y0) = grid(files, centre)
    if cars is None:
        return None
    from scipy.spatial import cKDTree
    under = []                                     # sol reel sous les vehicules (le modele les posait un peu en l'air)
    for v in cars[::23]:
        zs = [z for z, _ in floor.get((int(v[0] - x0), int(v[1] - y0)), []) if z <= v[2] + 0.3]
        if zs:
            under.append(max(zs))
    yard = float(np.median(under))
    for v in cars[cars[:, 2] < yard + 2.5][::3]:  # les vehicules gares barrent le passage
        wall[(int(v[0] - x0), int(v[1] - y0))].append((yard, yard + 2.0))
    ctree = cKDTree(cars[:, :2])

    def top(c):
        return max((z for z, _ in floor.get(c, []) if z < yard + 12), default=None)

    def free(c):
        for di in range(-7, 8, 2):
            for dj in range(-7, 8, 2):
                d = (c[0] + di, c[1] + dj)
                z = top(d)
                if z is None or abs(z - yard) > 0.7 or any(a < yard + 3 and b > yard + 0.6 for a, b in wall.get(d, [])):
                    return False
        return ctree.query((c[0] + x0, c[1] + y0))[0] > 8.0

    cands = sorted(floor, key=lambda c: math.hypot(c[0] + x0 - centre[0], c[1] + y0 - centre[1]))

    def path_from(s):                              # marches de 0,45 m au plus, sans mur ni plafond bas
        start = (s, top(s))
        prev = {(s, round(start[1], 0)): None}
        q = collections.deque([(s, start[1], (s, round(start[1], 0)))])
        while q:
            c, z, key = q.popleft()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                d = (c[0] + di, c[1] + dj)
                fl = floor.get(d, [])
                for h, mat in fl:
                    if abs(h - z) > 0.45 or any(h + 0.5 < h2 < h + 2.8 for h2, _ in fl):
                        continue
                    if any(a < h + 2.0 and b > h + 0.5 for a, b in wall.get(d, [])):
                        continue
                    k = (d, round(h, 0))
                    if k in prev:
                        continue
                    prev[k] = key
                    if mat in ("route", "road_main"):
                        p = []
                        while k:
                            p.append(k[0])
                            k = prev[k]
                        return p[::-1]
                    q.append((d, h, k))
        return None

    tried = 0
    for c in cands:
        if not free(c):
            continue
        p = path_from(c)
        if p:
            a = p[min(15, len(p) - 1)]
            x, y = c[0] + x0 + 0.5, c[1] + y0 + 0.5
            cap = math.degrees(math.atan2(a[0] - c[0], -(a[1] - c[1])))
            return x, y, top(c), cap, len(p)
        tried += 1
        if tried > 25:
            break
    return None


def ground_cars(files, yard):
    """Repose les vehicules gares sur le sol de la cour."""
    for path in files:
        mats, objs = load(path)
        hit = False
        for o in objs:
            if "gare_vehicules" in o[0]:
                gap = float(o[1][:, 2].min()) - yard
                if 0.1 < gap < 1.5:
                    o[1] = o[1] - (0.0, 0.0, gap)
                    hit = True
                    print(f"vehicules gares redescendus de {gap:.2f} m", flush=True)
        if hit:
            open(path, "wb").write(write3ds(mats, [tuple(o) for o in objs]))


def move_spawn(map_dir, s):
    x, y, z, cap = s[:4]
    pos = f"{x:.2f} {z + 0.8:.2f} {-y:.2f} {cap:.1f}"
    name = os.path.basename(map_dir.rstrip("/"))
    open(f"{map_dir}/spawnpoints.txt", "w").write(f"# Point de depart de la carte {name}\nDepart {pos}\n")
    p = f"{map_dir}/rsmg_stops.txt"
    if os.path.exists(p):
        lines = open(p, encoding="utf-8").read().splitlines()
        for i, ln in enumerate(lines):
            if "Gare routiere" in ln:
                q = ln.split(", ")
                q[1:4] = [f"{x:.2f}", f"{-y:.2f}", f"{cap:.1f}"]
                lines[i] = ", ".join(q)
        open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- textures
def sharpen_textures(map_dir):
    bl = os.path.join(HERE, "..", "assets", "blender")

    def grain(name):
        a = Image.open(os.path.join(bl, name)).convert("L").resize((1024, 1024), Image.LANCZOS)
        hp = np.asarray(a, float) - np.asarray(a.filter(ImageFilter.GaussianBlur(6)), float)
        return np.tile(hp / (hp.std() + 1e-6), (2, 2))

    asphalt, grass = grain("road_main.jpg"), grain("grass.jpg")
    n = 0
    for f in glob.glob(f"{map_dir}/textures/gare_*.png"):
        base = os.path.basename(f)[5:-4]
        if base[:3] not in ("gnd", "mat") or base[3:5] not in ("01", "02", "04", "05", "07", "10", "12"):
            continue
        im = Image.open(f)
        if max(im.size) >= 2048:
            continue
        alpha = im.getchannel("A").resize((2048, 2048), Image.LANCZOS) if "A" in im.getbands() else None
        big = im.convert("RGB").resize((2048, 2048), Image.LANCZOS).filter(ImageFilter.UnsharpMask(3, 110, 2))
        a = np.asarray(big, float)
        if base[3:5] in ("04", "05", "07"):        # matieres (beton, tole, asphalte, herbe) : grain fin
            r, g, b = a[..., 0], a[..., 1], a[..., 2]
            green = (g > r * 1.03) & (g > b * 1.1)
            h = np.where(green, grass, asphalt)
            a = a * (1 + 0.085 * np.clip(h, -2.5, 2.5) * (a.sum(2) > 45))[..., None]
        out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        if alpha is not None:
            out.putalpha(alpha)
        out.save(f, optimize=True)
        n += 1
    return n


def main(map_dir):
    name = os.path.basename(map_dir.rstrip("/"))
    files = sorted(glob.glob(f"{map_dir}/tiles/{name}/part_c*.3ds"))
    gfile = [f for f in files if f.endswith("_90.3ds")]
    if not gfile:
        print("pas de gare dans cette carte : rien a retoucher")
        return
    sp = open(f"{map_dir}/spawnpoints.txt").read().split("Depart ")[-1].split()
    centre = np.array([float(sp[0]), -float(sp[2]), float(sp[1])])
    print("collisions :", dict(fix_collisions(files, centre)), flush=True)
    near = [f for f in files if os.path.basename(f).startswith(("part_c00", "part_c01"))]
    s = find_spawn(near, centre)
    if s:
        move_spawn(map_dir, s)
        ground_cars(gfile, s[2])
        print(f"depart dans la cour : x={s[0]:.1f} y={s[1]:.1f} sol={s[2]:.2f} cap={s[3]:.0f}, sortie vers la route en {s[4]} m", flush=True)
    else:
        print("ATTENTION : aucun point de la cour relie a la route n'a ete trouve, depart inchange", flush=True)
    print("textures de la gare affinees :", sharpen_textures(map_dir), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
