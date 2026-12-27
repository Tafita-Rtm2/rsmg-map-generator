"""Retouche d'une carte deja exportee (appelee a la fin d'export_rsmg.py, ou a la main) :
  python3 scripts/fix_gare.py <dossier_de_la_carte>
1. les routes eloignees de la route principale (_nocol_far) retrouvent leur collision, ainsi que le sol autour de la gare ;
2. les surfaces roulantes de la gare passent en objets _gencol_ground_ (meme nom que la route, qui elle a des collisions) ;
3. le point de depart est pose dans la cour, au niveau des vehicules gares, cap vers la sortie ;
4. les textures de la gare (512 px, floues) sont remplacees par les versions 2048 px rendues avec Blender (assets/gare_hd)."""
import collections, glob, math, os, shutil, sys
import numpy as np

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
def rebuild_ramps(files, floor):
    """Les deux rampes du modele ne sont que 2 triangles geants : le jeu les manque quand on arrive par le bas.
    On les remplace par des rampes finement decoupees (0,5 x 1 m), entree douce, asphalte, sans plancher dessous."""
    import shapely
    from declutter import _cut, _cells
    loaded = {f: load(f) for f in files}
    found = []                                                   # [sommets uniques] de chaque rampe
    for mats, objs in loaded.values():
        for o in objs:
            if "vehic" in o[0]:
                continue
            V, F, fm, names = o[1], o[3], o[4], o[5]
            T = V[F]
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            a = np.linalg.norm(n, axis=1) / 2
            nz = np.abs(n[:, 2]) / (2 * a + 1e-12)
            z0, z1 = T[:, :, 2].min(1), T[:, :, 2].max(1)
            gare = np.array([names[i].startswith("gare_gnd05") for i in fm], bool)
            for t in T[gare & (nz > 0.9) & (nz < 0.996) & (a > 40) & (z1 - z0 > 2.5) & (np.abs(z0 - floor) < 0.7)]:
                for r in found:
                    d = np.linalg.norm(t[:, None] - np.array(r)[None], axis=2).min(1)
                    if (d < 0.2).sum() >= 2:
                        r.extend(v for v, dd in zip(t, d) if dd >= 0.2)
                        break
                else:
                    found.append(list(t))
    ramps = [np.array(r) for r in found if len(r) == 4]
    if not ramps:
        return 0

    frames, news = [], []
    for R in ramps:
        order = np.argsort(R[:, 2])
        lo, hi = R[order[:2]], R[order[2:]]
        across = lo[1, :2] - lo[0, :2]
        if np.dot(hi[1, :2] - hi[0, :2], across) < 0:
            hi = hi[::-1]
        up = hi.mean(0) - lo.mean(0)
        length = float(np.hypot(*up[:2]))
        ns, nt = int(length / 0.5) + 1, int(np.hypot(*across) / 1.0) + 1
        s_ = np.r_[-1.2 / length, -0.6 / length, np.linspace(0, 1, ns)]     # 1,2 m d'amorce a plat dans la cour
        t_ = np.linspace(0, 1, nt + 1)
        zl, zh = float(lo[:, 2].mean()), float(hi[:, 2].mean())
        u = np.clip(s_, 0, 1)
        k = 0.12                                                  # pied de rampe arrondi
        prof = np.where(u < k, u * u / (2 * k), u - k / 2) / (1 - k / 2)
        # hauteur reelle du sol juste devant le pied de la rampe
        foot = lo[:, :2].mean(0) - up[:2] / length * 0.8
        start = None
        for _, objs in loaded.values():
            for o in objs:
                if not o[0].startswith("_gencol_ground"):
                    continue
                T = o[1][o[3]]
                p0, p1, p2 = T[:, 0], T[:, 1], T[:, 2]
                d = (p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (p0[:, 1] - p2[:, 1])
                ok = np.abs(d) > 1e-6
                d = np.where(ok, d, 1.0)
                l1 = ((p1[:, 1] - p2[:, 1]) * (foot[0] - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (foot[1] - p2[:, 1])) / d
                l2 = ((p2[:, 1] - p0[:, 1]) * (foot[0] - p2[:, 0]) + (p0[:, 0] - p2[:, 0]) * (foot[1] - p2[:, 1])) / d
                hit = ok & (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
                z_ = l1[hit] * p0[hit, 2] + l2[hit] * p1[hit, 2] + (1 - l1[hit] - l2[hit]) * p2[hit, 2]
                z_ = z_[np.abs(z_ - floor) < 0.8]
                if len(z_):
                    start = float(z_.max()) if start is None else max(start, float(z_.max()))
        start = floor if start is None else start
        z = start + (zh - start) * prof + np.where(s_ < -0.9 / length, -0.02, 0.0)
        A = lo[0, :2] + across * t_[:, None]                      # bas
        B = hi[0, :2] + (hi[1, :2] - hi[0, :2]) * t_[:, None]     # haut
        XY = A[None] + (B - A)[None] * s_[:, None, None]
        Z = np.repeat(z[:, None], nt + 1, axis=1) + 0.01
        V = np.dstack([XY, Z]).reshape(-1, 3)
        w = nt + 1
        a_ = (np.arange(nt)[None, :] + w * np.arange(len(s_) - 1)[:, None]).ravel()
        F = np.concatenate([np.stack([a_, a_ + 1, a_ + w + 1], 1), np.stack([a_, a_ + w + 1, a_ + w], 1)])
        e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        down = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] < 0
        F[down] = F[down][:, ::-1]
        news.append((V, V[:, :2] / 4.2, F))
        quad = shapely.Polygon([lo[0, :2], lo[1, :2], hi[1, :2], hi[0, :2]])
        frames.append((R, quad, lo[:, :2].mean(0), up[:2] / length, length, start, zh))

    for f, (mats, objs) in loaded.items():
        changed = False
        for k, o in enumerate(objs):
            name, V, UV, F, fm, names = o
            if "vehic" in name or UV is None:
                continue
            T = V[F]
            drop = np.zeros(len(F), bool)
            for R, quad, *_ in frames:                            # anciens triangles de la rampe (les deux sens)
                d = np.linalg.norm(T[:, :, None] - R[None, None], axis=3).min(2)
                drop |= (d < 0.2).all(1)
            if drop.any():
                F, fm, changed = F[~drop], fm[~drop], True
            if name.startswith("_gencol_ground"):                 # plancher de la cour sous la rampe : decoupe
                parts = []
                for m in np.unique(fm):
                    d_ = {"v": V.ravel().tolist(), "f": F[fm == m].ravel().tolist(), "uv": UV.ravel().tolist()}
                    n_cut = 0
                    for R, quad, p0, dirv, length, fl, zh in frames:
                        side = np.array([-dirv[1], dirv[0]]) * 30
                        a0, a1 = p0 + dirv * 1.5, p0 + dirv * (length - 0.4)
                        zone = quad.buffer(-0.15).intersection(shapely.Polygon([a0 - side, a0 + side, a1 + side, a1 - side]))
                        cs = _cells(zone)
                        n_cut += _cut(d_, cs, shapely.STRtree(cs), zmax=fl + 0.3)
                    V2 = np.array(d_["v"]).reshape(-1, 3)
                    UV2 = np.array(d_["uv"]).reshape(-1, 2)
                    F2 = np.array(d_["f"], int).reshape(-1, 3)
                    parts.append((V2, UV2, F2, m))
                    changed = changed or n_cut > 0
                if parts:
                    off, Vs, UVs, Fs, Ms = 0, [], [], [], []
                    for V2, UV2, F2, m in parts:
                        used, inv = np.unique(F2.ravel(), return_inverse=True)
                        Vs.append(V2[used]); UVs.append(UV2[used]); Fs.append(inv.reshape(-1, 3) + off)
                        Ms.append(np.full(len(F2), m)); off += len(used)
                    V, UV, F, fm = np.vstack(Vs), np.vstack(UVs), np.vstack(Fs), np.concatenate(Ms)
            objs[k] = [name, V, UV, F, fm, names]
        # BARRIERE INVISIBLE : le mur de l'ancien coin restait sous le sommet de la rampe ; l'avant du vehicule le
        # heurtait en montant. Tout mur cache sous la surface d'une rampe garde son image mais perd sa collision.
        u_, v_ = np.meshgrid(np.linspace(0, 1, 24), np.linspace(0, 1, 24))
        u_, v_ = u_[u_ + v_ <= 1][:, None], v_[u_ + v_ <= 1][:, None]
        hidden = []
        for k, o in enumerate(objs):
            name, V, UV, F, fm, names = o
            if not name.startswith(("_gencol", "solid")) or "rampe" in name or not len(F):
                continue
            T = V[F]
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            steep = np.abs(n[:, 2]) < 0.5 * (np.linalg.norm(n, axis=1) + 1e-12)
            drop = np.zeros(len(F), bool)
            for R, quad, p0, dirv, length, fl, zh in frames:
                side = np.array([-dirv[1], dirv[0]])
                half_w = np.abs((R[:, :2] - p0) @ side).max() - 0.15
                near = steep & (np.linalg.norm(T[:, :, :2] - (p0 + dirv * length / 2), axis=2).min(1) < length + 40)
                for i in np.where(near)[0]:
                    Q = T[i, 0] + u_ * (T[i, 1] - T[i, 0]) + v_ * (T[i, 2] - T[i, 0])
                    along = (Q[:, :2] - p0) @ dirv
                    inz = (along > 0.3) & (along < length + 0.8) & (np.abs((Q[:, :2] - p0) @ side) < half_w)
                    if not inz.any():
                        continue
                    surf = fl + (zh - fl) * np.clip(along[inz] / length, 0, 1)
                    if (Q[inz, 2] - surf).max() < 0.35 and Q[inz, 2].max() > fl + 0.3:   # cache sous la rampe
                        drop[i] = True
            if drop.any():
                hidden.append((V, None if UV is None else UV, F[drop], fm[drop], names))
                objs[k] = [name, V, UV, F[~drop], fm[~drop], names]
                changed = True
        for i, (V, UV, F, fm, names) in enumerate(hidden):
            used, inv = np.unique(F.ravel(), return_inverse=True)
            objs.append([f"_nocol_mur_rampe_{os.path.basename(f)[-9:-4]}_{i}", V[used],
                         None if UV is None else UV[used], inv.reshape(-1, 3), fm, names])
        if hidden:
            print(f"murs sous les rampes sans collision : {sum(len(h[2]) for h in hidden)} faces", flush=True)
        if f.endswith("_90.3ds"):
            for i, (V, UV, F) in enumerate(news):
                objs.append([f"_gencol_ground_rampe_{i}", V, UV, F, np.zeros(len(F), int), ["route_unie"]])
            changed = True
        if changed:
            allm = list(mats)
            for o in objs:
                allm += [n for n in o[5] if n not in allm]
            open(f, "wb").write(write3ds(allm, [tuple(o) for o in objs]))
    return len(ramps)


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


def find_spawn(files, centre, face=None):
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
            return x, y, top(c), cap if face is None else face, len(p)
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
    """Remplace les textures de la gare par les versions HD cuites avec Blender (bake_gare_blender.py, assets/gare_hd)."""
    n = 0
    for f in glob.glob(f"{map_dir}/textures/gare_*.png"):
        base = os.path.basename(f)[5:-4]                  # gndNN / matNN partagent la meme image
        src = os.path.join(HERE, "..", "assets", "gare_hd", f"gnd{base[3:]}.png")
        if base[:3] in ("gnd", "mat") and os.path.exists(src):
            shutil.copyfile(src, f)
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
    print("rampes de la gare reconstruites :", rebuild_ramps(files, centre[2] - 0.8), flush=True)
    near = [f for f in files if os.path.basename(f).startswith(("part_c00", "part_c01"))]
    s = find_spawn(near, centre, float(sp[3]) if len(sp) > 3 else None)
    if s:
        move_spawn(map_dir, s)
        ground_cars(gfile, s[2])
        print(f"depart dans la cour : x={s[0]:.1f} y={s[1]:.1f} sol={s[2]:.2f} cap={s[3]:.0f}, sortie vers la route en {s[4]} m", flush=True)
    else:
        print("ATTENTION : aucun point de la cour relie a la route n'a ete trouve, depart inchange", flush=True)
    print("textures de la gare affinees :", sharpen_textures(map_dir), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
