#!/usr/bin/env python3
"""Textures de sol creees avec Blender (vrais cailloux et brins d'herbe en 3D, rendus vus de dessus).
Usage : blender -b --factory-startup -P scripts/bake_textures_blender.py -- [noms...]
Sortie : assets/blender/<nom>.jpg (raccordees sans couture ; road_edge seulement dans la longueur)."""
import bpy, bmesh, math, os, random, sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "blender")
os.makedirs(OUT, exist_ok=True)


def lin(c):
    return tuple((v / 255 / 12.92) if v / 255 <= 0.04045 else (((v / 255 + 0.055) / 1.055) ** 2.4) for v in c) + (1.0,)


def material(name, colors, rough=0.9):
    """Couleur tiree au hasard par objet dans `colors`."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    info = nt.nodes.new("ShaderNodeObjectInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    el = ramp.color_ramp.elements
    while len(el) < len(colors):
        el.new(1.0)
    for i, c in enumerate(colors):
        el[i].position = i / len(colors)
        el[i].color = lin(c)
    nt.links.new(info.outputs["Random"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def stone_meshes(mat, n=6):
    out = []
    for i in range(n):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
        for v in bm.verts:
            v.co *= random.uniform(0.7, 1.3)
        me = bpy.data.meshes.new(f"st{i}")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat)
        out.append(me)
    return out


def tuft_meshes(mat, n=8, blades=45, length=0.16):
    out = []
    for i in range(n):
        V, F = [], []
        for _ in range(blades):
            a = random.uniform(0, 2 * math.pi)
            L = random.uniform(0.45, 1.2) * length
            r0 = random.uniform(0, length * 0.25)
            w = random.uniform(0.0025, 0.005)
            dx, dy = math.cos(a), math.sin(a)
            base = len(V)
            for k, (t, z, ww) in enumerate(((0, 0, 1), (0.45, 0.45, 0.8), (0.8, 0.55, 0.45), (1.0, 0.45, 0.08))):
                x, y = dx * (r0 + L * t), dy * (r0 + L * t)
                V.append((x - dy * w * ww, y + dx * w * ww, z * L))
                V.append((x + dy * w * ww, y - dx * w * ww, z * L))
                if k:
                    j = base + 2 * k
                    F.append((j - 2, j - 1, j + 1, j))
        me = bpy.data.meshes.new(f"tf{i}")
        me.from_pydata(V, [], F)
        me.materials.append(mat)
        out.append(me)
    return out


class Tile:
    def __init__(self, w, h, wrap_x=True):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.w, self.h, self.wrap_x = w, h, wrap_x
        self.col = bpy.context.scene.collection

    def put(self, me, x, y, z, scale, rz=None):
        """Pose une instance ; les objets proches du bord sont repetes de l'autre cote (raccord parfait)."""
        rz = random.uniform(0, 6.283) if rz is None else rz
        reach = max(scale[0], scale[1]) * (1.4 if me.name.startswith("st") else 0.3)
        xs = [x] + ([x + self.w] if self.wrap_x and x < reach else []) + ([x - self.w] if self.wrap_x and x > self.w - reach else [])
        ys = [y] + ([y + self.h] if y < reach else []) + ([y - self.h] if y > self.h - reach else [])
        rnd = random.random()
        for px in xs:
            for py in ys:
                o = bpy.data.objects.new("i", me)
                o.location = (px, py, z)
                o.scale = scale
                o.rotation_euler = (0, 0, rz)
                o.color = (rnd, rnd, rnd, 1)
                # meme nom = meme valeur "Random" impossible : la couleur vient du maillage et de l'indice
                self.col.objects.link(o)

    def stones(self, meshes, n, r0, r1, flat=(0.35, 0.6), z=0.0, region=None):
        for _ in range(n):
            x, y = random.uniform(0, self.w), random.uniform(0, self.h)
            if region and random.random() > region(x, y):
                continue
            r = random.uniform(r0, r1)
            self.put(random.choice(meshes), x, y, z, (r, r * random.uniform(0.65, 1.2), r * random.uniform(*flat)))

    def tufts(self, meshes, n, s0, s1, region=None):
        for _ in range(n):
            x, y = random.uniform(0, self.w), random.uniform(0, self.h)
            if region and random.random() > region(x, y):
                continue
            s = random.uniform(s0, s1)
            self.put(random.choice(meshes), x, y, 0.0, (s, s, s))

    def ground(self, colfn, step=0.02):
        """Sol de base : grille coloree par sommet (colfn(x, y) -> RGB 0-255, periodique)."""
        nx, ny = int((self.w + 0.6) / step), int((self.h + 0.6) / step)
        V = [(-0.3 + i * step, -0.3 + j * step, -0.004) for j in range(ny + 1) for i in range(nx + 1)]
        F = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
             for j in range(ny) for i in range(nx)]
        me = bpy.data.meshes.new("gnd")
        me.from_pydata(V, [], F)
        ca = me.color_attributes.new("c", "FLOAT_COLOR", "POINT")
        for k, (x, y, _) in enumerate(V):
            ca.data[k].color = lin(colfn(x, y))
        m = bpy.data.materials.new("g")
        m.use_nodes = True
        nt = m.node_tree
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = "c"
        nt.links.new(a.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
        nt.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.95
        me.materials.append(m)
        self.col.objects.link(bpy.data.objects.new("gnd", me))

    def render(self, name, px, py, samples=24):
        sc = bpy.context.scene
        cam = bpy.data.cameras.new("c")
        cam.type = "ORTHO"
        cam.ortho_scale = max(self.w, self.h)
        co = bpy.data.objects.new("c", cam)
        co.location = (self.w / 2, self.h / 2, 10)
        self.col.objects.link(co)
        sc.camera = co
        sun = bpy.data.lights.new("s", "SUN")
        sun.energy, sun.angle, sun.color = 2.6, math.radians(8), (1.0, 0.95, 0.86)
        so = bpy.data.objects.new("s", sun)
        so.rotation_euler = (math.radians(38), math.radians(-30), 0)
        self.col.objects.link(so)
        wd = bpy.data.worlds.new("w")
        sc.world = wd
        wd.use_nodes = True
        bg = wd.node_tree.nodes["Background"]
        bg.inputs["Color"].default_value = (0.65, 0.75, 0.95, 1)
        bg.inputs["Strength"].default_value = 0.75
        sc.render.engine = "CYCLES"
        sc.cycles.samples = samples
        sc.cycles.use_denoising = False
        sc.cycles.max_bounces = 3
        sc.cycles.filter_width = 1.2
        sc.view_settings.view_transform = "Standard"
        sc.render.resolution_x, sc.render.resolution_y = px, py
        sc.render.image_settings.file_format = "JPEG"
        sc.render.image_settings.quality = 93
        sc.render.filepath = os.path.join(OUT, name + ".jpg")
        bpy.ops.render.render(write_still=True)
        print("[blender]", name, flush=True)


def periodic(w, h, seed, scale=1):
    """Bruit fractal periodique (grilles de valeurs raccordees, 4 octaves), 0..1. Pas de bandes."""
    r = random.Random(seed)
    layers = []
    for o in range(4):
        g = 4 * scale * 2 ** o
        layers.append((g, [[r.random() for _ in range(g)] for _ in range(g)], 0.55 ** o))
    total = sum(a for _, _, a in layers)

    def f(x, y):
        v = 0.0
        for g, T, amp in layers:
            px, py = (x / w * g) % g, (y / h * g) % g
            i, j = int(px), int(py)
            u, t = px - i, py - j
            u, t = u * u * (3 - 2 * u), t * t * (3 - 2 * t)
            i1, j1 = (i + 1) % g, (j + 1) % g
            v += amp * ((T[j][i] * (1 - u) + T[j][i1] * u) * (1 - t) + (T[j1][i] * (1 - u) + T[j1][i1] * u) * t)
        return min(1.0, max(0.0, 0.5 + (v / total - 0.5) * 2.2))
    return f


def mix(a, b, t):
    return tuple(a[i] * (1 - t) + b[i] * t for i in range(3))


ASPH = [(92, 90, 89), (78, 76, 76), (106, 102, 98), (66, 64, 66), (118, 112, 104), (84, 82, 82)]
GRAV = [(176, 160, 136), (148, 134, 118), (196, 180, 154), (124, 112, 100), (168, 128, 100)]
SOIL = [(166, 98, 66), (138, 80, 54), (186, 124, 88), (112, 68, 50)]
BLADE = [(118, 134, 56), (146, 150, 66), (96, 118, 46), (182, 162, 92), (128, 140, 60)]
DRY = [(188, 164, 96), (164, 146, 82), (128, 132, 60), (204, 182, 116)]


def mats(prefix, colors, kind="stone", **kw):
    # une couleur par groupe de maillages : palette stable d'un rendu a l'autre
    out = []
    for i, c in enumerate(colors):
        m = material(f"{prefix}{i}", [c])
        out += stone_meshes(m, 3) if kind == "stone" else tuft_meshes(m, 3, **kw)
    return out


def cracks(t, n, length, z, seed, color=(16, 15, 15), r=0.0035):
    """Fissures : marches aleatoires de petits eclats sombres."""
    me = stone_meshes(material(f"crk{seed}", [color]), 3)
    rnd = random.Random(seed)
    for _ in range(n):
        x, y, a = rnd.uniform(0, t.w), rnd.uniform(0, t.h), rnd.uniform(0, 6.283)
        for _ in range(int(length / r)):
            a += rnd.uniform(-0.35, 0.35)
            x, y = (x + math.cos(a) * r) % t.w, (y + math.sin(a) * r) % t.h
            s_ = r * rnd.uniform(0.6, 1.3)
            t.put(rnd.choice(me), x, y, z, (s_, s_, s_ * 0.2))


def road_main():
    """Enrobe noir : granulats serres, reprises de goudron, taches d'huile, fissures."""
    t = Tile(4.2, 28 / 6)
    n1, n2, n3 = periodic(t.w, t.h, 1), periodic(t.w, t.h, 11, 2), periodic(t.w, t.h, 12, 8)

    def col(x, y):
        c = mix((40, 39, 41), (47, 45, 44), n1(x, y))
        c = mix(c, (38, 37, 38), max(0.0, n2(x, y) - 0.74) * 0.6)
        return mix(c, (68, 62, 55), max(0.0, n3(x, y) - 0.72) * 1.4)
    t.ground(col, 0.02)
    g = mats("a", ASPH)
    oil = lambda x, y: 0.95 if n2(x, y) > 0.74 else 1.0
    t.stones(g, 48000, 0.005, 0.0115, flat=(0.3, 0.5), z=-0.001, region=oil)
    t.stones(g, 5000, 0.011, 0.017, flat=(0.2, 0.35), z=-0.001, region=oil)
    t.stones(mats("aq", [(170, 164, 150), (140, 126, 108)]), 2200, 0.003, 0.006, flat=(0.3, 0.5), z=0.001)
    cracks(t, 9, 0.9, 0.004, 21)
    t.render("road_main", 1024, 1138, 48)


def road_edge():
    """Cote de la route : u=0 contre l'asphalte, u=1 dans l'herbe. 1,4 m x 5,6 m."""
    t = Tile(1.4, 5.6, wrap_x=False)
    j = periodic(1.4, 5.6, 5, 2)
    j2 = periodic(1.4, 5.6, 9, 1)
    ph = [(k, random.uniform(0, 6.28), a) for k, a in ((3, .016), (11, .012), (29, .010), (67, .008), (131, .005))]

    def lim(y):      # bord casse irregulier, periodique sur 5,6 m
        return 0.19 + sum(a * math.sin(2 * math.pi * k * y / 5.6 + p) for k, p, a in ph)

    def col(x, y):
        if x < lim(y):
            return (58, 56, 57)
        sand = mix(mix((170, 134, 100), (194, 166, 130), j2(x, y)), (160, 96, 62), max(0.0, j(x * 2, y * 2) - 0.45) * 1.6)
        k = min(1.0, max(0.0, (x - 0.75) / 0.45 + (j(x, y) - 0.5) * 0.6))
        return mix(sand, mix((112, 80, 52), (104, 100, 50), j2(x * 2, y)), k)
    t.ground(col, 0.012)
    t.stones(mats("ea", ASPH), 26000, 0.005, 0.011, flat=(0.3, 0.45), region=lambda x, y: 1.0 if x < lim(y) else (0.05 if x < lim(y) + 0.12 else 0))
    g = mats("eg", GRAV)
    t.stones(g, 9000, 0.005, 0.012, region=lambda x, y: 0 if x < lim(y) else max(0.08, 1.1 - x))
    t.stones(g, 500, 0.014, 0.032, region=lambda x, y: 0 if x < lim(y) + 0.05 else max(0.05, 0.8 - x))
    tf = mats("et", BLADE, "tuft", blades=30, length=0.10)
    t.tufts(tf, 900, 0.5, 1.2, region=lambda x, y: min(1.0, max(0.0, (x - 0.72) / 0.45 + (j2(x, y) - 0.5) * 0.9)))
    t.render("road_edge", 384, 1536, 32)


def road_minor():
    t = Tile(5, 5)
    n1, n2 = periodic(5, 5, 2), periodic(5, 5, 3, 2)
    t.ground(lambda x, y: mix((70, 66, 64), (92, 78, 68), max(0, n1(x, y) - 0.6) * 1.5), 0.04)
    t.stones(mats("m", ASPH), 45000, 0.006, 0.014, flat=(0.25, 0.4), z=-0.001, region=lambda x, y: 1.0 if n2(x, y) < 0.72 else 0.4)
    t.render("road_minor", 1024, 1024)


def shoulder():
    t = Tile(2.4, 2.4)
    n1 = periodic(2.4, 2.4, 4)
    t.ground(lambda x, y: mix((166, 136, 104), (198, 172, 136), n1(x, y)))
    g = mats("s", GRAV)
    t.stones(g, 14000, 0.005, 0.012)
    t.stones(g, 800, 0.014, 0.034)
    t.tufts(mats("st", DRY, "tuft", blades=18, length=0.08), 70, 0.5, 1.1)
    t.render("shoulder", 1024, 1024)


def laterite():
    t = Tile(3.5, 3.5)
    n1, n2 = periodic(3.5, 3.5, 6), periodic(3.5, 3.5, 7, 3)
    t.ground(lambda x, y: mix((150, 78, 48), (188, 108, 68), 0.6 * n1(x, y) + 0.4 * n2(x, y)))
    g = mats("l", SOIL)
    t.stones(g, 15000, 0.006, 0.016)
    t.stones(g, 600, 0.02, 0.055)
    t.tufts(mats("lt", DRY, "tuft", blades=16, length=0.09), 60, 0.5, 1.0)
    t.render("laterite", 1024, 1024)


def grass():
    t = Tile(4.5, 4.5)
    n1, n2 = periodic(4.5, 4.5, 8), periodic(4.5, 4.5, 10, 2)
    t.ground(lambda x, y: mix((88, 84, 42), (132, 98, 62), max(0, n1(x, y) - 0.5) * 2), 0.04)
    t.tufts(mats("gg", BLADE, "tuft", blades=50, length=0.14), 3600, 0.6, 1.3, region=lambda x, y: 0.35 + 0.65 * n2(x, y))
    t.tufts(mats("gd", DRY, "tuft", blades=30, length=0.17), 700, 0.6, 1.2, region=lambda x, y: n1(x, y))
    t.render("grass", 1024, 1024)


def _water(t, x, y, n1, n2, n3):
    """Eau trouble : brun-ocre, reflets du ciel en plaques, petites rides."""
    c = mix((106, 88, 60), (128, 112, 80), n1(x, y))
    c = mix(c, (150, 164, 174), max(0.0, n2(x, y) - 0.55) * 1.7)
    r = n3(x, y * 3.0)                       # petites rides horizontales, irregulieres
    return mix(c, (172, 182, 188), max(0.0, r - 0.66) * 1.1)


def _water_mesh(t, z=0.0, n=640):
    """Plan d'eau : vraies vagues (somme d'ondes periodiques), reflet du ciel selon la pente, eau profonde trouble."""
    import numpy as np
    u = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(u * t.w, u * t.h)
    rng = np.random.default_rng(12)
    H, Gx, Gy = 0.0, 0.0, 0.0
    for count, lo, hi, amp in ((10, 1, 4, 0.020), (26, 4, 14, 0.0050), (60, 14, 48, 0.0011)):
        for _ in range(count):
            f = rng.integers(lo, hi + 1)
            a = rng.normal(0.0, 0.55) + math.pi / 2                  # vent dominant : rides surtout transversales
            kx, ky = int(round(f * math.cos(a))), int(round(f * math.sin(a)))
            if not kx and not ky:
                continue
            p = rng.uniform(0, 2 * math.pi) + 2 * math.pi * (kx * X / t.w + ky * Y / t.h)
            s_, c_ = np.sin(p), np.cos(p)
            H = H + amp * s_
            Gx = Gx + amp * c_ * 2 * math.pi * kx / t.w
            Gy = Gy + amp * c_ * 2 * math.pi * ky / t.h
    N = np.dstack([-Gx, -Gy, np.ones_like(X)])
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    V = np.array([0.0, -0.82, 0.57])                                 # regard rasant, comme depuis la route
    ndv = np.clip(N @ V, 0.02, 1.0)
    Rz = np.clip(2 * ndv * N[..., 2] - V[2], 0.0, 1.0)
    Rx = 2 * ndv * N[..., 0] - V[0]
    s = np.clip(Rz * 1.25, 0, 1)[..., None]
    sky = np.array([188, 201, 214]) * (1 - s) + np.array([78, 122, 176]) * s
    cloud = np.clip((np.sin(Rx * 9 + Rz * 13) * np.sin(Rz * 21 - Rx * 5) - 0.25) * 1.6, 0, 1)[..., None]
    sky = sky * (1 - cloud) + np.array([226, 230, 234]) * cloud
    deep = np.array([52, 60, 44]) + np.clip(H * 500, -8, 14)[..., None]
    fres = np.clip(0.30 + 0.80 * (1 - ndv) ** 3, 0, 1)[..., None]
    C = deep * (1 - fres) + sky * fres
    P = np.dstack([X, Y, H * 0.3 + z]).reshape(-1, 3)
    w = n + 1
    a = (np.arange(n)[None, :] + w * np.arange(n)[:, None]).ravel()
    F = np.stack([a, a + 1, a + w + 1, a + w], 1)
    me = bpy.data.meshes.new("eau")
    me.from_pydata(P.tolist(), [], F.tolist())
    ca = me.color_attributes.new("c", "FLOAT_COLOR", "POINT")
    lc = np.ones((len(P), 4), np.float32)
    c = C.reshape(-1, 3) / 255.0
    lc[:, :3] = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    ca.data.foreach_set("color", lc.ravel())
    m = bpy.data.materials.new("eau")
    m.use_nodes = True
    nt = m.node_tree
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "c"
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(at.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], nt.nodes["Material Output"].inputs["Surface"])
    me.materials.append(m)
    t.col.objects.link(bpy.data.objects.new("eau", me))


def water(name="water", w=9.0, h=9.0):
    t = Tile(w, h)
    _water_mesh(t)
    t.render(name, 1024, 1024, 8)


def water_surface():
    water("water_surface", 9.0, 9.0)


RICE = [(132, 164, 48), (156, 180, 58), (112, 146, 42), (172, 182, 74)]


def _rice(name, ground, spacing, scale, seed):
    """Riz repique en lignes, sur boue ou sur eau. Motif de 3,6 m."""
    t = Tile(3.6, 3.6)
    ground(t)
    tf = mats("r" + name, RICE, "tuft", blades=22, length=0.13)
    n = int(round(3.6 / spacing))
    for i in range(n):
        for j in range(n):
            x, y = (i + 0.5) * 3.6 / n + random.uniform(-.03, .03), (j + 0.5) * 3.6 / n + random.uniform(-.04, .04)
            s = scale * random.uniform(0.75, 1.2)
            t.put(random.choice(tf), x, y, 0.0, (s, s, s))
    t.render(name, 1024, 1024)


def _wet(t):
    n1, n2 = periodic(3.6, 3.6, 21), periodic(3.6, 3.6, 22, 2)
    t.ground(lambda x, y: mix((82, 64, 40), (108, 90, 54), n1(x, y)) if n2(x, y) < 0.6 else (74, 80, 46), 0.02)


def paddy():
    _rice("paddy", _wet, 0.17, 1.15, 1)


def paddy_jeune():
    _rice("paddy_jeune", _wet, 0.26, 0.7, 2)


def paddy_eau():
    _rice("paddy_eau", lambda t: _water_mesh(t, -0.02, 360), 0.30, 0.45, 3)


def diguette():
    """Levee de terre : u en travers (herbe sur les cotes, terre tassee au milieu), v le long (2 m)."""
    t = Tile(1.0, 2.0, wrap_x=False)
    n1, n2 = periodic(1.0, 2.0, 41), periodic(1.0, 2.0, 42, 2)
    edge = lambda x: min(1.0, abs(x - 0.5) * 2.6)
    t.ground(lambda x, y: mix(mix((142, 104, 70), (112, 82, 54), n1(x, y)), (84, 88, 40), max(0, edge(x) - 0.55) * 2), 0.01)
    g = mats("d", [(150, 114, 80), (108, 80, 56), (168, 140, 104)])
    t.stones(g, 1500, 0.004, 0.02)
    t.tufts(mats("dt", BLADE, "tuft", blades=30, length=0.09), 420, 0.5, 1.1,
            region=lambda x, y: max(0.04, edge(x) ** 2 - 0.15 + (n2(x, y) - 0.5) * 0.5))
    t.render("diguette", 384, 768)


def mud():
    t = Tile(3, 3)
    n1, n2 = periodic(3, 3, 51), periodic(3, 3, 52, 3)
    t.ground(lambda x, y: mix((88, 66, 46), (124, 98, 68), 0.6 * n1(x, y) + 0.4 * n2(x, y)))
    t.stones(mats("mu", [(96, 72, 50), (130, 104, 76), (70, 54, 40)]), 4000, 0.006, 0.03, flat=(0.15, 0.35))
    t.render("mud", 768, 768)


def trottoir():
    """Trottoir beton : dalles de 0,8 m aux teintes differentes, joints creux, fissures, taches, gravillons."""
    t = Tile(3.2, 3.2)
    n1, n2, n3 = periodic(3.2, 3.2, 61), periodic(3.2, 3.2, 62, 3), periodic(3.2, 3.2, 63, 10)
    rnd = random.Random(64)
    tone = [[rnd.uniform(0.86, 1.08) for _ in range(4)] for _ in range(4)]

    def col(x, y):
        c = mix((112, 108, 102), (142, 136, 126), n1(x, y))
        c = tuple(v * tone[int(y / 0.8) % 4][int(x / 0.8) % 4] for v in c)
        c = mix(c, (74, 66, 56), max(0.0, n2(x, y) - 0.6) * 1.8)
        c = mix(c, (168, 162, 150), max(0.0, n3(x, y) - 0.7) * 1.2)
        d = min(x % 0.8, 0.8 - x % 0.8, y % 0.8, 0.8 - y % 0.8)
        if d < 0.008:
            return (40, 36, 30)
        return mix(c, (88, 80, 68), max(0.0, 1 - (d - 0.008) / 0.035))
    t.ground(col, 0.006)
    t.stones(mats("tr", [(164, 156, 142), (84, 78, 70), (124, 106, 90)]), 16000, 0.002, 0.006, flat=(0.2, 0.4))
    t.stones(mats("trg", GRAV), 350, 0.006, 0.014)
    cracks(t, 7, 0.7, 0.003, 65, (38, 34, 30), 0.0028)
    t.render("trottoir", 1024, 1024, 48)


def bordure():
    """Bordure en blocs de beton (0,8 m), joints et salissures."""
    t = Tile(3.2, 0.8)
    n1, n2 = periodic(3.2, 0.8, 71, 2), periodic(3.2, 0.8, 72, 6)

    def col(x, y):
        if min(x % 0.8, 0.8 - x % 0.8) < 0.012:
            return (38, 34, 28)
        return mix(mix((110, 106, 98), (146, 140, 128), n1(x, y)), (72, 62, 50), max(0.0, n2(x, y) - 0.55) * 1.7)
    t.ground(col, 0.006)
    t.stones(mats("bo", [(160, 154, 142), (78, 72, 64), (128, 114, 98)]), 6000, 0.002, 0.009, flat=(0.2, 0.4))
    t.render("bordure", 1024, 256, 48)


JOBS = dict(water=water, water_surface=water_surface, paddy=paddy, paddy_jeune=paddy_jeune, paddy_eau=paddy_eau,
            diguette=diguette, mud=mud, trottoir=trottoir, bordure=bordure, road_main=road_main, road_edge=road_edge, road_minor=road_minor, shoulder=shoulder, laterite=laterite, grass=grass)
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
# eau : image fournie par le proprietaire (eau sale), rendue seulement si on la demande par son nom
for name in (args or [k for k in JOBS if k not in ("water", "water_surface")]):
    random.seed(sum(map(ord, name)))
    JOBS[name]()
