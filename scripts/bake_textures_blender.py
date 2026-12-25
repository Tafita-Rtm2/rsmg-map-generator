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
    """Bruit lisse periodique (somme de sinus a frequences entieres), 0..1."""
    r = random.Random(seed)
    waves = [(r.randint(-3, 3) * scale, r.randint(-3, 3) * scale, r.uniform(0, 6.28)) for _ in range(7)]

    def f(x, y):
        s = sum(math.sin(2 * math.pi * (a * x / w + b * y / h) + p) for a, b, p in waves)
        return min(1.0, max(0.0, 0.5 + s / 5.0))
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


def road_main():
    t = Tile(4.2, 28 / 6)
    n1 = periodic(t.w, t.h, 1)
    t.ground(lambda x, y: mix((52, 51, 53), (66, 63, 62), n1(x, y)), 0.04)
    g = mats("a", ASPH)
    t.stones(g, 75000, 0.005, 0.010, flat=(0.25, 0.4), z=-0.001)
    t.stones(g, 5000, 0.010, 0.016, flat=(0.18, 0.3), z=-0.001)
    t.render("road_main", 1024, 1138)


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
        sand = mix((170, 140, 108), (196, 170, 134), j2(x, y))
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


JOBS = dict(road_main=road_main, road_edge=road_edge, road_minor=road_minor, shoulder=shoulder, laterite=laterite, grass=grass)
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
for name in (args or JOBS):
    random.seed(sum(map(ord, name)))
    JOBS[name]()
