#!/usr/bin/env python3
"""Image de fond de l'apercu (assets/preview_bg.jpg) : route des hauts plateaux, rizieres, maisons, collines.
Usage : blender -b --factory-startup -P scripts/bake_preview_blender.py"""
import bpy, math, os, random
from mathutils import Vector, noise

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "..", "assets", "blender")
random.seed(5)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def lin(c):
    return tuple((v / 255) ** 2.2 for v in c) + (1.0,)


def mat(color=None, tex=None, rough=0.9):
    m = bpy.data.materials.new("m")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    if tex:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(os.path.join(TEX, tex + ".jpg"))
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = lin(color)
    return m


def mesh(V, F, m, UV=None):
    me = bpy.data.meshes.new("o")
    me.from_pydata(V, [], F)
    if UV:
        uv = me.uv_layers.new()
        for k, vi in enumerate(v for f in F for v in f):
            uv.data[k].uv = UV[vi]
    me.materials.append(m)
    o = bpy.data.objects.new("o", me)
    sc.collection.objects.link(o)
    return o


def road_x(y):
    return 9.0 * math.sin(y / 55.0)


def height(x, y):
    d = abs(x - road_x(y))
    far = max(0.0, min(1.0, (d - 45) / 90.0)) + max(0.0, min(1.0, (y - 230) / 120.0))
    return min(1.0, far) * (16 + 22 * noise.noise(Vector((x / 90.0, y / 90.0, 0.3))))


def grid(x0, x1, y0, y1, step, m, zoff=0.0, scale=4.5):
    nx, ny = int((x1 - x0) / step) + 1, int((y1 - y0) / step) + 1
    V = [(x0 + i * step, y0 + j * step, height(x0 + i * step, y0 + j * step) + zoff) for j in range(ny) for i in range(nx)]
    F = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)]
    mesh(V, F, m, [(v[0] / scale, v[1] / scale) for v in V])


grid(-280, 280, -40, 460, 6.0, mat(tex="grass"), -0.05)


def ribbon(o0, o1, z, m, vlen, u0=0.0, u1=1.0):
    V, UV, F = [], [], []
    for k, y in enumerate(range(-40, 432, 3)):
        for o, u in ((o0, u0), (o1, u1)):
            V.append((road_x(y) + o, y, height(road_x(y), y) + z))
            UV.append((u, y / vlen))
        if k:
            F.append((2 * k - 2, 2 * k - 1, 2 * k + 1, 2 * k))
    mesh(V, F, m, UV)


ribbon(-4.2, 4.2, 0.08, mat((52, 52, 56)), 6)
ribbon(4.2, 6.4, 0.06, mat(tex="road_edge"), 5.6)
ribbon(-6.4, -4.2, 0.06, mat(tex="road_edge"), 5.6, 1.0, 0.0)

paddies = [mat(tex=n) for n in ("paddy", "paddy", "paddy_jeune", "paddy_eau")]
dike = mat((126, 92, 62))
for side in (-1, 1):
    for j in range(16):
        for i in range(3):
            y0, x0 = -20 + j * 13.0, side * (10 + i * 12.0)
            q = [(x0 + road_x(y0 + b * 13) + side * a * 12 + random.uniform(-1, 1), y0 + b * 13) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            if side < 0:
                q = q[::-1]
            mesh([(x, y, 0.03) for x, y in q], [(0, 1, 2, 3)], random.choice(paddies), [(x / 4, y / 4) for x, y in q])
            for a, b in ((q[0], q[1]), (q[1], q[2])):
                d = Vector((b[0] - a[0], b[1] - a[1], 0)).normalized()
                n = Vector((-d.y, d.x, 0)) * 0.4
                A, B = Vector((*a, 0)), Vector((*b, 0))
                mesh([A - n, B - n, B + Vector((0, 0, 0.45)), A + Vector((0, 0, 0.45)), A + n, B + n],
                     [(0, 1, 2, 3), (3, 2, 5, 4)], dike)


def box(x, y, z, w, d, h, m):
    V = [(x + a * w / 2, y + b * d / 2, z + c * h) for c in (0, 1) for b in (-1, 1) for a in (-1, 1)]
    mesh(V, [(0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6), (4, 5, 7, 6)], m)


walls = [mat(c) for c in ((214, 176, 128), (196, 110, 82), (228, 214, 188), (210, 150, 90), (232, 190, 110))]
roofs = [mat(c) for c in ((166, 62, 44), (178, 82, 50), (132, 56, 42), (128, 134, 142))]
dark = mat((58, 66, 78))


def house(x, y, s=1.0):
    z, w, d, h = height(x, y), 6 * s, 5 * s, random.choice((3.2, 5.6)) * s
    box(x, y, z, w, d, h, random.choice(walls))
    V = [(x - w / 2 - .3, y - d / 2 - .3, z + h), (x + w / 2 + .3, y - d / 2 - .3, z + h), (x + w / 2 + .3, y + d / 2 + .3, z + h),
         (x - w / 2 - .3, y + d / 2 + .3, z + h), (x - w / 2 - .3, y, z + h + 2 * s), (x + w / 2 + .3, y, z + h + 2 * s)]
    mesh(V, [(0, 1, 5, 4), (2, 3, 4, 5), (0, 4, 3), (1, 2, 5)], random.choice(roofs))
    for k in (-1.8, 0, 1.8):
        for lv in range(int(h / (2.4 * s))):
            box(x + k * s, y - d / 2 - 0.02, z + (0.9 + lv * 2.4) * s, 0.8 * s, 0.05, 1.1 * s, dark)


for _ in range(520):
    side, y = random.choice((-1, 1)), random.uniform(30, 420)
    x = road_x(y) + side * (random.uniform(50, 200) if y < 190 else random.uniform(8, 200))
    house(x, y)
for y in (34, 62, 118, 160):
    house(road_x(y) + 10.5, y, 0.9)

leaf = [mat(c) for c in ((62, 94, 44), (84, 112, 50), (48, 78, 40), (104, 122, 58))]
trunk = mat((96, 70, 50))
blob = []
for m in leaf:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0)
    o = bpy.context.object
    for v in o.data.vertices:
        v.co *= 1.0 + 0.45 * noise.noise(v.co * 3.1)
    o.data.materials.append(m)
    blob.append(o.data)
    bpy.data.objects.remove(o)
for _ in range(2200):
    side, y = random.choice((-1, 1)), random.uniform(-10, 440)
    x = road_x(y) + side * (random.uniform(46, 230) if y < 200 else random.uniform(8, 230))
    z, s = height(x, y), random.uniform(1.0, 2.6)
    box(x, y, z, 0.35, 0.35, s * 1.2, trunk)
    for _ in range(3):
        o = bpy.data.objects.new("t", random.choice(blob))
        o.location = (x + random.uniform(-.7, .7) * s, y + random.uniform(-.7, .7) * s, z + s * 1.3 + random.uniform(0, .8) * s)
        r = s * random.uniform(0.6, 0.95)
        o.scale = (r, r, r * random.uniform(.8, 1.3))
        sc.collection.objects.link(o)

# un taxi-brousse sur la route
white, black = mat((235, 234, 228), rough=0.4), mat((28, 28, 30))
vx, vy = road_x(20) + 2.0, 20
box(vx, vy, 0.6, 2.1, 5.0, 1.9, white)
box(vx, vy, 1.55, 2.14, 4.2, 0.65, dark)
box(vx, vy, 2.5, 1.8, 3.4, 0.45, mat((60, 90, 150)))
for a in (-1, 1):
    for b in (-1.7, 1.7):
        box(vx + a * 0.95, vy + b, 0.15, 0.3, 0.8, 0.75, black)

cam = bpy.data.cameras.new("c")
cam.lens, cam.clip_end = 30, 3000
co = bpy.data.objects.new("c", cam)
sc.collection.objects.link(co)
sc.camera = co
co.location = (road_x(-22) + 3, -24, 11)
co.rotation_euler = (Vector((road_x(70) - 1, 70, 3)) - co.location).to_track_quat("-Z", "Y").to_euler()
sun = bpy.data.lights.new("s", "SUN")
sun.energy, sun.color, sun.angle = 3.6, (1.0, 0.86, 0.66), 0.03
so = bpy.data.objects.new("s", sun)
so.rotation_euler = (math.radians(58), math.radians(-42), 0)
sc.collection.objects.link(so)
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
nt = w.node_tree
tc = nt.nodes.new("ShaderNodeTexCoord")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
ramp = nt.nodes.new("ShaderNodeValToRGB")
nt.links.new(tc.outputs["Generated"], sep.inputs[0])
nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
ramp.color_ramp.elements[0].color = lin((232, 214, 196))
ramp.color_ramp.elements[1].position = 0.28
ramp.color_ramp.elements[1].color = lin((86, 138, 204))
nz = nt.nodes.new("ShaderNodeTexNoise")
nz.inputs["Scale"].default_value = 3.0
nz.inputs["Detail"].default_value = 9.0
mp = nt.nodes.new("ShaderNodeMapping")
mp.inputs["Scale"].default_value = (1.0, 1.0, 3.5)
nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
cl = nt.nodes.new("ShaderNodeMapRange")
cl.inputs["From Min"].default_value, cl.inputs["From Max"].default_value = 0.52, 0.72
nt.links.new(nz.outputs["Fac"], cl.inputs["Value"])
mix = nt.nodes.new("ShaderNodeMixRGB")
nt.links.new(cl.outputs["Result"], mix.inputs["Fac"])
nt.links.new(ramp.outputs["Color"], mix.inputs["Color1"])
mix.inputs["Color2"].default_value = (0.95, 0.91, 0.88, 1)
nt.links.new(mix.outputs["Color"], nt.nodes["Background"].inputs["Color"])
nt.nodes["Background"].inputs["Strength"].default_value = 0.85

sc.render.engine = "CYCLES"
sc.cycles.samples = 40
sc.cycles.use_denoising = False
sc.view_settings.view_transform = "Standard"
sc.render.resolution_x = sc.render.resolution_y = 1024
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 92
sc.render.filepath = os.path.join(HERE, "..", "assets", "preview_bg.jpg")
bpy.ops.render.render(write_still=True)
print("[apercu] ok")
