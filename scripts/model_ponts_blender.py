"""Modeles des ponts (Blender) : modules de 5 m exportes dans assets/ponts/ponts.npz + textures acier/beton.
Lancer : blender -b --factory-startup -P scripts/model_ponts_blender.py
Repere d'un module : x = sens du pont (0..5), y = lateral, z = 0 au niveau de la chaussee."""
import bpy, bmesh, math, os, random
import numpy as np
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/assets/ponts"
L, H, YT, HW = 5.0, 5.8, 4.85, 5.15          # panneau, hauteur treillis, axe des poutres, demi-tablier
S, C = "acier_pont", "beton_pont"
mods = {}


def add(mod, mat, verts, faces):
    mods.setdefault(mod, {}).setdefault(mat, []).append((verts, faces))


def prism(mod, mat, ring0, ring1):
    n = len(ring0)
    f = [list(range(n))[::-1], [n + i for i in range(n)]]
    f += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    add(mod, mat, [Vector(p) for p in ring0 + ring1], f)


def beam(mod, mat, a, b, w, h):
    """Poutre rectangulaire de a vers b (w = largeur laterale, h = epaisseur dans le plan vertical)."""
    a, b = Vector(a), Vector(b)
    d = (b - a).normalized()
    side = d.cross(Vector((0, 0, 1)))
    side = side.normalized() if side.length > 1e-6 else Vector((0, -1, 0))
    up = side.cross(d).normalized()
    ring = [-side * w / 2 - up * h / 2, side * w / 2 - up * h / 2, side * w / 2 + up * h / 2, -side * w / 2 + up * h / 2]
    prism(mod, mat, [a + r for r in ring], [b + r for r in ring])


def box(mod, mat, x0, x1, y0, y1, z0, z1):
    prism(mod, mat, [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
          [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)])


def gusset(mod, x, y, z):
    box(mod, S, x - 0.38, x + 0.38, y - 0.19, y + 0.19, z - 0.3, z + 0.3)


def deck_truss(m):
    box(m, C, 0, L, -HW, HW, -0.45, -0.05)
    for y in (-3.0, 0.0, 3.0):
        box(m, S, 0, L, y - 0.12, y + 0.12, -0.85, -0.45)          # longerons
    box(m, S, -0.15, 0.15, -HW, HW, -1.0, -0.45)                   # entretoise
    for s in (-1, 1):
        box(m, S, 0, L, s * YT - 0.17, s * YT + 0.17, -0.6, 0.15)  # membrure basse
        for z in (0.55, 0.9):
            box(m, S, 0, L, s * 4.5 - 0.04, s * 4.5 + 0.04, z - 0.09, z + 0.09)   # glissiere
        for x in (0.6, 2.3, 4.0):
            box(m, S, x - 0.05, x + 0.05, s * 4.57 - 0.05, s * 4.57 + 0.05, -0.05, 0.95)


def top(m, x0, x1):
    for s in (-1, 1):
        beam(m, S, (x0, s * YT, H), (x1, s * YT, H), 0.32, 0.36)
    beam(m, S, (x0, -YT, H), (x1, YT, H), 0.1, 0.12)               # contreventement en X
    beam(m, S, (x0, YT, H), (x1, -YT, H), 0.1, 0.12)


def portal(m, x):
    box(m, S, x - 0.11, x + 0.11, -YT, YT, H - 0.2, H + 0.12)


for name, rise in (("truss_a", True), ("truss_b", False)):
    deck_truss(name)
    top(name, 0, L)
    portal(name, 0)
    for s in (-1, 1):
        y = s * YT
        beam(name, S, (0, y, 0), (0, y, H), 0.26, 0.24)
        beam(name, S, (0, y, 0 if rise else H), (L, y, H if rise else 0), 0.24, 0.28)
        gusset(name, 0.0, y, 0.15)
        gusset(name, 0.0, y, H - 0.1)
for name, a, b in (("truss_start", (0, 0.0), (L, H)), ("truss_end", (0, H), (L, 0.0))):
    deck_truss(name)
    if name == "truss_end":            # a l'entree, le portique vient du panneau suivant (sinon 2 poutres superposees = noir)
        portal(name, 0)
    for s in (-1, 1):
        y = s * YT
        beam(name, S, (a[0], y, a[1]), (b[0], y, b[1]), 0.34, 0.4)   # montant d'extremite incline
        if name == "truss_end":
            beam(name, S, (0, y, 0), (0, y, H), 0.26, 0.24)
            gusset(name, 0.0, y, H - 0.1)
        gusset(name, 0.0 if name == "truss_start" else L, y, 0.15)

# pont en poutres beton avec garde-corps metallique
box("beam", C, 0, L, -HW, HW, -0.4, -0.05)
for y in (-3.3, 0.0, 3.3):
    box("beam", C, 0, L, y - 0.3, y + 0.3, -1.6, -0.4)
box("beam", C, -0.2, 0.2, -3.3, 3.3, -1.3, -0.4)
for s in (-1, 1):
    y0, y1 = sorted((s * 4.55, s * HW))
    box("beam", C, 0, L, y0, y1, -0.05, 0.25)                       # trottoir / corniche
    for z in (0.7, 1.18):
        box("beam", S, 0, L, s * 4.95 - 0.045, s * 4.95 + 0.045, z - 0.045, z + 0.045)
    for i in range(4):
        x = 0.1 + i * 1.25
        box("beam", S, x - 0.045, x + 0.045, s * 4.95 - 0.045, s * 4.95 + 0.045, 0.25, 1.18)

# pile : fut de hauteur 1 (etire a la pose), nez arrondis ; chevetre sous le tablier (z = 0 -> dessus)
ring = [(0.7 * math.cos(t), (3.0 if math.sin(t) >= 0 else -3.0) + 0.7 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 13)[:-1]]
prism("pier", C, [(x, y, 0) for x, y in ring], [(x, y, 1) for x, y in ring])
box("cap", C, -0.95, 0.95, -4.6, 4.6, -0.8, 0)

# ---------------------------------------------------------------- export (normales sortantes, UV en boite, 2 m par texture)
data = {}
for mod, by_mat in mods.items():
    for mat, parts in by_mat.items():
        V, UV, F = [], [], []
        for verts, faces in parts:
            bm = bmesh.new()
            bv = [bm.verts.new(v) for v in verts]
            for f in faces:
                bm.faces.new([bv[i] for i in f])
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.normal_update()
            for f in bm.faces:
                ax = max(range(3), key=lambda k: abs(f.normal[k]))
                u, v = [(1, 2), (0, 2), (0, 1)][ax]
                base = len(V)
                for lp in f.loops:
                    V.append(tuple(lp.vert.co))
                    UV.append((lp.vert.co[u] / 2.0, lp.vert.co[v] / 2.0))
                F += [(base, base + k, base + k + 1) for k in range(1, len(f.loops) - 1)]
            bm.free()
        data[f"{mod}|{mat}|V"] = np.array(V, np.float32)
        data[f"{mod}|{mat}|UV"] = np.array(UV, np.float32)
        data[f"{mod}|{mat}|F"] = np.array(F, np.int32)
np.savez_compressed(f"{OUT}/ponts.npz", **data)
print({m: sum(len(data[f"{m}|{k}|F"]) for k in v) for m, v in mods.items()})


# ---------------------------------------------------------------- textures rendues (Cycles, vue de dessus de 2 x 2 m)
def bake(name, base, rough, metal, bump, rivets):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.5
    noise.inputs["Detail"].default_value = 12
    noise.inputs["Roughness"].default_value = 0.75
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[1].position = 0.7
    ramp.color_ramp.elements[0].color = (*[c * 0.6 for c in base], 1)
    ramp.color_ramp.elements[1].color = (*base, 1)
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    bpy.ops.mesh.primitive_plane_add(size=2.4)
    bpy.context.object.data.materials.append(mat)
    if rivets:
        for y in (-0.86, -0.72, 0.72, 0.86):
            for i in range(14):
                bpy.ops.mesh.primitive_uv_sphere_add(radius=0.035, location=(-0.93 + i * 0.143, y, 0))
                bpy.context.object.data.materials.append(mat)
    cam = bpy.data.cameras.new("c")
    cam.type, cam.ortho_scale = "ORTHO", 2.0
    ob = bpy.data.objects.new("c", cam)
    ob.location = (0, 0, 5)
    sc.collection.objects.link(ob)
    sun = bpy.data.objects.new("s", bpy.data.lights.new("s", "SUN"))
    sun.data.energy, sun.rotation_euler = 3.0, (math.radians(40), math.radians(25), 0)
    sc.collection.objects.link(sun)
    sc.world = bpy.data.worlds.new("w")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.6, 0.65, 0.75, 1)
    sc.camera, sc.render.engine, sc.cycles.samples = ob, "CYCLES", 24
    sc.cycles.use_denoising = False
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x = sc.render.resolution_y = 1024
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 90
    sc.render.filepath = f"{OUT}/{name}.jpg"
    bpy.ops.render.render(write_still=True)


bake(S, (0.34, 0.36, 0.37), 0.5, 0.45, 0.25, True)
bake(C, (0.45, 0.43, 0.39), 0.9, 0.0, 0.6, False)
