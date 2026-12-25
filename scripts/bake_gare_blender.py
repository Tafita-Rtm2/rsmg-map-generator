"""Textures HD de la gare rendues avec Blender (bpy) : vraie geometrie (tole, briques, pierres, gravillons, brins d'herbe) eclairee et
vue de dessus, posee a la place exacte de chaque vignette des atlas gnd04 / gnd05 / gnd07 (UV inchanges). Sortie : assets/gare_hd/.
  python3 scripts/bake_gare_blender.py        (module bpy, Python 3.11)"""
import math, os, random, sys, tempfile
import bpy
import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
OUT, SRC, RES = f"{ROOT}/gare_hd", f"{ROOT}/gare", 512
rnd = random.Random(7)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = 10
    s.cycles.use_denoising = False
    s.render.resolution_x = s.render.resolution_y = RES
    s.view_settings.view_transform = "Standard"
    cam = bpy.data.cameras.new("c")
    cam.type, cam.ortho_scale = "ORTHO", 2.0
    o = bpy.data.objects.new("c", cam)
    o.location = (0, 0, 5)
    s.collection.objects.link(o)
    s.camera = o
    sun = bpy.data.lights.new("s", "SUN")
    sun.energy, sun.angle = 3.0, 0.1
    so = bpy.data.objects.new("s", sun)
    so.rotation_euler = (math.radians(-35), math.radians(30), 0)
    s.collection.objects.link(so)
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.6, 0.7, 0.85, 1)
    bg.inputs[1].default_value = 0.7


def mat(col, rough=0.85, metal=0.0, noise=40.0, amp=0.25, bump=0.3):
    m = bpy.data.materials.new("m")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    geo = n.new("ShaderNodeNewGeometry")
    t = n.new("ShaderNodeTexNoise")
    t.inputs["Scale"].default_value, t.inputs["Detail"].default_value = noise, 8
    l.new(geo.outputs["Position"], t.inputs["Vector"])
    r = n.new("ShaderNodeValToRGB")
    lin = [(c / 255) ** 2.2 for c in col]
    r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.3, 0.7
    r.color_ramp.elements[0].color = [c * (1 - amp) for c in lin] + [1]
    r.color_ramp.elements[1].color = [min(c * (1 + amp), 1) for c in lin] + [1]
    l.new(t.outputs["Fac"], r.inputs[0])
    l.new(r.outputs[0], b.inputs["Base Color"])
    bp = n.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = bump, 0.02
    fine = n.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = noise * 4
    l.new(geo.outputs["Position"], fine.inputs["Vector"])
    l.new(fine.outputs["Fac"], bp.inputs["Height"])
    l.new(bp.outputs[0], b.inputs["Normal"])
    return m


def mesh(V, F, m):
    me = bpy.data.meshes.new("g")
    me.from_pydata(V, [], F)
    me.materials.append(m)
    o = bpy.data.objects.new("g", me)
    bpy.context.scene.collection.objects.link(o)
    return o


def plane(m, z=0.0):
    mesh([(-1.2, -1.2, z), (1.2, -1.2, z), (1.2, 1.2, z), (-1.2, 1.2, z)], [(0, 1, 2, 3)], m)


def box(x, y, w, h, d, m, bev=0.01):
    V = [(x + sx * w / 2, y + sy * h / 2, z) for z in (0, d) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    o = mesh(V, F, m)
    md = o.modifiers.new("b", "BEVEL")
    md.width, md.segments = bev, 2


def plaster(col):
    plane(mat(col, noise=3, amp=0.12, bump=0.6))


def corrugated(col, ribs, metal=0.6, rough=0.4, rust=False):
    n = ribs * 16
    xs = np.linspace(-1.1, 1.1, n + 1)
    z = 0.035 * np.sin(xs * math.pi * ribs)
    V = [(x, y, h) for x, h in zip(xs, z) for y in (-1.2, 1.2)]
    F = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n)]
    mesh(V, F, mat(col, rough, metal, noise=4 if rust else 8, amp=0.45 if rust else 0.1, bump=0.25))


def bricks(col, joint, rows, ratio, irregular=0.0):
    plane(mat(joint, noise=30, amp=0.2), 0.0)
    ms = [mat([min(255, c * k) for c in col], noise=25, amp=0.22, bump=0.7) for k in (0.82, 0.93, 1.0, 1.08, 1.18)]
    h = 2.0 / rows
    for r in range(rows + 1):
        x = -1.2 - (r % 2) * h * ratio / 2
        while x < 1.2:
            w = h * ratio * (1 + rnd.uniform(-irregular, irregular))
            box(x + w / 2, -1 + r * h, w - h * 0.12, h * (0.86 - rnd.random() * irregular * 0.3), 0.04 + rnd.random() * (0.01 + irregular * 0.07),
                rnd.choice(ms), 0.008 + irregular * 0.03)
            x += w


def gravel(col):
    plane(mat(col, noise=12, amp=0.25, bump=0.8))
    ms = [mat([min(255, c * k) for c in col], rough=0.75, noise=60, amp=0.2) for k in (0.7, 0.9, 1.1, 1.45)]
    for m, num in zip(ms, (2200, 2600, 1800, 350)):
        V, F = [], []
        for _ in range(num):
            x, y, s, a = rnd.uniform(-1.05, 1.05), rnd.uniform(-1.05, 1.05), rnd.uniform(0.008, 0.022), rnd.random() * 6.28
            b = len(V)
            V += [(x + s * math.cos(a + k * 1.256), y + s * math.sin(a + k * 1.256), 0.0) for k in range(5)] + [(x, y, s * 0.6)]
            F += [(b + k, b + (k + 1) % 5, b + 5) for k in range(5)]
        mesh(V, F, m)


def grass(col):
    plane(mat([c * 0.55 for c in col], noise=6, amp=0.35))
    ms = [mat([min(255, c * k) for c in col], rough=0.6, noise=2, amp=0.2, bump=0) for k in (0.8, 1.0, 1.2, 1.45)]
    for m in ms:
        V, F = [], []
        for _ in range(2600):
            x, y, a, ln = rnd.uniform(-1.1, 1.1), rnd.uniform(-1.1, 1.1), rnd.random() * 6.28, rnd.uniform(0.04, 0.13)
            dx, dy, b = math.cos(a), math.sin(a), len(V)
            V += [(x - dy * 0.006, y + dx * 0.006, 0), (x + dy * 0.006, y - dx * 0.006, 0),
                  (x + dx * ln * 0.6, y + dy * ln * 0.6, ln * 0.7), (x + dx * ln * 1.1, y + dy * ln * 1.1, ln * 0.8)]
            F += [(b, b + 1, b + 2), (b + 2, b + 1, b + 3)]
        mesh(V, F, m)


CACHE = {}


def render(fn, *a):
    if fn in (gravel, grass) and fn in CACHE:       # un seul rendu, reteinte par vignette
        return CACHE[fn]
    reset()
    fn(*a)
    p = os.path.join(tempfile.gettempdir(), "bake.png")
    bpy.context.scene.render.filepath = p
    bpy.ops.render.render(write_still=True)
    CACHE[fn] = Image.open(p).convert("RGB")
    return CACHE[fn]


def tint(img, mean):
    a = np.asarray(img, float)
    return Image.fromarray(np.clip(a * (mean / np.maximum(a.reshape(-1, 3).mean(0), 1)), 0, 255).astype(np.uint8))


# boites (x0, y0, x1, y1) en pixels de l'atlas 512
TILES = {
    "04": [((417, 35, 487, 105), corrugated, (9,)), ((36, 37, 150, 113), plaster, None), ((173, 38, 284, 113), plaster, None),
           ((295, 38, 415, 111), bricks, ((178, 110, 82), (185, 172, 155), 22, 2.6)), ((32, 119, 155, 201), plaster, None),
           ((415, 119, 505, 179), corrugated, (12, 0.6, 0.45, True)), ((297, 120, 409, 183), corrugated, (10, 0.2, 0.4)),
           ((175, 122, 286, 197), bricks, ((135, 126, 112), (165, 158, 145), 11, 1.7, 0.4)), ((297, 188, 402, 258), corrugated, (7, 0.6, 0.45, True)),
           ((164, 205, 286, 288), corrugated, (22,))],
    "05": [(b, gravel, None) for b in ((134, 0, 271, 113), (285, 0, 405, 120), (16, 6, 124, 113), (12, 131, 201, 218),
                                        (203, 132, 314, 218), (318, 139, 425, 215))] +
          [(b, grass, None) for b in ((12, 227, 123, 335), (308, 341, 356, 372),
                                       (364, 341, 404, 380), (408, 341, 456, 388), (459, 343, 505, 387), (307, 390, 408, 414),
                                       (417, 391, 447, 421), (451, 391, 501, 428))],
    "07": [(b, grass, None) for b in ((139, 2, 236, 98), (0, 3, 119, 77), (247, 3, 363, 116), (372, 6, 482, 113), (354, 123, 475, 214),
                                       (0, 124, 247, 181), (269, 124, 341, 197))],
}


def main():
    os.makedirs(OUT, exist_ok=True)
    for n in sys.argv[1:] or ("01", "02", "04", "05", "07", "10", "12"):
        im = Image.open(f"{SRC}/gnd{n}.png")
        alpha = im.getchannel("A").resize((2048, 2048), Image.LANCZOS) if "A" in im.getbands() else None
        src = np.asarray(im.convert("RGB"), float)
        big = im.convert("RGB").resize((2048, 2048), Image.LANCZOS).filter(ImageFilter.UnsharpMask(3, 90, 2))
        for (x0, y0, x1, y1), fn, args in TILES.get(n, []):
            reg = src[y0:y1, x0:x1].reshape(-1, 3)
            mean = reg[reg.sum(1) > 40].mean(0)
            w, h = (x1 - x0) * 4, (y1 - y0) * 4
            old = np.asarray(big.crop((x0 * 4, y0 * 4, x1 * 4, y1 * 4)), float)
            if fn is grass:                        # herbe : brins rendus, avec les variations de couleur de la photo
                k = max(w, h)
                hd = tint(render(grass, list(mean)).resize((k, k), Image.LANCZOS).crop((0, 0, w, h)), mean)
                new = 0.75 * np.asarray(hd, float) + 0.25 * old
            else:                                  # route et murs : la photo reste (bords, lignes, rouille), Blender ajoute le relief
                col = (128, 128, 128)
                r = render(gravel, list(col)) if fn is gravel else render(plaster, list(col))
                t = np.asarray(r.convert("L").resize((384, 384), Image.LANCZOS), float)
                t /= t.mean()
                d = np.tile(t, (h // 384 + 1, w // 384 + 1))[:h, :w]
                new = old * (1 + (0.3 if fn is gravel else 0.8) * (d - 1))[..., None]
            big.paste(Image.fromarray(np.clip(new, 0, 255).astype(np.uint8)), (x0 * 4, y0 * 4))
            print(n, fn.__name__, (x0, y0), flush=True)
        if alpha is not None:
            big.putalpha(alpha)
        big.save(f"{OUT}/gnd{n}.png", optimize=True)


if __name__ == "__main__":
    main()
