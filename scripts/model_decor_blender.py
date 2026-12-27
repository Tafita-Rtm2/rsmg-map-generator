"""Decor modele avec Blender : plaques (supports, cadres), etals de marche, maisons modernes malgaches.
Sorties (deja incluses dans le depot, Blender n'est PAS necessaire pour generer la carte) :
  assets/decor/decor.npz          modeles (V, UV, F par module et materiau)
  assets/decor/deco_marche.jpg    atlas des marches et des supports de plaques (rendu Cycles)
  assets/decor/deco_maison.jpg    atlas des maisons : murs, tuiles, fenetres, portes (rendu Cycles)
Lancer : blender -b --factory-startup -P scripts/model_decor_blender.py [-- --apercu dossier]
     ou : python scripts/model_decor_blender.py [--apercu dossier]   (module pip `bpy`)
Repere d'un module : x = le long de la facade, +y = avant (cote route), z = 0 au sol."""
import bpy, bmesh, math, os, random, sys, tempfile
import numpy as np
from mathutils import Vector, Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/assets/decor"
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
PREVIEW = ARGS[ARGS.index("--apercu") + 1] if "--apercu" in ARGS else None
R = random.Random(7)


# =================================================================== outils Blender
def lin(c):
    return tuple(((v / 255 + 0.055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92 for v in c) + (1.0,)


_mats = {}


def pmat(c, rough=0.75, metal=0.0, noise=0.0, scale=14.0, stretch=(1, 1, 1), bump=0.0):
    """Materiau procedural : couleur sRGB, variation de teinte par bruit, relief."""
    key = (c, rough, metal, noise, scale, stretch, bump)
    if key in _mats:
        return _mats[key]
    m = bpy.data.materials.new(f"m{len(_mats)}")
    m.use_nodes = True
    nt = m.node_tree
    bs = nt.nodes["Principled BSDF"]
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Base Color"].default_value = lin(c)
    if noise or bump:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = stretch
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = 6.0
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
        if noise:
            rp = nt.nodes.new("ShaderNodeValToRGB")
            a = lin(tuple(max(0, int(v * (1 - noise))) for v in c))
            b = lin(tuple(min(255, int(v * (1 + noise))) for v in c))
            rp.color_ramp.elements[0].position, rp.color_ramp.elements[0].color = 0.35, a
            rp.color_ramp.elements[1].position, rp.color_ramp.elements[1].color = 0.65, b
            nt.links.new(nz.outputs["Fac"], rp.inputs["Fac"])
            nt.links.new(rp.outputs["Color"], bs.inputs["Base Color"])
        if bump:
            bp = nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = bump
            bp.inputs["Distance"].default_value = 0.02
            nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
            nt.links.new(bp.outputs["Normal"], bs.inputs["Normal"])
    _mats[key] = m
    return m


def obj(name, verts, faces, mat, coll=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    o = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(o)
    if mat:
        me.materials.append(mat)
    return o


BOX_F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def box_v(x0, x1, y0, y1, z0, z1):
    return [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]


# =================================================================== 1. ATLAS (rendus Cycles d'objets 3D)
def render_atlas(path, cells, size=1024):
    """16 cases rendues UNE PAR UNE (aucune bavure entre voisines) puis assemblees : chaque fonction construit sa case dans
    le carre [0,1]x[0,1] (vue de dessus, relief en z)."""
    from PIL import Image
    atlas = Image.new("RGB", (size, size))
    tmp = os.path.join(tempfile.mkdtemp(), "case.png")
    for k, fn in enumerate(cells):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        _mats.clear()
        sc = bpy.context.scene
        fn()
        cam = bpy.data.cameras.new("c")
        cam.type, cam.ortho_scale = "ORTHO", 1.0
        co = bpy.data.objects.new("c", cam)
        co.location = (0.5, 0.5, 10)
        sc.collection.objects.link(co)
        sc.camera = co
        sun = bpy.data.lights.new("s", "SUN")
        sun.energy, sun.angle = 2.6, math.radians(12)
        so = bpy.data.objects.new("s", sun)
        so.rotation_euler = (math.radians(-38), math.radians(-18), 0)   # lumiere d'en haut a gauche : relief lisible
        sc.collection.objects.link(so)
        w = bpy.data.worlds.new("w")
        w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[0].default_value = (0.8, 0.85, 0.95, 1)
        w.node_tree.nodes["Background"].inputs[1].default_value = 0.55
        sc.world = w
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 24
        sc.cycles.use_denoising = False
        sc.render.resolution_x = sc.render.resolution_y = size // 4
        sc.render.image_settings.file_format = "PNG"
        sc.view_settings.view_transform = "Standard"
        sc.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        atlas.paste(Image.open(tmp).convert("RGB"), ((k % 4) * size // 4, (k // 4) * size // 4))
    atlas.save(path, quality=93)


def rect(x0, x1, y0, y1, z0, z1, c, bevel=0.0, **kw):
    o = obj("b", box_v(x0, x1, y0, y1, z0, z1), BOX_F, pmat(c, **kw))
    if bevel:
        md = o.modifiers.new("bv", "BEVEL")
        md.width, md.segments = bevel, 2
    return o


def flat(c, **kw):
    rect(-0.03, 1.03, -0.03, 1.03, -0.1, 0.0, c, **kw)


def ball(x, y, z, r, c, rough=0.45, sq=1.0):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=r)
    for v in bm.verts:
        v.co.z *= sq
        v.co += Vector((x, y, z))
    me = bpy.data.meshes.new("s")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(pmat(c, rough, noise=0.12, scale=9))
    o = bpy.data.objects.new("s", me)
    bpy.context.scene.collection.objects.link(o)


def c_planks(base):
    def fn():
        flat((40, 28, 18))
        for i in range(6):
            t = R.uniform(0.86, 1.14)
            rect(i / 6 + 0.006, (i + 1) / 6 - 0.006, -0.03, 1.03, 0, 0.04, tuple(min(255, int(v * t)) for v in base),
                 bevel=0.008, noise=0.22, scale=4, stretch=(9, 0.8, 1), bump=0.4)
    return fn


def c_plain(c, **kw):
    return lambda: flat(c, **kw)


def c_stripes(a, b, n=6):
    def fn():
        for i in range(n * 1):
            rect(i / n, (i + 1) / n, -0.03, 1.03, 0, 0.01 + 0.015 * (i % 2), a if i % 2 else b, noise=0.08, scale=60, bump=0.3, rough=0.9)
    return fn


def c_wicker():
    flat((96, 62, 30))
    for j in range(16):
        for i in range(8):
            x = (i + (j % 2) * 0.5) / 8
            t = R.uniform(0.85, 1.15)
            rect(x + 0.004, x + 0.118, j / 16 + 0.006, (j + 1) / 16 - 0.004, 0, 0.028, (int(188 * t), int(138 * t), int(74 * t)),
                 bevel=0.018, noise=0.2, scale=40)


def c_tin():
    n = 12
    V, F = [], []
    for i in range(n * 6 + 1):
        x = -0.03 + 1.06 * i / (n * 6)
        z = 0.022 * math.sin(i / 6 * 2 * math.pi)
        V += [(x, -0.03, z), (x, 1.03, z)]
    for i in range(n * 6):
        F.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1))
    obj("tin", V, F, pmat((158, 160, 160), 0.45, 0.6, noise=0.25, scale=3, stretch=(3, 0.5, 1)))


def c_heap(cols, r, bg=(70, 50, 30), sq=1.0, n=90):
    def fn():
        flat(bg)
        for i in range(n):
            ball(R.uniform(0.04, 0.96), R.uniform(0.04, 0.96), R.uniform(0, 0.07), r * R.uniform(0.85, 1.15), R.choice(cols), sq=sq)
    return fn


def c_bananas():
    flat((80, 62, 30))
    for k in range(34):
        x, y = R.uniform(0.08, 0.92), R.uniform(0.08, 0.92)
        a = R.uniform(-0.5, 0.5)
        for f in range(4):
            for s in range(7):
                t = s / 6 - 0.5
                ball(x + f * 0.035 * math.cos(a) - t * 0.17 * math.sin(a) + 0.03 * (t * t) * 3,
                     y + f * 0.035 * math.sin(a) + t * 0.17 * math.cos(a), 0.03 + k * 0.002, 0.022 * (1.1 - abs(t)),
                     (232, 196, 52) if k % 4 else (150, 170, 56))


def c_leaves():
    flat((24, 50, 20))
    for i in range(380):
        x, y, a, l = R.uniform(0, 1), R.uniform(0, 1), R.uniform(0, 6.3), R.uniform(0.05, 0.1)
        d = Vector((math.cos(a), math.sin(a), 0)) * l
        s = Vector((-d.y, d.x, 0)) * 0.42
        p = Vector((x, y, R.uniform(0.005, 0.07)))
        obj("lf", [p - d, p + s + Vector((0, 0, 0.015)), p + d, p - s], [(0, 3, 2, 1)],
            pmat(R.choice([(62, 128, 44), (88, 150, 52), (48, 104, 40), (116, 164, 66)]), 0.6))


def c_burlap():
    flat((176, 146, 98), noise=0.15, scale=40, bump=0.5)
    for i in range(30):
        rect(i / 30, i / 30 + 0.009, -0.03, 1.03, 0, 0.006, (150, 122, 80))
        rect(-0.03, 1.03, i / 30, i / 30 + 0.009, 0, 0.004, (196, 168, 120))


ATLAS_MK = [
    c_plain((164, 170, 176), rough=0.35, metal=0.75, noise=0.1, scale=30),   # 0 acier galvanise
    c_plain((58, 62, 68), rough=0.5, metal=0.4, noise=0.08),                  # 1 metal peint sombre
    c_plain((172, 166, 156), noise=0.18, scale=12, bump=0.6),                 # 2 beton
    c_plain((232, 232, 226), noise=0.04),                                     # 3 peinture blanche
    c_planks((142, 98, 58)),                                                  # 4 planches
    c_wicker,                                                                 # 5 vannerie (soubika)
    c_heap([(196, 36, 26), (214, 62, 30), (168, 28, 24), (222, 100, 38)], 0.065),   # 6 tomates
    c_leaves,                                                                 # 7 brèdes
    c_bananas,                                                                # 8 bananes
    c_heap([(238, 138, 20), (230, 120, 16), (244, 164, 34)], 0.07),           # 9 oranges
    c_stripes((28, 92, 168), (232, 232, 228)),                                # 10 toile bleue / blanche
    c_stripes((190, 40, 34), (240, 196, 48)),                                 # 11 toile rouge / jaune
    c_tin,                                                                    # 12 tole ondulee
    c_burlap,                                                                 # 13 sac de jute
    c_heap([(232, 226, 204), (222, 214, 190), (240, 236, 220)], 0.017, (190, 180, 150), 0.55, 1400),  # 14 riz
    c_heap([(128, 40, 76), (150, 56, 88), (178, 128, 78), (160, 108, 62)], 0.062, sq=0.85),           # 15 oignons / pommes de terre
]


def c_render(c):
    return lambda: flat(c, noise=0.07, scale=5, bump=0.45, rough=0.9)


def c_brick():
    flat((188, 172, 150), noise=0.1, scale=30)
    rows, per = 14, 5
    for j in range(rows):
        for i in range(-1, per + 1):
            x = (i + (j % 2) * 0.5) / per
            t = R.uniform(0.82, 1.14)
            x0, x1 = max(x + 0.006, -0.02), min(x + 1 / per - 0.006, 1.02)
            if x1 > x0:
                rect(x0, x1, j / rows + 0.006, (j + 1) / rows - 0.006, 0, 0.022, (int(168 * t), int(80 * t), int(52 * t)),
                     bevel=0.004, noise=0.16, scale=26, bump=0.3)


def c_tiles():
    flat((80, 34, 22))
    cols, rows = 8, 7
    for j in range(rows):
        for i in range(cols):
            t = R.uniform(0.82, 1.15)
            x = (i + 0.5) / cols
            y0, y1 = j / rows, (j + 1) / rows + 0.02
            V, F = [], []
            for k in range(7):
                a = math.pi * k / 6
                dx, dz = -math.cos(a) * 0.45 / cols, math.sin(a) * 0.035
                V += [(x + dx, y0, dz + 0.03), (x + dx, y1, dz)]
            F = [(2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1) for k in range(6)]
            obj("tl", V, F, pmat((int(172 * t), int(72 * t), int(44 * t)), 0.65, noise=0.2, scale=14))


GLASS = (52, 82, 108)


def _glass(x0, x1, y0, y1):
    rect(x0, x1, y0, y1, 0.0, 0.01, GLASS, rough=0.08, metal=0.3, noise=0.45, scale=1.6, stretch=(1.6, 0.6, 1))


def _frame(x0, x1, y0, y1, w, c, z=0.05, **kw):
    rect(x0, x1, y0, y0 + w, 0, z, c, bevel=0.006, **kw)
    rect(x0, x1, y1 - w, y1, 0, z, c, bevel=0.006, **kw)
    rect(x0, x0 + w, y0, y1, 0, z, c, bevel=0.006, **kw)
    rect(x1 - w, x1, y0, y1, 0, z, c, bevel=0.006, **kw)


def c_window_alu():
    flat((70, 70, 72))
    _glass(0.05, 0.95, 0.05, 0.95)
    _frame(0.0, 1.0, 0.0, 1.0, 0.075, (236, 238, 240), 0.07)
    rect(0.47, 0.53, 0.05, 0.95, 0, 0.055, (236, 238, 240), bevel=0.005)
    rect(0.05, 0.95, 0.66, 0.70, 0, 0.045, (236, 238, 240))
    for x in (0.14, 0.24, 0.34, 0.66, 0.76, 0.86):                       # grille de securite
        rect(x, x + 0.012, 0.07, 0.93, 0.055, 0.07, (60, 62, 66), metal=0.5)


def c_window_volets():
    flat((60, 40, 28))
    _glass(0.27, 0.73, 0.08, 0.92)
    _frame(0.25, 0.75, 0.05, 0.95, 0.045, (240, 236, 224))
    rect(0.485, 0.515, 0.08, 0.92, 0, 0.04, (240, 236, 224))
    for x0 in (0.0, 0.76):
        _frame(x0, x0 + 0.24, 0.03, 0.97, 0.045, (36, 104, 92), 0.08)
        for i in range(14):
            rect(x0 + 0.04, x0 + 0.2, 0.08 + i * 0.061, 0.08 + i * 0.061 + 0.042, 0, 0.05, (44, 122, 108), bevel=0.012)


def c_french_door():
    flat((60, 60, 62))
    _glass(0.05, 0.95, 0.05, 0.95)
    _frame(0.0, 1.0, 0.0, 1.0, 0.055, (112, 72, 46), 0.07, noise=0.2, stretch=(8, 1, 1))
    for x in (0.31, 0.485, 0.66):
        rect(x, x + 0.035, 0.04, 0.96, 0, 0.055, (112, 72, 46), bevel=0.006)
    rect(0.04, 0.96, 0.04, 0.22, 0, 0.06, (112, 72, 46), bevel=0.01)


def c_door():
    flat((100, 62, 36), noise=0.22, scale=4, stretch=(9, 0.8, 1))
    _frame(0.0, 1.0, -0.02, 1.0, 0.07, (84, 50, 30), 0.08)
    for x0 in (0.14, 0.54):
        for y0, y1 in ((0.08, 0.3), (0.36, 0.62), (0.68, 0.9)):
            _frame(x0, x0 + 0.32, y0, y1, 0.035, (130, 84, 50), 0.05)
            rect(x0 + 0.07, x0 + 0.25, y0 + 0.05, y1 - 0.05, 0, 0.04, (122, 78, 46), bevel=0.02)
    ball(0.86, 0.45, 0.08, 0.028, (214, 176, 80), 0.25)


def c_shop():
    flat((52, 40, 30))
    cols = [(196, 52, 40), (44, 100, 170), (232, 186, 48), (66, 140, 76), (232, 228, 214), (214, 110, 34)]
    for j in range(2):                                                    # etageres : bouteilles, boites, bocaux
        y = 0.55 + j * 0.2
        rect(0.03, 0.97, y - 0.02, y, 0, 0.09, (150, 110, 70), noise=0.2, stretch=(1, 9, 1))
        x = 0.06
        while x < 0.9:
            w, h = R.uniform(0.035, 0.1), R.uniform(0.07, 0.15)
            rect(x, min(x + w, 0.94), y, y + h, 0, 0.05, R.choice(cols), bevel=0.014)
            if w < 0.05:
                rect(x + 0.01, x + w - 0.01, y + h, y + h + 0.03, 0, 0.04, (60, 60, 60))
            x += w + 0.012
    for x in (0.12, 0.3, 0.48):                                           # fruits suspendus
        for i in range(7):
            ball(x + R.uniform(-0.05, 0.05), 0.92 - R.uniform(0, 0.08), 0.06, 0.028, (232, 190, 50))
    rect(-0.02, 1.02, 0.0, 0.36, 0, 0.12, (38, 112, 122), bevel=0.01, noise=0.08)          # comptoir peint
    rect(-0.02, 1.02, 0.36, 0.4, 0, 0.15, (176, 132, 84), bevel=0.008, noise=0.2, stretch=(1, 9, 1))
    for i in range(4):
        x = 0.07 + i * 0.23
        rect(x, x + 0.18, 0.06, 0.28, 0.1, 0.135, (48, 130, 140), bevel=0.015)
    for x, c in ((0.16, (232, 226, 204)), (0.38, (178, 40, 36)), (0.62, (160, 108, 62)), (0.84, (238, 138, 20))):
        for i in range(26):                                               # bacs sur le comptoir
            ball(x + R.uniform(-0.08, 0.08), 0.43 + R.uniform(0, 0.06), 0.14, 0.025, c)
    _frame(0.0, 1.0, 0.0, 1.0, 0.035, (52, 56, 62), 0.18)


def c_gate():
    flat((44, 46, 50))
    _frame(0.0, 1.0, 0.0, 1.0, 0.05, (30, 34, 40), 0.08, metal=0.5)
    for i in range(1, 14):
        rect(i / 14 - 0.008, i / 14 + 0.008, 0.02, 0.98, 0, 0.06, (84, 90, 100), metal=0.6, rough=0.4)
    rect(0.02, 0.98, 0.3, 0.34, 0, 0.07, (30, 34, 40))


def c_stone():
    flat((120, 108, 92), noise=0.15, scale=18)
    for j in range(6):
        x = -0.02 - R.uniform(0, 0.1)
        while x < 1.0:
            w = R.uniform(0.15, 0.3)
            t = R.uniform(0.8, 1.15)
            rect(max(x, -0.02), min(x + w - 0.012, 1.02), j / 6 + 0.006, (j + 1) / 6 - 0.006, 0, 0.05,
                 (int(150 * t), int(138 * t), int(120 * t)), bevel=0.025, noise=0.25, scale=14, bump=0.8)
            x += w


ATLAS_H = [
    c_render((226, 190, 128)),      # 0 crepi ocre
    c_render((240, 230, 204)),      # 1 crepi creme
    c_render((214, 142, 112)),      # 2 crepi saumon
    c_render((236, 236, 230)),      # 3 crepi blanc
    c_brick,                        # 4 brique
    c_tiles,                        # 5 tuiles
    c_window_alu,                   # 6 fenetre alu + grille
    c_window_volets,                # 7 fenetre a volets
    c_french_door,                  # 8 porte-fenetre
    c_door,                         # 9 porte bois
    c_shop,                         # 10 boutique
    c_gate,                         # 11 portail metal
    c_stone,                        # 12 soubassement pierre
    c_plain((176, 172, 164), noise=0.1, scale=9, bump=0.3),      # 13 beton
    c_plain((64, 68, 76), rough=0.4, metal=0.5, noise=0.06),      # 14 ferronnerie
    c_render((122, 150, 160)),      # 15 crepi bleu gris
]


# =================================================================== 2. MODELES (UV sur les cases de l'atlas)
class Model:
    """Module : liste de faces (points, uv, materiau)."""

    def __init__(self, atlas):
        self.atlas, self.faces = atlas, []

    def face(self, pts, cell, solid=True, fit=None):
        """Face plane convexe (sens trigo vue de l'exterieur) : la case de l'atlas est ajustee a son rectangle."""
        P = [Vector(p) for p in pts]
        n = Vector((0, 0, 0))
        for i in range(len(P)):
            n += P[i].cross(P[(i + 1) % len(P)])
        n.normalize()
        u = Vector((0, 0, 1)).cross(n)
        u = u.normalized() if u.length > 1e-5 else Vector((1, 0, 0))
        v = n.cross(u)
        a = [p.dot(u) for p in P]
        b = [p.dot(v) for p in P]
        a0, b0, da, db = min(a), min(b), max(max(a) - min(a), 1e-6), max(max(b) - min(b), 1e-6)
        e = 0.012
        col, row = cell % 4, cell // 4
        uv = [((col + e + (1 - 2 * e) * (x - a0) / da) / 4, 1 - (row + 1 - e - (1 - 2 * e) * (y - b0) / db) / 4) for x, y in zip(a, b)]
        self.faces.append((P, uv, self.atlas + ("" if solid else "#d")))

    def tiled(self, p0, p1, p2, p3, cell, tile=2.2, solid=True):
        """Grand quadrilatere (bas gauche, bas droit, haut droit, haut gauche) decoupe en carreaux : texture a l'echelle."""
        p0, p1, p2, p3 = (Vector(p) for p in (p0, p1, p2, p3))
        nu = max(1, round(max((p1 - p0).length, (p2 - p3).length) / tile))
        nv = max(1, round(max((p3 - p0).length, (p2 - p1).length) / tile))

        def at(s, t):
            return (p0.lerp(p1, s)).lerp(p3.lerp(p2, s), t)
        for i in range(nu):
            for j in range(nv):
                q = [at(i / nu, j / nv), at((i + 1) / nu, j / nv), at((i + 1) / nu, (j + 1) / nv), at(i / nu, (j + 1) / nv)]
                if (q[2] - q[3]).length < 1e-4:
                    q = q[:3]
                self.face(q, cell, solid)

    def box(self, x0, x1, y0, y1, z0, z1, cell, solid=True, top=None, tile=2.2, bottom=False):
        v = box_v(x0, x1, y0, y1, z0, z1)
        for i, f in enumerate(BOX_F):
            if i == 0 and not bottom:
                continue
            q = [v[k] for k in f]
            c = top if (i == 1 and top is not None) else cell
            if i >= 2:
                self.tiled(*q, c, tile, solid)
            else:
                self.face(q, c, solid)

    def tube(self, a, b, r0, r1, cell, seg=8, solid=True, cap=True):
        a, b = Vector(a), Vector(b)
        d = (b - a).normalized()
        s = d.cross(Vector((0, 0, 1)))
        s = s.normalized() if s.length > 1e-4 else Vector((1, 0, 0))
        t = d.cross(s)
        ring = [s * math.cos(2 * math.pi * k / seg) - t * math.sin(2 * math.pi * k / seg) for k in range(seg)]
        ra = [a + q * r0 for q in ring]
        rb = [b + q * r1 for q in ring]
        for k in range(seg):
            j = (k + 1) % seg
            q = [ra[k], ra[j], rb[j], rb[k]]
            n = (q[1] - q[0]).cross(q[2] - q[0])
            if n.dot(ring[k] + ring[j]) < 0:
                q = q[::-1]
            self.face(q, cell, solid)
        if cap and r1 > 0.01:
            q = list(rb)
            n = (q[1] - q[0]).cross(q[2] - q[0])
            self.face(q if n.dot(d) > 0 else q[::-1], cell, solid)

    def dome(self, x, y, z, rx, ry, h, cell, seg=10, solid=False):
        """Tas de marchandises bombe."""
        rings = [(1.0, 0.0), (0.78, 0.62), (0.42, 0.93)]
        pts = [[Vector((x + rx * f * math.cos(2 * math.pi * k / seg), y + ry * f * math.sin(2 * math.pi * k / seg), z + h * g))
                for k in range(seg)] for f, g in rings]
        for a, b in zip(pts, pts[1:]):
            for k in range(seg):
                j = (k + 1) % seg
                self.face([a[k], a[j], b[j], b[k]], cell, solid)
        top = Vector((x, y, z + h))
        for k in range(seg):
            self.face([pts[-1][k], pts[-1][(k + 1) % seg], top], cell, solid)

    def both(self, pts, cell, solid=False):
        self.face(pts, cell, solid)
        self.face(pts[::-1], cell, solid)


# --------------------------------------------------------------- supports de plaques
# cases atlas marche
GALVA, DARK, CONC, WHITE, WOOD, WICKER, TOMATO, LEAF, BANANA, ORANGE, BLUE, RED, TIN, JUTE, RICE, ONION = range(16)


def sign_support(w, h, z0, frame_cell, lamps=False, posts=2):
    """Plaque de largeur w, hauteur h, bas a z0. Les poteaux sont DERRIERE la face ; la face texturee est ajoutee a la generation."""
    m = Model("deco_marche")
    hw, t, z1 = w / 2, 0.07, z0 + h
    m.box(-hw - t, hw + t, -0.035, 0.035, z0 - t, z0, frame_cell, bottom=True, tile=9)        # cadre en relief
    m.box(-hw - t, hw + t, -0.035, 0.035, z1, z1 + t, frame_cell, bottom=True, tile=9)
    for s in (-1, 1):
        m.box(min(s * hw, s * (hw + t)), max(s * hw, s * (hw + t)), -0.035, 0.035, z0, z1, frame_cell, tile=9)
    px = hw * 0.74
    for s in ((-1, 1) if posts == 2 else (0,)):
        x = s * px
        m.tube((x, -0.14, -0.4), (x, -0.14, z1 - 0.05), 0.065, 0.065, GALVA)
        m.box(x - 0.2, x + 0.2, -0.34, 0.06, -0.4, 0.14, CONC, tile=9)                       # massif en beton
        for z in (z0 + h * 0.18, z0 + h * 0.82):                                              # brides
            m.box(x - 0.11, x + 0.11, -0.1, -0.015, z - 0.05, z + 0.05, DARK, solid=False, bottom=True, tile=9)
    for z in (z0 + h * 0.18, z0 + h * 0.82):                                                  # raidisseurs au dos
        m.box(-hw, hw, -0.09, -0.02, z - 0.035, z + 0.035, GALVA, solid=False, tile=9)
    if lamps:                                                                                 # 2 projecteurs sur bras
        for x in (-hw * 0.45, hw * 0.45):
            m.tube((x, -0.02, z1 + t), (x, 0.38, z1 + 0.34), 0.022, 0.022, DARK, 6, False)
            m.box(x - 0.14, x + 0.14, 0.3, 0.48, z1 + 0.27, z1 + 0.37, DARK, solid=False, bottom=True, tile=9)
    return m


# --------------------------------------------------------------- marches
def table(m, x0, x1, y0, y1, z):
    m.box(x0, x1, y0, y1, z - 0.06, z, WOOD, bottom=True, tile=1.0)
    for x in (x0 + 0.08, x1 - 0.08):
        for y in (y0 + 0.08, y1 - 0.08):
            m.box(x - 0.035, x + 0.035, y - 0.035, y + 0.035, 0, z - 0.06, WOOD, tile=1.5)


def crate(m, x, y, z, w, d, goods):
    h = 0.16
    m.box(x - w / 2, x + w / 2, y - d / 2, y + d / 2, z, z + h, WOOD, solid=False, tile=1.0)
    m.dome(x, y, z + h + 0.001, w * 0.47, d * 0.47, 0.17, goods, 9)


def basket(m, x, y, r, h, goods, z=0.0):
    """Soubika : panier en vannerie plein."""
    m.tube((x, y, z), (x, y, z + h), r * 0.7, r, WICKER, 10, False, cap=False)
    m.tube((x, y, z + h - 0.03), (x, y, z + h + 0.025), r * 1.05, r * 1.05, WICKER, 10, False, cap=False)
    m.dome(x, y, z + h - 0.01, r * 0.98, r * 0.98, r * 0.55, goods, 10)


def sack(m, x, y, goods, r=0.24, h=0.55):
    m.tube((x, y, 0), (x, y, h * 0.45), r, r * 1.1, JUTE, 9, False, cap=False)
    m.tube((x, y, h * 0.45), (x, y, h), r * 1.1, r * 0.9, JUTE, 9, False, cap=False)
    m.tube((x, y, h - 0.02), (x, y, h + 0.05), r * 0.98, r * 0.98, JUTE, 9, False, cap=False)
    m.dome(x, y, h, r * 0.92, r * 0.92, 0.12, goods, 9)


def parasol(m, x, y, cell, r=1.55, z=2.3):
    m.tube((x, y, 0), (x, y, z + 0.28), 0.032, 0.028, GALVA, 6)
    m.tube((x, y, 0), (x, y, 0.1), 0.3, 0.26, CONC, 8)
    top = Vector((x, y, z + 0.36))
    n = 8
    rim = [Vector((x + r * math.cos(2 * math.pi * k / n), y + r * math.sin(2 * math.pi * k / n), z - 0.1)) for k in range(n)]
    mid = [Vector((x + r * 0.55 * math.cos(2 * math.pi * k / n), y + r * 0.55 * math.sin(2 * math.pi * k / n), z + 0.21)) for k in range(n)]
    for k in range(n):
        j = (k + 1) % n
        c = cell[k % len(cell)]
        m.both([rim[k], rim[j], mid[j], mid[k]], c)
        m.both([mid[k], mid[j], top], c)
        drop = Vector((0, 0, -0.17))
        m.both([rim[k] + drop, rim[j] + drop, rim[j], rim[k]], c)                 # lambrequin


def canopy(m, w, yb, yf, zb, zf, cell, valance=True):
    """Toit incline sur 4 poteaux de bois (yb arriere haut -> yf avant)."""
    hw = w / 2
    for x in (-hw + 0.08, hw - 0.08):
        m.box(x - 0.045, x + 0.045, yb + 0.05, yb + 0.14, 0, zb, WOOD, tile=2)
        m.box(x - 0.045, x + 0.045, yf - 0.14, yf - 0.05, 0, zf, WOOD, tile=2)
    n = max(2, round(w / 1.0))
    for i in range(n):
        x0, x1 = -hw + w * i / n, -hw + w * (i + 1) / n
        m.both([(x0, yf, zf), (x1, yf, zf), (x1, yb, zb), (x0, yb, zb)], cell)
        if valance:
            m.both([(x0, yf, zf - 0.22), (x1, yf, zf - 0.22), (x1, yf, zf), (x0, yf, zf)], cell)


def stall_legumes():
    m = Model("deco_marche")
    canopy(m, 2.8, -1.1, 1.25, 2.5, 2.15, BLUE)
    table(m, -1.25, 1.25, 0.15, 1.0, 0.82)
    for i, g in enumerate((TOMATO, LEAF, ONION, TOMATO)):
        crate(m, -0.93 + i * 0.62, 0.58, 0.82, 0.56, 0.66, g)
    basket(m, -0.95, 1.35, 0.27, 0.3, LEAF)
    basket(m, -0.25, 1.4, 0.24, 0.27, ONION)
    basket(m, 0.95, 1.35, 0.29, 0.32, TOMATO)
    sack(m, 1.05, -0.45, ONION)
    return m


def stall_fruits():
    m = Model("deco_marche")
    parasol(m, 0.0, -0.1, (RED, BLUE))
    table(m, -1.0, 1.0, 0.25, 0.95, 0.72)
    crate(m, -0.64, 0.6, 0.72, 0.6, 0.6, ORANGE)
    crate(m, 0.02, 0.6, 0.72, 0.6, 0.6, BANANA)
    crate(m, 0.68, 0.6, 0.72, 0.6, 0.6, ORANGE)
    basket(m, -0.8, 1.35, 0.3, 0.32, BANANA)
    basket(m, -0.1, 1.45, 0.25, 0.26, ORANGE)
    basket(m, 0.65, 1.35, 0.31, 0.34, BANANA)
    return m


def stall_riz():
    m = Model("deco_marche")
    canopy(m, 3.0, -1.2, 1.3, 2.75, 2.3, TIN, valance=False)
    m.box(-1.45, 1.45, -1.12, -1.06, 0, 2.3, WOOD, tile=1.2)
    for z in (1.2, 1.7):
        m.box(-1.35, 1.35, -1.06, -0.82, z, z + 0.04, WOOD, solid=False, bottom=True, tile=1)
        for i in range(9):
            x = -1.2 + i * 0.3
            m.tube((x, -0.94, z + 0.04), (x, -0.94, z + 0.3), 0.075, 0.06, (ORANGE, BLUE, RED, GALVA)[i % 4], 7, False)
    for i, g in enumerate((RICE, RICE, ONION, LEAF)):
        sack(m, -1.02 + i * 0.68, 0.85, g)
    table(m, -1.1, 0.2, -0.15, 0.35, 0.8)
    basket(m, -0.75, 0.1, 0.2, 0.18, RICE, 0.8)
    basket(m, -0.2, 0.1, 0.2, 0.18, ONION, 0.8)
    return m


def stall_parasol():
    """Vendeuse au sol : parasol, natte et soubika."""
    m = Model("deco_marche")
    parasol(m, 0.0, -0.45, (BLUE, WHITE), 1.45, 2.05)
    m.box(-1.15, 1.15, 0.0, 1.35, 0.0, 0.025, JUTE, solid=False, tile=1.1)
    for x, y, r, g in ((-0.7, 0.4, 0.33, TOMATO), (0.05, 0.3, 0.29, LEAF), (0.75, 0.45, 0.34, ONION),
                       (-0.35, 1.0, 0.27, BANANA), (0.42, 1.02, 0.27, ORANGE)):
        basket(m, x, y, r, 0.24, g, 0.025)
    m.box(-0.2, 0.2, -0.45, -0.1, 0.0, 0.3, WOOD, solid=False, tile=1)
    return m


def halle():
    """Halle de marche : piliers de brique, charpente, grand toit de tole a deux pans, etals dessous."""
    m = Model("deco_marche")
    hw, hd = 5.0, 3.0
    for x in (-4.7, -1.57, 1.57, 4.7):
        for y in (-2.6, 2.6):
            m.box(x - 0.18, x + 0.18, y - 0.18, y + 0.18, 0, 0.5, CONC, tile=2)
            m.box(x - 0.12, x + 0.12, y - 0.12, y + 0.12, 0.5, 3.0, WOOD, tile=1.4)
    for y in (-2.6, 2.6):
        m.box(-4.9, 4.9, y - 0.09, y + 0.09, 3.0, 3.2, WOOD, bottom=True, tile=1.5)
    n = 8
    for i in range(n):
        x0, x1 = -hw - 0.3 + (2 * hw + 0.6) * i / n, -hw - 0.3 + (2 * hw + 0.6) * (i + 1) / n
        m.both([(x0, hd + 0.4, 3.02), (x1, hd + 0.4, 3.02), (x1, 0, 4.45), (x0, 0, 4.45)], TIN, True)
        m.both([(x0, 0, 4.45), (x1, 0, 4.45), (x1, -hd - 0.4, 3.02), (x0, -hd - 0.4, 3.02)], TIN, True)
    for x in (-4.9, 4.9):
        m.both([(x, -2.7, 3.2), (x, 2.7, 3.2), (x, 0, 4.38)], WOOD)
    for k, (cx, goods) in enumerate(((-3.1, (TOMATO, ONION, LEAF)), (0.0, (ORANGE, BANANA, ORANGE)), (3.1, (LEAF, TOMATO, ONION)))):
        for cy in (-1.5, 1.5):
            table(m, cx - 1.1, cx + 1.1, cy - 0.45, cy + 0.45, 0.85)
            for i, g in enumerate(goods):
                crate(m, cx - 0.7 + i * 0.7, cy, 0.85, 0.62, 0.7, g)
    for i, x in enumerate((-4.2, -2.0, 1.1, 3.9)):
        sack(m, x, 0.0, (RICE, ONION)[i % 2])
    return m


# --------------------------------------------------------------- maisons modernes malgaches
OCRE, CREAM, SALMON, HWHITE, BRICK, TILE, W_ALU, W_VOL, FDOOR, DOOR, SHOP, GATE, STONE, HCONC, IRON, BLUEGREY = range(16)


def wall_ring(m, x0, x1, y0, y1, z0, z1, cell):
    m.box(x0, x1, y0, y1, z0, z1, cell, tile=2.2)


def opening(m, x, y, z, w, h, cell, ny=1, sill=True, frame=HWHITE):
    """Fenetre / porte sur un mur perpendiculaire a y (ny = +1 avant, -1 arriere), avec appui et linteau en relief."""
    yy = y + ny * 0.025
    q = [(x - w / 2 * ny, yy, z), (x + w / 2 * ny, yy, z), (x + w / 2 * ny, yy, z + h), (x - w / 2 * ny, yy, z + h)]
    q = [q[1], q[0], q[3], q[2]]            # sens : exterieur
    m.face(q, cell, False)
    a, b = sorted((y, y + ny * 0.11))
    if sill:
        m.box(x - w / 2 - 0.08, x + w / 2 + 0.08, a, b, z - 0.08, z, frame, False, bottom=True, tile=9)
    m.box(x - w / 2 - 0.08, x + w / 2 + 0.08, a, b, z + h, z + h + 0.1, frame, False, bottom=True, tile=9)


def side_opening(m, x, y, z, w, h, cell, nx):
    xx = x + nx * 0.025
    q = [(xx, y - w / 2 * nx, z), (xx, y + w / 2 * nx, z), (xx, y + w / 2 * nx, z + h), (xx, y - w / 2 * nx, z + h)]
    m.face(q, cell, False)
    a, b = sorted((x, x + nx * 0.11))
    m.box(a, b, y - w / 2 - 0.08, y + w / 2 + 0.08, z - 0.08, z, HWHITE, False, bottom=True, tile=9)
    m.box(a, b, y - w / 2 - 0.08, y + w / 2 + 0.08, z + h, z + h + 0.1, HWHITE, False, bottom=True, tile=9)


def railing(m, x0, x1, y, z, cell=IRON, step=0.19):
    m.box(x0, x1, y - 0.035, y + 0.035, z + 0.92, z + 0.99, cell, False, bottom=True, tile=9)
    m.box(x0, x1, y - 0.02, y + 0.02, z + 0.1, z + 0.14, cell, False, bottom=True, tile=9)
    n = max(2, int((x1 - x0) / step))
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        m.both([(x - 0.018, y, z), (x + 0.018, y, z), (x + 0.018, y, z + 0.93), (x - 0.018, y, z + 0.93)], cell)


def hip_roof(m, x0, x1, y0, y1, z, rise, ov=0.45, cell=TILE):
    x0, x1, y0, y1 = x0 - ov, x1 + ov, y0 - ov, y1 + ov
    yc, run = (y0 + y1) / 2, min((y1 - y0) / 2, (x1 - x0) / 2 - 0.3)
    a, b = (x0 + run, yc, z + rise), (x1 - run, yc, z + rise)
    m.tiled((x0, y1, z), (x0, y0, z), a, a, cell, 1.7)
    m.tiled((x1, y0, z), (x1, y1, z), b, b, cell, 1.7)
    m.tiled((x1, y1, z), (x0, y1, z), a, b, cell, 1.7)
    m.tiled((x0, y0, z), (x1, y0, z), b, a, cell, 1.7)
    m.face([(x0, y0, z), (x0, y1, z), (x1, y1, z), (x1, y0, z)], HWHITE, False)          # sous-face
    for e in ((x0, x1, y1 - 0.04, y1 + 0.04), (x0, x1, y0 - 0.04, y0 + 0.04), (x0 - 0.04, x0 + 0.04, y0, y1), (x1 - 0.04, x1 + 0.04, y0, y1)):
        m.box(*e, z - 0.1, z + 0.04, HWHITE, False, bottom=True, tile=9)                   # planche de rive
    m.box(a[0], b[0], yc - 0.09, yc + 0.09, z + rise - 0.05, z + rise + 0.09, TILE, False, tile=1.5)


def arch(m, x0, x1, y, z_spring, z_top, cell, depth=0.22):
    """Arc en plein cintre aplati entre deux piliers."""
    cx, rx, rz = (x0 + x1) / 2, (x1 - x0) / 2, min((x1 - x0) / 2, z_top - z_spring - 0.18)
    n = 10
    pts = [(cx - rx * math.cos(math.pi * i / n), z_spring + rz * math.sin(math.pi * i / n)) for i in range(n + 1)]
    for (ax, az), (bx, bz) in zip(pts, pts[1:]):
        m.face([(bx, y, bz), (ax, y, az), (ax, y, z_top), (bx, y, z_top)], cell, False)
        m.face([(ax, y - depth, az), (bx, y - depth, bz), (bx, y - depth, z_top), (ax, y - depth, z_top)], cell, False)
        m.face([(ax, y, az), (bx, y, bz), (bx, y - depth, bz), (ax, y - depth, az)], HWHITE, False)


def steps(m, x0, x1, y, h):
    for i in range(3):
        m.box(x0, x1, y, y + 0.3 * (3 - i), h * i / 3, h * (i + 1) / 3, HCONC, tile=9)


def base(m, x0, x1, y0, y1, h=0.45):
    m.box(x0, x1, y0, y1, -1.6, h, STONE, top=HCONC, tile=1.6)


def villa_arcades(up=OCRE, down=BRICK):
    """R+1 des Hautes Terres modernisee : rez-de-chaussee en brique, etage en crepi, varangue a arcades, balcon, toit a 4 pans."""
    m = Model("deco_maison")
    base(m, -4.6, 4.6, -3.5, 3.5)
    wall_ring(m, -4.4, 4.4, -3.3, 1.5, 0.45, 3.35, down)
    wall_ring(m, -4.4, 4.4, -3.3, 1.5, 3.35, 6.25, up)
    xs = (-4.3, -1.45, 1.45, 4.3)
    for x in xs:
        m.box(x - 0.18, x + 0.18, 2.95, 3.3, 0.45, 3.1, down, tile=1.8)
        m.box(x - 0.24, x + 0.24, 2.9, 3.36, 2.35, 2.45, HWHITE, False, bottom=True, tile=9)
        m.box(x - 0.11, x + 0.11, 3.0, 3.22, 3.35, 5.95, HWHITE, tile=9)
    for a, b in zip(xs, xs[1:]):
        arch(m, a + 0.18, b - 0.18, 3.28, 2.45, 3.1, down)
        railing(m, a + 0.12, b - 0.12, 3.18, 3.35)
    m.box(-4.55, 4.55, 1.5, 3.42, 3.1, 3.35, HWHITE, top=HCONC, bottom=True, tile=9)      # dalle du balcon
    m.box(-4.55, 4.55, 2.9, 3.35, 5.9, 6.15, HWHITE, bottom=True, tile=9)
    opening(m, 0.0, 1.5, 0.47, 1.3, 2.35, DOOR, sill=False)
    for x in (-2.85, 2.85):
        opening(m, x, 1.5, 1.25, 1.55, 1.4, W_ALU)
        opening(m, x, 1.5, 3.4, 1.35, 2.3, FDOOR, sill=False)
    opening(m, 0.0, 1.5, 3.4, 1.7, 2.3, FDOOR, sill=False)
    for z in (1.3, 4.2):
        for x in (-2.6, 0.0, 2.6):
            opening(m, x, -3.3, z, 1.2, 1.35, W_VOL, -1)
        for s in (-1, 1):
            for y in (-1.8, 0.2):
                side_opening(m, s * 4.4, y, z, 1.15, 1.35, W_VOL, s)
    hip_roof(m, -4.4, 4.4, -3.3, 3.3, 6.25, 2.2)
    steps(m, -1.1, 1.1, 3.5, 0.45)
    return m


def villa_terrasse(col=HWHITE, accent=BLUEGREY):
    """Villa contemporaine : volumes cubiques, toit-terrasse a acrotere, grandes baies, balcon en porte-a-faux, garage."""
    m = Model("deco_maison")
    base(m, -4.6, 4.6, -3.5, 3.5, 0.3)
    wall_ring(m, -4.4, 4.4, -3.3, 2.0, 0.3, 3.3, col)
    wall_ring(m, -4.4, 1.2, -3.3, 2.0, 3.3, 6.2, col)
    m.box(1.2, 4.4, -3.3, 0.6, 3.3, 5.9, accent, tile=2.2)
    m.box(-4.6, 4.6, 2.0, 3.3, 3.12, 3.32, HWHITE, top=HCONC, bottom=True, tile=9)        # balcon / auvent
    railing(m, -4.55, 4.55, 3.25, 3.32, IRON, 0.16)
    for x in (-4.45, 1.25):
        m.box(x - 0.1, x + 0.1, 3.05, 3.25, 0.3, 3.12, HWHITE, tile=9)
    for x0, x1, y0, y1, z in ((-4.5, 1.3, -3.4, 2.1, 6.2), (1.3, 4.5, -3.4, 0.7, 5.9)):
        m.box(x0, x1, y0, y0 + 0.18, z, z + 0.5, col, tile=2.2)
        m.box(x0, x1, y1 - 0.18, y1, z, z + 0.5, col, tile=2.2)
        m.box(x0, x0 + 0.18, y0 + 0.18, y1 - 0.18, z, z + 0.5, col, tile=2.2)
        m.box(x1 - 0.18, x1, y0 + 0.18, y1 - 0.18, z, z + 0.5, col, tile=2.2)
        m.face([(x0, y0, z + 0.03), (x1, y0, z + 0.03), (x1, y1, z + 0.03), (x0, y1, z + 0.03)], HCONC)
    m.tube((-3.0, -2.0, 6.25), (-3.0, -2.0, 7.3), 0.55, 0.55, HCONC, 12, False)            # citerne
    opening(m, -2.55, 2.0, 0.32, 2.6, 2.4, FDOOR, sill=False, frame=accent)
    opening(m, 0.1, 2.0, 0.32, 1.15, 2.4, DOOR, sill=False, frame=accent)
    opening(m, 2.85, 2.0, 0.32, 2.4, 2.4, GATE, sill=False, frame=accent)
    opening(m, -2.55, 2.0, 3.35, 2.8, 2.35, FDOOR, sill=False, frame=accent)
    opening(m, -0.1, 2.0, 4.0, 1.4, 1.5, W_ALU, frame=accent)
    opening(m, 2.8, 0.6, 3.35, 2.1, 2.2, FDOOR, sill=False)
    for z in (1.2, 4.1):
        for x in (-2.6, 0.0, 2.6):
            opening(m, x, -3.3, z, 1.3, 1.3, W_ALU, -1)
        for s in (-1, 1):
            side_opening(m, s * 4.4, -1.3, z, 1.6, 1.3, W_ALU, s)
    return m


def immeuble(col=SALMON, trim=HWHITE):
    """Immeuble de ville R+2 : boutiques au rez-de-chaussee, balcons filants, toit de tuiles."""
    m = Model("deco_maison")
    base(m, -4.7, 4.7, -3.4, 3.4, 0.25)
    wall_ring(m, -4.5, 4.5, -3.2, 2.3, 0.25, 9.0, col)
    m.box(-4.62, 4.62, 2.3, 3.0, 2.95, 3.15, trim, top=HCONC, bottom=True, tile=9)
    for x in (-3.0, 0.0, 3.0):
        if x:
            opening(m, x, 2.3, 0.27, 2.45, 2.4, SHOP, sill=False, frame=IRON)
        else:
            opening(m, x, 2.3, 0.27, 1.3, 2.45, DOOR, sill=False)
    for k, z in enumerate((3.15, 6.1)):
        if k:
            m.box(-4.62, 4.62, 2.3, 3.0, z - 0.18, z, trim, top=HCONC, bottom=True, tile=9)
        railing(m, -4.55, 4.55, 2.95, z, IRON, 0.18)
        for x in (-3.0, 0.0, 3.0):
            opening(m, x, 2.3, z + 0.03, 1.5, 2.25, FDOOR if x else W_VOL, sill=False)
    for z in (1.1, 4.1, 7.0):
        for x in (-2.8, 0.0, 2.8):
            opening(m, x, -3.2, z, 1.15, 1.3, W_VOL, -1)
        for s in (-1, 1):
            side_opening(m, s * 4.5, -0.5, z, 1.2, 1.35, W_VOL, s)
    m.box(-4.62, 4.62, -3.32, 2.42, 8.9, 9.1, trim, bottom=True, tile=9)
    hip_roof(m, -4.5, 4.5, -3.2, 2.3, 9.1, 1.9, 0.5)
    return m


def villa_pignon(col=CREAM, accent=SALMON):
    """Maison R+1 a pignon avance, toit de tuiles raide, porche a colonnes."""
    m = Model("deco_maison")
    base(m, -4.5, 4.5, -3.4, 3.4)
    wall_ring(m, -4.3, 0.2, -3.2, 1.6, 0.45, 5.85, col)
    wall_ring(m, 0.2, 4.3, -3.2, 3.0, 0.45, 5.85, accent)
    # toit principal a deux pans (faitage selon x), pignons
    zt, zr, yc = 5.85, 8.2, -0.8
    m.tiled((0.2, 1.95, zt - 0.22), (-4.7, 1.95, zt - 0.22), (-4.7, yc, zr), (0.2, yc, zr), TILE, 1.7)
    m.tiled((-4.7, -3.55, zt - 0.22), (0.2, -3.55, zt - 0.22), (0.2, yc, zr), (-4.7, yc, zr), TILE, 1.7)
    m.both([(-4.3, -3.2, zt), (-4.3, 1.6, zt), (-4.3, yc, zr - 0.12)], col, True)
    # aile avancee : faitage selon y
    xc, ra = 2.25, 8.4
    m.tiled((4.65, -3.55, zt - 0.2), (4.65, 3.4, zt - 0.2), (xc, 3.4, ra), (xc, -3.55, ra), TILE, 1.7)
    m.tiled((-0.15, 3.4, zt - 0.2), (-0.15, -3.55, zt - 0.2), (xc, -3.55, ra), (xc, 3.4, ra), TILE, 1.7)
    for y in (3.0, -3.2):
        m.both([(0.2, y, zt), (4.3, y, zt), (xc, y, ra - 0.12)], accent, True)
    m.box(xc - 0.09, xc + 0.09, -3.55, 3.4, ra - 0.05, ra + 0.09, TILE, False, tile=1.5)
    m.box(-4.7, 0.2, yc - 0.09, yc + 0.09, zr - 0.05, zr + 0.09, TILE, False, tile=1.5)
    opening(m, xc, 3.0, 6.35, 0.9, 0.9, W_VOL)
    # porche a colonnes
    m.box(-4.4, 0.2, 1.6, 3.3, 3.0, 3.2, HWHITE, top=HCONC, bottom=True, tile=9)
    for x in (-4.2, -2.1, 0.0):
        m.tube((x, 3.08, 0.45), (x, 3.08, 3.0), 0.15, 0.13, HWHITE, 10)
        m.box(x - 0.2, x + 0.2, 2.88, 3.28, 0.45, 0.65, HWHITE, False, tile=9)
    railing(m, -4.35, 0.15, 3.22, 3.2)
    opening(m, -1.05, 1.6, 0.47, 1.2, 2.3, DOOR, sill=False)
    opening(m, -3.05, 1.6, 1.25, 1.6, 1.35, W_ALU)
    opening(m, -3.05, 1.6, 3.25, 1.35, 2.2, FDOOR, sill=False)
    opening(m, -1.05, 1.6, 3.9, 1.3, 1.4, W_VOL)
    opening(m, xc, 3.0, 1.2, 2.1, 1.5, W_ALU)
    opening(m, xc, 3.0, 3.9, 2.1, 1.45, W_VOL)
    for z in (1.3, 3.9):
        for x in (-2.7, 0.0, 2.6):
            opening(m, x, -3.2, z, 1.15, 1.3, W_VOL, -1)
        for s in (-1, 1):
            side_opening(m, s * 4.3, -1.4, z, 1.1, 1.3, W_VOL, s)
    steps(m, -1.8, -0.3, 3.4, 0.45)
    return m


MODELS = {
    "plaque_ville": lambda: sign_support(2.4, 0.9, 1.45, DARK),
    "plaque_dest": lambda: sign_support(2.8, 1.05, 1.6, WHITE),
    "plaque_boa": lambda: sign_support(4.6, 2.3, 1.5, GALVA, lamps=True),
    "etal_legumes": stall_legumes, "etal_fruits": stall_fruits, "etal_riz": stall_riz, "etal_parasol": stall_parasol,
    "halle": halle,
    "villa_arcades": villa_arcades, "villa_arcades_creme": lambda: villa_arcades(CREAM, SALMON),
    "villa_terrasse": villa_terrasse, "villa_terrasse_ocre": lambda: villa_terrasse(OCRE, BRICK),
    "immeuble": immeuble, "immeuble_bleu": lambda: immeuble(BLUEGREY, HWHITE),
    "villa_pignon": villa_pignon, "villa_pignon_ocre": lambda: villa_pignon(OCRE, HWHITE),
}


# =================================================================== export et apercu
def export(models):
    data = {}
    for name, m in models.items():
        bymat = {}
        for pts, uv, mat in m.faces:
            d = bymat.setdefault(mat, ([], [], []))
            b = len(d[0])
            d[0].extend([tuple(p) for p in pts])
            d[1].extend(uv)
            d[2].extend([(b, b + i, b + i + 1) for i in range(1, len(pts) - 1)])
        for mat, (V, UV, F) in bymat.items():
            data[f"{name}|{mat}|V"] = np.array(V, np.float32)
            data[f"{name}|{mat}|UV"] = np.array(UV, np.float32)
            data[f"{name}|{mat}|F"] = np.array(F, np.uint16)
        print(f"{name:22s} {sum(len(f[0]) - 2 for f in m.faces):5d} triangles", flush=True)
    np.savez_compressed(f"{OUT}/decor.npz", **data)


def preview(models, folder, names, file, cols, pitch, cam, look):
    """Rendu de controle des modeles avec leurs atlas."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    mats = {}
    for a in ("deco_marche", "deco_maison"):
        m = bpy.data.materials.new(a)
        m.use_nodes = True
        m.use_backface_culling = True
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(f"{OUT}/{a}.jpg")
        bs = m.node_tree.nodes["Principled BSDF"]
        bs.inputs["Roughness"].default_value = 0.8
        m.node_tree.links.new(t.outputs["Color"], bs.inputs["Base Color"])
        mats[a] = m
    for k, name in enumerate(names):
        md = models[name]
        V, F, UV = [], [], []
        for pts, uv, mat in md.faces:
            b = len(V)
            V += pts
            F.append(tuple(range(b, b + len(pts))))
            UV += uv
        o = obj(name, V, F, mats[md.atlas])
        lay = o.data.uv_layers.new()
        for i, loop in enumerate(o.data.loops):
            lay.data[i].uv = UV[loop.vertex_index]
        o.location = ((k % cols) * pitch[0], -(k // cols) * pitch[1], 0)
    obj("sol", [(-60, -80, -0.02), (80, -80, -0.02), (80, 60, -0.02), (-60, 60, -0.02)], [(0, 1, 2, 3)], pmat((150, 112, 84), noise=0.1, scale=0.5))
    c = bpy.data.cameras.new("c")
    c.lens = 55
    co = bpy.data.objects.new("c", c)
    co.location = cam
    co.rotation_euler = (Vector(look) - Vector(cam)).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(co)
    sc.camera = co
    sun = bpy.data.lights.new("s", "SUN")
    sun.energy, sun.angle = 3.2, math.radians(3)
    so = bpy.data.objects.new("s", sun)
    so.rotation_euler = (math.radians(-48), math.radians(-28), 0)
    sc.collection.objects.link(so)
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.55, 0.85, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.8
    sc.world = w
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 24
    sc.cycles.use_denoising = False
    sc.render.resolution_x, sc.render.resolution_y = 1600, 900
    sc.view_settings.view_transform = "Standard"
    sc.render.filepath = f"{folder}/{file}"
    bpy.ops.render.render(write_still=True)
    _mats.clear()


def main():
    os.makedirs(OUT, exist_ok=True)
    if "--sans-atlas" not in ARGS:
        render_atlas(f"{OUT}/deco_marche.jpg", ATLAS_MK)
        render_atlas(f"{OUT}/deco_maison.jpg", ATLAS_H)
    models = {k: f() for k, f in MODELS.items()}
    export(models)
    if PREVIEW:
        _mats.clear()
        preview(models, PREVIEW, ["etal_legumes", "etal_fruits", "etal_riz", "etal_parasol"], "etals.png", 4, (3.8, 4), (13.5, 11, 5.2), (5.6, 0, 0.8))
        preview(models, PREVIEW, ["villa_arcades", "villa_terrasse", "immeuble", "villa_pignon"], "maisons.png", 4, (11.5, 12), (31, 38, 15), (17, 0, 3.2))
        preview(models, PREVIEW, ["halle"], "halle.png", 1, (12, 12), (11, 14, 6), (0, 0, 1.6))


if __name__ == "__main__":
    main()
