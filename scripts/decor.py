"""Pose les modeles faits avec Blender (assets/decor/, voir model_decor_blender.py) : plaques, etals, halle, maisons modernes.
Repere local : a = le long de la facade, b = vers l'avant (face a la route) ; `ang` = direction de l'axe a."""
import math
import os
import shutil

import numpy as np

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "decor")
ATLASES = ("deco_marche", "deco_maison")
STALLS = ("etal_legumes", "etal_fruits", "etal_riz", "etal_parasol")
HOUSES = ("villa_arcades", "villa_arcades_creme", "villa_terrasse", "villa_terrasse_ocre", "villa_pignon", "villa_pignon_ocre")
TOWN_HOUSES = HOUSES + ("immeuble", "immeuble_bleu")
_cache = None


def modules():
    global _cache
    if _cache is None:
        z = np.load(os.path.join(DIR, "decor.npz"))
        _cache = {}
        for k in z.files:
            mod, mat, what = k.split("|")
            _cache.setdefault(mod, {}).setdefault(mat, {})[what] = z[k]
    return _cache


def available():
    return os.path.exists(os.path.join(DIR, "decor.npz")) and all(os.path.exists(os.path.join(DIR, a + ".jpg")) for a in ATLASES)


def textures(out):
    for a in ATLASES:
        src = os.path.join(DIR, a + ".jpg")
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(out, a + ".jpg"))


def kind(mat):
    """Type de collision d'un materiau du decor."""
    return "DETAIL" if mat.endswith("#d") else "SOLID"


def bounds(name):
    """(a_min, a_max, b_min, b_max) du module."""
    V = np.vstack([g["V"] for g in modules()[name].values()])
    return float(V[:, 0].min()), float(V[:, 0].max()), float(V[:, 1].min()), float(V[:, 1].max())


def place(name, x, y, z, ang, sa=1.0, sb=1.0):
    """Rend {materiau: [(V, UV, F)]} en coordonnees de la carte."""
    c, s = math.cos(ang), math.sin(ang)
    out = {}
    for mat, g in modules()[name].items():
        v = g["V"].astype(float)
        a, b = v[:, 0] * sa, v[:, 1] * sb
        V = np.column_stack([x + c * a - s * b, y + s * a + c * b, z + v[:, 2]])
        out[mat] = [(V, g["UV"].astype(float), g["F"].astype(int))]
    return out


def face(x, y, z0, ang, w, h, uv, b=0.04):
    """Face imprimee d'une plaque, tournee vers +b (texte a l'endroit pour celui qui regarde depuis +b)."""
    c, s = math.cos(ang), math.sin(ang)
    V = np.array([[x + c * a - s * b, y + s * a + c * b, z] for a, z in
                  ((w / 2, z0), (-w / 2, z0), (-w / 2, z0 + h), (w / 2, z0 + h))], float)
    u0, v0, u1, v1 = uv
    return V, np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], float), np.array([[0, 1, 2], [0, 2, 3]])
