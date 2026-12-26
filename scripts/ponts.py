"""Pose les modules de pont (assets/ponts/ponts.npz, faits avec Blender) le long de la route. Voir model_ponts_blender.py."""
import math
import os
import numpy as np

ASSET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "ponts", "ponts.npz")
MODLEN = 5.0
LONG_PONT = 70.0            # grand treillis : seulement les longs ponts de riviere hors des villes ; sinon tablier avec garde-corps
_cache = None


def modules():
    global _cache
    if _cache is None:
        z = np.load(ASSET)
        _cache = {}
        for k in z.files:
            mod, mat, what = k.split("|")
            _cache.setdefault(mod, {}).setdefault(mat, {})[what] = z[k]
    return _cache


def place(name, a, b, za, zb, zscale=1.0):
    """Module place de a vers b (x, y) : etire a la longueur du troncon, pente de za a zb. Rend [(materiau, V, UV, F)]."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    ln = float(np.hypot(*d))
    t = d / max(ln, 1e-9)
    nl = np.array([-t[1], t[0]])
    out = []
    for mat, g in modules()[name].items():
        v = g["V"].astype(float)
        u = v[:, 0] / MODLEN
        xy = a + t * (u * ln)[:, None] + nl * v[:, 1:2]
        z = v[:, 2] * zscale + za + (zb - za) * u
        out.append((mat, np.column_stack([xy, z]), g["UV"].astype(float), g["F"].astype(int)))
    return out


def build(P, roadh, i0, i1, ground, metal=True):
    """Pont complet entre les stations i0 et i1. ground(x, y) = hauteur du sol sous le pont (lit de riviere compris)."""
    nseg = i1 - i0
    length = float(np.sum(np.hypot(*np.diff(P[i0:i1 + 1], axis=0).T)))
    truss = metal and length >= LONG_PONT and nseg >= 3
    out = []
    for k in range(nseg):
        i = i0 + k
        if not truss:
            name = "beam"
        elif k == 0:
            name = "truss_start"
        elif k == nseg - 1:
            name = "truss_end"
        else:
            name = "truss_a" if k % 2 else "truss_b"
        out += place(name, P[i], P[i + 1], float(roadh[i]), float(roadh[i + 1]))
    under = 1.0 if truss else 1.6                       # epaisseur du tablier au-dessus du chevetre
    piers = list(range(i0 + 3, i1 - 1, 3))
    for i in [i0] + piers + [i1]:
        t = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        t = t / max(float(np.hypot(*t)), 1e-9)
        a, b = P[i] - t * MODLEN / 2, P[i] + t * MODLEN / 2
        top = float(roadh[i]) - under
        out += place("cap", a, b, top, top)
        zb = float(ground(P[i][0], P[i][1])) - 0.8
        h = top - 0.8 - zb
        if h > 0.2:
            out += place("pier", a, b, zb, zb, zscale=h)
    return out, truss
