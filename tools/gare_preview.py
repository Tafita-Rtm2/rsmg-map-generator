#!/usr/bin/env python3
"""Apercu de la gare generee (vue de dessus + coupe), sans lancer toute la generation de la carte.

  python tools/gare_preview.py                      route synthetique (essai)
  python tools/gare_preview.py work/route.csv [x y r]   vraie route de la carte (+ rond-point OSM x y rayon, repere de route.csv)

Ecrit gare_preview.png et affiche les controles : triangles, collisions, normales, raccord au bord de chaussee."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import gare as G  # noqa


def synthetic():
    x = np.arange(0, 900, 5.0)
    y = 18.0 * np.sin(x / 260.0)
    z = 1283.0 + 0.004 * x
    return np.column_stack([x + 1000.0, y + 2000.0, z, x / 1000.0]), (1000.0 + 430.0, 2000.0 + 18.0 * math_sin(430 / 260.0), 34.0)


def math_sin(v):
    return float(np.sin(v))


def main():
    if len(sys.argv) > 1 and sys.argv[1].endswith(".csv"):
        R = np.loadtxt(sys.argv[1], delimiter=",", skiprows=1)
        rb = tuple(float(v) for v in sys.argv[2:5]) if len(sys.argv) >= 5 else None
    else:
        R, rb = synthetic()
    g = G.Gare(R, R[0, 0], R[0, 1], 0.0, None, rb)
    print(f"fenetre route : stations {g.ia}..{g.ib} ({g.L:.0f} m), cote {'gauche' if g.side > 0 else 'droit'}, portails u = {g.gates[0]:.0f} / {g.gates[1]:.0f}")
    data = {}
    n = g.inject(data, 0.0, 0.0)
    tot = {k: len(v["f"]) // 3 for k, v in data.items()}
    print("triangles par matiere :", tot, "total", n)
    # controles : aucun triangle de sol retourne vers le bas, indices valides
    bad = 0
    for k, v in data.items():
        Vv = np.array(v["v"]).reshape(-1, 3)
        Ff = np.array(v["f"]).reshape(-1, 3)
        assert Ff.max() < len(Vv) and len(Vv) < 65000 * 10, k
        if v["kind"] == "GND":
            t = Vv[Ff]
            nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2]
            bad += int((nz < 0).sum())
    print("triangles de sol retournes :", bad)
    # raccord : chaque sommet du bord de chaussee cote gare (station i) doit exister a l'identique dans l'apron / le trottoir
    idx = np.arange(g.ia, g.ib + 1)
    E = g.Rl[idx] + g.NL[idx] * (g.side * G.ROAD_HALF)
    allv = np.vstack([np.array(data[k]["v"]).reshape(-1, 3) for k in ("gare:road_main", "gare:trottoir")])
    err = []
    for k, i in enumerate(idx):
        d = np.hypot(allv[:, 0] - E[k, 0], allv[:, 1] - E[k, 1])
        j = int(np.argmin(d))
        zr = g.Rz[i]
        err.append((d[j], abs(allv[d < 1e-3, 2] - zr).min() if (d < 1e-3).any() else 9.9))
    err = np.array(err)
    print(f"raccord bord de chaussee : ecart horizontal max {err[:, 0].max():.4f} m, ecart vertical min (par station) max {err[:, 1].max():.4f} m")
    # dessin
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    col = {"road_main": "#3b3b40", "road_beton": "#b9b6ad", "trottoir": "#9c9a92", "ligne": "#ffffff", "wall_white": "#efefe6", "wall_ochre": "#d1a35a",
           "wall_pink": "#d59aa0", "wall_green": "#6aa56e", "wall_brick": "#a8573d", "roof_tin": "#8e9aa3", "roof_tin_red": "#a44a3c",
           "roof_tin_blue": "#4c6fa5", "beton": "#8a8a85", "pole": "#222222", "bois": "#7a5230"}
    fig, ax = plt.subplots(figsize=(15, 9), dpi=110)
    ax.plot(g.Rl[:, 0], g.Rl[:, 1], "-", color="#c33", lw=0.8)
    if g.rb is not None:
        ax.add_patch(plt.Circle(g.rb[0], g.rb[1], fill=False, color="#37c"))
    polys, cols, zs = [], [], []
    for k, v in data.items():
        m = v["alias"]
        Vv = np.array(v["v"]).reshape(-1, 3)
        Ff = np.array(v["f"]).reshape(-1, 3)
        for t in Ff:
            polys.append(Vv[t][:, :2])
            cols.append(col.get(m, "#f0f"))
            zs.append(Vv[t][:, 2].mean() + (0.5 if m == "ligne" else 0))
    o = np.argsort(zs)
    ax.add_collection(PolyCollection([polys[i] for i in o], facecolors=[cols[i] for i in o], edgecolors="none"))
    allp = np.vstack(polys)
    ax.set_xlim(allp[:, 0].min() - 15, allp[:, 0].max() + 15)
    ax.set_ylim(allp[:, 1].min() - 25, allp[:, 1].max() + 10)
    ax.set_aspect("equal")
    plt.savefig("gare_preview.png", bbox_inches="tight")
    # vue oblique (3D) pour juger les volumes
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(15, 9), dpi=100)
    a3 = fig.add_subplot(111, projection="3d")
    P3, C3 = [], []
    for k, v in data.items():
        m = v["alias"]
        Vv = np.array(v["v"]).reshape(-1, 3)
        Ff = np.array(v["f"]).reshape(-1, 3)
        z0 = Vv[:, 2].min()
        for t in Ff:
            P3.append(Vv[t] - np.array([0, 0, 1283.0]))
            C3.append(col.get(m, "#f0f"))
    a3.add_collection3d(Poly3DCollection(P3, facecolors=C3, edgecolors="none"))
    a3.set_xlim(allp[:, 0].min(), allp[:, 0].max())
    a3.set_ylim(allp[:, 1].min() - 20, allp[:, 1].max())
    a3.set_zlim(-10, 60)
    a3.set_box_aspect((np.ptp(allp[:, 0]), np.ptp(allp[:, 1]) + 20, 70))
    a3.view_init(elev=32, azim=-62)
    plt.savefig("gare_preview3d.png", bbox_inches="tight")
    print("ecrit gare_preview.png et gare_preview3d.png")


if __name__ == "__main__":
    main()
