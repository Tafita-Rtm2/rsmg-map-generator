"""Apercu (3 vues) des modeles legers : python tools/props_preview.py baked.npz sortie.png"""
import sys, numpy as np
from PIL import Image, ImageDraw


def shade(V, F, col, view, size=230, light=(0.4, -0.5, 0.75)):
    # view : 'side' (regarde -y, avant a droite), 'front' (regarde depuis +x), 'top'
    if view == "side":
        X, Y, D = V[:, 0], V[:, 2], V[:, 1]
    elif view == "front":
        X, Y, D = V[:, 1], V[:, 2], -V[:, 0]
    else:
        X, Y, D = V[:, 0], V[:, 1], V[:, 2]
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    L = np.array(light) / np.linalg.norm(light)
    sh = 0.55 + 0.45 * np.clip(nrm @ L, -0.2, 1)
    mn = np.array([X.min(), Y.min()]); mx = np.array([X.max(), Y.max()])
    s = (size - 16) / max(mx - mn)
    px = (X - mn[0]) * s + 8
    py = size - 8 - (Y - mn[1]) * s
    im = Image.new("RGB", (size, size), (225, 228, 232))
    dr = ImageDraw.Draw(im)
    order = np.argsort(D[F].mean(1))
    for k in order:
        pts = [(px[i], py[i]) for i in F[k]]
        c = tuple(int(x) for x in np.clip(col[k] * sh[k], 0, 255))
        dr.polygon(pts, fill=c)
    return im


if __name__ == "__main__":
    z = np.load(sys.argv[1])
    names = sorted({k.split("__")[0] for k in z.files})
    rows = []
    for n in names:
        V, F, C = z[n + "__V"], z[n + "__F"], z[n + "__col"]
        row = Image.new("RGB", (690, 230))
        for i, v in enumerate(("side", "front", "top")):
            row.paste(shade(V, F, C, v), (i * 230, 0))
        ImageDraw.Draw(row).text((4, 4), f"{n} {len(F)} tri", fill=(0, 0, 0))
        rows.append(row)
    cols = 2
    sheet = Image.new("RGB", (690 * cols, 230 * ((len(rows) + cols - 1) // cols)), (255, 255, 255))
    for i, r in enumerate(rows):
        sheet.paste(r, ((i % cols) * 690, (i // cols) * 230))
    sheet.save(sys.argv[2])
    print(sheet.size)
