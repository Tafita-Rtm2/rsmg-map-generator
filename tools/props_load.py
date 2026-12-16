"""Chargement des modeles bruts (GLB / glTF) : nuage de points colore de la surface + maillage fusionne (outil hors ligne)."""
import numpy as np, trimesh


def _factor(mat):
    f = getattr(mat, "baseColorFactor", None)
    if f is None:
        return np.array([1.0, 1.0, 1.0])
    raw = np.asarray(f).ravel()[:3]
    if raw.dtype.kind in "ui":                      # facteur stocke en octets 0..255 ([1,1,1] = presque noir, pas blanc)
        return raw.astype(float) / 255.0
    f = raw.astype(float)
    return f / 255.0 if f.max() > 1.0 else f


def _color_at(mesh, idx, pts):
    """Couleur (RGB 0-255) de la surface aux points `pts` situes sur les triangles `idx` du maillage."""
    vis = mesh.visual
    mat = getattr(vis, "material", None)
    n = len(pts)
    if mat is not None:                              # vitres (transparentes ou nommees) : teinte sombre bleutee, jamais blanc
        nm = (getattr(mat, "name", "") or "").lower()
        fa = getattr(mat, "baseColorFactor", None)
        alpha = None
        if fa is not None:
            fa = np.asarray(fa).ravel()
            if len(fa) > 3:
                alpha = float(fa[3]) / (255.0 if fa.dtype.kind in "ui" else (255.0 if fa.max() > 1.0 else 1.0))
        if any(k in nm for k in ("vitre", "glass", "verre", "window", "pare", "windshield", "lunette")) or \
                str(getattr(mat, "alphaMode", "") or "").upper() == "BLEND" or (alpha is not None and alpha < 0.92):
            return np.tile([42.0, 56.0, 68.0], (n, 1))
    fac = _factor(mat) if mat is not None else np.ones(3)
    base = np.tile(fac * 255.0, (n, 1))
    img = getattr(mat, "baseColorTexture", None) if mat is not None else None
    if img is None and mat is not None:
        img = getattr(mat, "image", None)
    uv = getattr(vis, "uv", None)
    if img is not None and uv is not None and len(uv) == len(mesh.vertices):
        tri = mesh.vertices[mesh.faces[idx]]
        bc = trimesh.triangles.points_to_barycentric(tri, pts)
        puv = (uv[mesh.faces[idx]] * bc[:, :, None]).sum(1)
        im = np.asarray(img.convert("RGB"), float)
        h, w = im.shape[:2]
        x = np.clip(((puv[:, 0] % 1.0) * (w - 1)).astype(int), 0, w - 1)
        y = np.clip(((1 - (puv[:, 1] % 1.0)) * (h - 1)).astype(int), 0, h - 1)
        base = im[y, x] * fac
    elif getattr(vis, "kind", None) == "vertex":
        vc = np.asarray(vis.vertex_colors, float)[:, :3]
        tri = mesh.faces[idx]
        bc = trimesh.triangles.points_to_barycentric(mesh.vertices[tri], pts)
        base = (vc[tri] * bc[:, :, None]).sum(1)
    return np.clip(base, 0, 255)


def load_points(path, n=300000, seed=1):
    """-> points (n,3) colores (n,3), tels que dans la scene (transformations appliquees)."""
    sc = trimesh.load(path, force="scene")
    meshes = []
    for name in sc.graph.nodes_geometry:
        T, gname = sc.graph[name]
        g = sc.geometry[gname].copy()
        g.apply_transform(T)
        if len(g.faces):
            meshes.append(g)
    areas = np.array([m.area for m in meshes])
    tot = areas.sum()
    rng = np.random.default_rng(seed)
    P, C = [], []
    for m, a in zip(meshes, areas):
        k = max(10, int(n * a / tot))
        pts, idx = trimesh.sample.sample_surface(m, k, seed=int(rng.integers(1 << 30)))
        P.append(pts)
        C.append(_color_at(m, idx, pts))
    return np.vstack(P), np.vstack(C), meshes
