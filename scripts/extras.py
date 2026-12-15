"""Petites formes 3D (boites, poteaux, cables, abribus, station-service) renvoyees comme (V, UV, F)."""
import math
import numpy as np


def _fix_out(V, F, center):
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (nrm * (tri.mean(1) - center)).sum(1) < 0
    F = F.copy()
    F[flip] = F[flip][:, [0, 2, 1]]
    return F


def box(cx, cy, z0, ang, ha, hb, h, tile=2.0, bottom=False):
    """Boite orientee : (cx, cy) centre, ang = direction de l'axe long (rad), ha/hb demi-longueur/demi-largeur, h hauteur."""
    ax = np.array([math.cos(ang), math.sin(ang)])
    bx = np.array([-ax[1], ax[0]])
    c = np.array([cx, cy])
    cor = [c - ax * ha - bx * hb, c + ax * ha - bx * hb, c + ax * ha + bx * hb, c - ax * ha + bx * hb]
    V, UV, F = [], [], []
    for k in range(4):
        p0, p1 = cor[k], cor[(k + 1) % 4]
        w = float(np.linalg.norm(p1 - p0))
        b = len(V)
        V += [[p0[0], p0[1], z0], [p1[0], p1[1], z0], [p1[0], p1[1], z0 + h], [p0[0], p0[1], z0 + h]]
        UV += [[0, 0], [w / tile, 0], [w / tile, h / tile], [0, h / tile]]
        F += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    b = len(V)
    for p in cor:
        V.append([p[0], p[1], z0 + h])
        UV.append([p[0] / tile, p[1] / tile])
    F += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    if bottom:
        b = len(V)
        for p in cor:
            V.append([p[0], p[1], z0])
            UV.append([p[0] / tile, p[1] / tile])
        F += [[b, b + 2, b + 1], [b, b + 3, b + 2]]
    return np.array(V, float), np.array(UV, float), np.array(F, int)


def cylinder(cx, cy, z0, h, r0, r1, seg=8, tile=3.0):
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    bot = np.column_stack([cx + r0 * np.cos(ang), cy + r0 * np.sin(ang), np.full(seg, z0)])
    top = np.column_stack([cx + r1 * np.cos(ang), cy + r1 * np.sin(ang), np.full(seg, z0 + h)])
    V = np.vstack([bot, top])
    UV = np.column_stack([np.tile(ang / (2 * np.pi) * 2, 2), np.concatenate([np.zeros(seg), np.full(seg, h / tile)])])
    F = []
    for i in range(seg):
        j = (i + 1) % seg
        F += [[i, j, seg + j], [i, seg + j, seg + i]]
    return V, UV, np.array(F, int)


def ribbon(a, b, w=0.04):
    """Cable fin entre deux points 3D : deux rubans croises, chacun visible des deux cotes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    d2 = np.array([d[0], d[1], 0.0])
    nd = np.linalg.norm(d2)
    side = np.array([-d2[1], d2[0], 0.0]) / nd * w if nd > 1e-6 else np.array([w, 0, 0])
    up = np.array([0, 0, w])
    V, F = [], []
    for off in (side, up):
        i = len(V)
        V += [a - off, b - off, b + off, a + off]
        F += [[i, i + 1, i + 2], [i, i + 2, i + 3], [i, i + 2, i + 1], [i, i + 3, i + 2]]
    return np.array(V, float), np.zeros((len(V), 2)), np.array(F, int)


def cable(a, b, sag, seg=5, w=0.04):
    """Cable avec fleche (chainette simplifiee) entre a et b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pts = []
    for k in range(seg + 1):
        t = k / seg
        p = a + (b - a) * t
        p[2] -= 4 * sag * t * (1 - t)
        pts.append(p)
    Vs, Fs, n = [], [], 0
    for k in range(seg):
        V, _, F = ribbon(pts[k], pts[k + 1], w)
        Vs.append(V)
        Fs.append(F + n)
        n += len(V)
    V = np.vstack(Vs)
    return V, np.zeros((len(V), 2)), np.vstack(Fs)


def merge(parts):
    """Assemble plusieurs (V, UV, F)."""
    Vs, Us, Fs, n = [], [], [], 0
    for V, UV, F in parts:
        Vs.append(V)
        Us.append(UV)
        Fs.append(F + n)
        n += len(V)
    return np.vstack(Vs), np.vstack(Us), np.vstack(Fs)


def pole(x, y, z, ang, h=9.0, arm=1.8):
    """Poteau electrique (fut conique + traverse). ang = direction de la ligne. Renvoie (parties pole, tetes de cable)."""
    parts = [cylinder(x, y, z, h, 0.14, 0.09, 8)]
    parts.append(box(x, y, z + h - 0.6, ang + math.pi / 2, arm, 0.05, 0.1, 1.0))
    ax = np.array([math.cos(ang + math.pi / 2), math.sin(ang + math.pi / 2)])
    heads = [np.array([x, y, z + h - 0.45]) + np.array([ax[0] * o, ax[1] * o, 0.0]) for o in (-arm * 0.8, 0.0, arm * 0.8)]
    return merge(parts), heads


def lamp(x, y, z, ang_to_road, h=6.5):
    """Lampadaire : mat + bras vers la route + tete."""
    parts = [cylinder(x, y, z, h, 0.11, 0.07, 8)]
    ax = np.array([math.cos(ang_to_road), math.sin(ang_to_road)])
    parts.append(box(x + ax[0] * 0.6, y + ax[1] * 0.6, z + h - 0.15, ang_to_road, 0.7, 0.04, 0.08, 1.0))
    parts.append(box(x + ax[0] * 1.3, y + ax[1] * 1.3, z + h - 0.3, ang_to_road, 0.35, 0.12, 0.18, 1.0))
    return merge(parts)


def bus_shelter(x, y, z, ang):
    """Abribus : toit de tole sur 4 poteaux, banc, panneau arriere."""
    ax = np.array([math.cos(ang), math.sin(ang)])
    bx = np.array([-ax[1], ax[0]])
    roof = [box(x, y, z + 2.45, ang, 1.7, 0.95, 0.12, 3.0)]
    posts = []
    for sa in (-1.5, 1.5):
        for sb in (-0.8, 0.8):
            posts.append(box(x + ax[0] * sa + bx[0] * sb, y + ax[1] * sa + bx[1] * sb, z, ang, 0.06, 0.06, 2.45, 1.0))
    back = [box(x - bx[0] * 0.85, y - bx[1] * 0.85, z + 0.2, ang, 1.5, 0.03, 1.4, 2.0)]
    bench = [box(x - bx[0] * 0.55, y - bx[1] * 0.55, z + 0.4, ang, 1.2, 0.18, 0.06, 1.0)]
    return merge(roof), merge(posts + back + bench)


def skin_box(cx, cy, z0, ang, ha, hb, h, big=None, plain=(0.75, 0.5), tile=2.0):
    """Boite dont les deux grandes faces (+b / -b) portent une image (big = (u0, v0, u1, v1) dans l'atlas) et dont les
    autres faces prennent une couleur unie lue a `plain` dans la texture. Le texte reste lisible des deux cotes."""
    ax = np.array([math.cos(ang), math.sin(ang)])
    bx = np.array([-ax[1], ax[0]])
    c = np.array([cx, cy])
    cor = [c - ax * ha - bx * hb, c + ax * ha - bx * hb, c + ax * ha + bx * hb, c - ax * ha + bx * hb]
    V, UV, F = [], [], []
    for k in range(4):
        p0, p1 = cor[k], cor[(k + 1) % 4]
        b = len(V)
        V += [[p0[0], p0[1], z0], [p1[0], p1[1], z0], [p1[0], p1[1], z0 + h], [p0[0], p0[1], z0 + h]]
        if big is not None and k in (0, 2):
            u0, v0, u1, v1 = big
            UV += [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
        else:
            UV += [list(plain)] * 4
        F += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    b = len(V)
    for q in cor:
        V.append([q[0], q[1], z0 + h])
        UV.append(list(plain))
    F += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    return np.array(V, float), np.array(UV, float), np.array(F, int)


def quad2(p0, p1, p2, p3, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
    """Quadrilatere visible des deux cotes (toile de marche, panneau fin)."""
    V = np.array([p0, p1, p2, p3], float)
    UV = np.array(uv, float)
    F = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])
    return V, UV, F


def fuel_station(x, y, z, ang):
    """Station-service Jovena : auvent rouge avec logos, 2 pompes (face Jovena), boutique, atelier d'entretien, pylone prix.
    Renvoie {materiau: [(V, UV, F), ...]}."""
    ax = np.array([math.cos(ang), math.sin(ang)])
    bx = np.array([-ax[1], ax[0]])
    parts = {}

    def add(m, p):
        parts.setdefault(m, []).append(p)

    def at(a, b):
        return x + ax[0] * a + bx[0] * b, y + ax[1] * a + bx[1] * b
    add("jovena_rouge", box(x, y, z + 5.0, ang, 7.0, 4.5, 0.6, 4.0))
    for sb in (-4.62, 4.62):                      # logos sur les deux grandes faces de l'auvent
        px, py = at(0.0, sb)
        add("jovena_logo", skin_box(px, py, z + 5.02, ang, 1.5, 0.02, 0.56, big=(0, 0, 0.5, 1)))
    for a in (-5.5, 5.5):
        for b in (-3.0, 3.0):
            px, py = at(a, b)
            add("beton", box(px, py, z, ang, 0.25, 0.25, 5.0, 2.0))
    for a in (-2.4, 2.4):                         # 4 pompes : 2 ilots x 2 files, avec bornes de protection aux extremites
        for b in (-1.8, 1.8):
            px, py = at(a, b)
            add("beton", box(px, py, z, ang, 1.5, 0.75, 0.18, 2.0))
            add("jovena_pompe", skin_box(px, py, z + 0.18, ang, 0.38, 0.3, 1.6, big=(0, 0, 0.5, 1)))
            for ea in (-1.35, 1.35):
                qx, qy = at(a + ea, b)
                add("beton", box(qx, qy, z, ang, 0.1, 0.1, 0.85, 1.0))
    for vb in (-3.0, 3.0):                         # events des cuves enterrees, derriere la boutique
        vx, vy = at(2.5, vb - 7.5 if vb < 0 else vb - 7.5)
        add("pole", cylinder(vx, vy, z, 3.4, 0.05, 0.05, 6))
    ox, oy = at(-1.0, -7.5)
    add("jovena_boutique", skin_box(ox, oy, z, ang, 3.5, 2.5, 3.0, big=(0, 0, 0.5, 1)))
    add("roof_tin", box(ox, oy, z + 3.0, ang, 3.9, 2.9, 0.2, 3.0))
    gx, gy = at(6.6, -7.5)
    add("jovena_entretien", skin_box(gx, gy, z, ang, 2.0, 2.5, 3.2, big=(0, 0, 0.5, 1)))
    add("roof_tin", box(gx, gy, z + 3.2, ang, 2.4, 2.9, 0.2, 3.0))
    px, py = at(-9.0, 6.5)                         # pylone : panneau Jovena + tableau des prix (visibles le long de la route)
    add("pole", cylinder(px, py, z, 5.2, 0.12, 0.1, 8))
    add("jovena_panneau", skin_box(px, py, z + 3.0, ang + math.pi / 2, 0.72, 0.03, 1.95, big=(0, 0, 0.5, 1)))
    add("jovena_prix", skin_box(px, py, z + 1.45, ang + math.pi / 2, 0.55, 0.03, 1.45, big=(0, 0, 0.5, 1)))
    return parts


def kiosk(x, y, z, ang):
    """Cash point (Airtel Money / MVola / Orange Money) : cabine plus grande que le vrai, toit rouge. ang: face avant = +b."""
    parts = {"cashpoint": [skin_box(x, y, z, ang, 0.65, 0.6, 2.6, big=(0, 0, 0.5, 1), plain=(0.75, 0.25)),
                           skin_box(x, y, z + 2.6, ang, 0.78, 0.72, 0.14, big=None, plain=(0.75, 0.75))]}
    return parts


def stall(x, y, z, ang, rng, charcoal=False):
    """Etal de marche local : 4 poteaux, table, toile inclinee, marchandises colorees (ou sacs de charbon). Face avant = +b."""
    ax = np.array([math.cos(ang), math.sin(ang)])
    bx = np.array([-ax[1], ax[0]])
    parts = {}

    def add(m, p):
        parts.setdefault(m, []).append(p)

    def at(a, b, zz):
        return [x + ax[0] * a + bx[0] * b, y + ax[1] * a + bx[1] * b, z + zz]
    for a in (-1.25, 1.25):
        add("bois", box(x + ax[0] * a + bx[0] * 1.0, y + ax[1] * a + bx[1] * 1.0, z, ang, 0.04, 0.04, 2.3, 1.0))
        add("bois", box(x + ax[0] * a - bx[0] * 1.0, y + ax[1] * a - bx[1] * 1.0, z, ang, 0.04, 0.04, 1.9, 1.0))
    add("bache", quad2(at(-1.5, 1.2, 2.3), at(1.5, 1.2, 2.3), at(1.5, -1.2, 1.9), at(-1.5, -1.2, 1.9),
                       uv=((0, 0), (1, 0), (1, 1), (0, 1))))
    add("bois", box(x + bx[0] * 0.55, y + bx[1] * 0.55, z + 0.75, ang, 1.15, 0.4, 0.06, 1.0))
    for a in (-1.0, 1.0):
        add("bois", box(x + ax[0] * a + bx[0] * 0.55, y + ax[1] * a + bx[1] * 0.55, z, ang, 0.04, 0.04, 0.75, 1.0))
    if charcoal:
        sk_ = charcoal_sacks(x + bx[0] * 0.55, y + bx[1] * 0.55, z + 0.78, ang, rng, 4, small=True)
        for m_, pl_ in sk_.items():
            parts.setdefault(m_, []).extend(pl_)
    else:
        for i in range(int(rng.integers(3, 6))):
            a = -1.0 + i * 0.5
            cell = float(rng.integers(0, 8)) / 8.0 + 1 / 16.0
            add("marchandise", skin_box(x + ax[0] * a + bx[0] * 0.55, y + ax[1] * a + bx[1] * 0.55, z + 0.81, ang,
                                        0.2, 0.2, float(rng.uniform(0.12, 0.3)), big=None, plain=(cell, 0.5)))
    return parts


def sack_pile(x, y, z, ang, rng, n=6):
    """Pile de sacs de charbon au bord de la route (sacs couches en pyramide + sacs debout)."""
    return charcoal_sacks(x, y, z, ang, rng, n)


# ------------------------------------------------------------------ sacs de charbon realistes
def _frame(A):
    A = np.asarray(A, float) / np.linalg.norm(A)
    ref = np.array([0.0, 0.0, 1.0]) if abs(A[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    S1 = np.cross(A, ref)
    S1 /= np.linalg.norm(S1)
    S2 = np.cross(A, S1)
    return A, S1, S2


def sack_mesh(c, A, L, rx, ry, rng, pinch_lo=0.26, pinch_hi=0.26, lying=True, open_top=False, nr=9, seg=14):
    """Sac de 250 kg arrondi : ventre bombe, bouts pinces et lies. Renvoie (sac, paille) ou (sac, None) si le haut est ouvert.
    UV : u = tour du sac (0..1), v = longueur (0..1)."""
    c = np.asarray(c, float)
    if lying:
        A = np.asarray(A, float) / np.linalg.norm(A)
        S2 = np.array([0.0, 0.0, 1.0])
        S1 = np.cross(S2, A)
        S1 /= np.linalg.norm(S1)
    else:
        A, S1, S2 = _frame(A)
    ph = rng.uniform(0, 6.28, 3)
    V, UV = [], []
    for i in range(nr):
        s_ = i / (nr - 1)
        e = abs(2 * s_ - 1) ** 5
        f = 1 - (1 - (pinch_lo if s_ < 0.5 else pinch_hi)) * e
        if open_top and s_ > 0.5:
            f = 1.0 + 0.08 * (s_ - 0.5)
        for j in range(seg + 1):
            th = 2 * math.pi * j / seg
            ca, sa = math.cos(th), math.sin(th)
            wob = 1 + 0.07 * math.sin(3 * th + ph[0] + 4 * s_) + 0.05 * math.sin(5 * th + ph[1] - 3 * s_) + 0.03 * math.sin(2 * s_ * 6 + ph[2])
            rr_x, rr_y = rx * f * wob, ry * f * wob
            if lying and sa < 0:
                rr_y *= 0.55                      # le sac s'affaisse sur le sol
            V.append(c + A * ((s_ - 0.5) * L) + S1 * rr_x * ca + S2 * rr_y * sa)
            UV.append([j / seg, s_])
    V = np.array(V)
    UV = np.array(UV)
    F = []
    for i in range(nr - 1):
        for j in range(seg):
            a = i * (seg + 1) + j
            b = a + 1
            c2 = a + seg + 1
            d = c2 + 1
            F += [[a, b, d], [a, d, c2]]
    F = np.array(F)
    n0 = len(V)
    straw = None
    ends = [(0, -1)] if open_top else [(0, -1), (nr - 1, 1)]
    Vx, Ux, Fx = [], [], []
    Vs, Us, Fs = [], [], []
    for ri, sg in ends:
        ring = V[ri * (seg + 1): ri * (seg + 1) + seg]
        ctr = ring.mean(0)
        k0 = n0 + len(Vx)
        Vx.append(ctr)
        Ux.append([0.5, 0.0 if sg < 0 else 1.0])
        Fx += [[k0, ri * (seg + 1) + j, ri * (seg + 1) + j + 1] for j in range(seg)]
        if rng.random() < 0.8:                     # bout lie avec de la paille / de l'herbe seche
            apex = ctr + A * sg * float(rng.uniform(0.09, 0.2)) + S1 * float(rng.normal(0, 0.03)) + S2 * float(rng.normal(0, 0.03))
            b0 = len(Vs)
            Vs.append(apex)
            Us.append([0.5, 1.0])
            for j in range(seg):
                Vs.append(ring[j] + A * sg * 0.015)
                Us.append([j / seg, 0.0])
            Fs += [[b0, b0 + 1 + j, b0 + 1 + (j + 1) % seg] for j in range(seg)]
    if Vx:
        V = np.vstack([V, np.array(Vx)])
        UV = np.vstack([UV, np.array(Ux)])
        F = np.vstack([F, np.array(Fx)])
    F = _fix_out(V, F, c)
    if Vs:
        Vs = np.array(Vs)
        Fs = _fix_out(Vs, np.array(Fs), Vs.mean(0) - A * 0.0)
        straw = (Vs, np.array(Us), Fs)
    return (V, UV, F), straw


def tube(p0, p1, r0, r1, seg=6, tile=0.5):
    """Cylindre incline (morceau de charbon de bois)."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    A, S1, S2 = _frame(p1 - p0)
    V, UV, F = [], [], []
    for k, (p, r) in enumerate(((p0, r0), (p1, r1))):
        for j in range(seg + 1):
            th = 2 * math.pi * j / seg
            V.append(p + S1 * r * math.cos(th) + S2 * r * math.sin(th))
            UV.append([j / seg, k * np.linalg.norm(p1 - p0) / tile])
    for j in range(seg):
        a, b, c, d = j, j + 1, j + seg + 1, j + seg + 2
        F += [[a, b, d], [a, d, c]]
    V = np.array(V)
    return V, np.array(UV), _fix_out(V, np.array(F), (p0 + p1) / 2)


def charcoal_pieces(c, rng, n, spread=0.2):
    out = []
    for _ in range(n):
        base = np.asarray(c, float) + [float(rng.uniform(-spread, spread)), float(rng.uniform(-spread, spread)), float(rng.uniform(-0.05, 0.02))]
        d = np.array([rng.normal(0, 0.5), rng.normal(0, 0.5), 1.0])
        d /= np.linalg.norm(d)
        ln = float(rng.uniform(0.15, 0.4))
        r = float(rng.uniform(0.022, 0.05))
        out.append(tube(base, base + d * ln, r, r * float(rng.uniform(0.7, 1.0))))
    return out


SACK_MATS = ("sac_charbon_rose", "sac_charbon_rouge", "sac_charbon_gris")


def charcoal_sacks(x, y, z, ang, rng, n=7, small=False):
    """Tas de sacs de charbon comme au bord des routes malgaches : sacs couches et empiles en pyramide (bouts lies avec de la
    paille), quelques sacs debout dont le charbon deborde. Renvoie {materiau: [(V, UV, F), ...]}."""
    ax = np.array([math.cos(ang), math.sin(ang)])
    bx = np.array([-ax[1], ax[0]])
    mat = SACK_MATS[int(rng.integers(len(SACK_MATS)))]
    parts = {}

    def add(m, p):
        parts.setdefault(m, []).append(p)
    sc = 0.72 if small else 1.0
    L, rx, ry = 1.0 * sc, 0.27 * sc, 0.23 * sc
    nstack = int(np.clip(round(n / 3.0), 2, 4))
    placed = 0
    for si in range(nstack):
        layers = [3, 3, 2, 1][si % 4] if not small else 1
        if nstack >= 3 and si in (0, nstack - 1):
            layers = max(1, layers - 1)
        for ly in range(layers):
            for k in range(max(1, 2 if ly < layers - 1 else 1) if not small else 1):
                off = (si - (nstack - 1) / 2) * 0.62 * sc * 1.5 + (k - 0.5) * 0.35 * sc * (1 if ly < layers - 1 else 0)
                zc = z + ry * 0.55 + ly * ry * 1.55
                pc = np.array([x + ax[0] * off, y + ax[1] * off])
                a_ = ang + math.pi / 2 + float(rng.normal(0, 0.16)) + (math.pi / 2 if rng.random() < 0.15 else 0)
                A = np.array([math.cos(a_), math.sin(a_), float(rng.normal(0, 0.04))])
                sk, st = sack_mesh([pc[0], pc[1], zc], A, L * float(rng.uniform(0.92, 1.08)), rx, ry, rng)
                add(mat, sk)
                if st is not None:
                    add("paille_sac", st)
                placed += 1
    if not small:
        for k in range(int(rng.integers(1, 3))):                     # sacs debout, charbon qui deborde
            off = (nstack / 2 + 0.55 + k * 0.62) * 0.62 * 1.5 * (1 if rng.random() < 0.5 else -1)
            pc = np.array([x + ax[0] * off + bx[0] * 0.15, y + ax[1] * off + bx[1] * 0.15])
            sk, _ = sack_mesh([pc[0], pc[1], z + 0.5], [0, 0, 1], 1.0, 0.3, 0.26, rng, pinch_lo=0.8, lying=False, open_top=True)
            add(mat, sk)
            parts.setdefault("charbon_bois", []).extend(charcoal_pieces([pc[0], pc[1], z + 0.98], rng, int(rng.integers(9, 15)), 0.17))
    return parts


def shop(x, y, z, ang, rng, sign_mat, sign_uv, wall="wall_ochre"):
    """Epicerie / hotely / boutique de bord de route : local 3,6 x 3 m, auvent de toile, comptoir avec marchandises, enseigne."""
    ax = np.array([math.cos(ang), math.sin(ang)])
    bx = np.array([-ax[1], ax[0]])
    parts = {}

    def add(m, p):
        parts.setdefault(m, []).append(p)

    def at(a, b, zz):
        return [x + ax[0] * a + bx[0] * b, y + ax[1] * a + bx[1] * b, z + zz]
    add(wall, box(x, y, z, ang, 1.8, 1.5, 2.7, 3.0))
    add("roof_tin", box(x, y, z + 2.7, ang, 2.1, 1.8, 0.15, 3.0))
    add("bache", quad2(at(-2.0, 1.5, 2.45), at(2.0, 1.5, 2.45), at(2.0, 2.7, 2.1), at(-2.0, 2.7, 2.1)))
    add("bois", box(x + bx[0] * 1.95, y + bx[1] * 1.95, z, ang, 1.4, 0.3, 0.9, 1.0))
    for i in range(int(rng.integers(4, 8))):
        a = -1.2 + i * 0.4
        cell = float(rng.integers(0, 8)) / 8.0 + 1 / 16.0
        add("marchandise", skin_box(x + ax[0] * a + bx[0] * 1.95, y + ax[1] * a + bx[1] * 1.95, z + 0.9, ang, 0.17, 0.2,
                                    float(rng.uniform(0.15, 0.4)), big=None, plain=(cell, 0.5)))
    add(sign_mat, skin_box(x + bx[0] * 1.56, y + bx[1] * 1.56, z + 2.0, ang, 1.2, 0.03, 0.5, big=sign_uv,
                           plain=(sign_uv[0] + 0.01, sign_uv[1] + 0.01)))
    return parts


def borne_arch(cx, cy, z0, ang, big, plain, hw=0.255, hb=0.15, h=1.2, zb=0.14):
    """Borne kilometrique malgache : corps legerement conique, SOMMET ARRONDI (arche), socle plus large.
    Faces avant/arriere portent l'image (big = u0,v0,u1,v1), les cotes une couleur unie (plain)."""
    ax = np.array([math.cos(ang), math.sin(ang)])
    bx = np.array([-ax[1], ax[0]])
    rx, ry = 0.225, 0.27
    zs = h - ry
    prof = [(-hw, zb), (hw, zb)] + [(rx * math.cos(t), zs + ry * math.sin(t)) for t in np.linspace(0, math.pi, 13)]
    u0, v0, u1, v1 = big
    V, UV, F = [], [], []

    def pos(x, z, s):
        return [cx + ax[0] * x + bx[0] * s * hb, cy + ax[1] * x + bx[1] * s * hb, z0 + z]

    def tuv(x, z, flip):
        uu = (x + hw) / (2 * hw)
        if flip:
            uu = 1 - uu
        return [u0 + uu * (u1 - u0), v0 + (z - zb) / (h - zb) * (v1 - v0)]
    m = len(prof)
    zc = (zb + h) / 2
    first = {}
    for s, flip in ((-1, False), (1, True)):
        base = len(V)
        first[s] = base
        V.append(pos(0.0, zc, s)); UV.append(tuv(0.0, zc, flip))
        for x, z in prof:
            V.append(pos(x, z, s)); UV.append(tuv(x, z, flip))
        for i in range(m):
            a, b = base + 1 + i, base + 1 + (i + 1) % m
            F.append([base, a, b] if s == -1 else [base, b, a])
    # flancs (couleur unie)
    for i in range(m):
        (xa, za), (xb, zb_) = prof[i], prof[(i + 1) % m]
        b0 = len(V)
        V += [pos(xa, za, -1), pos(xb, zb_, -1), pos(xb, zb_, 1), pos(xa, za, 1)]
        UV += [list(plain)] * 4
        F += [[b0, b0 + 2, b0 + 1], [b0, b0 + 3, b0 + 2]]
    V0, UV0, F0 = np.array(V, float), np.array(UV, float), np.array(F, int)
    Vs, UVs, Fs = skin_box(cx, cy, z0, ang, hw + 0.05, hb + 0.02, zb, big=None, plain=plain)
    return np.vstack([V0, Vs]), np.vstack([UV0, UVs]), np.vstack([F0, Fs + len(V0)])


def rock_mesh(cx, cy, z, r, rng, segs=9, rings=4):
    """Rocher irregulier (sphere deformee, aplatie, enterree a moitie). Retourne (V, UV, F)."""
    sx, sy = rng.uniform(0.8, 1.3), rng.uniform(0.8, 1.3)
    yaw = rng.uniform(0, 2 * math.pi)
    cyw, syw = math.cos(yaw), math.sin(yaw)
    V = [[cx, cy, z + 0.55 * r * rng.uniform(0.9, 1.1) - 0.15 * r]]
    UV = [[0.5, 0.5]]
    for k in range(1, rings + 1):
        th = k * (math.pi * 0.66) / rings
        for j in range(segs):
            ph = 2 * math.pi * j / segs
            rr = r * rng.uniform(0.78, 1.18)
            lx = rr * sx * math.sin(th) * math.cos(ph)
            ly = rr * sy * math.sin(th) * math.sin(ph)
            lz = r * 0.62 * math.cos(th) * rng.uniform(0.9, 1.1) - 0.15 * r
            V.append([cx + lx * cyw - ly * syw, cy + lx * syw + ly * cyw, z + lz])
            UV.append([0.5 + 0.5 * math.sin(th) * math.cos(ph) * (r / 1.0), 0.5 + 0.5 * math.sin(th) * math.sin(ph) * (r / 1.0)])
    F = []
    for j in range(segs):
        F.append([0, 1 + j, 1 + (j + 1) % segs])
    for k in range(rings - 1):
        for j in range(segs):
            a, b = 1 + k * segs + j, 1 + k * segs + (j + 1) % segs
            d, c = a + segs, b + segs
            F += [[a, d, b], [b, d, c]]
    return np.array(V, float), np.array(UV, float), np.array(F, int)


def bridge_arches(O, E, zc0, zc1, nspan, rise, gz, width=8.2):
    """Dessous de pont en arches : murs de tete minces, voute (intrados), piles et culees.
    O, E : debut / fin du pont (x, y) ; zc0, zc1 : hauteur du dessous du tablier au debut / a la fin ;
    gz(x, y) : hauteur du sol (lit de la riviere). Faces dessinees des deux cotes (pas de souci d'orientation)."""
    O = np.array(O, float)
    E = np.array(E, float)
    d = E - O
    L = float(np.hypot(*d))
    t = d / max(L, 1e-9)
    nl = np.array([-t[1], t[0]])
    ang = math.atan2(t[1], t[0])
    V, UV, F = [], [], []

    def pt(s, w, z):
        return [O[0] + t[0] * s + nl[0] * w, O[1] + t[1] * s + nl[1] * w, z]

    def quad(a, b, c, dd):
        base = len(V)
        for q in (a, b, c, dd):
            V.append(q)
            UV.append([(q[0] * t[0] + q[1] * t[1]) / 3.0, q[2] / 3.0])
        F.extend([[base, base + 1, base + 2], [base, base + 2, base + 3], [base, base + 2, base + 1], [base, base + 3, base + 2]])

    def zc(s):
        return zc0 + (zc1 - zc0) * s / max(L, 1e-9)
    Ls = L / nspan
    wl = width / 2 - 0.25
    for k in range(nspan):
        s0 = k * Ls
        ss = [s0 + Ls * j / 8 for j in range(9)]
        zin = [zc(s) - rise * (2 * (s - s0) / Ls - 1) ** 2 for s in ss]
        for j in range(8):
            for w in (-wl - 0.2, -wl + 0.2, wl - 0.2, wl + 0.2):
                quad(pt(ss[j], w, zin[j]), pt(ss[j + 1], w, zin[j + 1]), pt(ss[j + 1], w, zc(ss[j + 1])), pt(ss[j], w, zc(ss[j])))
            quad(pt(ss[j], -wl - 0.2, zin[j]), pt(ss[j + 1], -wl - 0.2, zin[j + 1]), pt(ss[j + 1], wl + 0.2, zin[j + 1]), pt(ss[j], wl + 0.2, zin[j]))
    parts = []
    if V:
        parts.append((np.array(V, float), np.array(UV, float), np.array(F, int)))
    for k in range(nspan + 1):
        s = k * Ls
        end = k in (0, nspan)
        sc = min(max(s, 0.8), L - 0.8) if end else s
        x, y = O + t * sc
        zb = float(gz(x, y)) - 0.5
        ztop = zc(sc) - (0.0 if end else rise)
        if ztop - zb > 0.2:
            parts.append(box(x, y, zb, ang, 0.8 if end else 0.55, width / 2 - 0.1, ztop - zb, 3.0))
    return merge(parts)
