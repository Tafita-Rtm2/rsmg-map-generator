"""Relit les fichiers .3ds ecrits par export_rsmg.py comme le fait le jeu (RoadIndex) et compte les triangles de route.

Regle du jeu : seuls les objets dont le nom contient `_gencol_` sont lus ; un triangle est une route si le nom de l'objet,
le nom de sa matiere ou le nom de sa texture contient un mot de route (road, route, asphalt, piste, ...).
Ecrit un rapport (une ligne par fichier) et affiche un AVERTISSEMENT si une partie de la carte n'a aucune route.
"""
import glob
import os
import struct

WORDS = ("road", "asphalt", "asfalt", "street", "route", "estrada", "pave", "bitume", "piste", "highway", "avenue", "carretera",
         "jalan", "aspal", "tarmac", "goudron", "chaussee", "lalana", "rodovia", "pavimento", "carriageway", "mainroad",
         "boulevard", "freeway", "motorway", "expressway", "roundabout", "crossroad", "intersection", "calle", "camino",
         "autopista", "avenida", "strada", "strasse", "bypass", "ringroad", "bitumen")


def is_road(name):
    s = (name or "").lower()
    return any(w in s for w in WORDS)


def _cstr(b, p):
    q = b.index(b"\0", p)
    return b[p:q].decode("latin-1"), q + 1


def _chunks(b, p, end):
    while p + 6 <= end:
        cid, ln = struct.unpack_from("<HI", b, p)
        if ln < 6 or p + ln > end:
            return
        yield cid, p + 6, p + ln
        p += ln


def scan_file(path):
    """Retourne (triangles de route, triangles dans objets _gencol_, nombre d'objets _gencol_)."""
    b = open(path, "rb").read()
    mats = {}
    road_tris = gen_tris = gen_objs = 0
    root = next(((s, e) for cid, s, e in _chunks(b, 0, len(b)) if cid == 0x4D4D), None)
    if not root:
        return 0, 0, 0
    edit = next(((s, e) for cid, s, e in _chunks(b, root[0], root[1]) if cid == 0x3D3D), None)
    if not edit:
        return 0, 0, 0
    for cid, s, e in _chunks(b, edit[0], edit[1]):
        if cid == 0xAFFF:
            mname, tex = "", ""
            for c2, s2, e2 in _chunks(b, s, e):
                if c2 == 0xA000:
                    mname, _ = _cstr(b, s2)
                elif c2 == 0xA200:
                    for c3, s3, e3 in _chunks(b, s2, e2):
                        if c3 == 0xA300:
                            tex, _ = _cstr(b, s3)
            mats[mname] = tex
    for cid, s, e in _chunks(b, edit[0], edit[1]):
        if cid != 0x4000:
            continue
        oname, p = _cstr(b, s)
        if "_gencol_" not in oname.lower():
            continue
        gen_objs += 1
        for c2, s2, e2 in _chunks(b, p, e):
            if c2 != 0x4100:
                continue
            for c3, s3, e3 in _chunks(b, s2, e2):
                if c3 != 0x4120:
                    continue
                fc = struct.unpack_from("<H", b, s3)[0]
                gen_tris += fc
                if is_road(oname):
                    road_tris += fc
                    continue
                q = s3 + 2 + fc * 8
                for c4, s4, e4 in _chunks(b, q, e3):
                    if c4 == 0x4130:
                        mn, r = _cstr(b, s4)
                        n = struct.unpack_from("<H", b, r)[0]
                        if is_road(mn) or is_road(mats.get(mn, "")):
                            road_tris += n
    return road_tris, gen_tris, gen_objs


def report(tiles_dir, out_path):
    files = sorted(glob.glob(os.path.join(tiles_dir, "*.3ds")))
    lines = ["# fichier | triangles de route | triangles de sol (_gencol_) | objets _gencol_"]
    zero = []
    total = 0
    for f in files:
        try:
            r, g, o = scan_file(f)
        except Exception as e:      # fichier illisible = probleme a signaler aussi
            r, g, o = 0, 0, 0
            lines.append(f"{os.path.basename(f)} | ERREUR {type(e).__name__} {e}")
            zero.append(os.path.basename(f))
            continue
        total += r
        lines.append(f"{os.path.basename(f)} | {r} | {g} | {o}")
        if r == 0 and g > 0:
            zero.append(os.path.basename(f))
    lines.append(f"# total : {total} triangles de route dans {len(files)} fichiers")
    if zero:
        lines.append(f"# ATTENTION : {len(zero)} fichier(s) sans aucune route reconnue par le jeu : " + ", ".join(zero[:20]))
    open(out_path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[-3:]), flush=True)
    if zero:
        print(f"ATTENTION : {len(zero)} fichier(s) .3ds sans route reconnue (voir road_check.txt)", flush=True)
