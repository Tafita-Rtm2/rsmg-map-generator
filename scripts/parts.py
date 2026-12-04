"""Decoupage d'une grande carte en PARTIES (par defaut 20 km = 10 troncons de 2 km), nommees d'apres les lieux OpenStreetMap.

Le jeu ne charge que la partie choisie (plus 2 troncons de chaque cote) : sol, collisions, trafic et arrets de cette partie seulement.
A la frontiere d'une partie, il recharge la partie voisine (ecran noir « Loading map »), le bus reste au meme endroit.

Fichiers ecrits dans le dossier de la carte :
  parts.txt        id|premier_troncon|dernier_troncon|sx|sz|sdx|sdz|ex|ez|edx|edz   (S = debut, E = fin de la partie, d = sens de la route)
  spawnpoints.txt  une ligne par partie « id x y z cap » : c'est la liste « CHOISIR LE DEPART » du jeu
"""
import math
import re

import numpy as np

RANK = {"city": 3.0, "town": 2.5, "village": 1.5, "suburb": 1.2, "hamlet": 1.0}


def _clean(name):
    # le jeu lit les identifiants de depart avec des espaces : on retire ce qui casse le fichier (virgule, ; # = | parentheses)
    return re.sub(r"\s+", " ", re.sub(r"[,;#=|()]+", " ", name)).strip()


def make_parts(R, man, osm, game_pos, heading, part_tiles=10):
    """R : route (x, y, z, km). Retourne (lignes parts.txt, lignes spawnpoints.txt) ou None s'il y a une seule partie."""
    tiles = sorted(man["tiles"], key=lambda t: t["index"])
    if len(tiles) <= part_tiles:
        return None
    n = len(R)
    places = []
    for nd in osm.get("nodes", []):
        tg = nd.get("tags", {})
        if tg.get("place") in RANK and tg.get("name") and _clean(tg["name"]):
            places.append((float(nd["pt"][0]), float(nd["pt"][1]), _clean(tg["name"]), RANK[tg["place"]]))

    def place_near(i):
        best, best_score = None, 1e18
        for px, py, nm, w in places:
            d = math.hypot(float(R[i, 0]) - px, float(R[i, 1]) - py)
            if d > 4000.0:
                continue
            if d / w < best_score:
                best_score, best = d / w, nm
        return best

    def tangent(i):
        j = min(i + 3, n - 1)
        i0 = max(j - 6, 0)
        dx, dz = R[j, 0] - R[i0, 0], -(R[j, 1] - R[i0, 1])
        L = math.hypot(dx, dz) or 1.0
        return dx / L, dz / L

    km0 = float(man["km_from"])
    parts_txt = ["# parties de la carte : id|premier troncon|dernier troncon|debut x z dx dz|fin x z dx dz (genere par rsmg-map-generator)"]
    spawn_txt = ["# Une ligne par partie de la carte (liste du choix du depart) : id x y z cap"]
    for k in range(0, len(tiles), part_tiles):
        grp = tiles[k:k + part_tiles]
        sa = min(int(grp[0]["station_from"]), n - 1)
        sb = min(int(grp[-1]["station_to"]), n - 1)
        a_km, b_km = km0 + float(R[sa, 3]), km0 + float(R[sb, 3])
        sn = place_near(sa) or f"km {a_km:.0f}"
        en = place_near(sb) or f"km {b_km:.0f}"
        pid = f"P{k // part_tiles + 1} {sn} - {en} ({a_km:.0f}-{b_km:.0f} km)"
        sx, sz, _ = game_pos(sa, 0.0)
        ex, ez, _ = game_pos(sb, 0.0)
        sdx, sdz = tangent(sa)
        edx, edz = tangent(sb)
        parts_txt.append("|".join([pid, str(grp[0]["index"]), str(grp[-1]["index"])] +
                                  [f"{v:.2f}" for v in (sx, sz, sdx, sdz, ex, ez, edx, edz)]))
        i_sp = min(sa + 10, n - 1)
        x, z, y = game_pos(i_sp)
        spawn_txt.append(f"{pid} {x:.2f} {y + 0.5:.2f} {z:.2f} {heading(i_sp):.1f}")
    return parts_txt, spawn_txt
