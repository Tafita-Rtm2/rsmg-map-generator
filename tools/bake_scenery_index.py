#!/usr/bin/env python3
"""
Fabrique l'INDEX DU DÉCOR d'une carte, HORS du jeu (sur PC ou dans Termux), pour le livrer avec la carte.

Pourquoi : sans cet index, chaque téléphone doit lire tous les fichiers trees.txt / objects.txt de la carte au premier lancement
(des minutes, « préparation du décor 2 % ... ») puis le garde en cache. Avec le dossier `scenery_idx` fourni dans la carte, le jeu le
relit en une fraction de seconde et ne construit plus rien : préparation du décor quasi instantanée, et zéro charge mémoire/CPU en plus.

Utilisation :
    python3 tools/bake_scenery_index.py /chemin/vers/dossier_de_la_carte
    -> crée  /chemin/vers/dossier_de_la_carte/scenery_idx/   (à publier AVEC la carte, dans le même dossier)

Le format est EXACTEMENT celui que le jeu écrit lui-même (SceneryStreamer.kt, VERSION v2) :
    t_<gx>_<gz>.bin  : par zone de 250 m, 15 octets par végétal : x y z (float32 big-endian), classe, taille, choix
    o_<gx>_<gz>.txt  : par zone, les lignes de objects.txt (bâtiments) recopiées telles quelles
    cells.txt        : liste des zones « gx gz », dernière ligne « done »
    version.txt      : version du format (v2)
    sig.txt          : signature des fichiers sources (chemin relatif + taille) : si trees.txt / objects.txt changent, le jeu l'ignore
                       et reconstruit l'index lui-même.
"""
import math
import os
import re
import shutil
import struct
import sys

RC = 250.0                       # taille d'une zone (unités de la carte)
CAP = [200, 500, 600, 2500]      # max par zone : P pin, T arbre, B buisson, G herbe
OBJ_CAP = 400                    # max de bâtiments par zone
SPOTS_FILE = "trees.txt"
OBJECTS_FILE = "objects.txt"
CLS = {"P": 0, "T": 1, "B": 2, "G": 3}
MAX_OPEN = 64
VERSION = "v2"                   # = SceneryStreamer.VERSION : si le format change dans le jeu, l'index fourni est ignoré


def num_of(path):
    m = re.findall(r"\d+", os.path.basename(os.path.dirname(path)))
    return int(m[-1]) if m else 2 ** 31 - 1


def find_files(root, name):
    out = []
    for d, _dirs, files in os.walk(root):
        for f in files:
            if f.lower() == name.lower():
                out.append(os.path.join(d, f))
    out.sort(key=lambda p: (num_of(p), p))
    return out


class Writers:
    """Écrit en ajout dans des milliers de fichiers sans en garder plus de MAX_OPEN ouverts."""

    def __init__(self):
        self.open = {}

    def get(self, path, mode):
        h = self.open.pop(path, None)
        if h is None:
            if len(self.open) >= MAX_OPEN:
                old = next(iter(self.open))
                self.open.pop(old).close()
            h = open(path, mode)
        self.open[path] = h
        return h

    def close_all(self):
        for h in self.open.values():
            h.close()
        self.open.clear()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    map_dir = os.path.abspath(sys.argv[1])
    if not os.path.isdir(map_dir):
        print("Dossier introuvable :", map_dir)
        sys.exit(1)
    out = os.path.join(map_dir, "scenery_idx")
    tree_files = [p for p in find_files(map_dir, SPOTS_FILE) if os.sep + "scenery_idx" + os.sep not in p]
    obj_files = [p for p in find_files(map_dir, OBJECTS_FILE) if os.sep + "scenery_idx" + os.sep not in p]
    if not tree_files and not obj_files:
        print("Aucun %s ni %s dans %s : rien à indexer." % (SPOTS_FILE, OBJECTS_FILE, map_dir))
        sys.exit(1)
    sig = "|".join("%s:%d" % (os.path.relpath(p, map_dir).replace(os.sep, "/"), os.path.getsize(p)) for p in tree_files + obj_files)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)

    w = Writers()
    zones = set()
    counts = {}
    ocounts = {}
    n_tree = n_obj = 0

    for f in tree_files:
        print("arbres :", os.path.relpath(f, map_dir))
        with open(f, "r", encoding="utf-8", errors="replace") as r:
            for line in r:
                t = line.split()
                if len(t) < 6 or t[0].startswith("#"):
                    continue
                ci = CLS.get(t[3][:1], -1)
                if ci < 0:
                    continue
                try:
                    x = float(t[0]); z = float(t[2])
                except ValueError:
                    continue
                gx = math.floor(x / RC); gz = math.floor(z / RC)
                cnt = counts.setdefault((gx, gz), [0, 0, 0, 0])
                if cnt[ci] >= CAP[ci]:
                    continue
                try:
                    y = float(t[1])
                except ValueError:
                    continue
                try:
                    size = float(t[4])
                except ValueError:
                    size = 0.5
                try:
                    pick = float(t[5])
                except ValueError:
                    pick = 0.5
                cnt[ci] += 1
                h = w.get(os.path.join(out, "t_%d_%d.bin" % (gx, gz)), "ab")
                h.write(struct.pack(">fffBBB", x, y, z, ci, int(min(max(size, 0.0), 1.0) * 255), int(min(max(pick, 0.0), 1.0) * 255)))
                zones.add((gx, gz))
                n_tree += 1

    for f in obj_files:
        print("bâtiments :", os.path.relpath(f, map_dir))
        with open(f, "r", encoding="utf-8", errors="replace") as r:
            for line in r:
                t = line.rstrip("\n").strip("\r")
                if not t.strip() or t.startswith("#"):
                    continue
                tab = t.find("\t")
                if tab < 0:
                    continue
                p = t[:tab].strip().split()
                if len(p) < 5:
                    continue
                try:
                    x = float(p[0]); z = float(p[2])
                except ValueError:
                    continue
                gx = math.floor(x / RC); gz = math.floor(z / RC)
                c = ocounts.get((gx, gz), 0)
                if c >= OBJ_CAP:
                    continue
                ocounts[(gx, gz)] = c + 1
                h = w.get(os.path.join(out, "o_%d_%d.txt" % (gx, gz)), "ab")
                h.write((t + "\n").encode("utf-8"))
                zones.add((gx, gz))
                n_obj += 1

    w.close_all()
    with open(os.path.join(out, "sig.txt"), "w", encoding="utf-8") as s:
        s.write(sig)
    with open(os.path.join(out, "version.txt"), "w", encoding="utf-8") as s:
        s.write(VERSION)
    with open(os.path.join(out, "cells.txt"), "w", encoding="utf-8") as c:   # écrit EN DERNIER : sa dernière ligne « done » valide l'index
        for gx, gz in sorted(zones):
            c.write("%d %d\n" % (gx, gz))
        c.write("done\n")
    size = sum(os.path.getsize(os.path.join(out, n)) for n in os.listdir(out))
    print("\nIndex fabriqué : %d zones, %d végétaux, %d bâtiments, %.1f Mo -> %s" % (len(zones), n_tree, n_obj, size / 1048576.0, out))
    print("Publie ce dossier `scenery_idx` AVEC la carte (même dossier que trees.txt).")


if __name__ == "__main__":
    main()
