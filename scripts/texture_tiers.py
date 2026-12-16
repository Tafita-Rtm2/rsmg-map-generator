#!/usr/bin/env python3
"""Paliers de qualite des textures (low / medium / high / ultra) a partir de textures MAITRES (jusqu'en 4K).

Le generateur cree les textures une seule fois en haute resolution ("maitre"), puis ce module en tire des versions plus
legeres, ecrites dans des dossiers `textures_<palier>/` a cote de `textures/` (= palier par defaut). Le jeu choisit le
dossier selon la memoire du telephone (voir GAME_TextureTier.kt) : meme carte, un seul zip, tous les telephones servis.
Une texture n'est JAMAIS agrandie (taille = min(maitre, palier))."""
import json
import os
import shutil

from PIL import Image

# taille des textures de sol par palier (px) ; materiaux non listes = 512 (murs, toits...) ou 1024 par defaut pour le sol
TIER_GROUND = {
    "low":    {"shoulder": 1024, "grass": 1024, "laterite": 1024, "falaise": 512, "rock": 512, "forest": 512, "paddy": 512, "mud": 512, "water": 512},
    "medium": {"shoulder": 2048, "grass": 1024, "laterite": 1024, "falaise": 1024, "rock": 1024, "forest": 1024, "paddy": 512, "mud": 512, "water": 512},
    "high":   {"shoulder": 2048, "grass": 2048, "laterite": 2048, "falaise": 2048, "rock": 2048, "forest": 2048, "paddy": 1024, "mud": 1024, "water": 1024},
    "ultra":  {"shoulder": 4096, "grass": 4096, "laterite": 4096, "falaise": 2048, "rock": 2048, "forest": 2048, "paddy": 1024, "mud": 1024, "water": 1024},
}
TIER_ROAD = {"low": (768, 3072), "medium": (1024, 4096), "high": (1024, 4096), "ultra": (1024, 4096)}
_HOUSE = ["wall_brick", "wall_terre", "wall_white", "wall_ochre", "wall_pink", "wall_green", "roof_tile", "roof_tile_grey",
          "roof_tin", "roof_tin_rust", "roof_thatch", "roof_leaf", "roof_tin_red", "roof_tin_green", "roof_tin_blue", "road_pave", "ouvertures",
          "wall_blue", "wall_yellow", "wall_parpaing", "wall_wood", "wall_bamboo"]
_TRIM = ["trim_gris", "trim_jaune", "trim_blanc", "trim_brique"]
for _t, _s in (("low", 512), ("medium", 1024), ("high", 1024), ("ultra", 1024)):
    TIER_GROUND[_t].update({m: _s for m in _HOUSE})
    TIER_GROUND[_t].update({m: _s // 4 for m in _TRIM})
ORDER = ["low", "medium", "high", "ultra"]


def size_for(tier, mat, default=(512, 512)):
    if mat == "road_main":
        return TIER_ROAD[tier]
    if mat in TIER_GROUND[tier]:
        s = TIER_GROUND[tier][mat]
        return (s, s)
    return default


def mem_mb(sizes):
    return sum(w * h * 4 * 4 / 3 for w, h in sizes) / 1048576.0       # RGBA + mipmaps


def write_tiers(W, out_dir, used_mats, key, default_tier, tiers, ground_set, small_default):
    """W/tex/<mat>.jpg (maitres) -> out_dir/textures_<palier>/<key>.png. Retourne le manifeste (dict)."""
    manifest = {"default": default_tier, "default_dir": "textures", "tiers": {}}
    for t in tiers:
        if t not in TIER_GROUND:
            continue
        d = "textures" if t == default_tier else f"textures_{t}"
        sizes = []
        if t != default_tier:
            os.makedirs(f"{out_dir}/{d}", exist_ok=True)
        for mat, k in sorted(used_mats):
            src = f"{W}/tex/{mat}.jpg"
            if not os.path.exists(src):
                ref = f"{out_dir}/textures/{k}.png"          # palette des PNJ / vehicules : copiee telle quelle dans chaque palier
                if os.path.exists(ref) and t != default_tier:
                    shutil.copyfile(ref, f"{out_dir}/{d}/{k}.png")
                continue
            tiered = mat in TIER_GROUND[t] or mat == "road_main"
            if tiered:
                tw, th = size_for(t, mat)
                with Image.open(src) as im0:
                    sw, sh = im0.size
                    tw, th = min(tw, sw), min(th, sh)             # jamais d'agrandissement
                    sizes.append((tw, th))
                    if t != default_tier:
                        im0.convert("RGB").resize((tw, th), Image.LANCZOS).save(f"{out_dir}/{d}/{k}.png", optimize=True)
            else:
                ref = f"{out_dir}/textures/{k}.png"
                if os.path.exists(ref):
                    with Image.open(ref) as r:
                        sizes.append(r.size)
                    if t != default_tier:
                        shutil.copyfile(ref, f"{out_dir}/{d}/{k}.png")
        manifest["tiers"][t] = {"dir": d, "gpu_mb_estimate": round(mem_mb(sizes))}
    with open(f"{out_dir}/quality_tiers.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
