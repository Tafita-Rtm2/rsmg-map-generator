# rsmg-map-generator

Genere automatiquement (GitHub Actions + Blender) une carte 3D realiste d'une route de Madagascar
(relief reel Copernicus 30 m, route et batiments OpenStreetMap, villages completes, vegetation, textures),
decoupee en troncons de 2 km, avec zip et 7z au maximum de compression.

**Lancer** : onglet *Actions* > *Generate map* > *Run workflow* (route, km de debut/fin).
**Telecharger** : onglet *Releases* (lien direct) ou l'artifact du run.
Le format est decrit dans `manifest.json` (dans l'archive). Donnees (c) OpenStreetMap contributors (ODbL).

## Sortie
- `RN1_km0-20_RSMG.zip` / `.7z` : **format natif de Simulator MG** (cartes .map.txt + parties .3ds, trees.txt, arrets, trafic).
  Un seul zip, a plat : on tombe directement sur `<nom>.map.txt` et le dossier `<nom>/`. A extraire dans `RSMG/maps/`.
- `RN1_km0-20.zip` / `.7z` : glTF (Blender), pour d'autres usages.

## Maisons malgaches (scripts/houses.py, scripts/tex_houses.py)
- Les murs suivent l'emprise reelle OSM ; tous les batiments des donnees sont construits (y compris les multipolygones).
  Une maison qui mord sur une route est rognee ou reculee, jamais supprimee (seuls les contours de moins de 1 m2 sont ignores).
- Etages : `height` / `building:levels` d'OSM, sinon estimation selon la surface et le type (OSM ne les donne souvent pas).
- Portes, fenetres, volets, toits en tuiles ou tole, chainages, varangues, balcons, lucarnes ; eglises, ecoles, boutiques, halles.
- Options du workflow : `corridor` (distance couverte, defaut 600 m), `villages` (non = batiments reels uniquement),
  `house_detail` (leger / normal / ultra).

## Paysage et villages (Hautes Terres)
- **Rizieres en terrasses** (`terraces`, oui par defaut) : sur les pentes, dans les champs OSM, le sol devient une suite de planches plates
  separees par des talus de terre rouge qui suivent les courbes de niveau.
- **Collines lointaines** (`far`, 2500 m par defaut, 0 = aucune) : relief visible a l'horizon, sans arbres ni collision (tres leger).
- **Toits de chaume** (`roof_thatch`) sur les maisons en terre / cases, surtout dans les Hautes Terres ; tags OSM `roof:material=thatch|reed|grass|straw`.
- **Rues pavees** (`road_pave`) : `surface=paving_stones|cobblestone|sett` ou `highway=living_street|pedestrian`.
- **Taille du zip** : `corridor` (rayon), `tiers` (paliers de textures), `grass` (densite d'herbe), `villages`, `house_detail`.
