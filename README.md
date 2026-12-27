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

## Route, stations et ponts (nouveautes)
- **Nids-de-poule vraiment creuses** : cuvettes de 7 a 30 cm (moyenne ~17 cm) avec parois raides, fond plat en terre humide, bord d'asphalte casse en relief et contour irregulier ; certains contiennent une flaque. Maillage fin autour de chaque trou (raccord exact avec le reste de la route). Option `pothole_depth` (1 = normal, 1.5 = tres profond, 0 = aucun).
- **Stations-service** : en plus de celles d'OpenStreetMap, une station est ajoutee automatiquement environ tous les `fuel_km` km (defaut 12, 0 = seulement OSM), sur un terrain plat, loin des maisons, ponts, rivieres et virages. 4 pompes avec bornes de protection, auvent, boutique, atelier, pylone prix.
- **Ponts** : bordures de trottoir, joints de dilatation en travers, culees (murs de soutenement) aux deux extremites, en plus du tablier, des garde-corps et des arches existants.

## Textures de sol (Blender) et cotes de route
- `scripts/bake_textures_blender.py` cree asphalte, cote de route, herbe, terre rouge, gravier et petite route (rendus dans `assets/blender/`).
  Relancer : `blender -b --factory-startup -P scripts/bake_textures_blender.py -- road_main` (sans nom = tout).
- La chaussee (`route.png`) ne contient que l'asphalte. Les cotes (`bord_route.png`) sont une bande separee qui suit les virages.
- `scripts/network.py` fusionne toutes les routes OSM en une seule surface (angles arrondis), avec ronds-points, talus, trottoirs, marquages et chemins de trafic.

## Ponts modelises avec Blender
- Riviere : treillis metallique (montants, diagonales, portiques, contreventement, glissieres, rivets). Canal ou pont court : poutres beton avec garde-corps.
- Piles a nez arrondis et chevetres, terrain creuse sous le tablier.
- Modeles : `scripts/model_ponts_blender.py` -> `assets/ponts/` (deja inclus, Blender n'est pas necessaire pour generer la carte). Pose : `scripts/ponts.py`.
- Rizieres : parcelles irregulieres (riz haut, riz jeune, en eau) avec diguettes ; etangs a contour lisse et berges.
- Apercu : scripts/apercu.py (image assets/preview_bg.jpg, ou votre photo assets/preview/RN7.jpg) avec la destination.

## Decor modele avec Blender : plaques, marches, maisons modernes
- `scripts/model_decor_blender.py` cree les modeles et leurs textures (`assets/decor/`, deja inclus : Blender n'est pas necessaire pour generer la carte).
  Relancer : `blender -b --factory-startup -P scripts/model_decor_blender.py` (ou `python scripts/model_decor_blender.py` avec le module pip `bpy`).
- **Plaques** : poteaux derriere la face, cadre en relief, massifs en beton ; plaque Bank of Africa agrandie (4,6 x 2,3 m) avec projecteurs ;
  police routiere Overpass (`assets/fonts/`, licence OFL). Pose et dessin : `scripts/make_geometry.py`, `scripts/atlas.py`.
- **Marches** : etals de legumes, de fruits sous parasol, epicerie sous tole, vendeuse au sol avec soubika, et une halle couverte par ville.
- **Maisons modernes malgaches** (villes) : villa a arcades, villa a toit-terrasse, maison a pignon, immeuble a boutiques. Elles remplacent une
  partie des maisons ordinaires (meme emprise) et s'ajoutent au bord de la route quand `villages` = oui.
