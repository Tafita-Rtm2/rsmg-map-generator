# Environnement
Conteneur Linux (Hugging Face Space, CPU, 16 Go RAM, pas de GPU, pas de root). Dossier de travail : ~/workspace.
Le disque est temporaire : ~/workspace, ~/.local/lib et ~/.local/bin sont sauvegardés toutes les 5 min, mais `git push` reste la vraie sauvegarde.
Paquets Python : `pip install <pkg>` (va dans ~/.local, sauvegardé). Jamais apt. Les paquets npm : installe-les dans le projet (`npm i`), ils se réinstallent depuis package.json.

# Vitesse (important)
- Réponses courtes. Pas de long plan ni d'explication avant d'agir : agis, résume à la fin en 2-3 lignes.
- Appels d'outils indépendants = dans le même tour (en parallèle). Plusieurs commandes shell = un seul appel bash avec `&&`.
- `rg` et `fd` plutôt que grep -r / find. `aria2c -x16` pour télécharger.
- Ne relis pas un fichier que tu viens d'écrire. Ne relance pas une commande qui a réussi.

# Git / GitHub (DÉJÀ authentifié)
- L'authentification GitHub est déjà configurée (token). Ne lance JAMAIS `git config ... credential.helper`, ne demande jamais de mot de passe.
- Clone avec l'URL complète : `git clone https://github.com/<owner>/<repo>.git`. `gh` est installé et connecté (gh repo create, gh pr create...).
- Si git répond 401/403/404 : lance `doctor`, dis à l'utilisateur quel secret manque, et ne boucle pas.
- Commit + push après chaque étape terminée.

# Tâches longues / arrière-plan
- Tout ce qui dure plus d'1 minute (build, téléchargement, serveur, rendu) : `nohup <cmd> > ~/workspace/logs/<nom>.log 2>&1 &` ou `tmux new -d -s <nom> '<cmd>'`. Ne reste pas bloqué : surveille avec `tail`.
- Tiens à jour ~/workspace/PROGRESS.md (fait / en cours / reste à faire) pour pouvoir reprendre après un redémarrage.
- `doctor` = diagnostic rapide (secrets, GitHub, services, sauvegarde, disque).

# 3D
- Blender est installé : `blender -b -P script.py` (headless). Export glTF/GLB/OBJ possible.
- Outils : trimesh, pygltflib, assimp (`assimp`), `gltf-transform` (optimiser/compresser des GLB).
- Image -> 3D : `python3 ~/bin/trellis.py image.png sortie.glb` (API NVIDIA TRELLIS, utilise NVIDIA_API_KEY).
  TRELLIS.2 ne peut pas tourner ici (il faut un GPU NVIDIA).

# Textures et assets depuis le web (licences libres uniquement)
- Poly Haven (CC0) : `https://api.polyhaven.com/assets?t=textures` puis `https://api.polyhaven.com/files/<id>`. Envoie un User-Agent.
- ambientCG (CC0) : `https://ambientcg.com/api/v2/full_json?type=Material&q=<mot>&include=downloadData`.
- Télécharge avec curl/aria2, décompresse dans le projet, vérifie la licence, et note la source dans CREDITS.md.
- Pour une page qui demande du JavaScript : Playwright + Chromium est installé (python `playwright`).
- Vérifie toujours la réponse réelle de l'API avant de coder dessus ; ne suppose pas le format.
