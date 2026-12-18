#!/bin/bash
set -u
export HOME=/home/node
export PATH="/home/node/bin:/home/node/.local/bin:/home/node/.npm-global/bin:$PATH"

# .env optionnel (préfère les Secrets du Space : un .env dans le repo public = clés volées)
if [ -f /home/node/.env ]; then
  while IFS='=' read -r k v || [ -n "$k" ]; do
    k=$(printf '%s' "$k" | tr -d ' \r')
    case "$k" in ''|\#*) continue;; esac
    v=$(printf '%s' "$v" | tr -d '\r' | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")
    [ -n "$v" ] && export "$k=$v"
  done < /home/node/.env
fi

PASS="${OPENCODE_PASSWORD:-${OPENCODE_SERVER_PASSWORD:-}}"
if [ -z "$PASS" ]; then
  echo "ERREUR: ajoute le secret OPENCODE_PASSWORD (Settings > Secrets). Le Space est public." >&2
  exit 1
fi
export OPENCODE_PASSWORD="$PASS" OPENCODE_SERVER_PASSWORD="$PASS"
[ -z "${NVIDIA_API_KEY:-}" ] && echo "ATTENTION: secret NVIDIA_API_KEY absent." >&2

# ---- Git / GitHub : authentification prête AVANT que l'agent tape quoi que ce soit ----
git config --global user.name  "${GIT_NAME:-opencode}"
git config --global user.email "${GIT_EMAIL:-opencode@users.noreply.github.com}"
git config --global init.defaultBranch main
git config --global pull.rebase false
git config --global --replace-all safe.directory '*'
if [ -n "${GITHUB_TOKEN:-}" ]; then
  export GH_TOKEN="$GITHUB_TOKEN"
  ( umask 077; printf 'https://x-access-token:%s@github.com\n' "$GITHUB_TOKEN" > "$HOME/.git-credentials" )
  git config --global credential.helper store
else
  echo "ATTENTION: secret GITHUB_TOKEN absent : clone/push GitHub privé impossible." >&2
fi
git lfs install --skip-repo >/dev/null 2>&1 || true

mkdir -p "$HOME/workspace/logs"
cd "$HOME/workspace"

# Relance automatique d'un service s'il plante
keep() { local n=$1; shift; while true; do "$@"; echo "[$n] arrêté (code $?), relance dans 2s" >&2; sleep 2; done; }

# 1) Le port 7860 répond tout de suite (Hugging Face voit le Space « Running »)
keep caddy caddy run --config /home/node/Caddyfile --adapter caddyfile &
# Terminal web PERSISTANT : tmux garde tes commandes vivantes même navigateur fermé
keep ttyd ttyd -p 7681 -i 127.0.0.1 -b /term -c "opencode:$PASS" -W tmux new-session -A -s main &

# 2) Restaurer le disque sauvegardé, puis lancer l'agent
python3 /home/node/sync.py restore || true
keep opencode opencode web --hostname 127.0.0.1 --port 4096 &

# 3) Sauvegarde incrémentale périodique + finale à l'arrêt
( while true; do sleep "${BACKUP_EVERY:-300}"; python3 /home/node/sync.py backup || true; done ) &
cleanup() {
  trap - TERM INT
  echo "[stop] sauvegarde finale" >&2
  timeout 25 python3 /home/node/sync.py backup
  kill 0
  exit 0
}
trap cleanup TERM INT

wait
