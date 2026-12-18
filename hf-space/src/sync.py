"""Sauvegarde / restauration INCRÉMENTALE du « disque » du Space dans un dataset HF privé.

- Seuls les fichiers modifiés sont renvoyés (rapide), au lieu d'un gros tar.gz complet.
- Les dossiers .git sont empaquetés à part (upload_folder les ignore toujours).
- Sécurité : aucune sauvegarde tant que la restauration n'a pas réussi,
  sinon un disque vide écraserait la sauvegarde.
"""
import hashlib, os, shutil, subprocess, sys, tarfile

HOME = "/home/node"
TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
AUTHOR = os.environ.get("SPACE_AUTHOR_NAME")
REPO = os.environ.get("HF_DATASET") or (f"{AUTHOR}/space-home" if AUTHOR else None)

if not TOKEN or not REPO:
    print("[sync] HF_TOKEN / HF_DATASET absents : sauvegarde désactivée")
    sys.exit(0)

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import RepositoryNotFoundError

TMP = "/tmp/restore"
MARK = "/tmp/.restore_ok"
GIT_SIG = "/tmp/.git_sig"
COUNT = "/tmp/.backup_count"
SKIP_DIRS = ("node_modules", "__pycache__", ".cache", ".venv", "venv")


def pats(*names):
    out = []
    for n in names:
        out += [f"{n}/*", f"*/{n}/*"]
    return out


# dossier (relatif à HOME) -> motifs ignorés
PATHS = {
    "workspace": pats(*SKIP_DIRS) + ["*.pyc"],
    ".local/share/opencode": ["log/*", "snapshot/*"],
    ".local/state/opencode": [],
    ".local/lib": pats("__pycache__") + ["*.pyc"],  # paquets pip installés
    ".local/bin": [],
}


def git_dirs(ws, depth=4):
    res = []
    for root, dirs, _ in os.walk(ws):
        rel = os.path.relpath(root, ws)
        d = 0 if rel == "." else rel.count(os.sep) + 1
        if ".git" in dirs:
            res.append(os.path.relpath(os.path.join(root, ".git"), ws))
            dirs.remove(".git")
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        if d >= depth:
            dirs[:] = []
    return res


def fix_exec(root):
    """HF ne conserve pas le bit exécutable : on le remet sur les scripts (#!)."""
    for r, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS and x != ".git"]
        for f in files:
            p = os.path.join(r, f)
            try:
                if os.path.islink(p):
                    continue
                with open(p, "rb") as fh:
                    if fh.read(2) == b"#!":
                        os.chmod(p, os.stat(p).st_mode | 0o111)
            except OSError:
                pass


def restore():
    shutil.rmtree(TMP, ignore_errors=True)
    try:
        snapshot_download(REPO, repo_type="dataset", token=TOKEN, local_dir=TMP, max_workers=16)
    except RepositoryNotFoundError:
        print("[sync] pas encore de sauvegarde (premier démarrage)")
        open(MARK, "w").close()
        return
    except Exception as e:
        print(f"[sync] ERREUR restauration {type(e).__name__}: {e} -> sauvegarde suspendue", file=sys.stderr)
        return
    base = os.path.join(TMP, "home")
    for rel in PATHS:
        src = os.path.join(base, rel)
        if os.path.isdir(src):
            dst = os.path.join(HOME, rel)
            shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=True)
            fix_exec(dst)
    gz = os.path.join(base, "gitdirs.tar.gz")
    if os.path.isfile(gz):
        os.makedirs(f"{HOME}/workspace", exist_ok=True)
        subprocess.run(["tar", "-xzf", gz, "-C", f"{HOME}/workspace"], check=False)
    shutil.rmtree(TMP, ignore_errors=True)
    open(MARK, "w").close()
    print("[sync] disque restauré")


def backup_git(api):
    ws = f"{HOME}/workspace"
    gds = git_dirs(ws)
    if not gds:
        return
    h, total = hashlib.sha256(), 0
    for g in gds:
        for root, _, files in os.walk(os.path.join(ws, g)):
            for f in files:
                p = os.path.join(root, f)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}\n".encode())
                total += st.st_size
    sig = h.hexdigest()
    if os.path.exists(GIT_SIG) and open(GIT_SIG).read() == sig:
        return
    if total > 500 * 1024 * 1024:
        print("[sync] dossiers .git > 500 Mo : non sauvegardés (pense à git push)")
        return
    out = "/tmp/gitdirs.tar.gz"
    with tarfile.open(out, "w:gz", compresslevel=1) as t:
        for g in gds:
            t.add(os.path.join(ws, g), arcname=g)
    api.upload_file(path_or_fileobj=out, path_in_repo="home/gitdirs.tar.gz",
                    repo_id=REPO, repo_type="dataset", commit_message="backup git")
    open(GIT_SIG, "w").write(sig)
    print("[sync] .git sauvegardés")


def backup():
    if not os.path.exists(MARK):
        restore()  # on retente ; sinon on ne touche à rien
        if not os.path.exists(MARK):
            print("[sync] restauration non faite : sauvegarde ignorée", file=sys.stderr)
            return
    api = HfApi(token=TOKEN)
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    for rel, ign in PATHS.items():
        local = os.path.join(HOME, rel)
        if not os.path.isdir(local):
            continue
        try:
            api.upload_folder(folder_path=local, path_in_repo=f"home/{rel}", repo_id=REPO,
                              repo_type="dataset", ignore_patterns=ign, delete_patterns="*",
                              commit_message=f"backup {rel}")
        except Exception as e:
            print(f"[sync] échec {rel}: {type(e).__name__}: {e}", file=sys.stderr)
    try:
        backup_git(api)
    except Exception as e:
        print(f"[sync] échec .git: {type(e).__name__}: {e}", file=sys.stderr)
    # nettoyage de l'historique de temps en temps (évite un dataset énorme)
    n = (int(open(COUNT).read()) if os.path.exists(COUNT) else 0) + 1
    if n >= 40:
        try:
            api.super_squash_history(repo_id=REPO, repo_type="dataset")
        except Exception:
            pass
        n = 0
    open(COUNT, "w").write(str(n))
    print("[sync] sauvegarde OK")


if __name__ == "__main__":
    {"restore": restore, "backup": backup}.get(sys.argv[1] if len(sys.argv) > 1 else "", backup)()
