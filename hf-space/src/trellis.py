#!/usr/bin/env python3
"""Image -> modèle 3D (.glb) via l'API hébergée NVIDIA TRELLIS (clé NVIDIA_API_KEY).
Usage: python3 trellis.py photo.png sortie.glb [seed]
"""
import base64, json, mimetypes, os, sys
import requests

URL = "https://ai.api.nvidia.com/v1/genai/microsoft/trellis"
key = os.environ.get("NVIDIA_API_KEY")
if not key or len(sys.argv) < 3:
    sys.exit(__doc__)

src, out = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
mime = mimetypes.guess_type(src)[0] or "image/png"
b64 = base64.b64encode(open(src, "rb").read()).decode()
payload = {"image": f"data:{mime};base64,{b64}", "seed": seed,
           "ss_sampling_steps": 25, "slat_sampling_steps": 25}
r = requests.post(URL, json=payload, timeout=600,
                  headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
if r.status_code != 200:
    sys.exit(f"Erreur {r.status_code}: {r.text[:500]}")
body = r.json()


def find_b64(o):
    if isinstance(o, dict):
        if isinstance(o.get("base64"), str):
            return o["base64"]
        for v in o.values():
            f = find_b64(v)
            if f: return f
    elif isinstance(o, list):
        for v in o:
            f = find_b64(v)
            if f: return f

data = find_b64(body)
if not data:
    sys.exit("Réponse inattendue, clés: " + json.dumps(list(body)[:10]))
open(out, "wb").write(base64.b64decode(data))
print("OK ->", out)
