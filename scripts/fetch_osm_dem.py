#!/usr/bin/env python3
"""Telecharge la route (OSM), les objets autour (OSM) et le relief (Copernicus DEM 30 m)."""
import argparse, gzip, json, math, os, re, sys, time
import numpy as np
import requests
import networkx as nx
from common import ORIGIN_LAT, ORIGIN_LON, transformers, save_json

OVERPASS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
GARE_LL = (-18.8978, 47.4963)
ANOSIZATO_LL = (-18.9400, 47.4956)  # rond-point d'Anosizato : la RN4 de la gare y arrive, puis la RN1 continue
VIA_RN4 = ("RN1", "RN2", "RN7")      # gare routiere Parkazy (4F2W+VG7) : km 0 des RN1, RN2 et RN4
# trajet voulu par l'utilisateur apres la gare (points de passage, lat, lon), dans l'ordre. Le dernier est SUR la route nationale,
# la ou la carte continue ensuite avec les voies etiquetees de cette route.
ROUTE_VIA = {
    "RN7": [ANOSIZATO_LL,              # rond-point d'Anosizato (tronc commun avec la RN1)
            (-18.9481, 47.5164),       # Ankadimbahoaka, apres Fasan'ny Karana
            (-18.9589, 47.5195),       # Tanjombato
            (-18.9808, 47.5189),       # Andoharanofotsy
            (-18.9937, 47.5173),
            (-18.9989, 47.5218),       # sortie sur le by-pass, Iavoloha
            (-19.0084, 47.5200)],      # RN7 vers Ambatofotsy, Antsirabe
}
DEFAULT_START = {
    "RN1": GARE_LL,      # Anosizato, Antananarivo -> vers Tsiroanomandidy
    "RN2": GARE_LL,    # Anosizato Andrefana -> vers Moramanga (puis Toamasina)
    "RN7": (-18.9400, 47.4956),    # Anosizato Andrefana -> vers Antsirabe (puis Fianarantsoa)
    "RN4": GARE_LL,    # Anosizato Andrefana -> vers Mahajanga
}
UA = {"User-Agent": "rsmg-map-generator/1.0"}


def overpass(q):
    last = None
    for attempt in range(15):
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            r = requests.post(url, data={"data": q}, headers=UA, timeout=(15, 120))
            if r.status_code == 200:
                js = r.json()
                rem = str(js.get("remark", "")).lower()
                if "error" in rem or "timed out" in rem or "out of memory" in rem:
                    last = f"{url} -> {js.get('remark')}"
                else:
                    return js
            else:
                last = f"{url} -> HTTP {r.status_code}"
        except Exception as e:  # noqa
            last = f"{url} -> {e}"
        print("overpass: nouvel essai :", last, flush=True)
        time.sleep(min(6 + 4 * attempt, 40))
    raise RuntimeError("Overpass indisponible : " + str(last))


def road_graph(road, fwd, start_ll, km_to):
    m = re.match(r"^([A-Za-z]+)\s*0*(\d+)$", road.strip())
    if not m:
        sys.exit("Nom de route invalide : " + road)
    prefix, num = m.group(1).upper(), m.group(2)
    pre = "R?N" if prefix in ("RN", "N") else prefix
    pat = f"(^|;) ?{pre} ?0*{num}(;|$)"
    # petite zone autour du depart (requete legere) au lieu de tout Madagascar
    h = max(0.35, km_to / 70.0)
    lat0, lon0 = start_ll
    bb = f"{lat0 - h:.3f},{lon0 - h:.3f},{lat0 + h:.3f},{lon0 + h:.3f}"
    queries = [
        f'[out:json][timeout:120];way["highway"]["ref"~"{pat}"]({bb});out geom;',
        f'[out:json][timeout:120];way["highway"]["name"~"Route Nationale {num}($|[^0-9])|^RN ?{num}$"]({bb});out geom;',
    ]
    ways = []
    for q in queries:
        js = overpass(q)
        els = js.get("elements", [])
        print("requete route :", len(els), "elements", js.get("remark", ""), flush=True)
        ways = [e for e in els if e.get("type") == "way" and e.get("geometry")]
        if ways:
            break
    if not ways:
        sys.exit("Aucune route trouvee pour " + road)
    G = nx.Graph()
    pos = {}
    for w in ways:
        ids = w["nodes"]
        g = w["geometry"]
        lon = np.array([p["lon"] for p in g])
        lat = np.array([p["lat"] for p in g])
        x, y = fwd.transform(lon, lat)
        for nid, xx, yy in zip(ids, x, y):
            pos[nid] = (float(xx), float(yy))
        for a_, b_ in zip(ids[:-1], ids[1:]):
            d = math.hypot(pos[a_][0] - pos[b_][0], pos[a_][1] - pos[b_][1])
            G.add_edge(a_, b_, weight=d)
    print(f"{road}: {len(ways)} troncons OSM, {G.number_of_nodes()} noeuds", flush=True)
    return G, pos


def main_path(G, pos, start_xy):
    from scipy.spatial import cKDTree
    ids = list(G.nodes)
    arr = np.array([pos[n] for n in ids])
    # 1) recoller les troncons OSM dont les extremites ne se touchent pas (trous < 60 m, ex. carrefours, double chaussee)
    comp_of = {}
    for ci, comp in enumerate(nx.connected_components(G)):
        for n in comp:
            comp_of[n] = ci
    tree = cKDTree(arr)
    added = 0
    for i, j in tree.query_pairs(60.0):
        a_, b_ = ids[i], ids[j]
        if comp_of[a_] != comp_of[b_] and not G.has_edge(a_, b_):
            G.add_edge(a_, b_, weight=float(np.hypot(*(arr[i] - arr[j]))))
            added += 1
    if added:
        print(f"{added} jonction(s) ajoutee(s) entre troncons separes de moins de 60 m", flush=True)
    # 2) parmi les morceaux de route proches du depart (< 25 km), prendre celui qui donne la route continue la plus longue
    dstart = np.hypot(arr[:, 0] - start_xy[0], arr[:, 1] - start_xy[1])
    best = None
    for comp in nx.connected_components(G):
        idx = [ids.index(n) for n in comp] if len(comp) < 50 else [k for k, n in enumerate(ids) if n in comp]
        k0 = idx[int(np.argmin(dstart[idx]))]
        if dstart[k0] > 25000:
            continue
        H = G.subgraph(comp)
        dist = nx.single_source_dijkstra_path_length(H, ids[k0], weight="weight")
        f = max(dist, key=dist.get)
        if best is None or dist[f] > best[0]:
            best = (dist[f], ids[k0], f, H, float(dstart[k0]))
    if best is None:
        sys.exit("Aucune route a moins de 25 km du point de depart : donne start_lat / start_lon")
    length, s, f, H, d0 = best
    path = nx.dijkstra_path(H, s, f, weight="weight")
    print(f"depart {pos[s]} (a {d0:.0f} m du point demande) -> arrivee {pos[f]} : {length / 1000:.1f} km de route continue", flush=True)
    if length < 5000:
        print("ATTENTION : route continue tres courte, la route est probablement coupee dans OSM ; donne start_lat / start_lon", flush=True)
    return np.array([pos[n] for n in path])


def resample(pts, step):
    d = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(d)])
    t = np.arange(0, s[-1], step)
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])


def fetch_features(P, fwd, inv, radius):
    ways, nodes, seen = [], [], set()
    seg = 300
    for a in range(0, len(P), seg):
        sub = P[a:a + seg + 1]
        dec = np.vstack([sub[::20], sub[-1:]]) if len(sub) > 20 else sub
        if len(dec) < 2:
            continue
        lon, lat = inv.transform(dec[:, 0], dec[:, 1])
        coords = ",".join(f"{la:.5f},{lo:.5f}" for la, lo in zip(lat, lon))
        q = f"""[out:json][timeout:90];(
way["building"](around:{radius},{coords});
relation["building"](around:{radius},{coords});
way["landuse"](around:{radius},{coords});
way["natural"](around:{radius},{coords});
way["waterway"](around:{radius},{coords});
way["highway"](around:{radius},{coords});
node["natural"="tree"](around:{radius},{coords});
node["place"](around:1500,{coords});
);out geom;"""
        js = overpass(q)
        time.sleep(1)
        for e in js.get("elements", []):
            key = (e["type"], e["id"])
            if key in seen:
                continue
            seen.add(key)
            if e["type"] == "relation":
                for k_, m_ in enumerate(e.get("members", [])):
                    if m_.get("role") == "outer" and m_.get("geometry"):
                        x, y = fwd.transform(np.array([p["lon"] for p in m_["geometry"]]), np.array([p["lat"] for p in m_["geometry"]]))
                        ways.append({"id": e["id"] * 1000 + k_, "tags": e.get("tags", {}), "pts": np.round(np.column_stack([x, y]), 2).tolist()})
            elif e["type"] == "way" and e.get("geometry"):
                lo = np.array([p["lon"] for p in e["geometry"]])
                la = np.array([p["lat"] for p in e["geometry"]])
                x, y = fwd.transform(lo, la)
                ways.append({"id": e["id"], "tags": e.get("tags", {}),
                             "pts": np.round(np.column_stack([x, y]), 2).tolist()})
            elif e["type"] == "node" and "lat" in e:
                x, y = fwd.transform(e["lon"], e["lat"])
                nodes.append({"tags": e.get("tags", {}), "pt": [round(float(x), 2), round(float(y), 2)]})
        print(f"OSM {a // seg + 1}/{(len(P) + seg - 1) // seg} : {len(ways)} lignes, {len(nodes)} points", flush=True)
    return ways, nodes


def fetch_extra(P, fwd, inv, radius):
    """Equipements : lignes electriques, poteaux, stations-service, abribus, lampadaires, passages pietons, marches, commerces."""
    ways, nodes, seen = [], [], set()
    seg = 400
    for a in range(0, len(P), seg):
        sub = P[a:a + seg + 1]
        dec = np.vstack([sub[::20], sub[-1:]]) if len(sub) > 20 else sub
        if len(dec) < 2:
            continue
        lon, lat = inv.transform(dec[:, 0], dec[:, 1])
        coords = ",".join(f"{la:.5f},{lo:.5f}" for la, lo in zip(lat, lon))
        q = f"""[out:json][timeout:90];(
way["power"~"^(line|minor_line)$"](around:{radius},{coords});
node["power"~"^(pole|tower)$"](around:{radius},{coords});
node["amenity"~"^(fuel|bus_station|marketplace|atm|bank|money_transfer)$"](around:{radius},{coords});
way["amenity"~"^(fuel|marketplace)$"](around:{radius},{coords});
node["highway"~"^(bus_stop|street_lamp|crossing)$"](around:{radius},{coords});
node["shop"](around:{radius},{coords});
);out geom;"""
        js = overpass(q)
        time.sleep(1)
        for e in js.get("elements", []):
            key = (e["type"], e["id"])
            if key in seen:
                continue
            seen.add(key)
            if e["type"] == "way" and e.get("geometry"):
                lo = np.array([p["lon"] for p in e["geometry"]])
                la = np.array([p["lat"] for p in e["geometry"]])
                x, y = fwd.transform(lo, la)
                ways.append({"id": e["id"], "tags": e.get("tags", {}),
                             "pts": np.round(np.column_stack([x, y]), 2).tolist()})
            elif e["type"] == "node" and "lat" in e:
                x, y = fwd.transform(e["lon"], e["lat"])
                nodes.append({"tags": e.get("tags", {}), "pt": [round(float(x), 2), round(float(y), 2)]})
        print(f"OSM equipements {a // seg + 1}/{(len(P) + seg - 1) // seg} : {len(ways)} lignes, {len(nodes)} points", flush=True)
    return ways, nodes


def fill_nan(dem):
    if np.isnan(dem).all():
        raise RuntimeError("DEM vide")
    m = np.nanmean(dem)
    return np.where(np.isnan(dem), m, dem).astype("float32")


def dem_copernicus(w, s, e, n, out):
    import rasterio
    from rasterio.merge import merge
    urls = []
    for lat in range(math.floor(s), math.floor(n) + 1):
        for lon in range(math.floor(w), math.floor(e) + 1):
            ns = "N" if lat >= 0 else "S"
            ew = "E" if lon >= 0 else "W"
            name = f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"
            urls.append(f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif")
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        srcs = [rasterio.open(u) for u in urls]
        arr, tr = merge(srcs, bounds=(w, s, e, n))
        for x in srcs:
            x.close()
    dem = arr[0].astype("float32")
    dem[dem < -1000] = np.nan
    np.savez_compressed(out, dem=fill_nan(dem), west=tr.c, north=tr.f, dx=tr.a, dy=-tr.e)
    print("Relief : Copernicus DEM 30 m", dem.shape, flush=True)


def dem_skadi(w, s, e, n, out):
    lats = list(range(math.floor(s), math.floor(n) + 1))
    lons = list(range(math.floor(w), math.floor(e) + 1))
    rows = []
    for lat in reversed(lats):
        row = []
        for lon in lons:
            ns = "N" if lat >= 0 else "S"
            ew = "E" if lon >= 0 else "W"
            name = f"{ns}{abs(lat):02d}{ew}{abs(lon):03d}"
            url = f"https://s3.amazonaws.com/elevation-tiles-prod/skadi/{ns}{abs(lat):02d}/{name}.hgt.gz"
            r = requests.get(url, timeout=300)
            r.raise_for_status()
            a = np.frombuffer(gzip.decompress(r.content), dtype=">i2").reshape(3601, 3601).astype("float32")
            a[a < -1000] = np.nan
            row.append(a[:3600, :3600])
        rows.append(np.hstack(row))
    dem = np.vstack(rows)
    np.savez_compressed(out, dem=fill_nan(dem), west=float(min(lons)), north=float(max(lats) + 1),
                        dx=1 / 3600, dy=1 / 3600)
    print("Relief : SRTM 30 m (secours)", dem.shape, flush=True)


def _pbf_ok(path):
    try:
        if os.path.getsize(path) < 10_000_000:
            return False
        with open(path, "rb") as f:
            return b"OSMHeader" in f.read(200)
    except OSError:
        return False


def download_pbf(url, path):
    """Telecharge l'extrait OSM de Madagascar : curl en IPv4 (les runners GitHub n'ont pas d'IPv6), plusieurs miroirs."""
    import subprocess
    if _pbf_ok(path):
        return path
    urls = [url,
            "https://download.openstreetmap.fr/extracts/africa/madagascar-latest.osm.pbf",
            "https://download.openstreetmap.fr/extracts/africa/madagascar.osm.pbf",
            "http://download.geofabrik.de/africa/madagascar-latest.osm.pbf"]
    for rnd in range(3):
        for u in urls:
            print("telechargement PBF :", u, flush=True)
            try:
                r = subprocess.run(["curl", "-4", "-fL", "--retry", "2", "--connect-timeout", "30", "--max-time", "1200",
                                    "-o", path, u], capture_output=True, text=True)
                if r.returncode == 0 and _pbf_ok(path):
                    print(f"Extrait OSM Madagascar : {os.path.getsize(path) / 1e6:.0f} Mo", flush=True)
                    return path
                print("  echec :", (r.stderr or "").strip()[-200:], flush=True)
            except Exception as e:  # noqa
                print("  echec :", e, flush=True)
        time.sleep(15 * (rnd + 1))
    raise RuntimeError("Extrait OSM de Madagascar introuvable sur les miroirs")


RB_INFO = {}          # rond-point OSM le plus proche de la gare : {"xy": (x, y), "r": rayon} (rempli par gare_prefix)


def gare_prefix(a, fwd, pbf, osm_pbf_mod, target_xy):
    """Gare -> (reseau routier principal OSM) -> debut de la RN1 / RN2 / RN7 pres d'Anosizato : tronc commun. -> tableau de points (m) ou None.
    Avant, seules les voies etiquetees RN4 etaient utilisees : elles ne sont pas reliees entre elles dans OSM (« No path »), et la route
    partait alors du mauvais cote. Ici on suit les grandes routes (nationales, primaires, secondaires, liaisons de ronds-points)."""
    if os.environ.get("GARE", "oui") == "non" or a.start_lat is not None:
        return None
    if a.road.upper().replace(" ", "") not in VIA_RN4:
        return None
    m = 0.035
    via_ = ROUTE_VIA.get(a.road.upper().replace(" ", ""), [])
    lats = [GARE_LL[0], ANOSIZATO_LL[0]] + [p[0] for p in via_]
    lons = [GARE_LL[1], ANOSIZATO_LL[1]] + [p[1] for p in via_]
    wl = osm_pbf_mod.net_ways(pbf, (min(lats) - m, min(lons) - m, max(lats) + m, max(lons) + m))
    if not wl:
        print("reseau routier introuvable autour de la gare : pas de tronc commun", flush=True)
        return None
    G4, pos4, cls4 = nx.Graph(), {}, {}
    RB_INFO.clear()
    gx0, gy0 = fwd.transform(GARE_LL[1], GARE_LL[0])
    rings, node_labels = [], {}
    for hw, label, w in wl:
        isrb = label.endswith("|RB")
        if isrb:
            label = label[:-3]
            if len(w) >= 5:
                rx, ry = fwd.transform(np.array([t[1] for t in w]), np.array([t[2] for t in w]))
                cx, cy = float(np.mean(rx)), float(np.mean(ry))
                rr = float(np.mean(np.hypot(rx - cx, ry - cy)))
                dd = math.hypot(cx - gx0, cy - gy0)
                if rr < 80 and dd < 1200:
                    rings.append((dd, cx, cy, rr, {t[0] for t in w}, label))
        else:
            for t in w:
                node_labels.setdefault(t[0], set()).add(label)
        ids = [t[0] for t in w]
        x, y = fwd.transform(np.array([t[1] for t in w]), np.array([t[2] for t in w]))
        for nid, xx, yy in zip(ids, x, y):
            pos4[nid] = (float(xx), float(yy))
            cls4[nid] = min(cls4.get(nid, 9.0), osm_pbf_mod.NET_CLASSES[hw])
        f = osm_pbf_mod.NET_CLASSES[hw]
        for p_, q_ in zip(ids[:-1], ids[1:]):
            d = math.hypot(pos4[p_][0] - pos4[q_][0], pos4[p_][1] - pos4[q_][1])
            if not G4.has_edge(p_, q_) or G4[p_][q_]["weight"] > d * f:
                G4.add_edge(p_, q_, weight=d * f, length=d, hw=hw, label=label)
    best_rb = None
    for dd, cx, cy, rr, rids, lab in sorted(rings):
        refs = set()
        for nid in rids:
            refs |= {l for l in node_labels.get(nid, ()) if any(ch.isdigit() for ch in l)}
        print(f"  rond-point OSM a {dd:.0f} m de la gare (rayon {rr:.0f} m) : routes numerotees reliees = {sorted(refs) or 'aucune'}", flush=True)
        key = (len(refs), -dd)                               # le rond-point de la gare = celui ou se separent les nationales (RN4 / RN1 / ...)
        if best_rb is None or key > best_rb[0]:
            best_rb = (key, dd, cx, cy, rr)
    _ov = os.environ.get("GARE_RB_LL", "").strip()
    if _ov:                                                  # rond-point impose par l'utilisateur (lat,lon) : on prend l'anneau OSM le plus proche
        try:
            _la, _lo = [float(v) for v in _ov.replace(";", ",").split(",")[:2]]
            _ox, _oy = fwd.transform(_lo, _la)
            cand_ = sorted(rings, key=lambda q: math.hypot(q[1] - _ox, q[2] - _oy))
            if cand_ and math.hypot(cand_[0][1] - _ox, cand_[0][2] - _oy) < 150:
                c_ = cand_[0]
                best_rb = ((9, 0), c_[0], c_[1], c_[2], c_[3])
            else:
                best_rb = ((9, 0), 0.0, _ox, _oy, 25.0)
            print(f"rond-point impose GARE_RB_LL={_ov} -> centre ({best_rb[2]:.0f}, {best_rb[3]:.0f}), rayon {best_rb[4]:.0f} m", flush=True)
        except Exception as e_:
            print("GARE_RB_LL invalide :", e_, flush=True)
    if best_rb is not None:
        RB_INFO.update({"xy": (best_rb[2], best_rb[3]), "r": best_rb[4]})
        print(f"rond-point OSM retenu pour la gare : a {best_rb[1]:.0f} m du point de la gare, rayon {best_rb[4]:.0f} m", flush=True)
    else:
        print("aucun rond-point OSM a moins de 1200 m de la gare : la gare est calee sur le point de la gare", flush=True)
    ids = list(G4.nodes)
    arr = np.array([pos4[n] for n in ids])
    # recoller les voies separees de moins de 25 m (carrefours mal fermes)
    from scipy.spatial import cKDTree
    comp_of = {n: ci for ci, comp in enumerate(nx.connected_components(G4)) for n in comp}
    for i, j in cKDTree(arr).query_pairs(25.0):
        p_, q_ = ids[i], ids[j]
        if comp_of[p_] != comp_of[q_] and not G4.has_edge(p_, q_):
            d = float(np.hypot(*(arr[i] - arr[j])))
            G4.add_edge(p_, q_, weight=d * 2, length=d, hw="jonction", label="")

    def snap(xy, rmax):
        d = np.hypot(arr[:, 0] - xy[0], arr[:, 1] - xy[1])
        good = np.array([cls4[n] <= 1.3 for n in ids])          # de preference une grande route
        dd = np.where(good, d, d + 400.0)
        k = int(np.argmin(dd))
        return ids[k], float(d[k])

    gx, gy = fwd.transform(GARE_LL[1], GARE_LL[0])
    ng, dg = snap((gx, gy), 500)
    stops = [ng]
    for sv in os.environ.get("GARE_VIA", "").split(";"):                       # points de passage voulus : "lat,lon;lat,lon"
        try:
            la, lo = [float(t) for t in sv.split(",")]
            vx, vy = fwd.transform(lo, la)
            stops.append(snap((vx, vy), 500)[0])
        except Exception:  # noqa
            pass
    for k_, (la, lo) in enumerate(via_):                                       # trajet impose (RN7 par Tanjombato)
        vx, vy = fwd.transform(lo, la)
        n_, d_ = snap((vx, vy), 700)
        print(f"  point de passage {k_ + 1} ({la}, {lo}) : route a {d_:.0f} m", flush=True)
        stops.append(n_)
    nj, dj = snap(target_xy, 800)
    stops.append(nj)
    path = [stops[0]]
    try:
        for u, v in zip(stops[:-1], stops[1:]):
            path += nx.shortest_path(G4, u, v, weight="weight")[1:]
    except Exception as e:  # noqa
        print("reseau : pas de chemin gare -> Anosizato :", e, flush=True)
        return None
    pts = np.array([pos4[n] for n in path])
    km = sum(G4[p_][q_]["length"] for p_, q_ in zip(path[:-1], path[1:])) / 1000
    print(f"tronc commun gare -> Anosizato : {km:.1f} km (depart a {dg:.0f} m du point de la gare, arrivee a {dj:.0f} m de la RN)", flush=True)
    seq = []
    for p_, q_ in zip(path[:-1], path[1:]):                                      # resume lisible du trajet dans le journal
        e = G4[p_][q_]
        key = (e["hw"], e["label"])
        if seq and seq[-1][0] == key:
            seq[-1][1] += e["length"]
        else:
            seq.append([key, e["length"]])
    for (hw, lb), ln in seq:
        if ln >= 40:
            print(f"   {ln:6.0f} m  {hw:15s} {lb}", flush=True)
    return pts


def from_pbf(a, fwd):
    """Route + tous les objets autour, lus dans l'extrait complet de Madagascar (rapide, sans limite de longueur)."""
    import osm_pbf
    pbf = download_pbf(a.pbf_url, f"{a.out}/madagascar.osm.pbf")
    wl = osm_pbf.road_ways(pbf, a.road)
    if not wl:
        sys.exit("Aucune route trouvee pour " + a.road)
    G = nx.Graph()
    pos = {}
    for w in wl:
        ids = [t[0] for t in w]
        x, y = fwd.transform(np.array([t[1] for t in w]), np.array([t[2] for t in w]))
        for nid, xx, yy in zip(ids, x, y):
            pos[nid] = (float(xx), float(yy))
        for p_, q_ in zip(ids[:-1], ids[1:]):
            G.add_edge(p_, q_, weight=math.hypot(pos[p_][0] - pos[q_][0], pos[p_][1] - pos[q_][1]))
    print(f"{a.road}: {len(wl)} troncons OSM, {G.number_of_nodes()} noeuds", flush=True)
    if a.start_lat is not None and a.start_lon is not None:
        start_ll = (a.start_lat, a.start_lon)
    else:
        start_ll = DEFAULT_START.get(a.road.upper().replace(" ", ""), (ORIGIN_LAT, ORIGIN_LON))
    pre = None
    jx, jy = fwd.transform(ANOSIZATO_LL[1], ANOSIZATO_LL[0])
    if os.environ.get("GARE", "oui") != "non" and a.start_lat is None and a.road.upper().replace(" ", "") in VIA_RN4:
        via_ = ROUTE_VIA.get(a.road.upper().replace(" ", ""))
        if via_:                                                   # la route nationale reprend au dernier point impose
            jx, jy = fwd.transform(via_[-1][1], via_[-1][0])
        main = main_path(G, pos, (jx, jy))
        pre = gare_prefix(a, fwd, pbf, osm_pbf, main[0])
    if pre is not None:
        gap = float(np.hypot(*(main[0] - pre[-1])))
        if gap > 1500:
            print(f"ATTENTION : {a.road} commence a {gap:.0f} m du rond-point d'Anosizato : tronc commun ignore, depart a la gare", flush=True)
            pre = None
        else:
            full = resample(np.vstack([pre, main]), 5.0)
            print(f"route = reseau principal de la gare a Anosizato ({len(pre)} points) puis {a.road} (raccord {gap:.0f} m)", flush=True)
    if pre is None:
        sx, sy = fwd.transform(start_ll[1], start_ll[0])
        full = resample(main_path(G, pos, (sx, sy)), 5.0)
    i0, i1 = int(a.km_from * 200), int(a.km_to * 200)
    P = full[i0:i1 + 1]
    if len(P) < 20:
        sys.exit(f"Route trop courte ({len(full) * 5 / 1000:.1f} km) pour km {a.km_from}-{a.km_to}")
    print(f"Troncon retenu : {len(P) * 5 / 1000:.1f} km (route complete : {len(full) * 5 / 1000:.1f} km)", flush=True)
    ways, nodes = osm_pbf.features(pbf, P, fwd, int(a.corridor))
    print(f"OSM : {len(ways)} lignes, {len(nodes)} points autour de la route", flush=True)
    save_json(f"{a.out}/osm.json", {"ways": ways, "nodes": nodes})
    save_json(f"{a.out}/osm_extra.json", {"ways": [], "nodes": []})
    save_json(f"{a.out}/road.json", {"road": a.road, "km_from": a.km_from, "km_to": min(a.km_to, a.km_from + len(P) * 5 / 1000),
                                     "origin": [ORIGIN_LAT, ORIGIN_LON], "pts": np.round(P, 2).tolist(),
                                     "gare_xy": ([round(float(v), 2) for v in fwd.transform(GARE_LL[1], GARE_LL[0])] if (pre is not None and a.km_from == 0) else None),
                                     "gare_rb": ([round(RB_INFO["xy"][0], 2), round(RB_INFO["xy"][1], 2), round(RB_INFO["r"], 1)] if (pre is not None and a.km_from == 0 and RB_INFO) else None)})
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--road", default="RN1")
    ap.add_argument("--km-from", type=float, default=0)
    ap.add_argument("--km-to", type=float, default=20)
    ap.add_argument("--corridor", type=float, default=450)
    ap.add_argument("--far", type=float, default=2500)
    ap.add_argument("--start-lat", type=float, default=None)
    ap.add_argument("--start-lon", type=float, default=None)
    ap.add_argument("--out", default="work")
    ap.add_argument("--source", default="pbf", choices=["pbf", "overpass"])
    ap.add_argument("--pbf-url", default="https://download.geofabrik.de/africa/madagascar-latest.osm.pbf")
    a = ap.parse_args()
    fwd, inv = transformers()

    os.makedirs(a.out, exist_ok=True)
    rj, oj = f"{a.out}/road.json", f"{a.out}/osm.json"
    # CACHE : si une generation precedente avec les MEMES parametres a deja produit route + OSM + relief (restaures par
    # le workflow), on ne retelecharge ni ne relit rien (gain : ~10-30 min).
    sig = {"road": a.road.upper().replace(" ", ""), "km_from": a.km_from, "km_to": a.km_to, "corridor": a.corridor,
           "far": a.far, "start_lat": a.start_lat, "start_lon": a.start_lon, "v": 2}
    mj = f"{a.out}/cache_meta.json"
    cached = False
    try:
        cached = (all(os.path.exists(f"{a.out}/{f}") for f in ("road.json", "osm.json", "osm_extra.json", "dem.npz"))
                  and json.load(open(mj)) == sig)
    except Exception:  # noqa
        cached = False
    if cached:
        P = np.array(json.load(open(rj))["pts"], float)
        print(f"CACHE COMPLET (route + OSM + relief) : {len(P) * 5 / 1000:.1f} km, aucun telechargement", flush=True)
        return
    if a.source == "pbf":
        P = from_pbf(a, fwd)
    elif os.path.exists(rj) and os.path.exists(oj):
        # donnees OSM deja telechargees (cache GitHub) : on ne refait pas les ~30 min de requetes
        P = np.array(json.load(open(rj))["pts"], float)
        print(f"Donnees OSM en cache : {len(P) * 5 / 1000:.1f} km", flush=True)
    else:
        if a.start_lat is not None and a.start_lon is not None:
            start_ll = (a.start_lat, a.start_lon)
        else:
            start_ll = DEFAULT_START.get(a.road.upper().replace(" ", ""), (ORIGIN_LAT, ORIGIN_LON))
        G, pos = road_graph(a.road, fwd, start_ll, a.km_to)
        sx, sy = fwd.transform(start_ll[1], start_ll[0])
        full = resample(main_path(G, pos, (sx, sy)), 5.0)
        i0, i1 = int(a.km_from * 200), int(a.km_to * 200)
        P = full[i0:i1 + 1]
        if len(P) < 20:
            sys.exit(f"Route trop courte ({len(full) * 5 / 1000:.1f} km) pour km {a.km_from}-{a.km_to}")
        print(f"Troncon retenu : {len(P) * 5 / 1000:.1f} km", flush=True)
        ways, nodes = fetch_features(P, fwd, inv, int(a.corridor))
        save_json(oj, {"ways": ways, "nodes": nodes})
        save_json(rj, {"road": a.road, "km_from": a.km_from, "km_to": a.km_to,
                       "origin": [ORIGIN_LAT, ORIGIN_LON], "pts": np.round(P, 2).tolist()})

    xj = f"{a.out}/osm_extra.json"
    if not os.path.exists(xj):
        xw, xn = fetch_extra(P, fwd, inv, int(a.corridor))
        save_json(xj, {"ways": xw, "nodes": xn})

    margin = max(a.corridor + 500, a.far + 300)
    w, s = inv.transform(P[:, 0].min() - margin, P[:, 1].min() - margin)
    e, n = inv.transform(P[:, 0].max() + margin, P[:, 1].max() + margin)
    try:
        dem_copernicus(w, s, e, n, f"{a.out}/dem.npz")
    except Exception as ex:  # noqa
        print("Copernicus indisponible :", ex, flush=True)
        dem_skadi(w, s, e, n, f"{a.out}/dem.npz")
    save_json(mj, sig)


if __name__ == "__main__":
    main()
