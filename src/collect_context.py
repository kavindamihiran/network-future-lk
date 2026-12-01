"""Context data: administrative boundaries, a town list and elevation.

1. Districts and provinces : geoBoundaries LKA ADM2 / ADM1 (CC BY 4.0), https://www.geoboundaries.org
2. Towns                   : GeoNames Sri Lanka gazetteer (CC BY 4.0), https://www.geonames.org
                             populated places with population >= 1,000, plus every provincial and
                             district capital
3. Elevation               : OpenTopoData public API, SRTM 90 m DEM, one value per ~4.9 km cell
                             (rate limited, so progress is saved after every request and re-running continues)

Output : data/external/lka_adm1.geojson, lka_adm2.geojson, towns.csv, elevation.parquet
Usage  : python src/collect_context.py            (run after collect_ookla.py)
"""
from __future__ import annotations

import glob
import io
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

from geo import quadkey_to_latlon

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ookla"
EXT = ROOT / "data" / "external"
ELEV_API = "https://api.opentopodata.org/v1/srtm90m"
ELEV_ZOOM = 13


def boundaries() -> None:
    for level, name in (("ADM1", "lka_adm1.geojson"), ("ADM2", "lka_adm2.geojson")):
        out = EXT / name
        if out.exists():
            continue
        meta = requests.get(f"https://www.geoboundaries.org/api/current/gbOpen/LKA/{level}/", timeout=60).json()
        out.write_bytes(requests.get(meta["simplifiedGeometryGeoJSON"], timeout=120).content)
        print("saved", out)


DISTRICT_CAPITALS = [
    "Colombo", "Gampaha", "Kalutara", "Kandy", "Matale", "Nuwara Eliya", "Galle", "Matara", "Hambantota",
    "Jaffna", "Kilinochchi", "Mannar", "Vavuniya", "Mullaitivu", "Batticaloa", "Ampara", "Trincomalee",
    "Kurunegala", "Puttalam", "Anuradhapura", "Polonnaruwa", "Badulla", "Monaragala", "Ratnapura", "Kegalle",
]


def towns(min_pop: int = 1000, merge_km: float = 3.0) -> None:
    from geo import haversine_km

    out = EXT / "towns.csv"
    if out.exists():
        return
    z = zipfile.ZipFile(io.BytesIO(requests.get("https://download.geonames.org/export/dump/LK.zip", timeout=120).content))
    cols = {1: "town", 4: "lat", 5: "lon", 6: "fclass", 14: "population"}
    g = pd.read_csv(z.open("LK.txt"), sep="\t", header=None, usecols=list(cols), quoting=3).rename(columns=cols)
    g["town"] = g.town.replace({"Mullaittivu": "Mullaitivu"})  # match the district name spelling
    g = g[g.fclass == "P"].sort_values("population", ascending=False).drop_duplicates("town")
    g["capital"] = g.town.isin(DISTRICT_CAPITALS)
    g = g[(g.population >= min_pop) | g.capital]
    # merge places closer than merge_km (e.g. Kotte suburbs): keep capitals first, then the most populous
    g = g.sort_values(["capital", "population"], ascending=False).reset_index(drop=True)
    keep = []
    for i, r in g.iterrows():
        if all(haversine_km(r.lat, r.lon, g.lat[j], g.lon[j]) > merge_km for j in keep):
            keep.append(i)
    g = g.loc[keep].sort_values("population", ascending=False)
    g[["town", "lat", "lon", "population", "capital"]].round(5).to_csv(out, index=False)
    print(f"saved {out}: {len(g)} towns ({int(g.capital.sum())} district capitals)")


def elevation() -> None:
    out = EXT / "elevation.parquet"
    key = f"qk{ELEV_ZOOM}"
    cells = set()
    for f in glob.glob(str(RAW / "*.parquet")):
        cells.update(pd.read_parquet(f, columns=["quadkey"])["quadkey"].str[:ELEV_ZOOM])
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=[key, "elevation_m"])
    todo = sorted(cells - set(done[key]))
    print(f"elevation: {len(cells)} cells, {len(todo)} still to fetch")
    rows = []
    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        lat, lon = quadkey_to_latlon(chunk)
        params = {"locations": "|".join(f"{a:.5f},{b:.5f}" for a, b in zip(lat, lon))}
        for _ in range(8):
            r = requests.get(ELEV_API, params=params, timeout=60)
            if r.status_code == 200:
                break
            wait = 65 if r.status_code == 429 else 10
            print(f"  HTTP {r.status_code}, waiting {wait}s", flush=True)
            time.sleep(wait)
        r.raise_for_status()
        rows += list(zip(chunk, [res["elevation"] for res in r.json()["results"]]))
        pd.concat([done, pd.DataFrame(rows, columns=[key, "elevation_m"])], ignore_index=True).to_parquet(out, index=False)
        print(f"  {i + len(chunk)}/{len(todo)}", flush=True)
        time.sleep(1.5)


def main() -> None:
    EXT.mkdir(parents=True, exist_ok=True)
    boundaries()
    towns()
    elevation()


if __name__ == "__main__":
    main()
