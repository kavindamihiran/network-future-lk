"""Geographic helpers shared by the data scripts and the app: quadkeys, distances, districts and towns."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
COLOMBO = (6.9271, 79.8612)


def quadkey_to_latlon(quadkeys) -> tuple[np.ndarray, np.ndarray]:
    """Centre latitude and longitude of each web-mercator quadkey tile."""
    lats, lons = np.empty(len(quadkeys)), np.empty(len(quadkeys))
    for i, qk in enumerate(quadkeys):
        x = y = 0
        z = len(qk)
        for j, ch in enumerate(qk):
            mask, d = 1 << (z - j - 1), int(ch)
            if d & 1:
                x |= mask
            if d & 2:
                y |= mask
        n = 2.0 ** z
        lons[i] = (x + 0.5) / n * 360.0 - 180.0
        lats[i] = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 0.5) / n))))
    return lats, lons


def quadkey_bounds(qk: str) -> tuple[float, float, float, float]:
    """(west, south, east, north) of a quadkey tile, used to draw area squares on the map."""
    x = y = 0
    z = len(qk)
    for j, ch in enumerate(qk):
        mask, d = 1 << (z - j - 1), int(ch)
        if d & 1:
            x |= mask
        if d & 2:
            y |= mask
    n = 2.0 ** z
    lat = lambda yy: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yy / n))))
    return x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def assign_regions(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """District and province name for each point ('' when outside Sri Lanka)."""
    import shapely
    from shapely.geometry import shape

    out = []
    for fname in ("lka_adm2.geojson", "lka_adm1.geojson"):
        feats = json.load(open(EXT / fname))["features"]
        names = [f["properties"]["shapeName"].replace(" District", "").replace(" Province", "") for f in feats]
        geoms = [shape(f["geometry"]) for f in feats]
        label = np.full(len(lat), "", dtype=object)
        # exact polygons first, then a ~3 km buffer so coastal areas whose centre sits just offshore still count
        for buf in (0.0, 0.03):
            for nm, g in zip(names, geoms):
                inside = shapely.contains_xy(g.buffer(buf) if buf else g, lon, lat)
                label[inside & (label == "")] = nm
        out.append(label)
    return out[0], out[1]


def load_towns() -> pd.DataFrame:
    """Sri Lankan towns (GeoNames), columns: town, lat, lon, population."""
    return pd.read_csv(EXT / "towns.csv")


def nearest_town(lat: np.ndarray, lon: np.ndarray, towns: pd.DataFrame | None = None):
    """Name of and distance (km) to the nearest town for each point."""
    towns = load_towns() if towns is None else towns
    d = haversine_km(np.asarray(lat)[:, None], np.asarray(lon)[:, None],
                     towns["lat"].values[None, :], towns["lon"].values[None, :])
    i = d.argmin(axis=1)
    return towns["town"].values[i], d[np.arange(len(i)), i]


def town_centres(d: pd.DataFrame, by: tuple = ("net_type", "town")) -> pd.DataFrame:
    """Each town's centre area: per group, the area nearest the town's point (smallest town_km)."""
    return d.loc[d.groupby(list(by))["town_km"].idxmin()]
