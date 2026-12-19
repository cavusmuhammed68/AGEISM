"""Spatial helpers: state geometry, adjacency graph, Moran's I and an Albers-style layout for maps."""
from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely import affinity
from shapely.geometry import box

import config
import external_data as ed


def load_states() -> gpd.GeoDataFrame:
    gdf = ed.fetch_boundaries().sort_values("state").reset_index(drop=True)
    cen = gdf.to_crs(6933).geometry.centroid
    cen = gpd.GeoSeries(cen, crs=6933).to_crs(4326)
    gdf["lon"], gdf["lat"] = cen.x.to_numpy(), cen.y.to_numpy()
    gdf["region"] = gdf["state"].map(config.CENSUS_REGION)
    return gdf


def build_adjacency(gdf: gpd.GeoDataFrame, buffer_m: float = 2000.0, n_isolate_links: int = 3) -> dict[str, list[str]]:
    """Queen-style contiguity on a small buffer; Alaska and Hawaii are linked to their nearest states."""
    proj = gdf.to_crs(5070)
    geoms = proj.geometry.buffer(buffer_m)
    states = gdf["state"].tolist()
    nb: dict[str, set[str]] = {s: set() for s in states}
    for i, si in enumerate(states):
        for j in range(i + 1, len(states)):
            if geoms.iloc[i].intersects(geoms.iloc[j]):
                nb[si].add(states[j])
                nb[states[j]].add(si)
    xy = gdf[["lon", "lat"]].to_numpy()
    for s in states:
        if not nb[s]:
            i = states.index(s)
            d = np.sqrt(((xy - xy[i]) ** 2).sum(axis=1))
            d[i] = np.inf
            for j in np.argsort(d)[:n_isolate_links]:
                nb[s].add(states[j])
                nb[states[j]].add(s)
    return {s: sorted(v) for s, v in nb.items()}


def weights_matrix(neighbors: dict[str, list[str]], order: list[str], row_standardise: bool = True) -> np.ndarray:
    idx = {s: i for i, s in enumerate(order)}
    W = np.zeros((len(order), len(order)))
    for s, nbrs in neighbors.items():
        for t in nbrs:
            W[idx[s], idx[t]] = 1.0
    if row_standardise:
        W = W / np.clip(W.sum(axis=1, keepdims=True), 1, None)
    return W


def edge_list(neighbors: dict[str, list[str]], order: list[str]) -> np.ndarray:
    idx = {s: i for i, s in enumerate(order)}
    edges = {(min(idx[a], idx[b]), max(idx[a], idx[b])) for a, bs in neighbors.items() for b in bs}
    return np.array(sorted(edges), dtype=int)


def morans_i(values: np.ndarray, W: np.ndarray, n_perm: int = 999, seed: int = 0) -> dict[str, float]:
    z = np.asarray(values, dtype=float)
    z = z - z.mean()
    n = len(z)
    s0 = W.sum()
    stat = (n / s0) * (z @ W @ z) / (z @ z)
    rng = np.random.default_rng(seed)
    perm = np.empty(n_perm)
    for b in range(n_perm):
        zp = rng.permutation(z)
        perm[b] = (n / s0) * (zp @ W @ zp) / (zp @ zp)
    p = (1 + np.sum(perm >= stat)) / (n_perm + 1)
    return {"I": float(stat), "expected": float(-1 / (n - 1)), "p_value": float(p),
            "z": float((stat - perm.mean()) / perm.std(ddof=1))}


def albers_usa(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Contiguous states in Albers equal-area; Alaska and Hawaii scaled and placed below the south-west."""
    out = gdf.copy()
    conus = out[~out["state"].isin(["AK", "HI"])].to_crs(5070)
    ak = out[out["state"] == "AK"].to_crs(3338)
    hi = out[out["state"] == "HI"].to_crs("ESRI:102007")
    union = conus.geometry.union_all() if hasattr(conus.geometry, "union_all") else conus.geometry.unary_union
    minx, miny, maxx, maxy = union.bounds

    def place(g, scale, x_left, y_top):
        geom = g.geometry.iloc[0]
        geom = affinity.scale(geom, xfact=scale, yfact=scale, origin=(geom.centroid.x, geom.centroid.y))
        bx0, by0, bx1, by1 = geom.bounds
        return affinity.translate(geom, xoff=x_left - bx0, yoff=y_top - by1)

    ak_geom = place(ak, 0.33, minx + 0.05e6, miny + 0.75e6)
    hi_geom = place(hi, 1.0, minx + 1.45e6, miny - 0.03e6)
    conus = conus.copy()
    ak_g = ak.copy(); ak_g["geometry"] = [ak_geom]; ak_g = ak_g.set_crs(5070, allow_override=True)
    hi_g = hi.copy(); hi_g["geometry"] = [hi_geom]; hi_g = hi_g.set_crs(5070, allow_override=True)
    res = pd.concat([conus, ak_g, hi_g], ignore_index=True)
    return gpd.GeoDataFrame(res, geometry="geometry", crs=5070).sort_values("state").reset_index(drop=True)
