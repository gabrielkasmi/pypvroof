# -*- coding: utf-8 -*-
"""
Bulk characterization of roof planes (tilt, azimuth) under PV polygons, from
a DSM service and the Theil-Sen estimator, or from heuristics on the polygon
alone (`service=None`), with the installed capacity on request.

    from pypvroof import characterize_roofs
    out = characterize_roofs("detections.parquet", "fr-lidar", workers=8, capacity="clustered")

The output is always a GeoDataFrame (same CRS as the input), one row per
input polygon, or several when `split=True` and a polygon covers several roof
planes. pypvroof never applies a fallback: rows without a value carry a
`status` explaining why, and the service metadata (`meta_*` columns), so that
the caller decides what to do.

Statuses:
  ok, flat                          -> estimated (azimuth NaN when flat)
  multimodal                        -> several roof planes: NaN, inspect=True
                                       (or split into parts with split=True)
  too_few_points, fit_failed        -> estimator could not conclude
  no_coverage, service_error,
  too_large                         -> from the DSM service (see dsm.py)
  error                             -> unexpected exception (see meta_error)
  heuristic                         -> service=None: constant tilt, azimuth
                                       from the polygon's rectangle
"""

import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import zip_longest

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from scipy import ndimage

from . import dsm, heuristics, lod2, theilsen
from .capacity import installed_capacity
from .geometry import to_geodataframe, reproject

ERROR = "error"
HEURISTIC = "heuristic"

RESULT_COLUMNS = ["tilt", "azimuth", "status", "inspect", "surface_proj", "surface",
                  "n_pixels", "n_modes", "primary_share", "inlier_frac", "rmse",
                  "roughness", "offset_suspected", "modes"]
OPTIONAL_COLUMNS = ["elongation", "installed_capacity"]


def _empty(status):
    r = theilsen._nan_result(status)
    r.update(surface_proj=np.nan, surface=np.nan)
    return r


def _with_surfaces(result, area):
    result["surface_proj"] = float(area)
    tilt = result.get("tilt", np.nan)
    result["surface"] = float(area / np.cos(np.radians(tilt))) if np.isfinite(tilt) else np.nan
    return result


def polygon_mask(geom, patch):
    """
    Boolean grid of the pixels whose centre lies in `geom`.

    Implemented with shapely rather than rasterio.features, which is not
    thread safe (it intermittently ignores the transform when called from
    several threads).
    """
    h, w = patch.z.shape
    rows, cols = np.mgrid[0:h, 0:w]
    x, y = patch.pixel_centers(rows, cols)
    shapely.prepare(geom)
    return shapely.contains_xy(geom, x, y)


def _masks(geom, patch, p):
    """(full polygon mask, estimation mask, edge distance in metres) on the patch grid."""
    full = polygon_mask(geom, patch)
    xres, _ = patch.resolution
    mask = full
    if p.erosion > 0:
        with np.errstate(invalid="ignore"):  # spurious numpy warning in shapely's buffer
            inner = geom.buffer(-p.erosion)
        # keep the erosion only if what remains is still large enough
        if not inner.is_empty and inner.area >= max(p.min_pixels * xres * xres, p.min_area):
            mask = polygon_mask(inner, patch)
    edge = ndimage.distance_transform_edt(full) * xres
    return full, mask, edge


def _polygonal(geom):
    """Repairs invalid polygons (self-intersections), keeping polygonal parts only."""
    if geom.is_valid:
        return geom
    fixed = shapely.make_valid(geom)
    if fixed.geom_type == "GeometryCollection":
        parts = [g for g in fixed.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        fixed = shapely.union_all(parts) if parts else geom
    return fixed


def characterize_polygon(geometry, service, params=None, split=False):
    """
    Characterizes one polygon, expressed in `service.crs`.

    Returns a list of (geometry, result dict, meta dict), with one element, or
    one per part if `split=True` and the polygon is multimodal. Geometries
    are in `service.crs`.
    """
    p = theilsen.TheilSenParams.from_dict(params)
    try:
        fr = service.fetch(geometry)
    except Exception as e:  # a buggy service must not kill a bulk run
        return [(geometry, _empty(ERROR), {"error": repr(e)})]
    meta = dict(fr.meta or {})
    if fr.status != dsm.OK:
        return [(geometry, _with_surfaces(_empty(fr.status), geometry.area), meta)]

    try:
        full, mask, edge = _masks(geometry, fr.patch, p)
        result, fit = theilsen.estimate(fr.patch.z, fr.patch.transform, mask, edge, p,
                                        return_labels=True)
        if split and result["status"] == theilsen.MULTIMODAL and fit is not None:
            from .split import split_polygon
            parts = split_polygon(geometry, fr.patch, full, mask, fit, p)
            if parts:
                return [(g, _with_surfaces(r, g.area), meta) for g, r in parts]
    except Exception as e:
        meta["error"] = repr(e)
        return [(geometry, _with_surfaces(_empty(ERROR), geometry.area), meta)]
    return [(geometry, _with_surfaces(result, geometry.area), meta)]


def _heuristic_results(geoms, crs, tilt):
    """One result per geometry from the polygon alone (constant tilt, rectangle azimuth)."""
    gs = gpd.GeoSeries([_polygonal(g) if g is not None and not g.is_empty else None for g in geoms],
                       crs=crs)
    metric = gs.to_crs(gs.estimate_utm_crs()) if gs.crs.is_geographic else gs
    az, el = heuristics.bbox_azimuth([g if g is not None else shapely.Polygon() for g in metric])
    results = []
    for g, a, e in zip(metric, az, el):
        if g is None:
            results.append([(None, _empty(ERROR), {"error": "empty geometry"})])
            continue
        r = dict(status=HEURISTIC, inspect=False, tilt=float(tilt), azimuth=a, elongation=e)
        results.append([(None, _with_surfaces(r, g.area), {})])  # None: input geometry kept
    return results


def characterize_roofs(polygons, service="fr-lidar", *, crs=None, params=None, split=False,
                       workers=8, id_column=None, meta_prefix="meta_", progress=None,
                       capacity=None, tilt=30.0):
    """
    Characterizes the roof planes under a set of polygons.

    Parameters
    ----------
    polygons : GeoDataFrame, DataFrame with a geometry column, GeoJSON dict,
        list of features / shapely geometries, or a path (GeoJSON, GeoPackage,
        (Geo)Parquet, ...). See geometry.to_geodataframe.
    service : a DSMService, a service name from pypvroof.catalog
              ("fr-lidar", "nl-ahn"...), a folder of GeoTIFFs, an
              lod2.LOD2Service (or a "lod2" catalogue name such as "ee-lod2":
              vector 3D building models, tilt/azimuth from the roof face
              normals instead of a raster DSM; `params` and `workers` are
              ignored), or None for the heuristics (constant `tilt`, azimuth
              from the polygon's minimum rotated rectangle, `elongation`
              column; status "heuristic")
    crs : CRS of the input when it does not carry one (default EPSG:4326)
    params : dict or TheilSenParams, estimator parameters
    split : split multimodal polygons into homogeneous parts
    workers : number of polygons processed concurrently (threads). The work is
        dominated by I/O for remote services; mind their usage limits.
    id_column : column identifying the input polygons, copied into
        `parent_id` (default: the input index)
    meta_prefix : prefix of the columns holding the service metadata
    progress : optional callable(done, total)
    capacity : None (no capacity), "constant", "linear", "clustered" or a
        coefficient in kWp/m²: adds an `installed_capacity` column (kWp)
        computed from `surface`, see pypvroof.capacity.installed_capacity
    tilt : tilt (degrees) given by the heuristics (service=None only)

    Returns
    -------
    GeoDataFrame with the input columns (renamed with an `_input` suffix when
    they clash with the output ones), parent_id, part, the result columns
    (tilt, azimuth, status, inspect, surface_proj, surface, diagnostics) and
    the service metadata.
    """
    gdf = to_geodataframe(polygons, crs=crs)
    in_crs = gdf.crs
    if capacity is not None:
        installed_capacity(1.0, capacity)  # fail early on an unknown method
    if service is None:
        ignored = [k for k, v in (("params", params), ("split", split)) if v]
        if ignored:
            warnings.warn("service=None (heuristics): {} ignored".format(", ".join(ignored)), stacklevel=2)
        results = _heuristic_results(list(gdf.geometry.values), in_crs, tilt)
        if progress:
            progress(len(results), len(results))
        return _assemble(gdf, results, id_column, meta_prefix, capacity)

    service = dsm.get_service(service)
    if isinstance(service, lod2.LOD2Service):
        # vector 3D building models: no elevation grid, so no Theil-Sen. The
        # roof faces are read once for the whole extent, then every polygon is
        # intersected with them (batch, single thread; `workers` unused).
        if params:
            warnings.warn("service={!r} is a vector (LOD2) service: Theil-Sen "
                          "`params` are ignored".format(getattr(service, "source", "lod2")),
                          stacklevel=2)
        results = _lod2_results(gdf, in_crs, service, split, progress)
        return _assemble(gdf, results, id_column, meta_prefix, capacity)
    p = theilsen.TheilSenParams.from_dict(params)

    def work(geom):
        if geom is None or geom.is_empty:
            return [(geom, _empty(ERROR), {"error": "empty geometry"})]
        geom = _polygonal(geom)
        parts = characterize_polygon(reproject(geom, in_crs, service.crs), service, p, split)
        return [(reproject(g, service.crs, in_crs), r, m) for g, r, m in parts]

    geoms = list(gdf.geometry.values)
    total = len(geoms)
    results = [None] * total
    blocks = getattr(service, "block", None)
    if blocks:
        groups, last_use = _block_groups(geoms, in_crs, service, 4 * max(1, workers or 1))
    else:
        groups, last_use = [list(range(total))], {}
    done = 0
    for gi, group in enumerate(groups):
        if workers and workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {ex.submit(work, geoms[i]): i for i in group}
                for fut in as_completed(futures):
                    results[futures[fut]] = fut.result()
                    done += 1
                    if progress:
                        progress(done, total)
        else:
            for i in group:
                results[i] = work(geoms[i])
                done += 1
                if progress:
                    progress(done, total)
        if blocks:
            # Evict only the blocks no later group overlaps, kept cached until their
            # last use. Clearing the whole cache between groups re-downloaded the
            # blocks straddling two groups (each read once per group it touched).
            service.evict_blocks([k for k, lu in last_use.items() if lu <= gi])
    if blocks:
        service.shared_blocks = None
    return _assemble(gdf, results, id_column, meta_prefix, capacity)


def _lod2_results(gdf, in_crs, service, split, progress=None):
    """
    Per-polygon results from a vector (LOD2) service, as a list (one per input
    polygon) of lists of (geometry, result, meta), geometries in `in_crs`.

    Unlike the raster path (one `fetch` per polygon, run in threads), the roof
    faces are read once for the whole extent and every polygon is intersected
    with them in the calling thread. Surfaces are computed here, from the part
    areas in the metric `service.crs`, as `characterize_polygon` does.
    """
    geoms = list(gdf.geometry.values)
    total = len(geoms)
    results = [None] * total
    todo = {}
    for i, g in enumerate(geoms):
        if g is None or g.is_empty:
            results[i] = [(g, _empty(ERROR), {"error": "empty geometry"})]
        else:
            todo[i] = reproject(_polygonal(g), in_crs, service.crs)
    if todo:
        idx = list(todo)
        sgeoms = [todo[i] for i in idx]
        try:
            measured = service.measure(sgeoms, split=split)
        except Exception as e:  # a buggy service must not kill a bulk run
            measured = [[(g, _empty(ERROR), {"error": repr(e)})] for g in sgeoms]
        for i, parts in zip(idx, measured):
            row_parts = []
            for g, r, m in parts:
                area = g.area if g is not None else np.nan  # in service.crs (metres)
                row_parts.append((reproject(g, service.crs, in_crs) if g is not None else None,
                                  _with_surfaces(r, area), m))
            results[i] = row_parts
    if progress:
        progress(total, total)
    return results


def _block_groups(geoms, in_crs, service, per_group):
    """
    Polygon indices for a service read by blocks: groups of `per_group`
    neighbouring blocks, and within a group the polygons taken from each block
    in turn, so that the threads start by reading different blocks. Sets
    `service.shared_blocks`: the blocks overlapped by at least two polygons,
    the only ones read whole (a block costs about two polygon requests).

    Returns (groups, last_use): the groups, and for each block the index of the
    last group overlapped by it. A polygon is assigned to the group of its
    first block but reads every block it overlaps, so a block can be needed by
    several groups; `characterize_roofs` keeps it cached until `last_use`
    instead of clearing the whole cache between groups (which re-downloaded
    the blocks straddling two groups).
    """
    by_block, users, poly_blocks = {}, {}, {}
    for i, g in enumerate(geoms):
        keys = [None] if g is None or g.is_empty else service.blocks_of(reproject(g, in_crs, service.crs))
        poly_blocks[i] = keys
        by_block.setdefault(keys[0], []).append(i)
        for k in keys:
            users[k] = users.get(k, 0) + 1
    service.shared_blocks = {k for k, n in users.items() if k is not None and n >= 2}
    keys = sorted(by_block, key=lambda k: (k is None, k or (0, 0)))
    groups, last_use = [], {}
    for s in range(0, len(keys), per_group):
        rows = zip_longest(*(by_block[k] for k in keys[s:s + per_group]))
        group = [i for row in rows for i in row if i is not None]
        gi = len(groups)
        groups.append(group)
        for i in group:                    # groups come in order: last write wins
            for k in poly_blocks[i]:
                if k is not None:
                    last_use[k] = gi
    return groups, last_use


def _assemble(gdf, results, id_column, meta_prefix, capacity):
    """Output GeoDataFrame from the per-polygon results [(geometry or None, result, meta), ...]."""
    in_crs = gdf.crs
    heuristic = any(r.get("status") == HEURISTIC for parts in results for _g, r, _m in parts)
    # heuristics: no Theil-Sen diagnostics, the rectangle's elongation instead
    columns = (["tilt", "azimuth", "status", "inspect", "surface_proj", "surface", "elongation"]
               if heuristic else RESULT_COLUMNS)
    attrs = pd.DataFrame(gdf.drop(columns=gdf.geometry.name))
    clash = set(attrs.columns) & (set(RESULT_COLUMNS + OPTIONAL_COLUMNS) | {"parent_id", "part"})
    attrs = attrs.rename(columns={c: c + "_input" for c in clash})
    parent = gdf[id_column].values if id_column else gdf.index.values

    rows, out_geoms = [], []
    for i, parts in enumerate(results):
        base = attrs.iloc[i].to_dict()
        for k, (g, r, m) in enumerate(parts):
            row = dict(base)
            row["parent_id"] = parent[i]
            row["part"] = k
            row.update({c: r.get(c, np.nan) for c in columns})
            row.update({meta_prefix + key: v for key, v in (m or {}).items()})
            rows.append(row)
            out_geoms.append(g if g is not None else gdf.geometry.values[i])
    out = gpd.GeoDataFrame(pd.DataFrame(rows), geometry=out_geoms, crs=in_crs)
    if capacity is not None:
        out["installed_capacity"] = installed_capacity(out["surface"].values, capacity)
    return out
