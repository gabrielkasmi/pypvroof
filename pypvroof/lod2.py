# -*- coding: utf-8 -*-
"""
Surface model from LOD2 3D vector building models (e.g. the Estonian 3D
buildings of Maa- ja Ruumiamet, reconstructed from the national airborne
LiDAR and the ETAK footprints).

This is **not a raster DSM**, so `LOD2Service` is not a `dsm.DSMService`: there
is no elevation grid to run the Theil-Sen estimator on. Instead the roof faces
of the 3D models give the tilt and azimuth of the detected polygons directly,
from the face normals (Newell's method). `characterize_roofs` detects the
service (`kind = "vector"`) and uses a batch code path: the roof faces are
read once for the whole extent, then every polygon is intersected with them.

    from pypvroof import characterize_roofs
    out = characterize_roofs("detections.parquet", "ee-lod2", split=True)

Each polygon is intersected (in plan) with the roof faces of the models. With
`split=True`, every face covering at least `split_min_share` of the polygon
becomes a part (the rest of the polygon goes to its largest part); without
split, the face covering most of it gives the values of the whole polygon.

Statuses: "ok", "flat" (tilt below `flat_deg`, azimuth NaN), "no_coverage"
(no roof face under the polygon). The measurement date (the LiDAR year of the
building, column `date_column`) is reported in `meta["date"]`.

Requires `pyogrio` (optional dependency: ``pip install pypvroof[lod2]``).
"""

import hashlib
import os
import re
import sys
import threading
import time
import random
import urllib.error
import urllib.request
import zipfile

import numpy as np
import shapely
from rasterio.crs import CRS

from . import dsm, theilsen

FLAT_DEG = 5.0          # below: 'flat', no azimuth (as pypvroof)
WALL_NZ = 0.1           # |normal z| below: a wall
GROUND_M = 0.5          # faces whose top is this close to z_min: ground
SPLIT_MIN_SHARE = 0.2   # share of the polygon a face must cover to make a part

NO_COVERAGE = dsm.NO_COVERAGE
OK = theilsen.OK
FLAT = theilsen.FLAT


def _pyogrio():
    try:
        import pyogrio
    except ImportError:
        raise ImportError("LOD2Service needs pyogrio: pip install pyogrio "
                          "(or pip install 'pypvroof[lod2]')")
    return pyogrio


def face_planes(geom, z_min=None, flat_deg=FLAT_DEG):
    """
    (2D polygon, tilt, azimuth) of the roof faces of one 3D (Multi)Polygon.

    Each part of the geometry is a face (a 3D ring); its tilt and azimuth come
    from the upward normal (Newell's method). Walls (|normal z| < WALL_NZ) and
    ground faces (top less than GROUND_M above `z_min`) are dropped. Azimuth
    is 0 = north, clockwise, the direction the face slopes down to; NaN when
    the face is flat (tilt < `flat_deg`). `z_min` is the ground elevation of
    the building (computed from the geometry when not given).
    """
    out = []
    if z_min is None or not np.isfinite(z_min):
        z_min = shapely.get_coordinates(geom, include_z=True)[:, 2].min()
    for f in getattr(geom, "geoms", [geom]):
        c = np.asarray(f.exterior.coords)
        if c.shape[1] < 3 or len(c) < 4:
            continue
        v = c[:-1] - c[:-1].mean(0)
        n = np.sum(np.cross(v, np.roll(v, -1, 0)), 0)        # Newell: twice the vector area
        norm = np.linalg.norm(n)
        if norm == 0:
            continue
        n = n / norm
        if n[2] < 0:
            n = -n                                            # upward
        if n[2] < WALL_NZ or c[:, 2].max() - z_min < GROUND_M:
            continue
        tilt = float(np.degrees(np.arccos(min(1.0, n[2]))))
        azimuth = float(np.degrees(np.arctan2(n[0], n[1])) % 360) if tilt >= flat_deg else np.nan
        p = shapely.make_valid(shapely.Polygon(c[:, :2]))
        if not p.is_empty and p.area > 0:
            out.append((p, tilt, azimuth))
    return out


def _year(v):
    """The year of a date / year value, as 'YYYY-01-01' (None when there is none)."""
    m = re.search(r"(19|20)\d{2}", str(v)) if v is not None else None
    return "{}-01-01".format(m.group(0)) if m else None


def _default_downloads_dir():
    """Per-user cache folder for the downloaded datasets."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        base = xdg
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Caches")
    else:
        base = os.path.expanduser("~/.cache")
    return os.path.join(base, "pypvroof")


def _download(url, dest, retries=3, timeout=300, user_agent=None):
    """Streams `url` to `dest` (through a .part file), with retries on network
    errors and HTTP 429 / 5xx. Returns `dest`."""
    from . import __version__
    tmp = "{}.part{}".format(dest, os.getpid())
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent or "pypvroof/{}".format(__version__)})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, dest)
            return dest
        except urllib.error.HTTPError as e:
            last = e
            if e.code != 429 and e.code < 500:
                break                                   # 4xx (not 429): no point retrying
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = e
        if os.path.exists(tmp):
            os.remove(tmp)
        if attempt < retries:
            time.sleep(2.0 * 2 ** attempt + random.uniform(0, 1.0))
    raise RuntimeError("download of {} failed: {!r}".format(url, last))


def _find_dataset(folder):
    """The .gdb folder or .gpkg file under `folder`, or None."""
    if not os.path.isdir(folder):
        return None
    for d, dirs, files in os.walk(folder):
        for x in dirs + files:
            if x.lower().endswith((".gdb", ".gpkg")):
                return os.path.join(d, x)
    return None


def local_path(url, downloads_dir, user_agent=None):
    """
    The LOD2 dataset on disk (.gdb folder or .gpkg), downloaded and unzipped
    once into `downloads_dir` (a zip is extracted; a directly served .gpkg is
    kept as is). Subsequent calls return the local copy without downloading.
    """
    folder = os.path.join(downloads_dir, "lod2-" + hashlib.sha1(url.encode()).hexdigest()[:12])
    done = os.path.join(folder, ".done")
    if not os.path.isfile(done):
        os.makedirs(folder, exist_ok=True)
        zpath = os.path.join(folder, os.path.basename(url.split("?")[0]) or "lod2.zip")
        _download(url, zpath, user_agent=user_agent)
        if zipfile.is_zipfile(zpath):                   # by content: a script URL too
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(folder)
            os.remove(zpath)
        open(done, "w").close()
    found = _find_dataset(folder)
    if not found:
        raise RuntimeError("no .gdb / .gpkg found in {}".format(folder))
    return found


def _result(status, tilt=np.nan, azimuth=np.nan, inspect=False, **extra):
    """A result dict with the keys of the bulk output (NaN where not applicable
    to vector faces); `bulk._with_surfaces` adds surface_proj / surface."""
    r = dict(status=status, inspect=inspect, tilt=tilt, azimuth=azimuth, n_pixels=np.nan,
             n_modes=0, primary_share=np.nan, inlier_frac=np.nan, rmse=np.nan,
             roughness=np.nan, offset_suspected=False, modes=[])
    r.update(extra)
    return r


class LOD2Service:
    """
    Roof characterization from LOD2 3D vector building models (not a raster
    DSM). See the module docstring.

    Parameters
    ----------
    path : local dataset (.gdb folder or .gpkg file). Used directly.
    url : zip of a .gdb / .gpkg, downloaded and unzipped once into
        `downloads_dir` on first use (when `path` is not given).
    layer : layer of the dataset to read (default: the first layer).
    date_column : attribute column holding the measurement date (e.g. the
        LiDAR year); reported in `meta["date"]` as 'YYYY-01-01'.
    crs : CRS of the polygons passed to `measure` (projected, metres).
        Default: the CRS of the dataset (read from `path`; required when the
        dataset is given by `url`).
    downloads_dir : cache folder for the download (default: the user's cache
        folder, see `_default_downloads_dir`).
    margin : metres added around the polygons' bounding box when reading faces.
    split_min_share : share of a polygon a face must cover to become a part
        with split=True.
    flat_deg : tilt below which a face is "flat" (no azimuth).
    source, attribution : reported in `meta`.

    Notes
    -----
    `meta` keys: source, attribution (if given), date (per roof face).
    """

    kind = "vector"       # not a raster DSM service: characterize_roofs branches on it

    def __init__(self, path=None, url=None, layer=None, date_column=None, crs=None,
                 downloads_dir=None, margin=50.0, split_min_share=SPLIT_MIN_SHARE,
                 flat_deg=FLAT_DEG, source=None, attribution=None):
        if path is None and url is None:
            raise ValueError("LOD2Service needs a path or a url")
        self.path, self.url, self.layer = path, url, layer
        self.date_column = date_column
        self.downloads_dir = downloads_dir or _default_downloads_dir()
        self.margin = float(margin)
        self.split_min_share = float(split_min_share)
        self.flat_deg = float(flat_deg)
        self.source = source or "lod2"
        self.attribution = attribution
        if crs is not None:
            self.crs = CRS.from_user_input(crs)
        elif path is not None:
            info = _pyogrio().read_info(path, layer=layer)
            self.crs = CRS.from_user_input(info["crs"])
        else:
            raise ValueError("crs is required when the dataset is given by url")
        self._dataset = None        # resolved local dataset path (lazy)
        self._faces, self._faces_bbox = None, None
        self._lock = threading.Lock()

    # -- data access -----------------------------------------------------------

    def _dataset_path(self):
        """Local path of the dataset, downloaded on first use when given by url."""
        with self._lock:
            if self._dataset is None:
                self._dataset = self.path or local_path(self.url, self.downloads_dir)
            return self._dataset

    def _read_faces(self, bbox):
        """Roof faces intersecting `bbox` (in `self.crs`), from the dataset."""
        import geopandas as gpd
        from pyproj import Transformer
        pyogrio = _pyogrio()
        path = self._dataset_path()
        info = pyogrio.read_info(path, layer=self.layer)
        ds_crs = CRS.from_user_input(info["crs"]) if info.get("crs") else self.crs
        qbox = tuple(bbox)
        if ds_crs != self.crs:      # the bbox filter is expressed in the dataset CRS
            tr = Transformer.from_crs(self.crs, ds_crs, always_xy=True)
            xs, ys = tr.transform([bbox[0], bbox[2]], [bbox[1], bbox[3]])
            qbox = (min(xs), min(ys), max(xs), max(ys))
        cols = [c for c in ("z_min", self.date_column) if c and c in info["fields"]]
        df = pyogrio.read_dataframe(path, layer=self.layer, bbox=qbox, columns=cols)
        rows = []
        for i, g in enumerate(df.geometry.values):
            if g is None:
                continue
            zmin = df["z_min"].iloc[i] if "z_min" in df.columns else None
            date = _year(df[self.date_column].iloc[i]) if self.date_column in df.columns else None
            for p, t, a in face_planes(g, zmin, self.flat_deg):
                rows.append((p, t, a, date))
        if not rows:
            return gpd.GeoDataFrame({"tilt": [], "azimuth": [], "date": []}, geometry=[], crs=self.crs)
        p, t, a, d = zip(*rows)
        faces = gpd.GeoDataFrame({"tilt": t, "azimuth": a, "date": d}, geometry=list(p), crs=ds_crs)
        return faces.to_crs(self.crs) if ds_crs != self.crs else faces

    def load_faces(self, bbox):
        """Roof faces intersecting `bbox` (in `self.crs`): a GeoDataFrame with
        tilt, azimuth, date and the 2D face polygons. Cached while the requested
        bbox stays inside the loaded one."""
        with self._lock:
            if self._faces is not None and self._faces_bbox is not None:
                x0, y0, x1, y1 = bbox
                cx0, cy0, cx1, cy1 = self._faces_bbox
                if cx0 <= x0 and cy0 <= y0 and cx1 >= x1 and cy1 >= y1:
                    return self._faces
        faces = self._read_faces(bbox)
        with self._lock:
            self._faces, self._faces_bbox = faces, tuple(bbox)
        return faces

    # -- characterization ------------------------------------------------------

    def measure(self, geoms, split=False):
        """
        Characterizes polygons (shapely geometries in `self.crs`) against the
        roof faces. Returns a list (one per input geometry) of lists of
        (part geometry, result dict, meta dict), in `self.crs`.
        """
        geoms = list(geoms)
        if not geoms:
            return []
        m = self.margin
        bbox = (min(g.bounds[0] for g in geoms) - m, min(g.bounds[1] for g in geoms) - m,
                max(g.bounds[2] for g in geoms) + m, max(g.bounds[3] for g in geoms) + m)
        faces = self.load_faces(bbox)
        fgeom = faces.geometry.values
        tree = shapely.STRtree(fgeom) if len(faces) else None
        ftilt = faces["tilt"].values
        faz = faces["azimuth"].values
        fdate = faces["date"].values if "date" in faces.columns else np.array([None] * len(faces), dtype=object)
        return [self._measure_one(g, tree, fgeom, ftilt, faz, fdate, split) for g in geoms]

    def _meta(self, date=None):
        meta = {"source": self.source, "date": date}
        if self.attribution:
            meta["attribution"] = self.attribution
        return meta

    def _measure_one(self, poly, tree, fgeom, ftilt, faz, fdate, split):
        """The (geometry, result, meta) parts of one polygon."""
        if poly is None or poly.is_empty or tree is None:
            return [(poly, _result(NO_COVERAGE), self._meta())]
        hits = []
        for j in tree.query(poly, predicate="intersects"):
            inter = shapely.intersection(poly, fgeom[j])
            if not inter.is_empty and inter.area > 0:
                hits.append((inter.area, j, inter))
        if not hits:
            return [(poly, _result(NO_COVERAGE), self._meta())]
        hits.sort(key=lambda h: -h[0])
        keep = [h for h in hits if h[0] >= self.split_min_share * poly.area] if split else []
        if len(keep) <= 1:
            parts = [(hits[0][1], poly)]                    # the dominant face gives the whole polygon
        else:
            geoms = [h[2] for h in keep]
            rest = shapely.difference(poly, shapely.union_all(geoms))
            if not rest.is_empty:
                geoms[0] = shapely.union(geoms[0], rest)    # the rest goes to the largest part
            parts = [(h[1], g) for h, g in zip(keep, geoms)]
        out = []
        for j, g in parts:
            t, a = float(ftilt[j]), float(faz[j])
            status = FLAT if t < self.flat_deg else OK
            out.append((g, _result(status, tilt=t, azimuth=a, n_modes=len(hits),
                                   primary_share=float(hits[0][0] / poly.area) if poly.area > 0 else np.nan),
                        self._meta(fdate[j])))
        return out
