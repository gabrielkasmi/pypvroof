"""LOD2 vector 3D building model service: face extraction and bulk characterization (offline).

A synthetic 3D GeoPackage holds two buildings: a gable-roof one (two tilted
roof faces) and a flat-roof one. Walls and ground faces must be filtered out.
"""
import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, MultiPolygon, box

import geopandas as gpd

pyogrio = pytest.importorskip("pyogrio")

from pypvroof import characterize_roofs, get_service, LOD2Service
from pypvroof.geometry import reproject
from pypvroof.lod2 import face_planes

CRS = "EPSG:3301"                 # L-EST97, metres (the Estonian LOD2 CRS)
X0, Y0 = 500000.0, 6500000.0      # somewhere in Estonia
Z0 = 100.0                        # ground elevation of the synthetic buildings
TILT = math.degrees(math.atan(3 / 4))   # gable roof: rise 3 over run 4 -> 36.87 deg


def _ring(coords):
    """A 3D face ring, plan coordinates offset by (X0, Y0), heights by Z0."""
    return Polygon([(X0 + x, Y0 + y, Z0 + z) for x, y, z in coords])


def gable_building():
    """Footprint 10 x 8 at (X0, Y0), eaves z=5, ridge z=8 along x at y=4.

    The south roof face slopes down to the south (azimuth 180), the north face
    to the north (azimuth 0); both tilt TILT. Walls and floor are filtered.
    """
    return MultiPolygon([
        _ring([(0, 0, 5), (10, 0, 5), (10, 4, 8), (0, 4, 8), (0, 0, 5)]),    # south roof
        _ring([(0, 4, 8), (10, 4, 8), (10, 8, 5), (0, 8, 5), (0, 4, 8)]),    # north roof
        _ring([(0, 0, 0), (10, 0, 0), (10, 0, 5), (0, 0, 5), (0, 0, 0)]),    # walls
        _ring([(0, 8, 0), (10, 8, 0), (10, 8, 5), (0, 8, 5), (0, 8, 0)]),
        _ring([(10, 0, 0), (10, 8, 0), (10, 8, 5), (10, 0, 5), (10, 0, 0)]),
        _ring([(0, 0, 0), (0, 8, 0), (0, 8, 5), (0, 0, 5), (0, 0, 0)]),
        _ring([(0, 0, 0), (10, 0, 0), (10, 8, 0), (0, 8, 0), (0, 0, 0)]),    # floor (ground)
    ])


def flat_building():
    """Footprint 6 x 6 at (X0+20, Y0), walls z=0..4, flat roof at z=4 (tilt 0)."""
    x = 20
    return MultiPolygon([
        _ring([(x, 0, 4), (x + 6, 0, 4), (x + 6, 6, 4), (x, 6, 4), (x, 0, 4)]),   # flat roof
        _ring([(x, 0, 0), (x + 6, 0, 0), (x + 6, 0, 4), (x, 0, 4), (x, 0, 0)]),   # walls
        _ring([(x, 6, 0), (x + 6, 6, 0), (x + 6, 6, 4), (x, 6, 4), (x, 6, 0)]),
        _ring([(x + 6, 0, 0), (x + 6, 6, 0), (x + 6, 6, 4), (x + 6, 0, 4), (x + 6, 0, 0)]),
        _ring([(x, 0, 0), (x, 6, 0), (x, 6, 4), (x, 0, 4), (x, 0, 0)]),
        _ring([(x, 0, 0), (x + 6, 0, 0), (x + 6, 6, 0), (x, 6, 0), (x, 0, 0)]),   # floor
    ])


@pytest.fixture
def dataset(tmp_path):
    path = str(tmp_path / "lod2.gpkg")
    gdf = gpd.GeoDataFrame({"z_min": [Z0, Z0], "als_aasta": [2021, 2023]},
                           geometry=[gable_building(), flat_building()], crs=CRS)
    gdf.to_file(path, driver="GPKG", layer="hooned_lod2", engine="pyogrio")
    return path


@pytest.fixture
def svc(dataset):
    return LOD2Service(path=dataset, layer="hooned_lod2", date_column="als_aasta", crs=CRS)


# -- face extraction ---------------------------------------------------------

def test_face_planes_gable():
    faces = face_planes(gable_building(), z_min=Z0)
    assert len(faces) == 2                       # walls and floor are filtered out
    tilts = sorted(t for _p, t, _a in faces)
    azs = sorted(a for _p, _t, a in faces)
    assert tilts == pytest.approx([TILT, TILT], abs=1e-6)
    assert azs == pytest.approx([0.0, 180.0], abs=1e-6)   # north and south faces


def test_face_planes_flat_has_no_azimuth():
    faces = face_planes(flat_building(), z_min=Z0)
    assert len(faces) == 1
    _p, tilt, azimuth = faces[0]
    assert tilt == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(azimuth)                     # flat: no azimuth


def test_face_planes_z_min_from_geometry():
    # without a z_min column, the ground elevation is computed from the geometry
    assert len(face_planes(gable_building())) == 2


def test_face_planes_skips_2d():
    assert face_planes(box(X0, Y0, X0 + 10, Y0 + 8)) == []   # no z: not a 3D face


# -- service -----------------------------------------------------------------

def test_crs_read_from_dataset(dataset):
    svc = LOD2Service(path=dataset, layer="hooned_lod2")    # no crs given
    assert svc.crs.to_epsg() == 3301


def test_load_faces(svc):
    faces = svc.load_faces((X0 - 10, Y0 - 10, X0 + 40, Y0 + 20))
    assert len(faces) == 3                       # 2 gable roof faces + 1 flat roof
    assert sorted(faces["tilt"]) == pytest.approx([0.0, TILT, TILT], abs=1e-6)
    assert set(faces["date"]) == {"2021-01-01", "2023-01-01"}


def test_load_faces_empty(svc):
    faces = svc.load_faces((X0 - 5000, Y0 - 5000, X0 - 4000, Y0 - 4000))
    assert len(faces) == 0


def test_load_faces_cached(svc):
    bbox = (X0 - 10, Y0 - 10, X0 + 40, Y0 + 20)
    a = svc.load_faces(bbox)
    assert svc.load_faces((X0, Y0, X0 + 10, Y0 + 8)) is a   # inside the cached bbox


# -- bulk characterization ----------------------------------------------------

def test_measure_south_roof(svc):
    poly = box(X0 + 2, Y0 + 1, X0 + 8, Y0 + 3)          # entirely on the south face
    out = characterize_roofs([poly], svc, crs=CRS, workers=1)
    assert len(out) == 1
    r = out.iloc[0]
    assert r.status == "ok"
    assert r.tilt == pytest.approx(TILT, abs=1e-6)
    assert r.azimuth == pytest.approx(180.0, abs=1e-6)
    assert r.meta_date == "2021-01-01"
    assert r.meta_source == svc.source
    assert r.surface_proj == pytest.approx(12.0, rel=1e-6)          # 6 x 2 m
    assert r.surface == pytest.approx(12.0 / math.cos(math.radians(TILT)), rel=1e-6)


def test_measure_flat_roof(svc):
    poly = box(X0 + 22, Y0 + 1, X0 + 25, Y0 + 5)         # on the flat roof
    out = characterize_roofs([poly], svc, crs=CRS, workers=1)
    r = out.iloc[0]
    assert r.status == "flat"
    assert r.tilt == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(r.azimuth)
    assert r.meta_date == "2023-01-01"


def test_measure_no_coverage(svc):
    poly = box(X0 - 1000, Y0 - 1000, X0 - 990, Y0 - 990)  # away from any building
    out = characterize_roofs([poly], svc, crs=CRS, workers=1)
    assert out.iloc[0].status == "no_coverage"
    assert np.isnan(out.iloc[0].tilt)


def test_measure_input_in_lonlat(svc):
    # detections are usually not in the service CRS: reprojection must work
    poly = reproject(box(X0 + 2, Y0 + 1, X0 + 8, Y0 + 3), CRS, "EPSG:4326")
    out = characterize_roofs([poly], svc, crs="EPSG:4326", workers=1)
    r = out.iloc[0]
    assert r.status == "ok"
    assert r.tilt == pytest.approx(TILT, abs=1e-6)
    assert r.azimuth == pytest.approx(180.0, abs=1e-6)
    assert out.crs.to_epsg() == 4326


def test_split_spanning_polygon(svc):
    # spans the ridge: south face covers 18 m2 (60%), north face 12 m2 (40%),
    # both >= split_min_share (20%) of the 30 m2 polygon
    poly = box(X0 + 2, Y0 + 1, X0 + 8, Y0 + 6)
    out = characterize_roofs([poly], svc, crs=CRS, split=True, workers=1)
    assert len(out) == 2
    out = out.sort_values("part")
    assert list(out.part) == [0, 1]
    # part 0 is the largest (south) face, part 1 the north face
    assert out.iloc[0].azimuth == pytest.approx(180.0, abs=1e-6)
    assert out.iloc[1].azimuth == pytest.approx(0.0, abs=1e-6)
    assert out.iloc[0].tilt == pytest.approx(TILT, abs=1e-6)
    assert out.iloc[1].tilt == pytest.approx(TILT, abs=1e-6)
    assert out.iloc[0].surface_proj == pytest.approx(18.0, rel=1e-6)
    assert out.iloc[1].surface_proj == pytest.approx(12.0, rel=1e-6)
    # the parts tile the polygon
    assert shapely.union_all(list(out.geometry)).area == pytest.approx(poly.area, rel=1e-6)


def test_no_split_dominant_face(svc):
    poly = box(X0 + 2, Y0 + 1, X0 + 8, Y0 + 6)          # same polygon, no split
    out = characterize_roofs([poly], svc, crs=CRS, split=False, workers=1)
    assert len(out) == 1
    r = out.iloc[0]
    assert r.status == "ok"
    assert r.azimuth == pytest.approx(180.0, abs=1e-6)   # the dominant (south) face
    assert r.surface_proj == pytest.approx(poly.area, rel=1e-6)


def test_capacity_column(svc):
    poly = box(X0 + 2, Y0 + 1, X0 + 8, Y0 + 3)
    out = characterize_roofs([poly], svc, crs=CRS, workers=1, capacity=0.2)
    assert out.iloc[0].installed_capacity == pytest.approx(out.iloc[0].surface * 0.2, rel=1e-6)


def test_params_ignored_with_warning(svc):
    poly = box(X0 + 2, Y0 + 1, X0 + 8, Y0 + 3)
    with pytest.warns(UserWarning, match="params"):
        out = characterize_roofs([poly], svc, crs=CRS, params={"n_subsets": 100}, workers=1)
    assert out.iloc[0].status == "ok"


def test_empty_geometry(svc):
    # empty / None geometries arrive through a GeoDataFrame (a raw list holding
    # None is rejected earlier, by geometry.to_geodataframe)
    gdf = gpd.GeoDataFrame(geometry=[shapely.Polygon(), None, box(X0 + 2, Y0 + 1, X0 + 8, Y0 + 3)], crs=CRS)
    out = characterize_roofs(gdf, svc, workers=1)
    assert out.iloc[0].status == "error"
    assert out.iloc[1].status == "error"
    assert out.iloc[2].status == "ok"


# -- catalogue ----------------------------------------------------------------

def test_catalog_entry_builds_without_downloading():
    svc = get_service("ee-lod2")                    # lazy: no download at construction
    assert isinstance(svc, LOD2Service)
    assert svc.crs.to_epsg() == 3301
    assert svc.layer == "hooned_lod2"
    assert svc.date_column == "als_aasta"
    assert get_service(svc) is svc                  # instances pass through


def test_requires_path_or_url():
    with pytest.raises(ValueError):
        LOD2Service(crs=CRS)
    with pytest.raises(ValueError):                 # url without crs cannot be resolved lazily
        LOD2Service(url="https://example.org/lod2.zip")
