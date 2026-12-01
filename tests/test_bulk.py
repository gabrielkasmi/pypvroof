"""Bulk API: inputs, outputs, metadata passthrough, capacity, heuristics."""
import json
import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import mapping

from pypvroof import characterize_roofs, dsm
from pypvroof.geometry import reproject, to_geodataframe
from pypvroof.heuristics import bbox_azimuth
from synthetic import FunctionService, X0, Y0, gable, plane, rect


def lonlat(geom):
    return reproject(geom, "EPSG:2154", "EPSG:4326")


@pytest.fixture
def polys():
    return [lonlat(rect(X0 + 20 * i, Y0, 6, 4)) for i in range(5)]


def test_inputs_are_generic(polys, tmp_path):
    feats = [{"type": "Feature", "geometry": mapping(g), "properties": {"id": i}}
             for i, g in enumerate(polys)]
    fc = {"type": "FeatureCollection", "features": feats}
    path = tmp_path / "in.geojson"
    path.write_text(json.dumps(fc))
    gdf = gpd.GeoDataFrame({"id": range(5)}, geometry=polys, crs="EPSG:4326")
    gdf.to_parquet(tmp_path / "in.parquet")
    wkb = pd.DataFrame({"id": range(5), "geometry": [g.wkb for g in polys]})
    for data in (fc, feats, polys, gdf, str(path), str(tmp_path / "in.parquet"), wkb,
                 gdf.to_crs("EPSG:2154")):
        assert len(to_geodataframe(data)) == 5


def test_output_table(polys):
    svc = FunctionService(plane(30, 180), meta={"source": "synthetic", "acquisition": "2023"})
    gdf = gpd.GeoDataFrame({"name": list("abcde"), "tilt": 99.0}, geometry=polys, crs="EPSG:4326")
    out = characterize_roofs(gdf, svc, workers=3, id_column="name")
    assert len(out) == 5 and out.crs == gdf.crs
    assert list(out.parent_id) == list("abcde") and (out.part == 0).all()
    assert (out.status == "ok").all()
    assert np.allclose(out.tilt, 30, atol=0.5)
    assert (out.tilt_input == 99.0).all()  # clashing input columns are kept, renamed
    assert (out.meta_acquisition == "2023").all()
    assert np.allclose(out.surface_proj, 24, rtol=1e-3)
    assert np.allclose(out.surface, 24 / math.cos(math.radians(30)), rtol=1e-2)


def test_split_rows(polys):
    gs = [lonlat(rect(X0 + 20 * i, Y0, 8, 6)) for i in range(3)]
    svc = FunctionService(gable(35, Y0 + 3))
    out = characterize_roofs(gs, svc, split=True, workers=2)
    assert len(out) == 6
    assert out.groupby("parent_id").part.apply(list).tolist() == [[0, 1]] * 3
    unsplit = characterize_roofs(gs, svc, split=False, workers=2)
    assert len(unsplit) == 3 and (unsplit.status == "multimodal").all() and unsplit.inspect.all()


class Broken(dsm.DSMService):
    crs = FunctionService.crs

    def fetch(self, geometry):
        raise RuntimeError("boom")


class Down(dsm.DSMService):
    crs = FunctionService.crs

    def fetch(self, geometry):
        return dsm.FetchResult(dsm.SERVICE_ERROR, None, {"http_status": 503})


def test_service_failures_do_not_stop_bulk(polys):
    out = characterize_roofs(polys, Broken(), workers=2)
    assert (out.status == "error").all() and out.meta_error.str.contains("boom").all()
    out = characterize_roofs(polys, Down(), workers=2)
    assert (out.status == "service_error").all() and (out.meta_http_status == 503).all()


def test_capacity_column(polys):
    svc = FunctionService(plane(25, 135))
    out = characterize_roofs(polys, svc, workers=2, capacity="constant")
    assert np.allclose(out.installed_capacity, out.surface / 6.5)
    out = characterize_roofs(polys, svc, workers=2, capacity=0.2)
    assert np.allclose(out.installed_capacity, out.surface * 0.2)
    assert "installed_capacity" not in characterize_roofs(polys, svc, workers=2).columns
    with pytest.raises(ValueError):
        characterize_roofs(polys, svc, capacity="lut")


def test_capacity_per_roof_plane():
    gs = [lonlat(rect(X0, Y0, 8, 6))]
    out = characterize_roofs(gs, FunctionService(gable(35, Y0 + 3)), split=True, capacity="constant")
    assert len(out) == 2 and np.allclose(out.installed_capacity, out.surface / 6.5)


def test_heuristics_without_service(polys):
    gdf = gpd.GeoDataFrame({"id": range(5)}, geometry=polys, crs="EPSG:4326")
    out = characterize_roofs(gdf, None, tilt=20, capacity="constant", id_column="id")
    assert (out.status == "heuristic").all() and (out.tilt == 20).all()
    assert np.allclose(out.azimuth, 180, atol=1) and np.allclose(out.elongation, 1.5, rtol=1e-2)
    assert np.allclose(out.surface_proj, 24, rtol=1e-2)
    assert np.allclose(out.surface, out.surface_proj / math.cos(math.radians(20)))
    assert np.allclose(out.installed_capacity, out.surface / 6.5)
    assert out.geometry.equals(gdf.geometry) and list(out.parent_id) == list(range(5))


@pytest.mark.parametrize("angle,expected", [(0, [180]), (90, [90, 270]), (45, [135]), (-45, [225])])
def test_bounding_box_azimuth_convention(angle, expected):
    # rectangle whose long side is rotated by `angle` degrees from east-west;
    # the panels face the normal closest to south (east and west are equally
    # close for a north-south rectangle: either may be returned)
    from shapely import affinity
    g = affinity.rotate(rect(X0, Y0, 8, 3), angle, origin="center")
    [az], [el] = bbox_azimuth([g])
    assert any(abs(az - e) <= 1.0 for e in expected), az
    assert el == pytest.approx(8 / 3)


def test_invalid_and_unclosed_inputs(tmp_path):
    from shapely.geometry import Polygon
    # bow-tie (self-intersecting) polygon, and a GeoJSON file with an unclosed ring
    bowtie = lonlat(Polygon([(X0, Y0), (X0 + 6, Y0 + 4), (X0 + 6, Y0), (X0, Y0 + 4)]))
    out = characterize_roofs([bowtie], FunctionService(plane(30, 180)), workers=1)
    assert out.status.iloc[0] in ("ok", "too_few_points")
    ring = [list(c) for c in lonlat(rect(X0, Y0, 6, 4)).exterior.coords][:-1]  # not closed
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}
    path = tmp_path / "unclosed.geojson"
    path.write_text(json.dumps(fc))
    out = characterize_roofs(str(path), FunctionService(plane(30, 180)), workers=1)
    assert out.status.iloc[0] == "ok"


def test_plot_polygon_offline():
    pytest.importorskip("matplotlib")
    from pypvroof.viz import plot_polygon
    svc = FunctionService(gable(35, Y0 + 3))
    fig = plot_polygon(lonlat(rect(X0, Y0, 8, 6)), services=[svc, FunctionService(plane(20, 180))],
                       ortho=False)
    assert len(fig.axes) >= 2


def test_heuristics_columns_and_ignored_args(polys):
    with pytest.warns(UserWarning, match="split"):
        out = characterize_roofs(polys, None, split=True)
    assert "elongation" in out.columns and "rmse" not in out.columns and "modes" not in out.columns
