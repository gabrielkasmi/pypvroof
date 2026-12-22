"""DSM services: local GeoTIFFs (offline) and the IGN WMS-R (opt-in network test)."""
import os
import urllib.parse

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from pypvroof import IGNCorrelService, IGNLidarService, LocalRasterService, characterize_roofs
from pypvroof import dsm
from pypvroof.dsm import get_service
from synthetic import X0, Y0, plane, rect


def write_tile(path, x0, y0, size=100, res=0.5, func=None, nodata=-9999.0, tags=None):
    n = int(size / res)
    t = from_origin(x0, y0 + size, res, res)
    cols, rows = np.meshgrid(np.arange(n), np.arange(n))
    x = x0 + (cols + 0.5) * res
    y = y0 + size - (rows + 0.5) * res
    z = func(x, y).astype("float32")
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32",
                       crs="EPSG:2154", transform=t, nodata=nodata) as ds:
        ds.write(z, 1)
        if tags:
            ds.update_tags(**tags)


@pytest.fixture
def tiles(tmp_path):
    f = plane(30, 180)
    write_tile(tmp_path / "a.tif", X0, Y0, func=f, tags={"acquisition": "2023-03-03"})
    write_tile(tmp_path / "b.tif", X0 + 100, Y0, func=f)
    return tmp_path


def test_local_service_single_tile(tiles):
    svc = LocalRasterService(str(tiles))
    fr = svc.fetch(rect(X0 + 10, Y0 + 10, 6, 4))
    assert fr.status == "ok"
    assert fr.meta["files"] == ["a.tif"]
    assert fr.meta["tags"]["acquisition"] == "2023-03-03"
    assert fr.patch.resolution == (0.5, 0.5)
    assert np.isfinite(fr.patch.z).all()


def test_local_service_mosaic_across_tiles(tiles):
    svc = LocalRasterService(str(tiles))
    geom = rect(X0 + 97, Y0 + 10, 6, 4)  # straddles a.tif / b.tif
    fr = svc.fetch(geom)
    assert fr.status == "ok" and sorted(fr.meta["files"]) == ["a.tif", "b.tif"]
    out = characterize_roofs([geom], svc, crs="EPSG:2154", workers=1)
    assert out.status.iloc[0] == "ok"
    assert out.tilt.iloc[0] == pytest.approx(30, abs=0.5)


def test_local_service_no_coverage(tiles):
    svc = LocalRasterService(str(tiles))
    assert svc.fetch(rect(X0 + 1000, Y0, 6, 4)).status == "no_coverage"
    out = characterize_roofs([rect(X0 + 1000, Y0, 6, 4)], svc, crs="EPSG:2154", workers=1)
    assert out.status.iloc[0] == "no_coverage" and np.isnan(out.tilt.iloc[0])


def test_local_service_nodata(tmp_path):
    write_tile(tmp_path / "void.tif", X0, Y0, func=lambda x, y: np.full_like(x, -9999.0))
    assert LocalRasterService(str(tmp_path)).fetch(rect(X0 + 10, Y0 + 10, 6, 4)).status == "no_coverage"


def test_get_service(tiles):
    assert isinstance(get_service(str(tiles)), LocalRasterService)
    assert isinstance(get_service("fr-lidar"), IGNLidarService)
    assert isinstance(get_service("fr-correl"), IGNCorrelService)
    with pytest.raises(ValueError):
        get_service("nowhere")


network = pytest.mark.skipif(not os.environ.get("PYPVROOF_NETWORK_TESTS"),
                             reason="set PYPVROOF_NETWORK_TESTS=1 to query the IGN services")


@network
def test_ign_service_paris():
    svc = IGNLidarService()
    fr = svc.fetch(rect(651400, 6862400, 10, 10))
    assert fr.status == "ok"
    assert fr.patch.resolution == (0.5, 0.5)
    # native grid: pixel edges at x.25 / x.75
    assert (fr.patch.transform.c - 0.25) % 0.5 == pytest.approx(0)
    assert fr.meta["date_fin_acquisition"].startswith("2023")
    assert fr.meta["tile"] == "0651-6863"


@network
def test_ign_service_no_coverage():
    fr = IGNLidarService().fetch(rect(100000, 6800000, 10, 10))  # Atlantic
    assert fr.status == "no_coverage"


@network
def test_ign_correl_covers_areas_without_lidar():
    # Lille: no LiDAR HD MNS yet, but MNS Correl is available
    assert IGNLidarService(fetch_metadata=False).fetch(rect(704000, 7059000, 10, 10)).status == "no_coverage"
    fr = IGNCorrelService().fetch(rect(704000, 7059000, 10, 10))
    assert fr.status == "ok" and fr.meta["source"] == "ign-mns-correl"
    assert fr.patch.resolution == (0.5, 0.5)


class FakeWCS(dsm.WCSService):
    """WCS 1.0.0 serving ESRI ASCII grids of a function, counting the requests."""

    def __init__(self, func, **kw):
        super().__init__("http://wcs.test", "dsm", 2154, 0.5, version="1.0.0",
                         format="image/x-aaigrid", **kw)
        self.func, self.urls = func, []

    def _get(self, url):
        import urllib.parse
        self.urls.append(url)               # list.append is atomic
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        minx, miny, maxx, maxy = map(float, q["BBOX"].split(","))
        w, h = int(q["WIDTH"]), int(q["HEIGHT"])
        cols, rows = np.meshgrid(np.arange(w), np.arange(h))
        z = self.func(minx + (cols + 0.5) * 0.5, maxy - (rows + 0.5) * 0.5)
        head = "ncols {}\nnrows {}\nxllcorner {}\nyllcorner {}\ncellsize 0.5\nNODATA_value -9999\n".format(
            w, h, minx, miny)
        body = head + "\n".join(" ".join("{:.4f}".format(v) for v in r) for r in z)
        return 200, "text/plain", body.encode()


def test_wcs_blocks_give_the_same_grid_with_fewer_requests():
    f = plane(30, 200)
    per_polygon, by_block = FakeWCS(f), FakeWCS(f, block=50.0)
    polys = [rect(X0 + 7 * i, Y0 + 3 * i, 6, 4) for i in range(12)]     # straddle block edges
    for g in polys:
        a, b = per_polygon.fetch(g), by_block.fetch(g)
        assert a.status == b.status == "ok"
        np.testing.assert_allclose(a.patch.z, b.patch.z, atol=1e-3)
        assert a.patch.transform.almost_equals(b.patch.transform)
    assert len(per_polygon.urls) == 12 and len(by_block.urls) < 12


def test_bulk_reads_each_block_once():
    f = plane(25, 160)
    polys = [rect(X0 + 12 * i, Y0 + 9 * j, 6, 4) for i in range(8) for j in range(8)]
    svc = FakeWCS(f, block=50.0)
    out = characterize_roofs(polys, svc, crs="EPSG:2154", workers=8)
    ref = characterize_roofs(polys, FakeWCS(f), crs="EPSG:2154", workers=8)
    np.testing.assert_allclose(out["tilt"], ref["tilt"], atol=1e-6)
    np.testing.assert_allclose(out["azimuth"], ref["azimuth"], atol=1e-6)
    assert len(svc.urls) == len(set(svc.urls)) <= 9      # 100 m x 72 m over 50 m blocks


def test_bulk_isolated_polygons_keep_their_own_request():
    f = plane(25, 160)
    far = [rect(X0 + 10 + 500 * i, Y0 + 10, 6, 4) for i in range(3)]     # one per block
    near = [rect(X0 + 2010 + 8 * i, Y0 + 10, 6, 4) for i in range(4)]   # one shared block
    svc = FakeWCS(f, block=50.0)
    out = characterize_roofs(far + near, svc, crs="EPSG:2154", workers=4)
    assert (out["status"] == "ok").all()
    sizes = sorted(int(dict(urllib.parse.parse_qsl(urllib.parse.urlparse(u).query))["WIDTH"]) for u in svc.urls)
    assert sizes == [16, 16, 16, 100]          # 3 polygon extents (8 m), 1 block of 50 m
    assert svc.shared_blocks is None


def test_bulk_does_not_reread_blocks_across_groups():
    """Regression: characterize_roofs cleared the block cache after every group while
    _block_groups assigns each polygon by its FIRST block only, so a block overlapped
    by polygons landing in several groups was downloaded once per group. A block must
    be read at most once over a whole run, however many groups the zone spans."""
    f = plane(25, 160)
    # dense grid straddling several 50 m blocks; workers=2 -> groups of 4*2 = 8 blocks,
    # so this zone spans several groups and blocks sit on their boundaries
    polys = [rect(X0 + 10 * i, Y0 + 10 * j, 6, 4) for i in range(20) for j in range(20)]
    svc = FakeWCS(f, block=50.0)
    out = characterize_roofs(polys, svc, crs="EPSG:2154", workers=2)
    assert (out["status"] == "ok").all()
    counts = {}
    for u in svc.urls:
        bbox = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(u).query))["BBOX"]
        counts[bbox] = counts.get(bbox, 0) + 1
    reread = {b: c for b, c in counts.items() if c > 1}
    assert not reread, "blocks downloaded more than once: {}".format(reread)
