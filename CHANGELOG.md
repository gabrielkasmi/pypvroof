# Changelog

## 0.5.1 (2026-12-22)

### Fixed
- `characterize_roofs` with a block-read service (`WCSService(block=...)`, e.g.
  `pl`): the block cache was cleared after every group of blocks while polygons
  are grouped by their first block only, so a block overlapped by polygons
  landing in several groups was downloaded once per group. Blocks are now kept
  cached until the last group that overlaps them (`WCSService.evict_blocks`),
  which reads each block exactly once while bounding the cache to the blocks in
  flight. On a ~10 km dense zone this removed ~17% of redundant downloads
  (~100 min of serial request time); peak cached blocks stay ~the group size.

## 0.5.0 (2026-12-22)

### Added
- `LOD2Service` (`pypvroof.lod2`): roof characterization from LOD2 3D vector
  building models, which are not a raster DSM. The tilt and azimuth come from
  the roof face normals (Newell's method) instead of a Theil-Sen fit on an
  elevation grid; walls and ground faces are filtered out, faces below 5° are
  "flat" (no azimuth). `characterize_roofs` detects the service (`kind =
  "vector"`) and uses a batch code path: the roof faces are read once for the
  whole extent (pyogrio), then every polygon is intersected with them, with
  `split=True` turning each face covering enough of a polygon into a part. The
  measurement date (e.g. the LiDAR year) is reported in `meta_date`. Requires
  the optional `pyogrio` dependency (`pip install pypvroof[lod2]`).
- Catalogue: `ee-lod2`, Estonia, Maa- ja Ruumiamet LOD2 3D building models
  (EPSG:3301, open data). The dataset (a zipped FileGDB) is downloaded and
  unzipped once on first use into the user's cache folder (or `downloads_dir`).

## 0.4.2 (2026-12-22)

### Added
- `WCSService(block=...)`: the surface model is read by square blocks of
  `block` metres (cached, read once even when several threads ask for
  them) in place of one request per polygon. `characterize_roofs` reads
  whole the blocks overlapped by at least two polygons, several blocks at
  once (`workers`), and clears the cache between groups of blocks; an
  isolated polygon keeps its own request.

### Changed
- `pl` (Poland, GUGiK NMPT) reads 500 m blocks. This WCS answers in about
  50 s whatever the size of the request (40 m: 49 s, 200 m: 65 s, 500 m:
  86 s), so one request per polygon took hours in a city.

## 0.4.1 (2026-12-21)

### Fixed
- `pl` (Poland, GUGiK NMPT): heights are read as an ESRI ASCII grid
  (`image/x-aaigrid`). The `image/tiff` of this WCS is a rendered 3-band
  8-bit picture (heights cut to whole metres and to 0-255 m), which gave
  flat roofs.

### Added
- `WCSService` reads `format="image/x-aaigrid"` responses (ESRI ASCII grid).

## 0.4.0 (2026-12-21)

### Added
- `ArcGISImageService`: surface models served by an ArcGIS ImageServer
  (`exportImage`, requested in a metric CRS, the server reprojects), with a
  `z_scale` for elevations in feet. Many US state and county LiDAR surfaces
  are published this way.
- Catalogue: `us-ct`, Connecticut, CT ECO 2023 statewide LiDAR (maximum
  surface height, first return, in US feet, requested at 1 m in UTM 18N);
  public, no restrictions, U.S. Geological Survey (3DEP) acknowledged in the
  attribution.

## 0.3.1 (2026-12-02)

Documentation only, no code change.

### Changed
- The documentation moved to Read the Docs: https://pypvroof.readthedocs.io
  (the GitHub Pages site is discontinued). README links updated.

## 0.3.0 (2026-12-01)

`characterize_roofs` is now the single entry point: it covers everything
`MetadataExtraction` did (installed capacity, heuristics without a surface
model), on any input, with roof plane splitting.

### Added
- `characterize_roofs(..., capacity=...)`: `installed_capacity` column (kWp)
  from the panel surface, `"constant"` (1/6.5 kWp/m²), `"linear"`,
  `"clustered"` (calibrated on the BDPV registry, same coefficients as
  before) or a coefficient in kWp/m²; one value per roof plane with
  `split=True`.
- `characterize_roofs(polygons, None, tilt=30)`: heuristics from the polygon
  alone, without a surface model: constant tilt, azimuth from the minimum
  rotated rectangle computed in a metric CRS, `elongation` column (long side
  / short side, to filter squarish polygons whose azimuth is arbitrary),
  `status = "heuristic"`.
- `pypvroof.installed_capacity(surface, method)`, vectorized, with an
  optional custom calibration registry (`data`).
- `pypvroof.heuristics.bbox_azimuth(geoms)`: rectangle azimuth and elongation
  of projected geometries.

### Removed
- `MetadataExtraction` (and the `main`, `methods` and `utils` modules). Use
  `characterize_roofs` (`service=None` for the heuristics, `capacity=` for
  the installed capacity) and `installed_capacity`.
- The look-up table tilt method (`tilt-method: "lut"`, deprecated in 0.2.0)
  and the packaged `lut_france.json`.

### Changed
- The Gradio demo computes the installed capacity with `capacity="constant"`.

### Documentation
- Documentation site (MkDocs Material, `mkdocs serve`), with an API
  reference generated from the docstrings.
- Roof plane extraction (`split=True`) presented on the home page and in the
  README, with the Halle de Crémieu as an example (`docs/make_roof_planes.py`).

## 0.2.2 (2026-11-29)

- Theil-Sen: no more numpy `RuntimeWarning` (divide by zero / invalid value)
  on degenerate pixel subsets; their gradients were already discarded.
- DSM services: no more rasterio `NotGeoreferencedWarning` when a server
  returns a GeoTIFF without georeferencing (the transform is rebuilt from the
  requested bbox, as before).

## 0.2.1 (2026-11-27)

- Licence: the LICENSE file now holds the MIT licence, as declared in the
  package metadata (it still held the GPL v3 text in 0.2.0).

## 0.2.0 (2026-11-27)

### Added
- Tilt and azimuth measured on a DSM with a new Theil-Sen-type estimator
  (`pypvroof.theilsen`): plane fits on random pixel subsets, mode detection,
  pixel assignment, robust to misregistered polygons, chimneys and edges;
  statuses (`ok`, `flat`, `multimodal`, ...) and diagnostics.
- DSM services (`pypvroof.dsm`): `IGNLidarService` (IGN LiDAR HD through the
  Géoplateforme WMS-R, acquisition metadata from the WFS index) and
  `IGNCorrelService` (IGN MNS Correl, derived from the BD ORTHO images) and
  `LocalRasterService` (folder of GeoTIFFs). Services return free-form
  metadata that is passed through to the output.
- Bulk API `characterize_roofs`: generic inputs, concurrent processing,
  GeoDataFrame output, optional splitting of multimodal polygons.

- `pypvroof.viz.plot_polygon` (extra `viz`): orthophoto and elevation models
  under a polygon, with the estimates.
- Gradio demo (`app/`), deployable as a Hugging Face Space: draw a polygon on
  a map (computed on the fly, with the split roof planes drawn back on the map)
  or upload a file; the surface model is chosen from the location
  (`catalog.services_at`); national orthophotos as map layers; installed
  capacity optional ("Extract PV characteristics", off for roof pans).
- GeoJSON files with unclosed rings and self-intersecting polygons are
  accepted (repaired with `make_valid`).

- README simplified, with a new pipeline diagram (`docs/assets/pipeline.png`,
  drawn by `docs/make_diagram.py`) and a link to the Hugging Face Space.

- Surface models across Europe: generic `WCSService` (WCS 2.0.1 / 1.0.0) and
  `STACCogService` (STAC + Cloud-Optimized GeoTIFFs), and a catalogue of
  presets usable by name (`pypvroof.catalog`, `available_services()`):
  Netherlands (AHN), Flanders (DHMV II), England (Environment Agency),
  North Rhine-Westphalia and Mecklenburg-Vorpommern (DOM1), Poland (NMPT),
  Norway (NHM DOM), Switzerland (swissSURFACE3D).
- `IGNLidarService` now derives from `RemoteDSMService` (shared HTTP retries,
  grid snapping, GeoTIFF decoding).

- Continuous integration (GitHub Actions): offline tests on Python 3.10 and
  3.12; network tests on manual runs.
- `pyarrow` is now a dependency (parquet inputs).

### Removed
- The hands-on notebook (superseded by the demo app) and the old flowchart.

### Changed
- **Azimuth convention: 0 = north, clockwise** (was 0 = south).
- Theil-Sen: subsets drawn locally (`subset_radius`) and parallel pans
  detected, so that large roofs with many pans (repeated gables, sheds) are
  multimodal and split into each pan, instead of being reported flat. Planes
  sharing an orientation (roof at several heights) are not multimodal.
- The `theil-sen` method of `MetadataExtraction` uses the new estimator and a
  DSM service (`dsm-service`; `raster-folder` still accepted). The old
  implementation (8-bit reload of the DSM, resolution assumed to be 2 m) is
  removed, as are the GDAL / OpenCV / matplotlib / scikit-learn dependencies.
- `MetadataExtraction.extract_all_characteristics` accepts any input of the
  bulk API; installed capacity coefficients are fitted once.

## 0.1.2 (not released on PyPI, included in 0.2.0)

- Production fixes: relative imports, LUT nearest-cell fallback for NaN
  cells, lazy GDAL import, CSV shipped in the package, complete dependencies.
