# PyPVRoof

[![Try it on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-md.svg)](https://huggingface.co/spaces/gabrielkasmi/pypvroof)
[![PyPI](https://img.shields.io/pypi/v/pypvroof)](https://pypi.org/project/pypvroof/)
[![Docs](https://readthedocs.org/projects/pypvroof/badge/?version=latest)](https://pypvroof.readthedocs.io/en/latest/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7586879.svg)](https://doi.org/10.5281/zenodo.7586879)

PyPVRoof extracts the characteristics of rooftop PV systems from geocoded polygons.

- **Outputs:** tilt, azimuth, installed capacity (plus surface and location).
- **Inputs:** the polygons, and optionally a digital surface model (DSM). Open
  DSMs of several European countries and of Connecticut (United States) are
  queried on the fly (see
  [Covered countries](#covered-countries)); local GeoTIFFs work too. Without a
  DSM, heuristics give an estimate from the polygon alone.

<p align="center">
<img src="https://raw.githubusercontent.com/gabrielkasmi/pypvroof/master/docs/assets/pipeline.png" width=900px alt="pypvroof pipeline: PV polygons, a service fetches the surface model under each polygon, Theil-Sen fits the roof plane(s), output characteristics with a status; without a surface model, heuristics from the polygon">
</p>

It also extracts **roof planes**: draw one polygon over a whole roof, and
`split=True` returns one row per roof plane, with its own outline, tilt,
azimuth and surface.

<p align="center">
<img src="https://raw.githubusercontent.com/gabrielkasmi/pypvroof/master/docs/assets/roof_planes.png" width=700px alt="A polygon drawn over the whole roof of the Halle de Crémieu (France) is multimodal; with split=True it is split into a south-facing plane (16°, 185°, 857 m²) and a north-facing plane (16°, 5°, 489 m²)">
</p>

**Try it** online on [Hugging Face Spaces](https://huggingface.co/spaces/gabrielkasmi/pypvroof):
draw a polygon on a roof anywhere in the covered countries and get its
characteristics on the fly, or upload a file of polygons. Locally:
`pip install -e ".[viz]" gradio && python app/app.py`.

## Methods

- **Tilt and azimuth, with a DSM:** a robust Theil-Sen fit of the roof
  plane(s) under the polygon. Polygons covering several roof planes are
  flagged `multimodal`, or split into one row per plane (`split=True`). Flat
  roofs (tilt under 5°) have no azimuth.
- **Without a DSM** (`service=None`): tilt imputed with a constant (30° by
  default), azimuth from the polygon's minimum rotated rectangle, on the side
  closest to south (axis only, can be wrong by 180°).
- **Installed capacity** (`capacity=`): panel surface (projected surface /
  cos(tilt)) times a coefficient, constant (1/6.5 kWp/m²) or calibrated on
  the BDPV registry shipped with the package (`linear`, `clustered`).

Azimuths are in degrees, **0 = north, clockwise** (90 = east, 180 = south).
Details in the [documentation](https://pypvroof.readthedocs.io/en/latest/methods/).

## Covered countries

<!-- --8<-- [start:services] -->
| Country / region | Service | Product | Resolution | CRS | Protocol | Licence |
|---|---|---|---|---|---|---|
| France | `fr-lidar` | IGN LiDAR HD | 0.5 m | EPSG:2154 | WMS-R | Etalab 2.0 |
| France | `fr-correl` | IGN MNS Correl (from aerial images, less precise) | 0.5 m | EPSG:2154 | WMS-R | Etalab 2.0 |
| Netherlands | `nl-ahn` | AHN | 0.5 m | EPSG:28992 | WCS 2.0.1 | CC0 |
| Belgium (Flanders) | `be-flanders` | DHMV II (2013-2015) | 1 m | EPSG:31370 | WCS 2.0.1 | Modellicentie gratis hergebruik |
| United Kingdom (England) | `uk-england` | Environment Agency LiDAR composite DSM | 1 m | EPSG:27700 | WCS 2.0.1 | OGL v3 |
| Germany (North Rhine-Westphalia) | `de-nw` | DOM1 | 1 m | EPSG:25832 | WCS 2.0.1 | dl-de/zero-2-0 |
| Germany (Mecklenburg-Vorpommern) | `de-mv` | DOM1 | 1 m | EPSG:25833 | WCS 2.0.1 | CC BY 4.0 |
| Poland | `pl` | GUGiK NMPT (slow, ~20 s per polygon) | 0.5 m | EPSG:2180 | WCS 1.0.0 | GUGiK |
| Norway | `no` | Nasjonal høydemodell DOM | 1 m | EPSG:25833 | WCS 1.0.0 | CC BY 4.0 |
| Switzerland | `ch-swisssurface3d` | swisstopo swissSURFACE3D | 0.5 m | EPSG:2056 | STAC + COG | swisstopo OGD |
| United States (Connecticut) | `us-ct` | CT ECO 2023 LiDAR, maximum surface height | 1 m | EPSG:6347 | ArcGIS ImageServer | public, USGS acknowledgement |
| Anywhere | path to a folder | your GeoTIFFs (pixel = elevation in metres) | any | any projected | local files | yours |
<!-- --8<-- [end:services] -->

Polygons can be given in any CRS. At 1 m, polygons under about 12 m² have too
few pixels to be measured. `pypvroof.available_services()` returns this table.

## Installation

```bash
pip install pypvroof
```

From source: `git clone https://github.com/gabrielkasmi/pypvroof.git && cd pypvroof && pip install -e ".[dev]"`. Python >= 3.10.

## Usage

Tilt and azimuth measured on a DSM, for a whole file:

```python
from pypvroof import characterize_roofs

out = characterize_roofs("detections.geojson", "fr-lidar", workers=8)
```

The input can be a GeoDataFrame, a GeoJSON, a parquet file, a list of shapely
polygons... The output is a GeoDataFrame with `tilt`, `azimuth`, `surface`, a
`status` (`ok`, `flat`, `multimodal`, `no_coverage`, `too_few_points`...) and
the service metadata (`meta_*`, e.g. the LiDAR acquisition date). No fallback
is applied: when a value cannot be measured, `status` says why and you choose
what to do (another service, the heuristics...).

With the installed capacity (column `installed_capacity`, kWp), and one row
per roof plane:

```python
out = characterize_roofs("detections.geojson", "fr-lidar", split=True, capacity="clustered")
```

Without a surface model, heuristics from the polygon alone (constant tilt,
azimuth from the polygon's rectangle, `status = "heuristic"`):

```python
out = characterize_roofs("detections.geojson", None, tilt=30, capacity="constant")
```

The capacity of any panel surface: `installed_capacity(surface, "clustered")`.

Visual check of a polygon (orthophoto and DSMs, `pip install "pypvroof[viz]"`):

```python
from pypvroof.viz import plot_polygon
fig = plot_polygon(polygon, services=("fr-lidar", "fr-correl"))
```

See the [documentation](https://pypvroof.readthedocs.io/) for all parameters, output columns and statuses.

## Contributing: add a service

Your country is not in the table? Most national LiDAR surface models are
published as an OGC WCS (or STAC + Cloud-Optimized GeoTIFFs, or, in the United
States, an ArcGIS ImageServer), and adding one
is usually a single entry in [`pypvroof/catalog.py`](https://github.com/gabrielkasmi/pypvroof/blob/master/pypvroof/catalog.py).
See [CONTRIBUTING.md](https://github.com/gabrielkasmi/pypvroof/blob/master/CONTRIBUTING.md) for the step-by-step guide, then open a
pull request.

## Citation

```
@article{tremenbert2023pypvroof,
  title={PyPVRoof: a Python package for extracting the characteristics of rooftop PV installations using remote sensing data},
  author={Tr{\'e}menbert, Yann and Kasmi, Gabriel and Dubus, Laurent and Saint-Drenan, Yves-Marie and Blanc, Philippe},
  journal={arXiv preprint arXiv:2309.07143},
  year={2023}
}
```

PyPVRoof expands the characteristics extraction module of [Kasmi et al. (2022)](https://arxiv.org/abs/2207.07466).

## License

MIT, see [LICENSE](https://github.com/gabrielkasmi/pypvroof/blob/master/LICENSE). The surface models belong to their producers and
are used under their licences (see the table above).
