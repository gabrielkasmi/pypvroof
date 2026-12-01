# -*- coding: utf-8 -*-
"""
Heuristics from the polygon alone, when no surface model is available.

- tilt: a constant (30° by default);
- azimuth: from the minimum rotated rectangle of the polygon, normal to its
  long side, on the side facing south (panels facing north are rare). It
  gives the axis of the installation only, and can be wrong by 180°. On
  squarish polygons (low `elongation`) the long side, hence the azimuth, is
  arbitrary: filter on `elongation` (e.g. >= 1.3).

Used by `characterize_roofs(polygons, service=None)`.
"""

import numpy as np
import shapely


def _angdiff(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def bbox_azimuth(geoms):
    """
    (azimuth, elongation) of each polygon, from its minimum rotated rectangle.

    `geoms` are shapely geometries in a projected (metric) CRS. The azimuth is
    in degrees, 0 = north, clockwise, in [90, 270]; the elongation is the long
    side over the short side of the rectangle. NaN for empty geometries.
    """
    geoms = np.asarray(geoms, dtype=object)
    az = np.full(len(geoms), np.nan)
    el = np.full(len(geoms), np.nan)
    if not len(geoms):
        return az, el
    with np.errstate(invalid="ignore", divide="ignore"):  # spurious on axis-aligned rectangles
        mrr = shapely.minimum_rotated_rectangle(geoms)
    for i, r in enumerate(mrr):
        if r is None or r.is_empty or r.geom_type != "Polygon":
            continue
        co = np.asarray(r.exterior.coords)
        if len(co) < 4:
            continue
        e1, e2 = co[1] - co[0], co[2] - co[1]
        l1, l2 = np.hypot(*e1), np.hypot(*e2)
        long_e = e1 if l1 >= l2 else e2
        bearing = np.degrees(np.arctan2(long_e[0], long_e[1])) % 180  # long axis
        n1 = (bearing + 90) % 360
        n2 = (n1 + 180) % 360
        az[i] = n1 if _angdiff(n1, 180) <= _angdiff(n2, 180) else n2
        el[i] = max(l1, l2) / max(min(l1, l2), 1e-9)
    return az, el
