# -*- coding: utf-8 -*-
"""
Installed capacity (kWp) of PV systems from their panel surface (m²).

    from pypvroof import installed_capacity
    installed_capacity(25.0)                        # 1/6.5 kWp/m²
    installed_capacity(out["surface"], "clustered")

The capacity is proportional to the panel surface (the projected surface
divided by the cosine of the tilt). The coefficient is either a constant, or
calibrated on a registry of installations with known surface and capacity:
the BDPV extract shipped with the package by default.

Methods:
  "constant"   one coefficient, `coefficient` (default 1/6.5 kWp/m²)
  "linear"     one coefficient, the mean kWp / m² of the registry
  "clustered"  one coefficient per surface class (`clusters` classes of equal
               size in the registry)
  a number     used as the coefficient (kWp/m²)
"""

from functools import lru_cache
from importlib import resources

import numpy as np
import pandas as pd

DEFAULT_COEFFICIENT = 1 / 6.5
METHODS = ("constant", "linear", "clustered")


@lru_cache(maxsize=1)
def registry():
    """The calibration registry shipped with the package (columns `surface`, `kWp`, ...)."""
    path = resources.files("pypvroof").joinpath("data", "bdappv-metadata.csv")
    with resources.as_file(path) as p:
        return pd.read_csv(p)


def _fit(data, method, clusters):
    """(upper bounds of the surface classes, coefficient of each class)."""
    if method == "linear":
        coef = (data["kWp"] / data["surface"]).replace([np.inf, -np.inf], np.nan)
        return np.array([np.inf]), np.array([np.nanmean(coef)])
    # clustered
    n = clusters - 1
    if n < 1:
        raise ValueError("clustered capacity needs at least 2 clusters")
    s = data["surface"].values
    bounds = [np.quantile(s, i / n) for i in range(1, n)] + [np.ceil(np.max(s))]
    ordered = data.sort_values("surface").reset_index(drop=True)
    coef = (ordered["kWp"] / ordered["surface"]).values
    k = len(ordered) // n
    coefs = [np.mean(coef[i * k:(i + 1) * k]) for i in range(n)]
    return np.array(bounds), np.array(coefs)


@lru_cache(maxsize=16)
def _fit_registry(method, clusters):
    return _fit(registry(), method, clusters)


def installed_capacity(surface, method="constant", *, coefficient=DEFAULT_COEFFICIENT,
                       clusters=4, data=None):
    """
    Installed capacity (kWp) from the panel surface (m²).

    Parameters
    ----------
    surface : float or array-like
        Panel surface in m² (`surface` column of `characterize_roofs`, i.e.
        corrected for the tilt). NaN gives NaN.
    method : str or float
        "constant", "linear", "clustered", or a coefficient in kWp/m².
    coefficient : float
        Coefficient of the "constant" method (kWp/m²).
    clusters : int
        Number of surface classes of the "clustered" method.
    data : DataFrame, optional
        Calibration registry with columns `surface` (m²) and `kWp`, for the
        "linear" and "clustered" methods (default: the BDPV extract shipped
        with the package).

    Returns
    -------
    float for a scalar input, numpy array otherwise.
    """
    scalar = np.ndim(surface) == 0
    s = np.asarray(surface, dtype=float)
    if not isinstance(method, str):
        coef = np.full(s.shape, float(method))
    elif method == "constant":
        coef = np.full(s.shape, float(coefficient))
    elif method in ("linear", "clustered"):
        bounds, coefs = _fit_registry(method, clusters) if data is None else _fit(data, method, clusters)
        # class i holds surfaces in (bounds[i-1], bounds[i]]; beyond the last bound: last class
        idx = np.minimum(np.searchsorted(bounds, s, side="left"), len(coefs) - 1)
        coef = coefs[idx]
    else:
        raise ValueError("unknown capacity method: {!r} (one of {} or a number)".format(method, METHODS))
    out = s * coef
    return float(out) if scalar else out
