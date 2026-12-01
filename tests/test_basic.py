"""
Basic tests for pypvroof: package API, installed capacity.
"""
import math

import numpy as np
import pytest

import pypvroof
from pypvroof import installed_capacity
from pypvroof.capacity import registry


def test_public_api():
    for name in ("characterize_roofs", "installed_capacity", "available_services", "TheilSenParams"):
        assert hasattr(pypvroof, name)
    assert not hasattr(pypvroof, "MetadataExtraction")


def test_constant_capacity():
    assert installed_capacity(13.0) == pytest.approx(2.0)
    assert installed_capacity(10.0, 0.2) == pytest.approx(2.0)
    assert installed_capacity(10.0, coefficient=0.1) == pytest.approx(1.0)
    assert math.isnan(installed_capacity(float("nan")))


def test_registry_capacity():
    s = np.array([5.0, 20.0, 50.0, 1000.0])
    lin = installed_capacity(s, "linear")
    assert np.allclose(lin / s, lin[0] / s[0])  # one coefficient
    clu = installed_capacity(s, "clustered")
    assert clu.shape == s.shape and np.all(np.isfinite(clu))
    assert len(set(np.round(clu / s, 6))) > 1  # one coefficient per surface class
    # custom calibration data
    data = registry().assign(kWp=lambda d: d.surface * 0.25)
    assert np.allclose(installed_capacity(s, "linear", data=data), s * 0.25)
    assert np.allclose(installed_capacity(s, "clustered", data=data), s * 0.25)


def test_unknown_capacity_method():
    with pytest.raises(ValueError):
        installed_capacity(10.0, "lut")
