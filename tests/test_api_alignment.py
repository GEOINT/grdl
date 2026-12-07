# -*- coding: utf-8 -*-
"""Tests for Wave 1 API alignment across grdl components, Pipeline, and catalog_builder."""

import warnings
import numpy as np
import pytest

from grdl.coregistration import (
    AffineCoRegistration,
    CoRegistration,
    FeatureMatchCoRegistration,
    ProjectiveCoRegistration,
)
from grdl.discovery.catalog_builder import build_catalog_data
from grdl.image_processing import ImageDetector, ImageProcessor, Pipeline
from grdl.image_processing.detection.models import DetectionSet
from grdl.image_processing.filters import GaussianFilter
from grdl.image_processing.sar.image_formation.base import ImageFormationAlgorithm
from grdl.vector.conversion import RasterToPoints, Rasterize


class _DummyDetector(ImageDetector):
    __processor_version__ = "1.0.0"

    @property
    def output_fields(self) -> tuple[str, ...]:
        return ("score",)

    def detect(self, source, geolocation=None, valid_mask=None, **kwargs):
        return DetectionSet(
            detections=[], detector_name="dummy", detector_version="1.0.0"
        )


class _DummyImageFormation(ImageFormationAlgorithm):
    __processor_version__ = "1.0.0"

    def form_image(self, signal: np.ndarray, geometry) -> np.ndarray:
        return signal.astype(np.complex64)

    def get_output_grid(self):
        return {}


def test_coregistration_inherits_image_processor_and_executes():
    fixed_pts = np.array([[10.0, 10.0], [10.0, 50.0], [50.0, 30.0]])
    moving_pts = np.array([[11.0, 11.0], [11.0, 51.0], [51.0, 31.0]])
    coreg = AffineCoRegistration(fixed_pts, moving_pts)

    assert isinstance(coreg, ImageProcessor)
    assert isinstance(coreg, CoRegistration)
    assert coreg.__kwarg_inputs__ == {"moving": "raster"}

    fixed = np.zeros((64, 64), dtype=np.float32)
    moving = np.ones((64, 64), dtype=np.float32)

    aligned, meta = coreg.execute(None, fixed, moving=moving)
    assert aligned.shape == (64, 64)
    assert meta is None

    # Fan-in dict style (as from DAGExecutor)
    aligned2, _ = coreg.execute(None, {"fixed": fixed, "moving": moving})
    assert aligned2.shape == (64, 64)


def test_image_formation_inherits_image_processor_and_executes():
    algo = _DummyImageFormation()
    assert isinstance(algo, ImageProcessor)
    sig = np.ones((8, 8), dtype=np.float32)
    out, _ = algo.execute(None, sig, geometry=None)
    assert out.dtype == np.complex64


def test_raster_vector_converters_inherit_image_processor():
    r2p = RasterToPoints(threshold=0.5)
    rast = Rasterize(burn_value=2.0)
    assert isinstance(r2p, ImageProcessor)
    assert isinstance(rast, ImageProcessor)

    arr = np.zeros((10, 10), dtype=np.float32)
    arr[3, 4] = 1.0
    fset, _ = r2p.execute(None, arr)
    assert len(fset) == 1

    out_arr, _ = rast.execute(None, fset, shape=(10, 10))
    assert out_arr.shape == (10, 10)


def test_pipeline_supports_mixed_image_processors_and_serialization():
    pipe = Pipeline([GaussianFilter(sigma=1.0), _DummyDetector()])
    assert len(pipe) == 2

    arr = np.ones((32, 32), dtype=np.float32)
    det_set = pipe.apply(arr)
    assert isinstance(det_set, DetectionSet)

    from grdl.IO.models.base import ImageMetadata
    meta = ImageMetadata(format="array", rows=32, cols=32, dtype="float32")
    det_set2, out_meta = pipe.execute(meta, arr)
    assert isinstance(det_set2, DetectionSet)
    assert out_meta is not None

    # Serializable transform-only pipeline round-trip
    tpipe = Pipeline([GaussianFilter(sigma=1.5), Pipeline([GaussianFilter(sigma=0.5)])])
    data = tpipe.to_dict()
    restored = Pipeline.from_dict(data)
    assert len(restored) == 2
    assert isinstance(restored.steps[1], Pipeline)
    assert restored.steps[0].sigma == 1.5


def test_gdm_deprecation_and_contrast_modalities():
    from grdl.contrast.density import GDM, MangisDensity
    from grdl.contrast.nrl import NRLStretch

    assert "EO" in [m.value for m in MangisDensity.__processor_tags__["modalities"]]
    assert "EO" in [m.value for m in NRLStretch.__processor_tags__["modalities"]]

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        gdm = GDM(graze_deg=30.0, slope_deg=0.0)
        assert any(issubclass(item.category, DeprecationWarning) for item in w)
        assert gdm.graze_deg == 30.0


def test_catalog_builder_discovers_coreg_and_converters():
    data = build_catalog_data("grdl", ignore_errors=True)
    by_name = {a["name"]: a for a in data["artifacts"]}

    assert by_name["AffineCoRegistration"]["processor_type"] == "coregistration"
    assert by_name["AffineCoRegistration"]["kwarg_inputs"] == {"moving": "raster"}
    assert by_name["ProjectiveCoRegistration"]["processor_type"] == "coregistration"
    assert by_name["FeatureMatchCoRegistration"]["processor_type"] == "coregistration"
    assert by_name["RasterToPoints"]["processor_type"] == "converter"
    assert by_name["Rasterize"]["processor_type"] == "converter"
    assert "GDM" not in by_name
