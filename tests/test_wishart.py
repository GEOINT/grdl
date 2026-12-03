#!/usr/bin/env python
"""
Wishart regression tests and standalone synthetic packed-C2 demonstrations.

Includes metadata-aware SLC execution, formed matrices, packed storage,
non-finite input rejection, and Cholesky factorization/distance probes.
The standalone demonstrations exercise packed covariance storage; packed bands
must not be confused with a cube of raw scattering channels.
"""

import sys

import numpy as np
import pytest

from grdl.image_processing.filters.wishart import WishartFilter


@pytest.mark.parametrize("basis", ["C2", "T2", "C3", "T3"])
@pytest.mark.parametrize("axis_order", ["CYX", "YXC"])
def test_execute_slc_dispatch_and_matrix_metadata(basis, axis_order, monkeypatch):
    from grdl.image_processing.decomposition.pol_matrix import CoherencyMatrix, CovarianceMatrix
    from grdl.IO.models.base import ImageMetadata

    n_channels = 2 if basis.endswith("2") else 4
    rng = np.random.default_rng(42)
    cube = (
        rng.normal(size=(n_channels, 9, 11)) + 1j * rng.normal(size=(n_channels, 9, 11))
    ).astype(np.complex64)
    filtering = WishartFilter(kernel_size=3, enl=2, matrix_type=basis)
    constructor = CovarianceMatrix if basis.startswith("C") else CoherencyMatrix
    expected = filtering.filter_matrix(constructor(window_size=1).compute(cube))
    metadata = ImageMetadata(
        format="SAR",
        rows=9,
        cols=11,
        bands=n_channels,
        dtype="complex64",
        axis_order=axis_order,
    )
    source = cube if axis_order == "CYX" else np.moveaxis(cube, 0, -1)

    apply = filtering.apply

    def apply_channels(source, **kwargs):
        assert kwargs["input_kind"] == "channels"
        np.testing.assert_array_equal(source, cube)
        return apply(source, **kwargs)

    monkeypatch.setattr(filtering, "apply", apply_channels)
    actual, updated = filtering.execute(metadata, source)
    np.testing.assert_allclose(actual, expected)
    n = 2 if n_channels == 2 else 3
    assert actual.shape == (n, n, 9, 11)
    assert updated.axis_order == "CCYX" and updated.bands == n * n
    assert updated.channel_metadata[0].name == f"{basis}[0,0]"


def test_execute_preserves_formed_matrix_metadata():
    from grdl.image_processing.decomposition.pol_matrix import CoherencyMatrix
    from grdl.IO.models.base import ImageMetadata

    metadata = ImageMetadata(
        format="SAR",
        rows=9,
        cols=11,
        bands=4,
        dtype="complex64",
        axis_order="CYX",
    )
    cube = np.ones((4, 9, 11), dtype=np.complex64)
    matrix, matrix_metadata = CoherencyMatrix(window_size=1).execute(metadata, cube)
    filtering = WishartFilter(kernel_size=3, enl=2)
    actual, updated = filtering.execute(matrix_metadata, matrix)
    np.testing.assert_allclose(actual, filtering.filter_matrix(matrix))
    assert updated.channel_metadata == matrix_metadata.channel_metadata
    assert updated.axis_order == "CCYX" and updated.bands == 9


def test_execute_preserves_packed_band_api():
    from grdl.IO.models.base import ImageMetadata

    packed = np.zeros((4, 9, 11), dtype=np.float32)
    packed[0] = packed[3] = 1
    metadata = ImageMetadata(
        format="SAR",
        rows=9,
        cols=11,
        bands=4,
        dtype="float32",
        axis_order="CYX",
    )
    filtering = WishartFilter(kernel_size=3, enl=2)
    actual, updated = filtering.execute(metadata, packed)
    np.testing.assert_allclose(actual, filtering.apply(packed))
    assert actual.shape == packed.shape
    assert updated.axis_order == "CYX" and updated.bands == 4


@pytest.mark.parametrize(
    "basis,n_channels,axis_order,error",
    [
        ("auto", 4, "CYX", "explicit matrix_type"),
        ("T3", 2, "CYX", "requires 4"),
        ("T3", 4, "CCYX", "requires axis_order CYX or YXC"),
    ],
)
def test_execute_rejects_ambiguous_slc_inputs(basis, n_channels, axis_order, error):
    from grdl.exceptions import ValidationError
    from grdl.IO.models.base import ImageMetadata

    metadata = ImageMetadata(
        format="SAR",
        rows=9,
        cols=11,
        bands=n_channels,
        dtype="complex64",
        axis_order=axis_order,
    )
    with pytest.raises(ValidationError, match=error):
        WishartFilter(matrix_type=basis).execute(
            metadata,
            np.ones((n_channels, 9, 11), dtype=np.complex64),
        )


def test_execute_rejects_nonfinite_slc():
    from grdl.exceptions import ValidationError
    from grdl.IO.models.base import ImageMetadata

    metadata = ImageMetadata(
        format="SAR",
        rows=9,
        cols=11,
        bands=4,
        dtype="complex64",
        axis_order="CYX",
    )
    cube = np.ones((4, 9, 11), dtype=np.complex64)
    cube[0, 0, 0] = np.nan
    with pytest.raises(ValidationError, match="non-finite"):
        WishartFilter(matrix_type="T3").execute(metadata, cube)


def test_complex_slc_is_not_misinterpreted_as_packed_c2():
    from grdl.exceptions import ValidationError

    with pytest.raises(ValidationError, match="filter_channels"):
        WishartFilter().apply(np.ones((4, 9, 11), dtype=np.complex64))


def test_regularized_zero_and_rank_one_t3_have_finite_cholesky():
    batch = np.zeros((2, 3, 3), dtype=np.complex64)
    batch[1] = 1.0
    with np.errstate(all="raise"):
        factor = WishartFilter._batch_cholesky(batch)
    assert np.isfinite(factor).all()
    regularized = WishartFilter._regularise(batch)
    np.testing.assert_allclose(
        factor @ factor.swapaxes(-1, -2).conj(),
        regularized,
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize("dimension", [2, 3, 4])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("rank_one", [False, True])
def test_distance_identity_symmetry_and_scale_invariance(dimension, scale, rank_one):
    rng = np.random.default_rng(42)
    looks = 1 if rank_one else dimension + 2
    vectors = rng.normal(size=(2, dimension, looks)) + 1j * rng.normal(
        size=(2, dimension, looks)
    )
    matrices = vectors @ vectors.swapaxes(-1, -2).conj() / looks
    factors = WishartFilter._batch_cholesky(matrices)
    scaled_factors = WishartFilter._batch_cholesky(scale * matrices)
    forward = WishartFilter._batch_wishart_distance(factors[:1], factors[1:])
    reverse = WishartFilter._batch_wishart_distance(factors[1:], factors[:1])
    scaled = WishartFilter._batch_wishart_distance(scaled_factors[:1], scaled_factors[1:])
    identical = WishartFilter._batch_wishart_distance(scaled_factors, scaled_factors)
    np.testing.assert_allclose(identical, 0, atol=1e-10)
    np.testing.assert_allclose(forward, reverse, rtol=1e-10)
    np.testing.assert_allclose(forward, scaled, rtol=1e-8)
    assert np.all(forward >= 0)


@pytest.mark.parametrize("dimension", [2, 3, 4])
def test_distance_matches_regularized_trace_reference(dimension):
    rng = np.random.default_rng(81)
    samples = rng.normal(size=(2, dimension, dimension)) + 1j * rng.normal(
        size=(2, dimension, dimension)
    )
    matrices = samples @ samples.swapaxes(-1, -2).conj() + np.eye(dimension)
    factors = WishartFilter._batch_cholesky(matrices)
    regularized = WishartFilter._regularise(matrices)
    expected = (
        np.trace(np.linalg.solve(regularized[0], regularized[1])).real
        + np.trace(np.linalg.solve(regularized[1], regularized[0])).real
        - 2 * dimension
    )
    actual = WishartFilter._batch_wishart_distance(factors[:1], factors[1:])
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("dimension", [2, 3, 4])
def test_filter_is_scale_equivariant_and_preserves_dtype(dimension, dtype):
    matrix = np.broadcast_to(np.eye(dimension)[:, :, None, None], (dimension, dimension, 5, 5))
    matrix = matrix.astype(dtype).copy()
    matrix[:, :, 2, 2] *= 2
    filtering = WishartFilter(kernel_size=3)
    reference = filtering.apply(matrix)
    for scale in (1e-3, 1e3):
        actual = filtering.apply(matrix * scale)
        assert actual.dtype == matrix.dtype
        np.testing.assert_allclose(actual / scale, reference, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("dimension", [2, 3, 4])
def test_zero_and_collinear_samples_remain_finite_without_promising_hpd(dimension):
    filtering = WishartFilter(kernel_size=3)
    matrix = np.zeros((dimension, dimension, 5, 5), dtype=np.complex64)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        np.testing.assert_array_equal(filtering.apply(matrix), matrix)
        matrix[0, 0] = 1
        actual = filtering.apply(matrix)
    np.testing.assert_allclose(actual, matrix, atol=1e-7)
    assert np.all(np.linalg.matrix_rank(actual.transpose(2, 3, 0, 1)) == 1)


@pytest.mark.parametrize("defect", ["nonhermitian", "indefinite"])
def test_filter_rejects_invalid_matrix_physics(defect):
    from grdl.exceptions import ValidationError

    matrix = np.broadcast_to(np.eye(3)[:, :, None, None], (3, 3, 5, 5)).astype(complex).copy()
    if defect == "nonhermitian":
        matrix[0, 1, 2, 2] = 0.5j
    else:
        matrix[0, 0, 2, 2] = -1
    with pytest.raises(ValidationError, match="Hermitian|positive definite"):
        WishartFilter(kernel_size=3).apply(matrix)


def test_roundoff_hermitian_discrepancies_are_accepted():
    matrix = np.broadcast_to(np.eye(3)[:, :, None, None], (3, 3, 5, 5)).astype(np.complex64).copy()
    matrix[0, 1] = 1j * np.finfo(np.float32).eps
    actual = WishartFilter(kernel_size=3).apply(matrix)
    assert np.isfinite(actual).all()
    assert actual.dtype == matrix.dtype


def test_min_weight_sum_is_not_an_algorithm_parameter():
    import inspect

    assert "min_weight_sum" not in inspect.signature(WishartFilter).parameters
    filtering = WishartFilter(kernel_size=3)
    assert "min_weight_sum" not in filtering._resolve_params({})


def _wishart_reference(matrix, kernel_size=3, sigma_range=3.0):
    dimension, _, rows, cols = matrix.shape
    half = kernel_size // 2
    center = matrix.transpose(2, 3, 0, 1).reshape(-1, dimension, dimension)
    factors = WishartFilter._batch_cholesky(center)
    padded_factors = np.pad(
        factors.reshape(rows, cols, dimension, dimension),
        ((half, half), (half, half), (0, 0), (0, 0)), mode="reflect",
    )
    padded = np.pad(matrix, ((0, 0), (0, 0), (half, half), (half, half)), mode="reflect")
    distances = []
    neighbors = []
    for row_offset in range(kernel_size):
        for col_offset in range(kernel_size):
            neighbor_factor = padded_factors[
                row_offset:row_offset + rows, col_offset:col_offset + cols,
            ].reshape(-1, dimension, dimension)
            forward = np.linalg.solve(factors, neighbor_factor)
            reverse = np.linalg.solve(neighbor_factor, factors)
            distance = np.maximum(
                np.sum(np.abs(forward) ** 2, axis=(-2, -1))
                + np.sum(np.abs(reverse) ** 2, axis=(-2, -1)) - 2 * dimension, 0,
            )
            if row_offset == half and col_offset == half:
                distance[:] = 0
            distances.append(distance)
            neighbors.append(padded[
                :, :, row_offset:row_offset + rows, col_offset:col_offset + cols,
            ].transpose(2, 3, 0, 1).reshape(-1, dimension, dimension))
    distances = np.stack(distances)
    median = np.median(distances, axis=0)
    mad = np.median(np.abs(distances - median), axis=0)
    sigma = np.where(mad > 0, 1.4826 * mad, np.maximum(median, 1e-6))
    weights = np.where(
        distances <= median + sigma_range * sigma,
        np.exp(-distances / (sigma + 1e-10)), 0,
    )
    result = np.sum(weights[:, :, None, None] * np.stack(neighbors), axis=0)
    result /= weights.sum(axis=0)[:, None, None]
    result = result.reshape(rows, cols, dimension, dimension).transpose(2, 3, 0, 1)
    if not np.iscomplexobj(matrix):
        result = np.real(result)
    return result.astype(matrix.dtype)


@pytest.fixture(params=["numpy", "numba_serial", "numba_parallel"])
def wishart_backend(request, monkeypatch):
    from grdl.image_processing.filters import wishart

    if request.param == "numpy":
        monkeypatch.setattr(wishart, "_HAS_NUMBA", False)
        yield request.param
    else:
        if not wishart._HAS_NUMBA:
            pytest.skip("Numba is not installed")
        import numba

        threads = numba.get_num_threads()
        numba.set_num_threads(min(2, threads))
        monkeypatch.setattr(
            wishart, "_PARALLEL_MIN_PIXELS", 0 if request.param == "numba_parallel" else 10**9,
        )
        monkeypatch.setattr(wishart, "_PARALLEL_PIXELS_PER_THREAD", 0)
        try:
            yield request.param
        finally:
            numba.set_num_threads(threads)


@pytest.mark.parametrize("dimension", [2, 3, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("rank_one", [False, True])
def test_backends_match_general_solve_reference(wishart_backend, dimension, dtype, rank_one):
    rng = np.random.default_rng(312)
    looks = 1 if rank_one else dimension + 1
    samples = rng.normal(size=(dimension, looks, 7, 9)).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        samples += 1j * rng.normal(size=samples.shape).astype(dtype)
    matrix = np.einsum("ikxy,jkxy->ijxy", samples, samples.conj()) / looks
    matrix[:, :, 0] = 0
    actual = WishartFilter(kernel_size=3).apply(matrix)
    expected = _wishart_reference(matrix)
    tolerance = 2e-6 if np.dtype(dtype).itemsize <= 8 else 1e-9
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
    assert actual.dtype == matrix.dtype


@pytest.mark.parametrize("kernel_size", [3, 7])
def test_halo_cropped_tiles_match_monolithic_filter(wishart_backend, kernel_size):
    rng = np.random.default_rng(901)
    samples = rng.normal(size=(3, 4, 15, 17)) + 1j * rng.normal(size=(3, 4, 15, 17))
    matrix = np.einsum("ikxy,jkxy->ijxy", samples, samples.conj())
    filtering = WishartFilter(kernel_size=kernel_size)
    whole = filtering.apply(matrix)
    half_rows, half_cols = filtering.tile_halo
    for top, bottom, left, right in [(0, 6, 0, 7), (4, 10, 5, 12), (9, 15, 10, 17)]:
        row_start, row_stop = max(0, top - half_rows), min(15, bottom + half_rows)
        col_start, col_stop = max(0, left - half_cols), min(17, right + half_cols)
        tile = filtering.apply(matrix[:, :, row_start:row_stop, col_start:col_stop])
        core = tile[:, :, top - row_start:bottom - row_start, left - col_start:right - col_start]
        np.testing.assert_allclose(core, whole[:, :, top:bottom, left:right], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("shape", [(1, 1), (1, 4), (4, 1), (2, 3)])
def test_reflection_with_windows_larger_than_image(wishart_backend, shape):
    rng = np.random.default_rng(24)
    samples = rng.normal(size=(2, 3, *shape)) + 1j * rng.normal(size=(2, 3, *shape))
    matrix = np.einsum("ikxy,jkxy->ijxy", samples, samples.conj())
    actual = WishartFilter(kernel_size=7).apply(matrix)
    np.testing.assert_allclose(actual, _wishart_reference(matrix, 7), rtol=1e-10, atol=1e-10)


def test_numpy_distance_blocks_respect_memory_budget(monkeypatch):
    from grdl.image_processing.filters import wishart

    monkeypatch.setattr(wishart, "_HAS_NUMBA", False)
    monkeypatch.setattr(wishart, "_NUMPY_DISTANCE_BYTES", 8 * 9 * 5)
    batch_sizes = []
    distance = WishartFilter._batch_wishart_distance

    def record_distance(center_factor, neighbor_factor):
        batch_sizes.append(center_factor.shape[0])
        return distance(center_factor, neighbor_factor)

    monkeypatch.setattr(WishartFilter, "_batch_wishart_distance", staticmethod(record_distance))
    rng = np.random.default_rng(7)
    samples = rng.normal(size=(3, 4, 7, 9)) + 1j * rng.normal(size=(3, 4, 7, 9))
    matrix = np.einsum("ikxy,jkxy->ijxy", samples, samples.conj())
    actual = WishartFilter(kernel_size=3).apply(matrix)
    np.testing.assert_allclose(actual, _wishart_reference(matrix), rtol=1e-10, atol=1e-10)
    assert max(batch_sizes) <= 5
    assert len(batch_sizes) == 8 * 13


def test_nonfinite_distances_raise_on_every_backend(wishart_backend):
    from grdl.exceptions import ValidationError

    matrix = np.zeros((3, 3, 3, 3), dtype=np.complex128)
    matrix[:, :, 1, 1] = np.eye(3) * 1e300
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValidationError, match="distance must be finite"),
    ):
        WishartFilter(kernel_size=3).apply(matrix)


def test_wishart_filters_quad_slc_with_zero_border_as_t3():
    rng = np.random.default_rng(42)
    cube = (rng.normal(size=(4, 9, 11)) + 1j * rng.normal(size=(4, 9, 11))).astype(np.complex64)
    cube[2] = cube[1]
    cube[:, :2] = 0
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        filtered = WishartFilter(kernel_size=3, enl=2, matrix_type="T3").filter_channels(
            cube[0], cube[1], cube[2], cube[3], matrix_type="T3"
        )
    assert filtered.shape == (3, 3, 9, 11)
    assert filtered.dtype == np.complex64
    assert np.isfinite(filtered).all()
    np.testing.assert_allclose(filtered, filtered.swapaxes(0, 1).conj(), atol=1e-6)


def create_synthetic_c2_covmat(
    rows: int = 256, cols: int = 256, add_speckle: bool = True
) -> np.ndarray:
    """Create a synthetic C2 covariance matrix image.

    Parameters
    ----------
    rows : int
        Number of rows.
    cols : int
        Number of columns.
    add_speckle : bool
        Whether to average four complex Gaussian looks with the scene
        covariance, preserving positive semidefiniteness.

    Returns
    -------
    np.ndarray
        Synthetic C2 image with shape (4, rows, cols).
    """
    # Create a simple scene with different regions
    scene = np.zeros((rows, cols), dtype=np.float32)

    # Add regions with different backscatter
    scene[: rows // 2, : cols // 2] = 1.0  # Low backscatter
    scene[: rows // 2, cols // 2 :] = 3.0  # Medium backscatter
    scene[rows // 2 :, : cols // 2] = 5.0  # High backscatter
    scene[rows // 2 :, cols // 2 :] = 2.0  # Medium-low backscatter

    # Add smooth transitions (edges)
    scene = smooth_edges(scene, 20)

    # Create C2 matrix: [C11, C12_real, C12_imag, C22]
    c11 = scene.copy()
    c22 = scene * 0.8  # Different polarization response

    # Add correlation structure
    c12_real = np.sqrt(c11 * c22) * 0.3 * np.cos(2 * np.pi * np.arange(cols) / cols)[None, :]
    c12_imag = np.sqrt(c11 * c22) * 0.2 * np.sin(2 * np.pi * np.arange(rows) / rows)[:, None]

    # Stack into C2 format
    covmat = np.stack([c11, c12_real, c12_imag, c22], axis=0)

    if add_speckle:
        from grdl.image_processing.decomposition.pol_matrix import pack_matrix, unpack_matrix

        looks = 4
        rng = np.random.default_rng(42)
        covariance = unpack_matrix(covmat).transpose(2, 3, 0, 1)
        factor = np.linalg.cholesky(covariance)
        samples = (
            rng.normal(size=(rows, cols, 2, looks))
            + 1j * rng.normal(size=(rows, cols, 2, looks))
        ) / np.sqrt(2.0)
        # Sample correlated scattering vectors, not independent packed bands.
        scattering = factor @ samples
        covariance = scattering @ scattering.swapaxes(-1, -2).conj() / looks
        covmat = pack_matrix(covariance.transpose(2, 3, 0, 1))

    return covmat.astype(np.float32)


def smooth_edges(image: np.ndarray, width: int) -> np.ndarray:
    """Add smooth transitions at region boundaries.

    Parameters
    ----------
    image : np.ndarray
        Input image with sharp boundaries.
    width : int
        Width of the transition zone in pixels.

    Returns
    -------
    np.ndarray
        Image with smoothed edges.
    """
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(image, sigma=width / 3.0)


def compute_metrics(original: np.ndarray, filtered: np.ndarray) -> dict:
    """Compute quality metrics for filtered image.

    Parameters
    ----------
    original : np.ndarray
        Original covariance matrix image.
    filtered : np.ndarray
        Filtered covariance matrix image.

    Returns
    -------
    dict
        Dictionary of metrics.
    """
    # Use C11 (first band) as intensity proxy
    orig_int = original[0]
    filt_int = filtered[0]

    # Coefficient of variation (speckle index)
    orig_cv = np.std(orig_int) / (np.mean(orig_int) + 1e-10)
    filt_cv = np.std(filt_int) / (np.mean(filt_int) + 1e-10)

    # Edge preservation (correlation)
    correlation = np.corrcoef(orig_int.ravel(), filt_int.ravel())[0, 1]

    # Mean preservation
    orig_mean = np.mean(orig_int)
    filt_mean = np.mean(filt_int)
    mean_ratio = filt_mean / (orig_mean + 1e-10)

    return {
        "original_cv": orig_cv,
        "filtered_cv": filt_cv,
        "cv_reduction": (orig_cv - filt_cv) / (orig_cv + 1e-10),
        "correlation": correlation,
        "mean_ratio": mean_ratio,
    }


def test_c2_filtering():
    """Test C2 (dual-pol) filtering."""
    print("=" * 60)
    print("Testing WishartFilter with C2 (dual-pol) data")
    print("=" * 60)

    # Create synthetic C2 data
    print("\n1. Creating synthetic C2 covariance matrix image...")
    covmat = create_synthetic_c2_covmat(256, 256, add_speckle=True)
    print(f"   Shape: {covmat.shape}")
    print(f"   C11 range: [{covmat[0].min():.3f}, {covmat[0].max():.3f}]")
    print(f"   C22 range: [{covmat[3].min():.3f}, {covmat[3].max():.3f}]")

    # Apply Wishart filter with auto-detected matrix type
    print("\n2. Applying Wishart filter (auto-detect matrix type)...")
    filt = WishartFilter(kernel_size=7, enl=0.0, matrix_type="auto")
    filtered = filt.apply(covmat)
    print(f"   Output shape: {filtered.shape}")
    print(f"   Filtered C11 range: [{filtered[0].min():.3f}, {filtered[0].max():.3f}]")

    # Compute metrics
    print("\n3. Computing quality metrics...")
    metrics = compute_metrics(covmat, filtered)
    print(f"   Original CV (C11): {metrics['original_cv']:.4f}")
    print(f"   Filtered CV (C11): {metrics['filtered_cv']:.4f}")
    print(f"   CV reduction: {metrics['cv_reduction']*100:.1f}%")
    print(f"   Correlation: {metrics['correlation']:.4f}")
    print(f"   Mean preservation: {metrics['mean_ratio']:.4f}")

    # Verify output properties
    print("\n4. Verifying output properties...")
    assert filtered.shape == covmat.shape, "Output shape mismatch"
    assert np.all(np.isfinite(filtered)), "Output contains NaN or Inf"
    assert np.all(filtered[0] >= 0), "C11 should be non-negative"
    assert np.all(filtered[3] >= 0), "C22 should be non-negative"
    print("   ✓ All checks passed")

    return True


def test_explicit_matrix_types():
    """Test explicit matrix type specification."""
    print("\n" + "=" * 60)
    print("Testing explicit matrix type specification")
    print("=" * 60)

    # Test C2
    print("\n1. Testing with matrix_type='C2'...")
    covmat_c2 = create_synthetic_c2_covmat(128, 128, add_speckle=True)
    filt_c2 = WishartFilter(kernel_size=5, enl=4.0, matrix_type="C2")
    filtered_c2 = filt_c2.apply(covmat_c2)
    print(f"   Input shape: {covmat_c2.shape}, Output shape: {filtered_c2.shape}")
    assert filtered_c2.shape == covmat_c2.shape
    print("   ✓ C2 filtering successful")

    # Test with wrong matrix type (should raise error)
    print("\n2. Testing error handling with wrong matrix type...")
    try:
        filt_wrong = WishartFilter(kernel_size=5, matrix_type="C3")
        filt_wrong.apply(covmat_c2)  # Should fail - C2 has 4 bands, C3 expects 9
        print("   ✗ Expected error was not raised")
        return False
    except ValueError as e:
        print(f"   ✓ Expected error caught: {e}")

    return True


def test_edge_preservation():
    """Test edge preservation capabilities."""
    print("\n" + "=" * 60)
    print("Testing edge preservation")
    print("=" * 60)

    # Create data with sharp edges
    print("\n1. Creating scene with sharp edges...")
    rows, cols = 200, 200
    scene = np.ones((rows, cols), dtype=np.float32) * 2.0
    scene[rows // 3 : 2 * rows // 3, cols // 3 : 2 * cols // 3] = 10.0  # Bright square

    # Create C2 matrix
    c11 = scene.copy()
    c22 = scene * 0.9
    c12_real = np.zeros_like(scene)
    c12_imag = np.zeros_like(scene)

    # Add speckle
    for band in [c11, c22]:
        speckle = np.random.gamma(4.0, 0.25, size=band.shape)
        band *= speckle

    covmat = np.stack([c11, c12_real, c12_imag, c22], axis=0).astype(np.float32)

    # Apply filter with different sigma_range values
    print("\n2. Testing different sigma_range values...")
    for sigma_range in [1.0, 3.0, 5.0]:
        filt = WishartFilter(kernel_size=7, enl=4.0, sigma_range=sigma_range)
        filtered = filt.apply(covmat)
        metrics = compute_metrics(covmat, filtered)
        print(
            f"   sigma_range={sigma_range:.1f}: CV reduction={metrics['cv_reduction']*100:.1f}%, "
            f"correlation={metrics['correlation']:.3f}"
        )

    print("\n   ✓ Edge preservation test complete")
    return True


def main():
    """Run all tests."""
    print("\n")
    print("#" * 60)
    print("# WishartFilter Test Suite")
    print("#" * 60)

    try:
        # Run tests
        success = True
        success &= test_c2_filtering()
        success &= test_explicit_matrix_types()
        success &= test_edge_preservation()

        # Summary
        print("\n" + "=" * 60)
        if success:
            print("✓ All tests PASSED")
        else:
            print("✗ Some tests FAILED")
        print("=" * 60)
        print()

        return 0 if success else 1

    except Exception as e:
        print(f"\n✗ Test suite failed with exception: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
