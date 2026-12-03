"""
Complex Wishart Filter - Joint speckle filtering for polarimetric SAR data.

The Wishart filter smooths covariance or coherency matrix images from dual-pol
or quad-pol synthetic aperture radar (SAR) data while retaining edge structure
and inter-channel polarimetric information. Unlike scalar filters that process
intensity images or independent bands, it applies the same spatial weights to
all elements of the polarimetric matrix at each pixel.

The complex Wishart distribution is the multivariate generalization of the
gamma distribution for Hermitian positive-definite matrices. It provides a
statistical model for multilook sample covariance matrices of complex Gaussian
scattering vectors in homogeneous regions. Wishart-based matrix comparisons
therefore provide a measure of similarity for polarimetric SAR processing.

This implementation computes matrix distances over a local spatial window,
derives an adaptive threshold from their median and median absolute deviation,
and averages neighboring matrices with exponentially decaying weights. Neighbors
beyond the threshold receive zero weight. The distance is the symmetrized
Gaussian KL (Jeffreys) divergence of once-regularized matrices, evaluated using
Cholesky solves. The center always has unit weight. The retained enl argument
is informational and does not affect filtering.

Input Data Formats
------------------
Preformed C2/T2/C3/T3/C4/T4 matrices use canonical CCYX arrays with shape
(N, N, rows, cols), where N is 2, 3, or 4. A matrix_type descriptor validates
dimension but does not convert or establish the physical covariance/coherency
basis. Complex CYX scattering-channel cubes can be formed into C2/T2 or
reciprocal C3/T3 matrices by selecting input_kind='channels' and an explicit
matrix_type. C4/T4 formation from raw channels is not implemented.

Real packed CYX arrays with 4, 9, or 16 bands are also accepted at the storage
boundary. Each matrix row contributes its diagonal followed by real/imaginary
pairs for upper-triangle elements; C2/T2 order is [M11, Re(M12), Im(M12), M22].
Packed matrix elements must not be interpreted as raw scattering channels.

Channel formation, packed storage conversion, input validation, and execution
metadata are owned by the shared polarimetric filter contract. The kernel uses
the full matrix directly and preserves its floating/complex precision.

References
----------
[1] Lee, J.S., Grunes, M.R., Ainsworth, T.L., Du, L.J., Schuler, D.L., and Cloude, S.R.
    "Unsupervised classification using polarimetric decomposition and the complex
    Wishart classifier." IEEE Transactions on Geoscience and Remote Sensing, 1999.
[2] Vasile, G., Trouvé, E., Lee, J.S., and Buzuloiu, V. "Intensity-driven
    adaptive-neighborhood technique for polarimetric and interferometric SAR
    parameters estimation." IEEE Transactions on Geoscience and Remote Sensing, 2006.
[3] Conradsen, K., Nielsen, A.A., Skriver, H., and Schou, J. "A test statistic in
    the complex Wishart distribution and its application to change detection in
    polarimetric SAR data." IEEE Transactions on Geoscience and Remote Sensing, 2003.

Author
------
Jason Fritz, PhD
43161141+stryder-vtx@users.noreply.github.com

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.

Created
-------
2026-08-25

Modified
--------
2026-11-19
"""

import logging
import warnings
from importlib import import_module
from typing import Annotated, Any

import numpy as np

from grdl.exceptions import ValidationError
from grdl.image_processing.decomposition.pol_matrix import validate_matrix_type
from grdl.image_processing.filters.base import PolarimetricFilter
from grdl.image_processing.params import Desc, Range
from grdl.image_processing.versioning import processor_tags, processor_version
from grdl.vocabulary import ImageModality, ProcessorCategory

try:
    _numba: Any = import_module('numba')
    _HAS_NUMBA = True
except ImportError:
    _numba = None
    _HAS_NUMBA = False

logger = logging.getLogger(__name__)

_NUMPY_DISTANCE_BYTES = 8 * 1024 * 1024
_PARALLEL_MIN_PIXELS = 4096
_PARALLEL_PIXELS_PER_THREAD = 1024
_DISTANCE_ROUNDOFF = 64 * np.finfo(np.float64).eps


if _HAS_NUMBA:

    @_numba.njit(cache=True)
    def _wishart_distance_nb(
        center: np.ndarray, neighbor: np.ndarray,
        forward: np.ndarray, reverse: np.ndarray,
    ) -> float:
        """Evaluate one pair using reusable triangular-solve workspace."""
        dimension = center.shape[0]
        forward_sum = 0.0
        reverse_sum = 0.0
        for row in range(dimension):
            for column in range(row + 1):
                forward_value = neighbor[row, column]
                reverse_value = center[row, column]
                for inner in range(column, row):
                    forward_value -= center[row, inner] * forward[inner, column]
                    reverse_value -= neighbor[row, inner] * reverse[inner, column]
                forward_value /= center[row, row]
                reverse_value /= neighbor[row, row]
                forward[row, column] = forward_value
                reverse[row, column] = reverse_value
                forward_sum += abs(forward_value) ** 2
                reverse_sum += abs(reverse_value) ** 2
        trace_sum = forward_sum + reverse_sum
        distance = trace_sum - 2 * dimension
        tolerance = _DISTANCE_ROUNDOFF * max(trace_sum, 2 * dimension)
        if not np.isfinite(distance) or distance < -tolerance:
            return np.nan
        return max(distance, 0.0)

    @_numba.njit(cache=True)
    def _filter_wishart_rows_nb(
        padded: np.ndarray, factors: np.ndarray, kernel_size: int, sigma_range: float,
        start: int, stop: int, result: np.ndarray, valid: np.ndarray,
    ) -> None:
        """Fuse a row range using private, reusable window scratch buffers."""
        half = kernel_size // 2
        cols = padded.shape[1] - 2 * half
        dimension = padded.shape[2]
        count = kernel_size * kernel_size
        for row in range(start, stop):
            distances = np.empty(count, dtype=np.float64)
            deviations = np.empty(count, dtype=np.float64)
            forward = np.empty((dimension, dimension), dtype=np.complex128)
            reverse = np.empty((dimension, dimension), dtype=np.complex128)
            accumulated = np.empty((dimension, dimension), dtype=np.complex128)
            for col in range(cols):
                center_factor = factors[row + half, col + half]
                for row_offset in range(kernel_size):
                    for col_offset in range(kernel_size):
                        offset = row_offset * kernel_size + col_offset
                        if row_offset == half and col_offset == half:
                            distances[offset] = 0.0
                        else:
                            distance = _wishart_distance_nb(
                                center_factor, factors[row + row_offset, col + col_offset],
                                forward, reverse,
                            )
                            if not np.isfinite(distance):
                                valid[row] = False
                                distance = 0.0
                            distances[offset] = distance
                median = float(np.median(distances))
                for offset in range(count):
                    deviations[offset] = abs(distances[offset] - median)
                mad = float(np.median(deviations))
                sigma = 1.4826 * mad if mad > 0 else max(median, 1e-6)
                threshold = median + sigma_range * sigma
                weight_sum = 0.0
                accumulated[:, :] = 0.0
                for row_offset in range(kernel_size):
                    for col_offset in range(kernel_size):
                        distance = distances[row_offset * kernel_size + col_offset]
                        if distance > threshold:
                            continue
                        weight = np.exp(-distance / (sigma + 1e-10))
                        weight_sum += weight
                        for component_row in range(dimension):
                            for component_col in range(dimension):
                                accumulated[component_row, component_col] += weight * padded[
                                    row + row_offset, col + col_offset, component_row, component_col,
                                ]
                result[row, col] = accumulated / weight_sum

    @_numba.njit(parallel=True, cache=True)
    def _filter_wishart_nb(
        padded: np.ndarray, factors: np.ndarray, kernel_size: int, sigma_range: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filter independent rows in parallel with a distinct on-disk JIT cache."""
        half = kernel_size // 2
        rows, cols = padded.shape[0] - 2 * half, padded.shape[1] - 2 * half
        dimension = padded.shape[2]
        result = np.empty((rows, cols, dimension, dimension), dtype=np.complex128)
        valid = np.ones(rows, dtype=np.bool_)
        for row in _numba.prange(rows):
            _filter_wishart_rows_nb(
                padded, factors, kernel_size, sigma_range, row, row + 1, result, valid,
            )
        return result, valid

    @_numba.njit(cache=True)
    def _filter_wishart_serial_nb(
        padded: np.ndarray, factors: np.ndarray, kernel_size: int, sigma_range: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Avoid parallel scheduling overhead when filtering small tiles."""
        half = kernel_size // 2
        rows, cols = padded.shape[0] - 2 * half, padded.shape[1] - 2 * half
        dimension = padded.shape[2]
        result = np.empty((rows, cols, dimension, dimension), dtype=np.complex128)
        valid = np.ones(rows, dtype=np.bool_)
        _filter_wishart_rows_nb(
            padded, factors, kernel_size, sigma_range, 0, rows, result, valid,
        )
        return result, valid


@processor_version('2.0.2')
@processor_tags(category=ProcessorCategory.FILTERS, modalities=[ImageModality.SAR])
class WishartFilter(PolarimetricFilter):
    """Adaptive Wishart-distance averaging of C2/T2/C3/T3/C4/T4 matrices.

    Smooth neighboring covariance or coherency matrices according to their
    statistical similarity, applying common weights to every matrix element
    rather than filtering polarization channels independently. A local
    median/MAD distance threshold suppresses dissimilar neighbors to reduce
    smoothing across edges. Cholesky solves use trace-scaled regularization
    to accommodate singular or poorly conditioned positive-semidefinite inputs.

    Use ``apply(matrix)`` for a formed CCYX matrix or
    ``apply(cube, input_kind='channels', matrix_type='T3')`` for CYX SLC data.
    Only C2/T2 and reciprocal C3/T3 can be formed from raw channels. Matrix
    basis descriptors never trigger conversion of a preformed matrix.

    Parameters
    ----------
    kernel_size : int
        Odd spatial window size in [3, 31], default 7.
    enl : float
        Deprecated informational setting, default 0.0. It does not affect
        the weights, and zero does not request automatic ENL estimation.
    matrix_type : str
        Optional default input basis descriptor, not an algorithm parameter.
        ``'auto'`` leaves the basis unspecified for preformed/packed input.
        Raw channels require C2/T2/C3/T3, supplied here or to apply().
    sigma_range : float
        Multiplier for the robust distance spread in the adaptive threshold,
        in [0.5, 10], default 3. Smaller values exclude more dissimilar
        neighbors; larger values allow more spatial smoothing.

    Notes
    -----
    Legacy real packed CYX arrays remain supported at the input/output boundary.
    The filtering kernel always operates directly on a CCYX tensor.
    Construction and runtime overrides use the same Annotated constraints.
    ENL does not affect the weights or require a scene-wide estimation pass.
    Matrices must be Hermitian within dtype-scaled roundoff and positive
    definite after trace-scaled diagonal loading. Materially non-Hermitian or
    indefinite matrices raise ValidationError. Common nonnegative weights
    preserve positive semidefiniteness, but do not guarantee positive definite
    output: original, not diagonally loaded, matrices are averaged. In
    particular, collinear single-look samples can remain rank one. This is a
    pixel-similarity filter, not a patch-based Wishart likelihood-ratio test.
    Optional Numba acceleration (``grdl[polsar]``) fuses window distances,
    robust statistics, and averaging with row-local scratch buffers. Large
    tiles use parallel rows; small tiles avoid parallel launch overhead.
    Without Numba, NumPy processes bounded pixel blocks. Neither path stores
    kernel_size**2 distances for every image pixel. Compiled kernels are
    cached, but first use can incur JIT compilation latency.

    Examples
    --------
    >>> filtering = WishartFilter(kernel_size=3)
    >>> filtered = filtering.apply(t3, input_kind='matrix', matrix_type='T3')
    >>> filtered = filtering.apply(cube, input_kind='channels', matrix_type='T3')
    """

    _legacy_packed = True

    sigma_range: Annotated[
        float, Range(min=0.5, max=10.0), Desc('Adaptive similarity threshold'),
    ] = 3.0

    def __init__(
        self,
        kernel_size: int = 7,
        enl: float = 0.0,
        matrix_type: str = 'auto',
        sigma_range: float = 3.0,
    ) -> None:
        """Initialize an adaptive Wishart filter.

        Parameters
        ----------
        kernel_size : int
            Odd spatial window width and height. The supported range is
            3 through 31; the default is 7. A window of width ``k`` uses
            ``k**2`` neighbors for every output pixel.
        enl : float
            Deprecated informational equivalent number of looks. It is
            retained for compatibility but does not enter the distance,
            threshold, or weight equations. Nonzero values emit a
            ``DeprecationWarning``.
        matrix_type : str
            Default matrix basis descriptor. ``'auto'`` leaves the basis
            unspecified for preformed or packed matrices. Raw channels must
            explicitly select a supported C2/T2/C3/T3 basis.
        sigma_range : float
            Nonnegative multiplier for the robust distance spread in the
            adaptive threshold. The configured range is [0.5, 10.0].
        """
        self.kernel_size = kernel_size
        self.enl = enl
        self.matrix_type = validate_matrix_type(matrix_type)
        self.sigma_range = sigma_range
        self._resolve_params({})
        if enl != 0:
            warnings.warn(
                'Wishart enl is informational and deprecated; it does not affect filtering',
                DeprecationWarning, stacklevel=2,
            )

    @property
    def tile_halo(self) -> tuple[int, int]:
        """Wishart weights have finite support and require no global estimate."""
        return (self.kernel_size // 2, self.kernel_size // 2)

    def _filter_matrix(self, matrix: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        """Apply adaptive Wishart weighting directly to a CCYX tensor.

        Parameters
        ----------
        matrix : numpy.ndarray
            Matrix image with shape ``(n, n, rows, cols)``. The matrix is
            padded by reflection at the spatial boundary.
        params : dict[str, Any]
            Resolved filter parameters containing ``kernel_size`` and
            ``sigma_range``.

        Returns
        -------
        numpy.ndarray
            Filtered matrix image with the same shape and dtype as ``matrix``.

        Notes
        -----
        For each center matrix ``C`` and neighboring matrix ``N``, the
        symmetric distance ``D(C, N)`` is computed first. Let ``m`` be the
        median of the local distances and ``MAD`` their median absolute
        deviation. The robust spread and acceptance threshold are

        ``sigma = 1.4826 * MAD`` when ``MAD > 0``, otherwise
        ``sigma = max(m, 1e-6)``,

        ``threshold = m + sigma_range * sigma``.

        Accepted neighbors receive weight

        ``w = exp(-D / (sigma + 1e-10))`` when ``D <= threshold``;
        otherwise ``w = 0``.

        The output is the weighted matrix average

        ``S = sum(w * N) / sum(w)``.

        The center distance is exactly zero and its weight is one, so the
        denominator cannot vanish. The same weights apply to every matrix
        element. Regularization is only used for similarity calculations;
        averaging the original matrices does not guarantee full-rank output.
        """
        dimension, _, rows, cols = matrix.shape
        kernel_size = params['kernel_size']
        logger.info(
            'WishartFilter: processing %dx%d matrix image (%dx%d pixels) '
            'with kernel_size=%d, sigma_range=%g, dtype=%s',
            dimension, dimension, rows, cols, kernel_size,
            params['sigma_range'], matrix.dtype,
        )
        half = kernel_size // 2
        pixels = matrix.transpose(2, 3, 0, 1)
        center_factor = self._batch_cholesky(pixels.reshape(-1, dimension, dimension))
        padded_factors = np.pad(
            center_factor.reshape(rows, cols, dimension, dimension),
            ((half, half), (half, half), (0, 0), (0, 0)), mode='reflect',
        )
        padded = np.pad(
            np.ascontiguousarray(pixels, dtype=np.complex128),
            ((half, half), (half, half), (0, 0), (0, 0)), mode='reflect',
        )
        if _HAS_NUMBA:
            parallel_pixels = max(
                _PARALLEL_MIN_PIXELS, _PARALLEL_PIXELS_PER_THREAD * _numba.get_num_threads(),
            )
            kernel = (
                _filter_wishart_nb if rows * cols >= parallel_pixels
                else _filter_wishart_serial_nb
            )
            result, valid = kernel(padded, padded_factors, kernel_size, params['sigma_range'])
            if not np.all(valid):
                raise ValidationError('Wishart distance must be finite and nonnegative')
        else:
            result = self._filter_numpy(padded, padded_factors, kernel_size, params['sigma_range'])
        result = result.transpose(2, 3, 0, 1)
        if not np.iscomplexobj(matrix):
            result = np.real(result)
        return result.astype(matrix.dtype, copy=False)

    @staticmethod
    def _filter_numpy(
        padded: np.ndarray, factors: np.ndarray, kernel_size: int, sigma_range: float,
    ) -> np.ndarray:
        """Filter bounded pixel blocks without requiring optional Numba."""
        half = kernel_size // 2
        rows, cols = padded.shape[0] - 2 * half, padded.shape[1] - 2 * half
        dimension = padded.shape[2]
        stride = padded.shape[1]
        pixels = padded.reshape(-1, dimension, dimension)
        flat_factors = factors.reshape(-1, dimension, dimension)
        pixel_count = rows * cols
        block_size = max(1, _NUMPY_DISTANCE_BYTES // (8 * kernel_size * kernel_size))
        result = np.empty((pixel_count, dimension, dimension), dtype=np.complex128)
        for start in range(0, pixel_count, block_size):
            stop = min(start + block_size, pixel_count)
            indices = np.arange(start, stop)
            centers = (indices // cols + half) * stride + indices % cols + half
            center_factor = flat_factors[centers]
            distances = np.empty((kernel_size * kernel_size, stop - start), dtype=np.float64)
            for row_offset in range(kernel_size):
                for col_offset in range(kernel_size):
                    offset = row_offset * kernel_size + col_offset
                    if row_offset == half and col_offset == half:
                        distances[offset] = 0.0
                        continue
                    neighbors = centers + (row_offset - half) * stride + col_offset - half
                    distances[offset] = WishartFilter._batch_wishart_distance(
                        center_factor, flat_factors[neighbors],
                    )
            median = np.median(distances, axis=0)
            mad = np.median(np.abs(distances - median[np.newaxis, :]), axis=0)
            sigma = np.where(mad > 0, 1.4826 * mad, median.clip(min=1e-6))
            threshold = median + sigma_range * sigma
            weight_sum = np.zeros(stop - start, dtype=np.float64)
            accumulated = np.zeros((stop - start, dimension, dimension), dtype=np.complex128)
            for row_offset in range(kernel_size):
                for col_offset in range(kernel_size):
                    distance = distances[row_offset * kernel_size + col_offset]
                    weight = np.where(
                        distance > threshold, 0.0, np.exp(-distance / (sigma + 1e-10)),
                    )
                    neighbors = centers + (row_offset - half) * stride + col_offset - half
                    weight_sum += weight
                    accumulated += weight[:, np.newaxis, np.newaxis] * pixels[neighbors]
            result[start:stop] = accumulated / weight_sum[:, np.newaxis, np.newaxis]
        return result.reshape(rows, cols, dimension, dimension)

    @staticmethod
    def _regularise(batch: np.ndarray) -> np.ndarray:
        """Add trace-scaled Tikhonov regularisation to avoid singular matrices.

        Parameters
        ----------
        batch : numpy.ndarray
            Batch of square matrices with shape ``(..., n, n)``.

        Returns
        -------
        numpy.ndarray
            Complex128 matrices with a small diagonal term added.

        Notes
        -----
        Single-look coherency/covariance matrices are rank-1 and singular by
        construction. For each matrix ``M``, this adds

        ``M_reg = M + (1e-6 * max(real(trace(M)), 1e-10) / n) * I``.

        The trace scale keeps the perturbation relative to the matrix energy,
        while the lower bound prevents zero matrices from producing a zero
        regularizer. For positive-semidefinite input this makes eigenvalues
        positive while staying small relative to the matrix scale. It does
        not repair arbitrary indefinite matrices or load the filter output.
        """
        # Promote before loading so small diagonal terms survive for rank-one inputs.
        batch = batch.astype(np.complex128, copy=False)
        dimension = batch.shape[-1]
        trace = np.real(np.einsum('mii->m', batch)).clip(min=1e-10)
        scale = trace / dimension * 1e-6
        identity = np.eye(dimension, dtype=batch.dtype)
        return batch + scale[:, np.newaxis, np.newaxis] * identity[np.newaxis]

    @staticmethod
    def _batch_cholesky(batch: np.ndarray) -> np.ndarray:
        """Validate Hermitian input and factor each once-regularized matrix.

        Roundoff-sized Hermitian discrepancies are symmetrized for the
        distance calculation only. Diagonal loading permits PSD samples,
        including rank-one and zero matrices, but is not a general repair
        for indefinite input. A failed factorization raises ValidationError.
        """
        precision = np.finfo(np.real(batch).dtype).eps
        adjoint = batch.swapaxes(-1, -2).conj()
        magnitude = np.max(np.abs(batch), axis=(-2, -1))
        discrepancy = np.max(np.abs(batch - adjoint), axis=(-2, -1))
        if not np.isfinite(batch).all() or np.any(discrepancy > 32 * precision * magnitude):
            raise ValidationError('Wishart matrices must be finite and Hermitian')
        regularized = WishartFilter._regularise(batch)
        regularized = 0.5 * regularized + 0.5 * regularized.swapaxes(-1, -2).conj()
        try:
            return np.linalg.cholesky(regularized)
        except np.linalg.LinAlgError as error:
            raise ValidationError(
                'Wishart matrices must be positive definite after trace-scaled regularization'
            ) from error

    @staticmethod
    def _batch_wishart_distance(
        center_factor: np.ndarray,
        neighbor_factor: np.ndarray,
    ) -> np.ndarray:
        """Compute symmetrized Gaussian KL distance from Cholesky factors.

        Parameters
        ----------
        center_factor, neighbor_factor : numpy.ndarray
            Lower Cholesky factors of once-regularized HPD matrices, with
            shape ``(m, n, n)``. Factors are cached per pixel by the kernel.

        Returns
        -------
        numpy.ndarray
            One nonnegative distance per matrix pair.

        Notes
        -----
        For ``C = Lc @ Lc.H`` and ``N = Ln @ Ln.H``,

        ``D = ||solve(Lc, Ln)||_F**2 + ||solve(Ln, Lc)||_F**2 - 2*n``.

        This equals ``tr(inv(C) @ N) + tr(inv(N) @ C) - 2*n``; the
        log-determinants cancel. It is symmetric, vanishes at equality,
        and is invariant to common positive scaling above the regularizer's
        absolute trace floor. Only roundoff-sized negative values are clipped;
        materially negative or nonfinite distances raise ValidationError.
        """
        # Both factors and solutions are lower triangular; avoid general LU solves.
        forward = np.zeros_like(center_factor)
        reverse = np.zeros_like(neighbor_factor)
        for row in range(center_factor.shape[-1]):
            forward[:, row, :row + 1] = (
                neighbor_factor[:, row, :row + 1]
                - np.einsum(
                    'mi,mij->mj', center_factor[:, row, :row], forward[:, :row, :row + 1],
                )
            ) / center_factor[:, row, row, np.newaxis]
            reverse[:, row, :row + 1] = (
                center_factor[:, row, :row + 1]
                - np.einsum(
                    'mi,mij->mj', neighbor_factor[:, row, :row], reverse[:, :row, :row + 1],
                )
            ) / neighbor_factor[:, row, row, np.newaxis]
        trace_sum = (
            np.sum(np.abs(forward) ** 2, axis=(-2, -1))
            + np.sum(np.abs(reverse) ** 2, axis=(-2, -1))
        )
        dimension = center_factor.shape[-1]
        distance = trace_sum - 2 * dimension
        tolerance = _DISTANCE_ROUNDOFF * np.maximum(trace_sum, 2 * dimension)
        if not np.isfinite(distance).all() or np.any(distance < -tolerance):
            raise ValidationError('Wishart distance must be finite and nonnegative')
        return np.maximum(distance, 0.0)


__all__ = ['WishartFilter']
