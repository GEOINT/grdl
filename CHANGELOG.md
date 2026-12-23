# Changelog

All notable changes to GRDL will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.9.0] - 2026-12-22

### Added

- **Modality packages**: `grdl-sar` provides SAR image formation, polarimetry,
  speckle filtering, CFAR detection, and sub-aperture processing. `grdl-eo`
  provides pan-sharpening, spectral indices, and EO filtering components.
  Both packages build on GRDL's shared processor APIs.
- **Federated catalogs**: Added shared catalog contracts, `FileSystemBlobStore`,
  and tools for generating `catalog.yaml` from processor metadata. Installed
  component packages can advertise their catalogs through `grdl.catalogs`
  entry points. See the [federated catalog guide](docs/federated_catalogs.md).
- **Conda packaging**: Added a core recipe and a build-only CI workflow.
- **NISAR source geometry**: Added `build_sicd_metadata_from_nisar()` to expose
  the original RSLC grid as SICD metadata without synthesizing a polarization
  channel. Compact-pol synthesis now shares the same geometry helpers.

### Changed

- **Core framework**: Moved modality-specific processors out of core while
  retaining shared I/O, metadata, geolocation, processor APIs, and generic
  filters. Aligned `ImageProcessor` contracts and expanded `Pipeline`
  serialization.
- **Import migration**: Install the relevant modality package and use
  `grdl_sar` or `grdl_eo` imports in new code. Supported legacy
  `grdl.image_processing` imports redirect to the installed package and emit
  a deprecation warning.

### Fixed
- **SIDD polynomial fitting**: Reject nonfinite coordinate samples and fitted
  coefficients.
- **SIDD 3.0 polarization**: Read direct or wrapped collection and product
  polarization elements in XML, and retain product polarizations in the sarpy
  reader.

## [0.8.1] - 2026-11-05

### Added

- **Shared polarization channel resolution**: Centralized polarization channel
  handling in `IO.models.polarization` for polarimetric processing and compact
  polarization synthesis.
- **Ndimage adapter design recommendation**: Documented a proposed
  runtime-configurable filter adapter with an approved operation registry,
  CPU/GPU mappings, parameter validation, spatial halo rules, user-provided
  kernels, and PolSAR matrix-smoothing constraints. This is a design document,
  not an implemented API.

### Changed

- **Polarimetric matrix formation**: C2/T2 element-only helpers and C2/T2/C3/T3
  builders now share target-vector and upper-triangle calculations. Builders
  preserve complex64/complex128 input precision, mixed inputs are promoted
  before multiplication, and diagonal elements have exactly zero imaginary
  part. CovarianceMatrix and CoherencyMatrix processor versions are 0.2.0.
- **Polarization conventions and precision**: StokesVector 0.2.0 and dual/compact
  helpers share canonical `S3 = -2 Im(C12)`. Compact algorithms explicitly adapt
  transmit handedness, preserving their component meanings at negative, zero,
  and positive ellipticity. Stokes and two-component DoP preserve float32/float64;
  valid zero-power DoP returns 0 as a numerical undefined-power policy. Stable
  normalization avoids squared-power underflow/overflow. Affected dual/compact
  processors are version 1.1.0; full-pol Barakat DoP remains separate.
- **Shared numerical APIs**: Module-level functions in `decomposition.pol_matrix`
  now have public names without leading underscores; callers and tests use the
  new names. Class-method names are unchanged.
- **Shared spatial averaging**: MeanFilter and polarimetric boxcars use
  `filters.linear.boxcar_mean`, preserving reflected complex filtering and
  Pauli's amplitude-before-mixing semantics. MeanFilter declares finite halo
  requirements except for wrap boundaries.
- **Gaussian tiling**: GaussianFilter declares a finite spatial halo based on
  `sigma` and `truncate`. Periodic `wrap` boundaries require global execution.
- **Matrix execution logging**: CovarianceMatrix and CoherencyMatrix channel,
  window, and output-shape diagnostics now log at DEBUG rather than INFO.

### Fixed

- **Complex-valued smoothing**: MeanFilter and GaussianFilter no longer cast
  complex inputs to real values on CPU or GPU. Filtering retains imaginary
  components and complex64/complex128 precision, with independent bandwise
  dispatch for multichannel inputs.
- **CUDA Stokes DoP**: GPU power normalization no longer passes the unsupported
  `where` keyword to CuPy division. Safe denominators and explicit masking retain
  zero-power behavior and device residency.
- **SICD antenna polarization**: Corrected position-helper calls, ECF-to-SEZ
  arguments and vector shapes, and antenna polynomial coefficient ordering.
  Dictionary and dataclass metadata now share required-field validation and
  processed/receive-channel polarization resolution.

### Tests

- Added compact handedness baseline, explicit C21, malformed-power, metadata,
  and CUDA Stokes/DoP regressions plus precision-matched polarimetric kernel
  benchmarks with traced peak allocations.
- Added complex multichannel filtering, independent SciPy Gaussian-reference,
  tile-halo, and matrix logging-level regressions.
- Completed synthetic antenna geometry fixtures and aligned Wishart execution
  tests with the shared channel-dispatch API. Added polynomial-order,
  dictionary/dataclass parity, and ECF-to-SEZ shape regressions.
- Full suite in `grdx` with benchmark timing disabled: **3,764 passed,
  53 skipped, 1 failed**. The remaining failure is
  `test_burst_reader_preserves_original_packet_indices` in the Sentinel-1
  Level-0 reader tests, outside this PolSAR cleanup.
- Scoped static checks: Black passes for 32 changed/related Python files;
  mypy passes for 20 source files with `--follow-imports=silent`. Ruff retains
  one unsuppressed `B024` finding on the common `ImageProcessor` abstract base.
  Repository-wide formatting, lint, and type-check debt remains deferred.

### Install

```bash
pip install grdl==0.8.1
pip install grdl[sar]==0.8.1
pip install grdl[all]==0.8.1
```

## [0.8.0] — 2026-10-30

### Added

- **SAR collection validation and preprocessing**: Added SAR collection
  validation, antenna-polarization handling, halo-aware tiling, stitching
  primitives, and the completed SAR Toolbox antenna-polarization port.
- **ECF-to-SEZ conversion** (`grdl.geolocation.ecf_sez`): Added the
  Earth-centered, Earth-fixed to south-east-zenith coordinate conversion
  used by geolocation workflows.
- **Polarization collection discovery**: Added deterministic SICD grouping,
  native-product collection reporting, validation problem records, and
  JSON-safe manifests for metadata-based discovery.
- **Shared polarimetric filtering contract**: Wishart, Refined Lee, and IDAN
  now share `PolarimetricFilter.apply()` and `.execute()` behavior. Filtering
  supports CCYX matrix input, explicit CYX scattering channels, packed
  Hermitian storage, reciprocal three-channel products, and quad-pol
  four-channel products, with runtime parameter overrides.

### Changed

- **Polarimetric layouts and metadata**: Execution boundaries normalize
  metadata-described YXC input to canonical CYX. Joint filtering requires an
  explicit representation and formation basis, and outputs use canonical
  layouts with richer matrix metadata.
- **Polarimetric API**: Direct bandwise `apply()` calls now require canonical
  CYX input. Use `nlook` for Refined Lee equivalent-look configuration.
  Legacy `filter_matrix()` and `filter_channels()` adapters remain available
  but emit deprecation warnings.
- **DEM geolocation**: DEM line-of-sight solving is more robust and
  configurable, and pixel-center indexing is now consistent across DTED,
  GeoTIFF, and tiled backends.

### Fixed

- **Optional dependencies**: Importing `compact_pol_synthesis` no longer
  requires `h5py` unless HDF5 functionality is used.
- **DEM sampling**: Corrected half-pixel errors across DTED, GeoTIFF, and
  tiled DEM backends.
- **Wishart stability**: Regularization calculations now use `complex128`,
  avoiding cofactor cancellation and determinant underflow for rank-one and
  zero matrices.

### Install

```bash
pip install grdl==0.8.0
pip install grdl[sar]==0.8.0
pip install grdl[all]==0.8.0
```

## [0.7.5] - 2026-09-09

### Added
- **Synthetic Data Generation Framework** (`grdl.synthetic`): Modular framework for generating synthetic imagery.
  - `GeometricShapeGenerator`: Produces geometry and material descriptors.
  - `GeometricEOInjector` & `GeometricSARInjector`: Inject 3D physical objects into raster chips based on modality.
  - Annotation Writers: Support for GeoJSON, COCO, and YOLO formats.
  - Registered components in `catalog.yaml`.

---

## [0.7.4] — 2026-09-04

### Added

- **SIDD 3.0 product output** (`grdl/IO/sar/sidd_builder.py`): New
  `build_sidd_metadata()` builds complete SIDD 3.0 metadata from an
  orthorectification output grid and the source SICD, populating every
  required section plus every optional one derivable from the source --
  ARP polynomial, collection geometry, resolution, polarization,
  TimeCOAPoly, radiometric calibration and error statistics.  The
  projection is exact rather than fitted: `ENUGrid` and `RotatedENUGrid`
  become a `PlaneProjection`, `GeographicGrid` a `GeographicProjection`,
  and any other grid a fitted `PolynomialProjection`.  Helpers
  `infer_pixel_type()` and `to_display_samples()` convert a normalized
  `[0, 1]` stretch to the pixel type's integer range.  Exported from
  `grdl.IO.sar`.

- **`OrthoResult.save_sidd()`**: Go from an ortho result to a SIDD NITF
  in one call, taking geolocation and source metadata from the
  orthorectifier.

- **Expanded SICD metadata extraction**: Wider typed `SICDMetadata`
  surface and reader coverage, so more of the collection is reachable
  without going back to the raw backend object.  This is what lets the
  SIDD builder fill the SAR sections from the source collect.

### Performance

- **Polynomial evaluation** (`grdl/IO/models/common.py`): `Poly1D` and
  `Poly2D` evaluate by in-place Horner instead of `np.polyval`, which
  allocated a fresh full-size array per coefficient.  That churn
  profiled at **41% of the entire orthorectification mapping**.  The
  replacement is **5.4x faster** on a 1 Mpx array and bit-identical.
  Reducing allocator traffic also lifted thread scaling: the R/Rdot
  mapping had been stuck near 6 effective cores of 32 and now reaches
  12-14, cutting a strip from 2.56s to 1.63s.

### Fixed

- **SIDD polarization** (`sidd_builder.py`): Bare SICD tokens `OTHER`
  and `UNKNOWN` now map to themselves on transmit and receive.  They
  were dropped, and since `ExploitationFeatures/Product` requires a
  `Polarization` before `North`, the omission emitted `North` into the
  slot the schema reserves for `Polarization` -- so every product built
  from a SICD reporting those tokens failed schema validation.

- **Chip DEM assignment** (`grdl/geolocation/chip.py`):
  `ChipGeolocation.elevation` delegated reads to the parent but pinned
  assignments to the chip, so a DEM attached to a chip never reached the
  projection engine and terrain was silently ignored.  Assignment now
  delegates in the same direction reads already did.

- **Source/geolocation frame mismatch** (`grdl/image_processing/ortho`):
  Handing a chip to a full-image geolocation no longer returns a silent
  all-nodata grid that reads as "no coverage".  `_check_source_shape()`
  raises `ValueError` instead.

- **`OrthoBuilder.estimate()`** now reports the path `run()` will
  actually take.  It passed the raw `tile_size` while `run()`
  substitutes `AUTO_TILE_SIZE` past `AUTO_TILE_THRESHOLD_PX`, so a
  441 Mpx grid was reported as untiled at 29.46 GiB against an actual
  tiled peak of 3.26 GiB -- an order of magnitude over, failing any
  caller that gates on the estimate.  Both now resolve through
  `_effective_tile_size()`.

### Changed

- **`orthorectify_point_roi()` fills with 0.0** instead of NaN, matching
  `orthorectify`, `OrthoBuilder` and `Orthorectifier.apply`.  Every
  ortho entry point now fills the same way, so a result can go straight
  into an integer product without a separate NaN pass.  Pass
  `float('nan')` to keep uncovered pixels distinguishable from genuine
  zero-return samples.

### Install

```bash
pip install grdl==0.7.4
pip install grdl[sar]==0.7.4     # SICD/SIDD I/O (sarpy, sarkit)
pip install grdl[all]==0.7.4
```

---

## [0.7.3] — 2026-08-25

### Added

- **`gen_quicklooks`** (`grdl/discovery`): New batch SICD PNG quicklook
  generator with two multilook modes.  **Spatial-domain** (default) uses
  block-average intensity with no FFT and minimal memory.
  **Frequency-domain** (``--freq-multilook``) uses ``MultilookDecomposition``
  sub-aperture FFT with GPU acceleration and automatic CPU fallback on OOM.
  Applies Mangis density remap (``grdl.contrast.MangisDensity``) for improved
  SAR contrast matching GRDK display.  Three CUDA OOM mitigation strategies:
  GPU cache clearing between files, automatic CPU retry on OOM, and
  low-memory spatial mode.  Includes byte-order fix for big-endian SICD data
  on little-endian hosts.  CLI: ``python -m grdl.discovery.gen_quicklooks``.
  API: ``QuicklookGenerator`` class exported from ``grdl.discovery``.

- **Flexible channel selection** for all polarimetric decomposition
  ``to_rgb()`` methods.  Added ``channels`` parameter (``Optional[List[str]]``)
  to 19 decomposition classes for custom RGB channel mapping.  Refactored
  power-decomposition classes (``m_chi_cp``, ``m_delta_cp``, ``model_free_dp``,
  ``s_omega_cp``) to use shared ``_build_power_rgb()`` helper.  Added
  per-component rendering logic to ``Pauli``, ``Shannon``, ``Neumann``,
  ``Praks``, ``H/A/alpha`` (FP and DP), and ``ScatteringPowerDP``.  Updated
  abstract base class signatures in ``base.py`` and ``compact_pol_base.py``.
  Grayscale classes (``dop``, ``dprbi``, ``dprsi``) accept ``channels`` for
  API uniformity but always output grayscale.

### Fixed

- **``gen_quicklooks``** CLI: ``--freq-multilook`` is no longer mutually
  exclusive with ``--backend`` and ``--no-gpu``, allowing users to specify
  backend when using frequency-domain multilook (e.g.,
  ``--freq-multilook --backend torch``).

---

## [0.6.2] — 2026-06-25

### Added

- **Robust MAD normalization** (`grdl/data_prep`): `Normalizer` gains a
  ``'mad'`` method -- robust z-score ``(x - median) / (1.4826 * MAD)`` where
  ``MAD = median(|x - median(x)|)``. Outlier-resistant (50%% breakdown point);
  the ``1.4826`` consistency constant is exported as
  `grdl.data_prep.MAD_TO_STD`.
- `compute_image_statistics(..., mad=True)` and `Normalizer.fit_streaming`
  (for ``method='mad'``) compute the streaming median and MAD over a full
  image. The MAD is taken about the median, so it adds one deviation pass
  (non-negative single-pass float32 histogram) on top of the median pass.
- `StatsResult` gains `median` and `mad` fields and a `mad_std` property
  (``1.4826 * mad``). Both stay ``nan`` unless ``mad=True`` was requested; the
  internal median percentile is not leaked into ``percentiles``.

### Changed

- **Sub-aperture FFT backend** (`grdl/image_processing/sar/sublook.py`):
  `SublookDecomposition` now selects a multi-tier 1-D FFT backend, preferred
  ``torch`` > ``scipy`` (multithreaded, ``workers=-1``) > ``numpy``. For numpy
  input on a multicore CPU this makes the multithreaded `scipy.fft` the default
  (~17x faster 1-D FFT than single-threaded `numpy.fft`); results are
  bit-identical. Sub-look extraction also reuses one spectral buffer and clears
  only the band per look instead of allocating a full-size array per look.

### Removed

- **CPHD PVP-offset repair** (`grdl/IO/sar/cphd.py`): dropped the
  `_repair_pvp_offsets_sarkit` workaround (and its call in `CPHDReader`) along
  with `tests/test_io_cphd_pvp_offset.py`.

---

## [0.6.1] — 2026-06-17

### Added

- **Reader factory** (`grdl/IO/__init__.py`): `_READER_REGISTRY` — a 20-entry
  module-level dict mapping case-insensitive format keys (e.g. `'sicd'`,
  `'geotiff'`, `'sentinel1-slc'`) to `(module_path, ClassName)` tuples for
  lazy loading, mirroring the existing `_WRITER_REGISTRY`.
- `get_reader(format, filepath)` — symmetric counterpart to `get_writer`.
  Normalizes the key, lazy-imports the module, and raises a clean `ImportError`
  pointing to `requirements-optional.txt` when an optional dependency is absent.
- `list_reader_formats()` — returns `sorted(_READER_REGISTRY.keys())` for
  runtime enumeration of all registered reader formats.
- `register_reader(format, module_path, class_name, overwrite=False)` and
  `register_writer(...)` — runtime registration of custom readers/writers
  into the factory (keys normalized to lowercase-hyphen; `ValueError` on
  conflict unless `overwrite=True`).
- `_READER_EXTENSION_MAP` — 14-extension map (`.tif`, `.nitf`, `.h5`, `.jp2`,
  etc.) to registry keys, used by `open_reader()`.
- `open_reader(filepath)` — new primary auto-detect entry point, replacing
  `open_image()`. Extension → `get_reader()` fast path; captures `ImportError`
  into `_missing_lib_msg` and falls through to `open_any()`. Emits a
  `UserWarning` naming the missing package when a GDAL or
  `InvasiveProbeReader` fallback is used.
- `ImageReader._enforce_2d: bool = False` — class attribute; SAR readers that
  return single-channel data override this to `True`.
- `ImageReader._assert_2d(data, context, strict)` — static method that
  validates or squeezes an array to `(rows, cols)`. In strict mode, raises
  `ValueError` naming the reader class and method when a singleton band axis
  is present (e.g. `(1, R, C)`), catching backend shape regressions at the
  earliest possible point.

### Changed

- `open_any()` (`grdl/IO/generic.py`): accumulates `ImportError` and
  `DependencyError` messages from every skipped specialized reader into
  `_import_failures: List[str]`. Emits a consolidated `UserWarning` listing
  all missing libraries with bullet points before degrading to
  `GDALFallbackReader` (Phase 3) and again before `InvasiveProbeReader`
  (Phase 5), giving users an actionable path to resolve environment issues.
- `SICDReader`, `CPHDReader`, `CRSDReader`: set `_enforce_2d = True` and
  wrap the return paths of `read_chip()` and `read_full()` in
  `self._assert_2d(data, context, strict=self._enforce_2d)`, guaranteeing
  `(rows, cols)` output for all single-pol reads.
- `PolarFormatAlgorithm` / `PolarGrid`: default `scene_sizing` changed from
  `'toa'` to `'full'` — output grids are now sized to the data-unambiguous
  full-scene extent (FX swath in range, pulse-Nyquist in azimuth) instead of
  the receive-window grazing-angle heuristic, fixing ~50% cross-range
  cropping on space-based spotlight CPHDs. `'toa'` remains available.
- `IO.gmti`: consolidated `cphd_steering` onto the validated GMTI
  steering-matrix algorithm (`build_steering_matrix_from_cphd_metadata`),
  SRP-relative polynomial convention.

### Deprecated

- `open_image(filepath)` — replaced by `open_reader(filepath)`. `open_image`
  now emits a `DeprecationWarning` and delegates to `open_reader`. Will be
  removed in a future major release.

---

## [0.6.0] — 2026-06-09

### Added

- **Heterogeneous multi-image NITF support** in `EONITFReader`. Segments
  are grouped by compatible imaging characteristics (bands, dtype,
  ICHIPB `SCALE_FACTOR`, IMAG magnification, ICAT); the primary imagery
  group is auto-discovered (full resolution → geolocated → largest) and
  unified into one full-image grid. Mixed-segment files (overviews,
  cloud masks, support images) no longer raise `ValueError` at load.
  - New placement authority chain per group: ICHIPB chip→full affine →
    ILOC/IALVL attachment chain into the common coordinate system
    (MIL-STD-2500C) → sequential row stacking fallback (warns).
  - TRE aggregation, RPC extraction, and full-image dims are scoped to
    the primary group so `RSMGeolocation.from_reader()` /
    `RPCGeolocation.from_reader()` and `read_chip()` share the primary
    full-image coordinate space.
  - New `ImageGroupInfo` model and `EONITFMetadata.image_groups`;
    `ImageSegmentInfo` gains `group_id`, `is_primary`, `bands`,
    `dtype`, `iid1`, `icat`, `irep`, `imag`, `idlvl`, `ialvl`,
    `iloc_row`, `iloc_col`, and `placement`. Non-primary segments stay
    readable via `image_index` pinning.
- **EO NITF reader build-out** — coverage of the full STDI-0002 /
  MIL-STD-2500C permutation space plus read-path accelerations:
  - **TRE-overflow DES**: `load_xml_tres` walks `xml:DES` so TREs
    overflowed into a `TRE_OVERFLOW` Data Extension Segment (large RSM
    payloads) parse identically to subheader TREs.
  - **RSM error model**: RSMPIA, RSMDCA/RSMDCB, RSMECA/RSMECB,
    RSMAPA/RSMAPB parsing (`grdl.IO.models.rsm_error`,
    `grdl.IO.eo._tre_rsm_error`); `AccuracyInfo` now prefers rigorous
    CE90/LE90 derived from RSM error covariance over CSEXRA/USE00A.
  - **Corner-fallback geolocation**: `CornerGeolocation`
    (`grdl.geolocation.eo.corner`) from CSCRNA → BLOCKA → IGEOLO
    (ICORDS G/C/D/N/S/U incl. full MGRS decode);
    `create_geolocation()` now always returns a model for a NITF with
    any corner source. New `CSCRNAMetadata` + CSCRNA parsers.
  - **Band + airborne TREs**: BANDSB/BANDSA (`grdl.IO.models.eo_band`)
    feed `band_names`/`wavelengths`; SENSRB, MENSRB, MENSRA, ACFTB
    (`grdl.IO.models.eo_airborne`) for airborne EO.
  - **Pixel-domain support**: `read_mask()` (NITF pad-pixel / block
    masks, gap-aware in unified mode), `get_lut()` (IREP=LU color
    tables), `normalize_abpp()` (true ABPP bit-depth scaling).
  - **Chip-out writer**: `grdl.IO.eo.write_chip()` writes a NITF chip
    carrying composed ICHIPB + RPC00B + serialized RSMIDA/RSMPCA so
    chips geolocate identically to the parent.
  - **NITF dispatch in `open_any()`**: sniffs SICD/SIDD XML DES and
    routes SAR NITFs to `SICDReader`/`SIDDReader`, EO NITFs to
    `EONITFReader`.
  - **Remote NITFs**: `EONITFReader` accepts `https://`, `s3://`, and
    `/vsi*` URIs (GDAL range reads); `ReadConfig.gdal_env` +
    `apply_gdal_env()` for GDAL tuning.

### Performance

- **Decimated reads**: `read_chip(..., decimation=N)` served from
  matching IMAG overview segment groups, GDAL `out_shape` (embedded
  overviews / J2K resolution levels), or full-resolution read + slice
  fallback.
- **Parallel segment stitching**: unified multi-segment chips fan
  per-segment windows across the `ReadConfig` thread pool.
- **Parallel segment opening**: multi-image discovery opens + parses
  all subdatasets concurrently; unreadable segments are skipped with a
  warning instead of failing the file.
- **Nested DTED archive discovery**: `DTEDElevation` finds tiles in
  nested layouts (resolution subdirectories, per-longitude folders)
  via bbox-driven candidate paths; without a bbox a recursive scan
  discovers tiles at any depth. `open_elevation` routes both layouts.
- **DEM query deduplication**: repeat quantized coordinates within one
  DEM-cache query collapse to a single sample, bounding query count by
  distinct DEM cells during the R/Rdot vertical-step search.
- **Explicit DEM kwargs on `from_reader`**: every Geolocation factory
  (SICD, SIDD, GCP, NISAR, Sentinel-1, Affine, RPC, RSM) now takes
  `dem_path`, `geoid_path`, and `interpolation` explicitly instead of
  `**kwargs` pass-through.

### Changed

- **Single-pass percentiles in streaming statistics.** `StreamingStats`
  gains a `'float32'` histogram spacing (now the default) that bins values
  by the top bits of their IEEE-754 total-order key — a fixed,
  data-independent geometry with ~0.55% relative bin width at 65536 bins,
  needing no data-range pass. `compute_image_statistics` /
  `Normalizer.fit_streaming` (`hist_spacing='auto'`) now compute
  percentiles in the same pass as the exact moments: the image is read
  (and any process pool spun up) once instead of twice. Explicit
  `'log'`/`'linear'` spacing keeps the previous two-pass behavior.
- **Tile-local valid-data masks.** `'metadata'`/`'both'` masking
  rasterizes the valid-data polygon per tile instead of materializing a
  full-image boolean mask per worker (rows × cols bytes each on large
  imagery), and tiles wholly outside the polygon's bounding box are
  skipped without reading. Pixels exactly on the polygon outline may
  differ from the full-image rasterization by sub-pixel rounding where
  edges cross tile windows (~1e-5 of valid pixels on a 43-vertex
  Umbra polygon; interior fill is exact).

### Fixed

- **`'nonzero_finite'`/`'both'` masking now tests raw pixel values**,
  before the value transform. Previously zero-fill pixels passed the
  nonzero test under `transform='decibel'` (floored to -200 dB instead of
  0) and skewed the statistics.
- **Histogram binning no longer promotes float32 tiles to float64.** The
  log-spacing floor used `np.finfo(np.float64).tiny`, silently promoting
  the whole tile (~3x slower `log10`, double the memory bandwidth); the
  floor now matches the tile's dtype. `_decibel` likewise stays in the
  magnitude's native float dtype.

## [0.5.0] — 2026-04-26

### Added

- **New top-level `grdl.contrast` module** for display-time dynamic range
  adjustment across SAR / EO / MSI / PAN / HSI imagery. Full port of
  `sarpy.visualization.remap` plus generic stretches.
  - SAR (sarpy ports): `MangisDensity`, `Brighter`, `Darker`,
    `HighContrast`, `GDM`, `PEDF`, `NRLStretch`, `LogStretch`
  - Generic: `LinearStretch`, `GammaCorrection`, `SigmoidStretch`,
    `HistogramEqualization`, `CLAHE`
  - Re-exports from `image_processing.intensity`: `PercentileStretch`,
    `ToDecibels`
  - `auto_select(metadata)` modality-driven dispatcher (SAR → `Brighter`,
    EO NITF → `gamma`, MSI/unknown → `percentile`)
  - Helper utilities: `clip_cast`, `linear_map`, `nan_safe_stats`
  - All operators are `ImageTransform` subclasses with
    `@processor_version` / `@processor_tags` metadata; output is
    `float32` in `[0, 1]`; cross-tile consistency via per-call kwargs
    (`data_mean=`, `min_value=`/`max_value=`, `stats=`)
- **`orthorectify_point_roi()` + `PointRoiResult`** in
  `grdl.image_processing.ortho` — single-call helper for flat-plane ENU
  orthorectification centered on a lat/lon or pixel point. Auto-detects
  geolocation from any GRDL reader; samples a DEM at the center for
  flat-plane terrain; handles complex SAR via `complex_mode='magnitude'`
  or `'complex'`.
- **Lanczos-3 interpolation** in `Orthorectifier`. Use
  `interpolation='lanczos'` (maps to numba backend order 5). Keeps
  detail under both up-sampling and down-sampling.
- **SIDD dispatch** in `compute_output_resolution`. Resolves native
  pixel spacing from `measurement.plane_projection`,
  `cylindrical_projection`, exploitation-features product resolution,
  or `geographic_projection`.
- **Contrast-aware example**: `grdl/example/ortho/point_roi_ortho.py` +
  YAML config. Runs on any GRDL-supported format; auto-selects a
  display contrast from the reader's metadata.
- **Doc pages**: `grdl/contrast/README.md`, `grdl/contrast/ARCHITECTURE.md`,
  `grdl/image_processing/README.md`, `grdl/vector/README.md`.

### Changed

- `_build_elevation_model` / `open_elevation` now correctly **fall back
  to `ConstantElevation`** when a DEM directory contains no usable
  tiles. Previously returned an empty `DTEDElevation` (silent failure).
- Expanded `SIDDReader` and metadata coverage (parsing breadth +
  stacked typed metadata).
- Tiled GeoTIFF DEM and geoid backend refactor for clearer geoid
  handling.

### Test surface

- 65 new contrast tests + updated elevation tests
- Total: **2,212 passing** (+~280 over v0.4.3)
- Numerical regression tests against `sarpy.visualization.remap` for
  `LogStretch`, `MangisDensity`, `NRLStretch`

### Install

```bash
pip install grdl==0.5.0
pip install grdl[contrast]==0.5.0    # for CLAHE (scikit-image)
pip install grdl[all]==0.5.0
```

---

## [0.4.3] — 2026-04-19

- Bump version

## [0.4.2] — 2026-04-19

- Scrub personal email from `pyproject.toml` authors

## Earlier

See `git log` for the full history. Earlier releases predate this
changelog and are documented in commit messages.
