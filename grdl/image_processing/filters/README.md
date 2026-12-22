# Core Spatial Filters

Import general-purpose filters from `grdl.image_processing.filters`. For
modality-specific processing, see the
[GRDL-SAR filter guide](https://github.com/GEOINT/grdl-sar/blob/main/grdl_sar/filters/README.md)
for speckle, phase, and joint polarimetric filtering, and the
[GRDL-EO README](https://github.com/GEOINT/grdl-eo/blob/main/README.md)
for optical and multispectral processing. The generic edge and sharpening
filters listed below live in GRDL; GRDL-EO also re-exports them for compatibility.

## Array Conventions

Core filters process single images (`YX`) or multiband images (`CYX`), applying
the same operation independently to each band. Direct `apply()` calls expect
these layouts. Use `execute(metadata, source)` for a labelled channel-last
(`YXC`) image; bandwise execution restores that layout in the result.

GeoTIFF, GDAL fallback, and HDF5 readers label full multiband datasets `CYX`;
single selected bands are returned as 2D arrays. HDF5 assumes stored `CYX` for
3D datasets. Reader metadata describes the full dataset, so adjust it when
reading a subset of bands or a spatial chip. These readers' `get_shape()`
methods still report legacy `(rows, cols, bands)` tuples for multiband data;
use the returned array's `.shape` for its actual layout.

## Independent Image Filtering

```python
import numpy as np
from grdl.image_processing.filters import GaussianFilter, MeanFilter

rng = np.random.default_rng(42)
image = rng.random((15, 17)).astype(np.float32)
cube = rng.random((3, 15, 17)).astype(np.float32)

mean = MeanFilter(kernel_size=3)
smoothed = mean.apply(image)
bands = mean.apply(cube, kernel_size=5)  # Overrides this call only.
blurred = GaussianFilter(sigma=2.0).apply(image)
```

| Filters | Purpose | Declared tile halo |
|---|---|---|
| `MeanFilter` | Uniform boxcar smoothing | `kernel_size // 2`; global for `wrap` |
| `GaussianFilter` | Gaussian smoothing | `int(truncate * sigma + 0.5)`; global for `wrap` |
| `MedianFilter`, `MinFilter`, `MaxFilter` | Local rank statistics | No finite halo declared |
| `StdDevFilter` | Local standard deviation | No finite halo declared |
| `SobelFilter`, `LaplacianFilter` | Gradient and second-derivative edge detection | No finite halo declared |
| `UnsharpMaskFilter`, `HighPassFilter` | Sharpening and high-frequency detail extraction | No finite halo declared |

Mean and Gaussian support real and complex inputs on NumPy and CuPy. They
retain complex input precision and return `float32` for real inputs other
than `float64`, which stays `float64`. Use real inputs for the other filters;
bandwise dispatch does not guarantee dtype preservation or complex support.

## Shared Spatial Mean

`grdl.image_processing.filters.linear.boxcar_mean(source, window_size, mode='reflect')`
preserves floating-point precision and NumPy/CuPy residency. A window size of
one returns the input without copying; do not mutate the result if the input
must stay unchanged.

## Parameters and Tiling

Constructor settings are reusable defaults. `apply()` keyword overrides
affect only the current call. `tile_halo` describes instance settings, so
plan tiles using the effective parameters when overriding them. For a finite
halo, read real neighboring pixels and crop the result back to the tile core.
`wrap` needs the opposite image edge and is treated as a global operation.
