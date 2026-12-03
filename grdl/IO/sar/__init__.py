# -*- coding: utf-8 -*-
"""
SAR Readers - Synthetic Aperture Radar format readers.

Provides readers for NGA SAR standards (SICD, CPHD, CRSD, SIDD), ESA
BIOMASS products, Sentinel-1 IW SLC, and a convenience ``open_sar()``
auto-detection function.  Uses sarkit as the primary backend for NGA
formats with sarpy as fallback for SICD and CPHD.

Dependencies
------------
sarkit (primary) or sarpy (fallback)
rasterio (for BIOMASS, Sentinel-1, and GeoTIFF fallback)

Author
------
Duane Smalley, PhD
170194430+DDSmalls@users.noreply.github.com

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.

Created
-------
2026-02-09

Modified
--------
2026-05-27
"""

# Standard library
from pathlib import Path
from typing import Union

# SAR readers and writers
from grdl.IO.sar.sicd import SICDReader
from grdl.IO.sar.sicd_writer import SICDWriter
from grdl.IO.sar.cphd import CPHDReader
from grdl.IO.sar.crsd import CRSDReader
from grdl.IO.sar.sidd import SIDDReader
from grdl.IO.sar.sidd_writer import SIDDWriter
from grdl.IO.sar.sidd_builder import (
    build_sidd_metadata,
    infer_pixel_type,
    to_display_samples,
)

# Sentinel-1
from grdl.IO.sar.sentinel1_slc import Sentinel1SLCReader
from grdl.IO.sar.sentinel1_l0 import (
    ReaderConfig as S1L0ReaderConfig,
    Sentinel1L0Reader,
    open_safe_product,
)

# TerraSAR-X / TanDEM-X
from grdl.IO.sar.terrasar import TerraSARReader, open_terrasar

# BIOMASS
from grdl.IO.sar.biomass import BIOMASSL1Reader, open_biomass

# NISAR
from grdl.IO.sar.nisar import NISARReader, open_nisar
from grdl.IO.models.nisar import build_sicd_metadata_from_nisar
from grdl.IO.sar.compact_pol_synthesis import (
    convert_quad_pol_to_compact,
    synthesize_compact_pol,
    write_compact_pol_sicd,
    write_compact_pol_c2_h5,
)
from grdl.IO.sar.compact_pol_c2 import (
    CompactPolC2H5Reader,
    open_compact_pol_c2,
    is_compact_pol_c2_h5,
)

# SICD Collection (multi-polarization)
from grdl.IO.sar.sicd_collection import SICDCollectionReader, open_sicd_collection
from grdl.IO.sar.collection_validation import (
    CollectionIssue, CollectionReport, CollectionValidationError,
    ReciprocityError, ReciprocityResult, SICDPolarization, check_reciprocity,
    check_reciprocity_reader, classify_polarizations, parse_tx_rcv,
    sicd_polarization, validate_collection, validate_sicd_collection,
)

# Metadata models
from grdl.IO.models import (
    SICDMetadata, SIDDMetadata, BIOMASSMetadata, Sentinel1SLCMetadata,
    Sentinel1L0Metadata, TerraSARMetadata, NISARMetadata,
)

# Base class (for return type)
from grdl.IO.base import ImageReader

# Backend detection flags
from grdl.IO.sar._backend import _HAS_SARKIT, _HAS_SARPY


def open_sar(filepath: Union[str, Path]) -> ImageReader:
    """Auto-detect SAR format and return appropriate reader.

    Tries NGA formats (SICD, CPHD, CRSD, SIDD) first, then falls
    back to GeoTIFFReader for SAR GRD products.

    Parameters
    ----------
    filepath : str or Path
        Path to SAR file.

    Returns
    -------
    ImageReader
        Appropriate SAR reader instance.

    Raises
    ------
    ValueError
        If format cannot be determined or is unsupported.

    Examples
    --------
    >>> reader = open_sar('image.nitf')
    >>> print(f"Format: {reader.metadata['format']}")
    >>> chip = reader.read_chip(0, 1000, 0, 1000)
    >>> reader.close()
    """
    filepath = Path(filepath)

    # Try SICD (NITF container with complex SAR)
    if _HAS_SARKIT or _HAS_SARPY:
        try:
            return SICDReader(filepath)
        except (ValueError, ImportError, Exception):
            pass

        # Try CPHD
        try:
            return CPHDReader(filepath)
        except (ValueError, ImportError, Exception):
            pass

    # Try CRSD (sarkit-only)
    if _HAS_SARKIT:
        try:
            return CRSDReader(filepath)
        except (ValueError, ImportError, Exception):
            pass

    # Try SIDD (sarkit preferred, sarpy fallback)
    if _HAS_SARKIT or _HAS_SARPY:
        try:
            return SIDDReader(filepath)
        except (ValueError, ImportError, Exception):
            pass

    # Try Sentinel-1 SAFE — dispatch between L0 (RAW) and L1 (SLC)
    # by product identifier in the directory name.
    if filepath.is_dir() and (
        filepath.suffix.upper() == '.SAFE'
        or (filepath / 'manifest.safe').exists()
    ):
        name_upper = filepath.name.upper()
        if 'RAW' in name_upper:
            try:
                return Sentinel1L0Reader(filepath)
            except (ValueError, ImportError, Exception):
                pass
        try:
            return Sentinel1SLCReader(filepath)
        except (ValueError, ImportError, Exception):
            pass

    # Try TerraSAR-X / TanDEM-X
    # Check directory name prefix, or look for TSX1_SAR/TDX1_SAR XML inside
    if filepath.is_dir():
        name_upper = filepath.name.upper()
        is_tsx = name_upper.startswith(('TSX1_', 'TDX1_'))
        if not is_tsx:
            is_tsx = any(
                f.name.upper().startswith(('TSX1_SAR', 'TDX1_SAR'))
                for f in filepath.iterdir()
                if f.is_file() and f.suffix.lower() == '.xml'
            )
        if is_tsx:
            try:
                return TerraSARReader(filepath)
            except (ValueError, ImportError, Exception):
                pass

    # Try Compact-Pol C2 HDF5 before NISAR (both are .h5)
    if filepath.suffix.lower() in ('.h5', '.hdf5'):
        if is_compact_pol_c2_h5(filepath):
            return CompactPolC2H5Reader(filepath)

    # Try NISAR HDF5
    if filepath.suffix.lower() in ('.h5', '.hdf5'):
        try:
            return NISARReader(filepath)
        except (ValueError, ImportError, Exception):
            pass

    # Try GeoTIFF fallback (SAR GRD products)
    if filepath.suffix.lower() in ('.tif', '.tiff'):
        try:
            from grdl.IO.geotiff import GeoTIFFReader
            return GeoTIFFReader(filepath)
        except (ValueError, ImportError, Exception):
            pass

    raise ValueError(
        f"Could not determine SAR format for {filepath}. "
        "Ensure file is valid SICD, CPHD, CRSD, SIDD, Sentinel-1 SAFE, "
        "TerraSAR-X/TanDEM-X, NISAR, or GeoTIFF format and required "
        "libraries (sarkit, sarpy, rasterio, h5py) are installed."
    )


__all__ = [
    # NGA SAR formats
    'SICDReader',
    'SICDWriter',
    'CPHDReader',
    'CRSDReader',
    'SIDDReader',
    'SIDDWriter',
    'build_sidd_metadata',
    'infer_pixel_type',
    'to_display_samples',
    # Sentinel-1
    'Sentinel1SLCReader',
    'Sentinel1L0Reader',
    'SICDCollectionReader',
    'CollectionIssue',
    'CollectionReport',
    'CollectionValidationError',
    'ReciprocityError',
    'ReciprocityResult',
    'SICDPolarization',
    'check_reciprocity',
    'check_reciprocity_reader',
    'classify_polarizations',
    'parse_tx_rcv',
    'sicd_polarization',
    'validate_collection',
    'validate_sicd_collection',
    'S1L0ReaderConfig',
    'open_safe_product',
    # TerraSAR-X / TanDEM-X
    'TerraSARReader',
    'TerraSARMetadata',
    'open_terrasar',
    # BIOMASS
    'BIOMASSL1Reader',
    # NISAR
    'NISARReader',
    'NISARMetadata',
    # Metadata models
    'SICDMetadata',
    'SIDDMetadata',
    'BIOMASSMetadata',
    'Sentinel1SLCMetadata',
    'Sentinel1L0Metadata',
    # Convenience functions
    'open_sar',
    'open_sicd_collection',
    'open_biomass',
    'open_nisar',
    'build_sicd_metadata_from_nisar',
    'convert_quad_pol_to_compact',
    'synthesize_compact_pol',
    'write_compact_pol_sicd',
    'write_compact_pol_c2_h5',
    'CompactPolC2H5Reader',
    'open_compact_pol_c2',
    'is_compact_pol_c2_h5',
]
