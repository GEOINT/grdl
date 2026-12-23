"""Compact-pol synthesis from quad-pol SAR data.

Reads any quad-pol product supported by GRDL (NISAR, BIOMASS, 4-channel SICD,
TerraSAR-X, etc.) and writes:

- Two SICD NITF files (``{stem}_rh.nitf``, ``{stem}_rv.nitf``) for the
  synthesized RH and RV receive channels, readable by :class:`SICDCollectionReader`.
- One HDF5 covariance matrix file (``{stem}_c2.h5``) in PolSARpro C2 format,
  readable by :class:`CompactPolC2H5Reader` and all GRDL compact-pol decomposers.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path
from typing import Any

import numpy as np

try:
    import h5py

    _HAS_H5PY = True
except ImportError:
    _HAS_H5PY = False

from contextlib import suppress

from grdl.exceptions import DependencyError
from grdl.IO.base import ImageReader
from grdl.IO.generic import open_any
from grdl.IO.models._nisar_geometry import (
    _build_nisar_sicd_sections, _collect_duration_from_source,
    _collect_start_from_source, _side_of_track_from_source,
)
from grdl.IO.models.common import RowCol
from grdl.IO.models.nisar import NISARMetadata, _processed_frequency_range
from grdl.IO.models.polarization import channel_axis, resolve_quad_pol_mapping
from grdl.IO.models.sicd import (
    SICDSCPCOA,
    SICDCollectionInfo,
    SICDCollectionMetadata,
    SICDFullImage,
    SICDImageData,
    SICDMetadata,
    SICDRadarCollection,
    SICDRcvChannel,
    SICDTimeline,
)
from grdl.IO.sar.nisar import NISARReader
from grdl.IO.sar.sicd_writer import SICDWriter

logger = logging.getLogger(__name__)
# Sarpy logs a spurious error when CollectionInfo lacks full geometry for NGA naming.
_sarpy_naming_logger = logging.getLogger("sarpy.io.complex.naming.utils")

# SICD polarization strings per NGA.STND.0024-2_1.0.0
_TX_POL = {"R": "RHC", "L": "LHC"}
_TX_RCV_POL = {
    "R": {"H": "RHC:H", "V": "RHC:V"},
    "L": {"H": "LHC:H", "V": "LHC:V"},
}


# ---------------------------------------------------------------------------
# Source reading
# ---------------------------------------------------------------------------


def _is_nisar_h5(path: Path) -> bool:
    """Return True if path is a NISAR HDF5 product."""
    if path.suffix.lower() not in {".h5", ".hdf5"}:
        return False
    if not _HAS_H5PY:
        raise DependencyError(
            "h5py is required to read HDF5 inputs. " "Install with: pip install h5py"
        )
    try:
        with h5py.File(path, "r") as f:
            science = f.get("science")
            return science is not None and ("LSAR" in science or "SSAR" in science)
    except Exception:
        return False


def _read_source_cube(
    input_path: Path,
    frequency: str | None,
) -> tuple[np.ndarray, object]:
    """Read a quad-pol data cube using the most specific available reader.

    Supports any quad-pol source readable by GRDL: NISAR, BIOMASS,
    4-channel SICD, Sentinel-1, TerraSAR-X, or GeoTIFF.  The returned cube
    must contain at least four co-registered complex channels (HH/HV/VH/VV).
    """
    reader: ImageReader | None = None

    if _is_nisar_h5(input_path):
        try:
            reader = NISARReader(input_path, frequency=frequency, polarizations="all")
        except Exception as exc:
            logger.warning("NISARReader failed (%s); falling back to open_any()", exc)

    if reader is None:
        reader = open_any(input_path)

    with reader:
        cube = np.asarray(reader.read_full())
        metadata = reader.metadata
    return cube, metadata


# ---------------------------------------------------------------------------
# Channel mapping and extraction
# ---------------------------------------------------------------------------


def _channel_map_from_metadata(metadata: object) -> dict[str, int]:
    """Resolve a complete exact quad-pol descriptor mapping, without fallback."""
    channel_metadata = getattr(metadata, "channel_metadata", None)
    if not channel_metadata:
        return {}
    return resolve_quad_pol_mapping(len(channel_metadata), metadata)


def _extract_quad_pol(
    cube: np.ndarray,
    metadata: object,
    hh_band: int | None,
    hv_band: int | None,
    vh_band: int | None,
    vv_band: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    axis = channel_axis(cube.shape, metadata)
    byx = cube if axis == 0 else np.moveaxis(cube, -1, 0)
    mapping = resolve_quad_pol_mapping(
        byx.shape[0],
        metadata,
        {"HH": hh_band, "HV": hv_band, "VH": vh_band, "VV": vv_band},
    )

    return (
        byx[mapping["HH"]],
        byx[mapping["HV"]],
        byx[mapping["VH"]],
        byx[mapping["VV"]],
        {k: mapping[k] for k in ("HH", "HV", "VH", "VV")},
    )


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


def synthesize_compact_pol(
    s_hh: np.ndarray,
    s_hv: np.ndarray,
    s_vh: np.ndarray,
    s_vv: np.ndarray,
    transmit: str = "R",
) -> dict[str, np.ndarray]:
    """Synthesize compact-pol channels and C2 covariance from quad-pol S-matrix.

    Input must be quad-pol (HH/HV/VH/VV); all channels must share the same shape.

    Parameters
    ----------
    s_hh, s_hv, s_vh, s_vv : np.ndarray
        Complex quad-pol channels.
    transmit : {'R', 'L'}
        Circular transmit handedness.

    Returns
    -------
    dict with keys ``'RH'``, ``'RV'`` (complex64) and
    ``'C11'``, ``'C12_real'``, ``'C12_imag'``, ``'C22'`` (float32).
    """
    tx = transmit.upper()
    if tx not in {"R", "L"}:
        raise ValueError(f"transmit must be 'R' or 'L', got {transmit!r}")
    for arr in (s_hv, s_vh, s_vv):
        if arr.shape != s_hh.shape:
            raise ValueError("All quad-pol channels must have the same shape")

    inv_sqrt2 = np.float32(1.0 / np.sqrt(2.0))
    if tx == "R":
        s_rh = inv_sqrt2 * (s_hh - 1j * s_hv)
        s_rv = inv_sqrt2 * (s_vh - 1j * s_vv)
    else:
        s_rh = inv_sqrt2 * (s_hh + 1j * s_hv)
        s_rv = inv_sqrt2 * (s_vh + 1j * s_vv)

    c12 = s_rh * np.conj(s_rv)
    return {
        "RH": np.asarray(s_rh, dtype=np.complex64),
        "RV": np.asarray(s_rv, dtype=np.complex64),
        "C11": (np.abs(s_rh) ** 2).astype(np.float32),
        "C12_real": np.real(c12).astype(np.float32),
        "C12_imag": np.imag(c12).astype(np.float32),
        "C22": (np.abs(s_rv) ** 2).astype(np.float32),
    }


# ---------------------------------------------------------------------------
# SICD NITF output
# ---------------------------------------------------------------------------


def _stub_collection_info(source_meta: object) -> SICDCollectionInfo:
    """Build a minimal SICDCollectionInfo so sarpy can construct an NITF file title."""
    # Try to pull a sensor/platform name from the source metadata
    sensor = None
    for attr in ("sensor_name", "platform", "spacecraft_name", "mission_id"):
        sensor = getattr(source_meta, attr, None)
        if sensor:
            break
    source_format = str(getattr(source_meta, "format", "") or "")
    collector_name = sensor or (source_format.upper() if source_format else "UNKNOWN")
    return SICDCollectionInfo(
        collector_name=collector_name,
        core_name="COMPACT_POL",
        collect_type="MONOSTATIC",
    )


def _build_compact_pol_sicd_metadata(
    source_meta: object,
    rcv_label: str,
    rows: int,
    cols: int,
    transmit: str,
) -> SICDMetadata:
    """Derive SICDMetadata for one synthesized receive channel.

    Inherits geometry from the SICD source when available; always overrides
    polarization to reflect the circular transmit convention.
    """
    tx = transmit.upper()
    radar_collection = SICDRadarCollection(
        tx_frequency=_processed_frequency_range(source_meta),
        tx_polarization=_TX_POL[tx],
        rcv_channels=[SICDRcvChannel(tx_rcv_polarization=_TX_RCV_POL[tx][rcv_label], index=1)],
    )
    image_data = SICDImageData(
        pixel_type="RE32F_IM32F",
        num_rows=rows,
        num_cols=cols,
        first_row=0,
        first_col=0,
        full_image=SICDFullImage(num_rows=rows, num_cols=cols),
        scp_pixel=RowCol(row=rows // 2, col=cols // 2),
    )

    sicd_base: SICDMetadata | None = None
    side_of_track = _side_of_track_from_source(source_meta)
    collect_start = _collect_start_from_source(source_meta)
    if isinstance(source_meta, SICDMetadata):
        sicd_base = source_meta
    elif isinstance(source_meta, SICDCollectionMetadata) and source_meta.per_file_metadata:
        sicd_base = source_meta.per_file_metadata[0]

    if sicd_base is not None:
        # Ensure Timeline and CollectionInfo are present; sarpy requires both for NITF naming.
        base_timeline = sicd_base.timeline or SICDTimeline(
            collect_start=collect_start,
            collect_duration=_collect_duration_from_source(source_meta),
        )
        base_cinfo = sicd_base.collection_info or _stub_collection_info(source_meta)
        base_scpcoa = sicd_base.scpcoa
        if side_of_track is not None:
            if base_scpcoa is None:
                base_scpcoa = SICDSCPCOA(side_of_track=side_of_track)
            elif base_scpcoa.side_of_track != side_of_track:
                base_scpcoa = dataclasses.replace(base_scpcoa, side_of_track=side_of_track)
        return dataclasses.replace(
            sicd_base,
            format="SICD",
            rows=rows,
            cols=cols,
            dtype="complex64",
            bands=1,
            axis_order="YX",
            channel_metadata=None,
            image_data=image_data,
            radar_collection=radar_collection,
            timeline=base_timeline,
            collection_info=base_cinfo,
            scpcoa=base_scpcoa,
        )

    nisar_sections: dict[str, Any] = {}
    if isinstance(source_meta, NISARMetadata):
        nisar_sections = _build_nisar_sicd_sections(
            source_meta,
            rows,
            cols,
            side_of_track,
            collect_start,
        )

    return SICDMetadata(
        format="SICD",
        rows=rows,
        cols=cols,
        dtype="complex64",
        bands=1,
        axis_order="YX",
        image_data=image_data,
        radar_collection=radar_collection,
        geo_data=nisar_sections.get("geo_data"),
        grid=nisar_sections.get("grid"),
        position=nisar_sections.get("position"),
        timeline=nisar_sections.get(
            "timeline",
            SICDTimeline(
                collect_start=collect_start,
                collect_duration=_collect_duration_from_source(source_meta),
            ),
        ),
        collection_info=_stub_collection_info(source_meta),
        scpcoa=(
            nisar_sections.get("scpcoa")
            if "scpcoa" in nisar_sections
            else (SICDSCPCOA(side_of_track=side_of_track) if side_of_track is not None else None)
        ),
    )


def write_compact_pol_sicd(
    rh: np.ndarray,
    rv: np.ndarray,
    output_stem: str | Path,
    source_meta: object,
    transmit: str = "R",
) -> tuple[Path, Path]:
    """Write synthesized RH and RV channels as a SICD NITF pair.

    The pair is directly readable via::

        SICDCollectionReader([rh_path, rv_path], polarizations=['RH', 'RV'])

    Parameters
    ----------
    rh, rv : np.ndarray
        Complex64 2-D arrays, shape ``(rows, cols)``.
    output_stem : str or Path
        Path stem; files are written as ``{stem}_rh.nitf`` and ``{stem}_rv.nitf``.
    source_meta : ImageMetadata
        Source reader metadata; SICD geometry is inherited when available.
    transmit : {'R', 'L'}

    Returns
    -------
    (rh_path, rv_path)
    """
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = rh.shape

    _prev_level = _sarpy_naming_logger.level
    _sarpy_naming_logger.setLevel(logging.CRITICAL)
    try:
        for arr, label in ((rh, "H"), (rv, "V")):
            path = stem.parent / f"{stem.name}_r{label.lower()}.nitf"
            meta = _build_compact_pol_sicd_metadata(source_meta, label, rows, cols, transmit)
            SICDWriter(path, metadata=meta).write(arr)
            logger.info("Wrote %s", path)
    finally:
        _sarpy_naming_logger.setLevel(_prev_level)

    return (
        stem.parent / f"{stem.name}_rh.nitf",
        stem.parent / f"{stem.name}_rv.nitf",
    )


# ---------------------------------------------------------------------------
# PolSARpro-style C2 HDF5 output
# ---------------------------------------------------------------------------


def write_compact_pol_c2_h5(
    output_path: str | Path,
    c11: np.ndarray,
    c12_real: np.ndarray,
    c12_imag: np.ndarray,
    c22: np.ndarray,
    metadata: dict[str, object] | None = None,
) -> Path:
    """Write a PolSARpro-style compact-pol C2 covariance matrix HDF5 file.

    Layout mirrors the PolSARpro community naming convention:
    ``/C2/{C11, C12_real, C12_imag, C22}`` with PolSARpro config
    attributes (``Nrow``, ``Ncol``, ``PolarCase``, ``PolarType``).

    Parameters
    ----------
    output_path : str or Path
    c11, c12_real, c12_imag, c22 : np.ndarray
        Float32 covariance terms, shape ``(rows, cols)``.
    metadata : dict, optional
        Extra key/value pairs stored as string attributes under ``/metadata``.
    """
    if not _HAS_H5PY:
        raise DependencyError(
            "h5py is required to write compact-pol C2 HDF5 files. " "Install with: pip install h5py"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = c11.shape
    opts = {"compression": "gzip", "compression_opts": 4}

    with h5py.File(output_path, "w") as f:
        grp = f.create_group("C2")
        grp.attrs["Nrow"] = rows
        grp.attrs["Ncol"] = cols
        grp.attrs["PolarCase"] = "compact"
        grp.attrs["PolarType"] = "C2"
        grp.attrs["grdl_schema_version"] = "1.0"

        grp.create_dataset("C11", data=np.asarray(c11, np.float32), **opts)
        grp.create_dataset("C12_real", data=np.asarray(c12_real, np.float32), **opts)
        grp.create_dataset("C12_imag", data=np.asarray(c12_imag, np.float32), **opts)
        grp.create_dataset("C22", data=np.asarray(c22, np.float32), **opts)

        if metadata:
            mg = f.create_group("metadata")
            for k, v in metadata.items():
                with suppress(Exception):
                    mg.attrs[str(k)] = str(v)

    return output_path


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------


def convert_quad_pol_to_compact(
    input_path: str | Path,
    output_stem: str | Path,
    *,
    frequency: str | None = None,
    transmit: str = "R",
    hh_band: int | None = None,
    hv_band: int | None = None,
    vh_band: int | None = None,
    vv_band: int | None = None,
) -> tuple[Path, Path, Path]:
    """Convert quad-pol SAR data to compact-pol SICD NITF pair and C2 HDF5.

    Reads any quad-pol product supported by GRDL and writes three output files.
    The SICD pair can be opened with::

        SICDCollectionReader([rh_path, rv_path], polarizations=['RH', 'RV'])

    The C2 file can be opened with ``open_sar(c2_path)`` or
    ``CompactPolC2H5Reader(c2_path)``; its 4-band CYX cube plugs directly into
    all GRDL compact-pol decomposers (``CompactPolMChi``, ``CompactPolMDelta``, etc.).

    Parameters
    ----------
    input_path : str or Path
        Quad-pol input file or directory.
    output_stem : str or Path
        Output path stem (no extension or channel suffix).
    frequency : str, optional
        Frequency band selector for NISAR (``'A'`` or ``'B'``).
    transmit : {'R', 'L'}
        Circular transmit handedness.
    hh_band, hv_band, vh_band, vv_band : int, optional
        1-based channel index overrides for source channel mapping.

    Returns
    -------
    (rh_path, rv_path, c2_path)
        Paths to the three output files.
    """
    input_path = Path(input_path)
    output_stem = Path(output_stem)

    cube, meta = _read_source_cube(input_path, frequency)
    s_hh, s_hv, s_vh, s_vv, mapping = _extract_quad_pol(
        cube,
        meta,
        hh_band=hh_band,
        hv_band=hv_band,
        vh_band=vh_band,
        vv_band=vv_band,
    )
    cpol = synthesize_compact_pol(s_hh, s_hv, s_vh, s_vv, transmit=transmit)

    rh_path, rv_path = write_compact_pol_sicd(
        cpol["RH"],
        cpol["RV"],
        output_stem,
        meta,
        transmit=transmit,
    )

    c2_path = output_stem.parent / f"{output_stem.name}_c2.h5"
    write_compact_pol_c2_h5(
        c2_path,
        cpol["C11"],
        cpol["C12_real"],
        cpol["C12_imag"],
        cpol["C22"],
        metadata={
            "source_path": str(input_path),
            "transmit": transmit.upper(),
            "source_format": str(getattr(meta, "format", "")),
            "band_map": str(mapping),
        },
    )

    return rh_path, rv_path, c2_path


def main(argv: list[str] | None = None) -> int:
    """Run compact-pol synthesis from the command line."""
    from grdl.IO.sar import CompactPolC2H5Reader, SICDCollectionReader

    parser = argparse.ArgumentParser(
        description=(
            "Synthesize compact-pol outputs from quad-pol SAR data.\n\n"
            "Writes:\n"
            "  {stem}_rh.nitf  synthesized RH channel (SICD NITF)\n"
            "  {stem}_rv.nitf  synthesized RV channel (SICD NITF)\n"
            "  {stem}_c2.h5    PolSARpro-style compact-pol C2 covariance matrix"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input quad-pol product path (NISAR, BIOMASS, SICD, etc.)",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        required=True,
        help="Output path stem; produces {stem}_rh.nitf, {stem}_rv.nitf, {stem}_c2.h5",
    )
    parser.add_argument(
        "--frequency",
        type=str,
        default=None,
        help="NISAR frequency band (A or B)",
    )
    parser.add_argument(
        "--transmit",
        type=str,
        default="R",
        choices=["R", "L"],
        help="Circular transmit handedness (default: R)",
    )
    parser.add_argument(
        "--hh-band",
        type=int,
        default=None,
        help="1-based band index override for HH",
    )
    parser.add_argument(
        "--hv-band",
        type=int,
        default=None,
        help="1-based band index override for HV",
    )
    parser.add_argument(
        "--vh-band",
        type=int,
        default=None,
        help="1-based band index override for VH",
    )
    parser.add_argument(
        "--vv-band",
        type=int,
        default=None,
        help="1-based band index override for VV",
    )
    args = parser.parse_args(argv)

    rh_path, rv_path, c2_path = convert_quad_pol_to_compact(
        input_path=args.input,
        output_stem=args.output_stem,
        frequency=args.frequency,
        transmit=args.transmit,
        hh_band=args.hh_band,
        hv_band=args.hv_band,
        vh_band=args.vh_band,
        vv_band=args.vv_band,
    )
    print(f"[OK] {rh_path.name}")
    print(f"[OK] {rv_path.name}")
    print(f"[OK] {c2_path.name}")

    with SICDCollectionReader([rh_path, rv_path], polarizations=["RH", "RV"]) as r:
        meta = r.metadata
        print(f"[OK] SICD pair: bands={meta.bands}  shape=({meta.rows}, {meta.cols})")

    with CompactPolC2H5Reader(c2_path) as r:
        cube = r.read_full()
        print(f"[OK] C2 cube: shape={cube.shape}  dtype={cube.dtype}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
