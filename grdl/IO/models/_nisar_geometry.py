# -*- coding: utf-8 -*-
"""
NISAR Geometry - Derive SICD geometry metadata from a NISAR RSLC.

Map the NISAR geolocation grid to source image rows and columns to locate
the scene center and image corners and estimate local grid spacing. Fit
the orbit positions as a function of time relative to collection start
to obtain the SICD aperture reference point polynomial (Position.ARPPoly).

These helpers are shared by the native NISAR metadata conversion and
compact-polarimetric synthesis. They operate on metadata only; they do
not read image samples or assign polarization labels.

Dependencies
------------
numpy

Author
------
GRDL contributors

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.

Created
-------
2026-12-03

Modified
--------
2026-12-03
"""

from datetime import UTC, datetime
from typing import Any, cast

import numpy as np

from grdl.geolocation.coordinates import geodetic_to_ecef
from grdl.IO.models.common import LatLon, LatLonHAE, Poly1D, Poly2D, XYZ, XYZPoly
from grdl.IO.models.nisar import NISARMetadata
from grdl.IO.models.sicd import (
    SICDDirParam, SICDGeoData, SICDGrid, SICDPosition, SICDSCP, SICDSCPCOA, SICDTimeline,
)


def _collect_start_from_source(source_meta: object) -> str:
    """Extract an ISO 8601 collect-start string from source metadata."""
    for attr in ("collect_start", "zero_doppler_start_time", "start_time", "scene_start_time"):
        val = getattr(source_meta, attr, None)
        if val:
            return str(val)
    identification = getattr(source_meta, "identification", None)
    for attr in ("zero_doppler_start_time", "start_time"):
        val = getattr(identification, attr, None)
        if val:
            return str(val)
    extras = getattr(source_meta, "extras", {}) or {}
    for key in ("collect_start", "start_time", "zero_doppler_start_time"):
        if key in extras:
            return str(extras[key])
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _parse_iso8601(value: str) -> datetime | None:
    """Parse an ISO-8601 timestamp, accepting trailing ``Z``."""
    token = value.strip()
    if not token:
        return None
    if token.endswith("Z"):
        token = f"{token[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(token)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def _parse_time_reference(reference: str | None) -> datetime | None:
    """Parse a ``seconds since ...`` reference-epoch string."""
    if not reference:
        return None
    token = reference.strip()
    if token.lower().startswith("seconds since "):
        token = token[14:].strip()
    if "T" not in token and " " in token:
        parts = token.split()
        if len(parts) >= 2 and ":" in parts[1]:
            token = f"{parts[0]}T{parts[1]}"
    return _parse_iso8601(token)


def _seconds_from_reference(
    timestamp: str | None,
    reference_epoch: str | None,
) -> float | None:
    """Return seconds between an ISO timestamp and a reference epoch."""
    dt = _parse_iso8601(timestamp) if timestamp else None
    ref = _parse_time_reference(reference_epoch)
    if dt is None or ref is None:
        return None
    return float((dt - ref).total_seconds())


def _collect_duration_from_source(source_meta: object) -> float | None:
    """Extract collection duration in seconds when available."""
    identification = getattr(source_meta, "identification", None)
    start = getattr(identification, "zero_doppler_start_time", None)
    end = getattr(identification, "zero_doppler_end_time", None)
    start_dt = _parse_iso8601(start) if isinstance(start, str) else None
    end_dt = _parse_iso8601(end) if isinstance(end, str) else None
    if start_dt is not None and end_dt is not None:
        return float((end_dt - start_dt).total_seconds())

    geo = getattr(source_meta, "geolocation_grid", None)
    times = getattr(geo, "zero_doppler_time", None)
    if times is not None and np.size(times) > 1:
        arr = np.asarray(times, dtype=np.float64)
        return float(arr[-1] - arr[0])
    return None


def _time_reference_from_source(source_meta: object) -> str | None:
    """Choose the best available time-reference string from source metadata."""
    swath = getattr(source_meta, "swath_parameters", None)
    orbit = getattr(source_meta, "orbit", None)
    for ref in (
        getattr(swath, "zero_doppler_time_reference_epoch", None),
        getattr(orbit, "reference_epoch", None),
    ):
        if ref:
            return str(ref)
    return None


def _select_nisar_height_index(heights: np.ndarray | None) -> int:
    """Prefer the NISAR height layer closest to 0 m HAE."""
    if heights is None or np.size(heights) == 0:
        return 0
    arr = np.asarray(heights, dtype=np.float64).ravel()
    valid = np.isfinite(arr)
    if not np.any(valid):
        return int(arr.size // 2)
    valid_idx = np.flatnonzero(valid)
    return int(valid_idx[np.argmin(np.abs(arr[valid_idx]))])


def _build_nisar_row_axis(
    source_meta: NISARMetadata,
    rows: int,
) -> np.ndarray | None:
    """Map geolocation-grid azimuth samples to image row coordinates."""
    geo = source_meta.geolocation_grid
    if geo is None or geo.zero_doppler_time is None:
        return None
    grid_time = np.asarray(geo.zero_doppler_time, dtype=np.float64)
    if grid_time.size == 0:
        return None

    swath = source_meta.swath_parameters
    img_time = getattr(swath, "zero_doppler_time", None) if swath is not None else None
    if img_time is not None and np.size(img_time) > 1:
        img_arr = np.asarray(img_time, dtype=np.float64)
        return np.interp(
            grid_time,
            img_arr,
            np.arange(img_arr.size, dtype=np.float64),
        )

    ident = source_meta.identification
    ref = _time_reference_from_source(source_meta)
    start = _seconds_from_reference(
        getattr(ident, "zero_doppler_start_time", None) if ident is not None else None,
        ref,
    )
    end = _seconds_from_reference(
        getattr(ident, "zero_doppler_end_time", None) if ident is not None else None,
        ref,
    )
    if start is not None and end is not None and end != start and rows > 1:
        return (grid_time - start) * ((rows - 1) / (end - start))

    return np.linspace(0.0, max(rows - 1, 0), grid_time.size, dtype=np.float64)


def _build_nisar_col_axis(
    source_meta: NISARMetadata,
    cols: int,
) -> np.ndarray | None:
    """Map geolocation-grid range samples to image column coordinates."""
    geo = source_meta.geolocation_grid
    if geo is None or geo.slant_range is None:
        return None
    grid_range = np.asarray(geo.slant_range, dtype=np.float64)
    if grid_range.size == 0:
        return None

    swath = source_meta.swath_parameters
    img_range = getattr(swath, "slant_range", None) if swath is not None else None
    if img_range is not None and np.size(img_range) > 1:
        img_arr = np.asarray(img_range, dtype=np.float64)
        return np.interp(
            grid_range,
            img_arr,
            np.arange(img_arr.size, dtype=np.float64),
        )

    return np.linspace(0.0, max(cols - 1, 0), grid_range.size, dtype=np.float64)


def _build_nisar_geometry_context(
    source_meta: NISARMetadata,
    rows: int,
    cols: int,
) -> dict[str, Any] | None:
    """Build interpolation context from a NISAR RSLC geolocation grid."""
    geo = source_meta.geolocation_grid
    if (
        geo is None
        or geo.coordinate_x is None
        or geo.coordinate_y is None
        or geo.zero_doppler_time is None
        or geo.slant_range is None
    ):
        return None

    coord_x = np.asarray(geo.coordinate_x, dtype=np.float64)
    coord_y = np.asarray(geo.coordinate_y, dtype=np.float64)
    incidence = getattr(geo, "incidence_angle", None)
    elevation = getattr(geo, "elevation_angle", None)
    height_idx = _select_nisar_height_index(
        getattr(geo, "height_above_ellipsoid", None),
    )

    if coord_x.ndim == 3:
        lon_grid = coord_x[height_idx]
        lat_grid = coord_y[height_idx]
        inc_grid = (
            np.asarray(incidence[height_idx], dtype=np.float64)
            if incidence is not None and np.asarray(incidence).ndim == 3
            else None
        )
        ele_grid = (
            np.asarray(elevation[height_idx], dtype=np.float64)
            if elevation is not None and np.asarray(elevation).ndim == 3
            else None
        )
    elif coord_x.ndim == 2:
        lon_grid = coord_x
        lat_grid = coord_y
        inc_grid = np.asarray(incidence, dtype=np.float64) if incidence is not None else None
        ele_grid = np.asarray(elevation, dtype=np.float64) if elevation is not None else None
    else:
        return None

    heights = getattr(geo, "height_above_ellipsoid", None)
    if heights is not None and np.size(heights) > 0:
        height = float(np.asarray(heights, dtype=np.float64).ravel()[height_idx])
    else:
        height = 0.0

    row_axis = _build_nisar_row_axis(source_meta, rows)
    col_axis = _build_nisar_col_axis(source_meta, cols)
    if row_axis is None or col_axis is None:
        return None

    return {
        "lat_grid": lat_grid,
        "lon_grid": lon_grid,
        "inc_grid": inc_grid,
        "ele_grid": ele_grid,
        "height": height,
        "row_axis": np.asarray(row_axis, dtype=np.float64),
        "col_axis": np.asarray(col_axis, dtype=np.float64),
        "time_axis": np.asarray(geo.zero_doppler_time, dtype=np.float64),
        "range_axis": np.asarray(geo.slant_range, dtype=np.float64),
    }


def _bilinear_interpolate(
    grid: np.ndarray,
    row_axis: np.ndarray,
    col_axis: np.ndarray,
    row: float,
    col: float,
) -> float:
    """Bilinearly interpolate a 2-D grid on arbitrary row/col axes."""
    if grid.ndim != 2 or row_axis.size == 0 or col_axis.size == 0:
        raise ValueError("Expected a 2-D grid with non-empty axes")
    if row_axis.size == 1 and col_axis.size == 1:
        return float(grid[0, 0])

    row = float(np.clip(row, row_axis[0], row_axis[-1]))
    col = float(np.clip(col, col_axis[0], col_axis[-1]))

    r_hi = int(np.searchsorted(row_axis, row, side="right"))
    c_hi = int(np.searchsorted(col_axis, col, side="right"))
    r_hi = min(max(r_hi, 1), row_axis.size - 1)
    c_hi = min(max(c_hi, 1), col_axis.size - 1)
    r_lo = r_hi - 1
    c_lo = c_hi - 1

    r0 = float(row_axis[r_lo])
    r1 = float(row_axis[r_hi])
    c0 = float(col_axis[c_lo])
    c1 = float(col_axis[c_hi])
    fr = 0.0 if r1 == r0 else (row - r0) / (r1 - r0)
    fc = 0.0 if c1 == c0 else (col - c0) / (c1 - c0)

    g00 = float(grid[r_lo, c_lo])
    g01 = float(grid[r_lo, c_hi])
    g10 = float(grid[r_hi, c_lo])
    g11 = float(grid[r_hi, c_hi])
    return (
        (1.0 - fr) * (1.0 - fc) * g00
        + (1.0 - fr) * fc * g01
        + fr * (1.0 - fc) * g10
        + fr * fc * g11
    )


def _latlonhae_to_xyz(lat: float, lon: float, hae: float) -> XYZ:
    """Convert one WGS-84 point to ECF."""
    ecf = geodetic_to_ecef(np.array([lat, lon, hae], dtype=np.float64))
    return XYZ.from_array(ecf)


def _interpolate_nisar_llh(
    ctx: dict[str, Any],
    row: float,
    col: float,
) -> LatLonHAE:
    """Interpolate a geodetic point from NISAR grid context."""
    lat = _bilinear_interpolate(
        ctx["lat_grid"],
        ctx["row_axis"],
        ctx["col_axis"],
        row,
        col,
    )
    lon = _bilinear_interpolate(
        ctx["lon_grid"],
        ctx["row_axis"],
        ctx["col_axis"],
        row,
        col,
    )
    return LatLonHAE(lat=float(lat), lon=float(lon), hae=float(ctx["height"]))


def _interpolate_axis_value(
    samples: np.ndarray,
    sample_positions: np.ndarray,
    position: float,
) -> float | None:
    """Linearly interpolate a 1-D sampled axis at a pixel position."""
    if samples.size == 0 or sample_positions.size == 0:
        return None
    if samples.size == 1 or sample_positions.size == 1:
        return float(np.asarray(samples, dtype=np.float64).ravel()[0])
    return float(
        np.interp(
            float(position),
            np.asarray(sample_positions, dtype=np.float64),
            np.asarray(samples, dtype=np.float64),
        )
    )


def _build_nisar_geo_data(
    rows: int,
    cols: int,
    ctx: dict[str, Any],
) -> SICDGeoData:
    """Build SICD GeoData from the NISAR RSLC geolocation grid."""
    center_row = (rows - 1) / 2.0
    center_col = (cols - 1) / 2.0
    scp_llh = _interpolate_nisar_llh(ctx, center_row, center_col)
    scp = SICDSCP(
        ecf=_latlonhae_to_xyz(scp_llh.lat, scp_llh.lon, scp_llh.hae),
        llh=scp_llh,
    )
    image_corners = [
        _interpolate_nisar_llh(ctx, 0.0, 0.0),
        _interpolate_nisar_llh(ctx, 0.0, cols - 1),
        _interpolate_nisar_llh(ctx, rows - 1, cols - 1),
        _interpolate_nisar_llh(ctx, rows - 1, 0.0),
    ]
    return SICDGeoData(
        earth_model="WGS_84",
        scp=scp,
        image_corners=[LatLon(lat=pt.lat, lon=pt.lon) for pt in image_corners],
    )


def _build_nisar_grid(
    source_meta: NISARMetadata,
    rows: int,
    cols: int,
    ctx: dict[str, Any],
    scp_time: float,
) -> SICDGrid:
    """Build a locally consistent SICD plane grid from NISAR metadata."""
    center_row = (rows - 1) / 2.0
    center_col = (cols - 1) / 2.0
    row_span = min(8.0, max(min(center_row, (rows - 1) - center_row), 1.0))
    col_span = min(8.0, max(min(center_col, (cols - 1) - center_col), 1.0))

    r0 = max(center_row - row_span, 0.0)
    r1 = min(center_row + row_span, rows - 1)
    c0 = max(center_col - col_span, 0.0)
    c1 = min(center_col + col_span, cols - 1)

    row_p0 = _interpolate_nisar_llh(ctx, r0, center_col)
    row_p1 = _interpolate_nisar_llh(ctx, r1, center_col)
    col_p0 = _interpolate_nisar_llh(ctx, center_row, c0)
    col_p1 = _interpolate_nisar_llh(ctx, center_row, c1)

    row_v = (
        _latlonhae_to_xyz(row_p1.lat, row_p1.lon, row_p1.hae).to_array()
        - _latlonhae_to_xyz(row_p0.lat, row_p0.lon, row_p0.hae).to_array()
    )
    col_v = (
        _latlonhae_to_xyz(col_p1.lat, col_p1.lon, col_p1.hae).to_array()
        - _latlonhae_to_xyz(col_p0.lat, col_p0.lon, col_p0.hae).to_array()
    )

    row_norm = float(np.linalg.norm(row_v))
    col_norm = float(np.linalg.norm(col_v))
    row_ss = row_norm / max(r1 - r0, 1.0)
    col_ss = col_norm / max(c1 - c0, 1.0)

    swath = source_meta.swath_parameters
    if not np.isfinite(row_ss) or row_ss == 0.0:
        row_ss = float(
            getattr(swath, "scene_center_along_track_spacing", None) or 1.0,
        )
        row_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        row_norm = 1.0
    if not np.isfinite(col_ss) or col_ss == 0.0:
        col_ss = float(
            getattr(swath, "slant_range_spacing", None)
            or getattr(swath, "scene_center_ground_range_spacing", None)
            or 1.0,
        )
        col_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        col_norm = 1.0

    return SICDGrid(
        image_plane="SLANT",
        type="PLANE",
        row=SICDDirParam(
            uvect_ecf=XYZ.from_array(row_v / row_norm),
            ss=float(row_ss),
            sgn=1,
        ),
        col=SICDDirParam(
            uvect_ecf=XYZ.from_array(col_v / col_norm),
            ss=float(col_ss),
            sgn=1,
        ),
        time_coa_poly=Poly2D(coefs=np.array([[float(scp_time)]], dtype=np.float64)),
    )


def _build_nisar_position(
    source_meta: NISARMetadata,
    collect_start: str,
) -> SICDPosition | None:
    """Fit orbit state vectors into SICD Position.ARPPoly."""
    orbit = source_meta.orbit
    if orbit is None or orbit.time is None or orbit.position is None:
        return None
    time = np.asarray(orbit.time, dtype=np.float64).ravel()
    pos = np.asarray(orbit.position, dtype=np.float64)
    if time.size < 2 or pos.shape != (time.size, 3):
        return None

    t0 = _seconds_from_reference(collect_start, orbit.reference_epoch)
    if t0 is None:
        t0 = float(time[0])
    rel_time = time - t0
    deg = min(5, rel_time.size - 1)
    px = np.polynomial.Polynomial.fit(rel_time, pos[:, 0], deg=deg).convert()
    py = np.polynomial.Polynomial.fit(rel_time, pos[:, 1], deg=deg).convert()
    pz = np.polynomial.Polynomial.fit(rel_time, pos[:, 2], deg=deg).convert()
    return SICDPosition(
        arp_poly=XYZPoly(
            x=Poly1D(coefs=np.asarray(px.coef, dtype=np.float64)),
            y=Poly1D(coefs=np.asarray(py.coef, dtype=np.float64)),
            z=Poly1D(coefs=np.asarray(pz.coef, dtype=np.float64)),
        )
    )


def _interpolate_orbit_vector(
    orbit: Any,
    seconds_since_reference: float,
    field: str,
) -> np.ndarray | None:
    """Interpolate an orbit position or velocity vector at the requested time."""
    time = np.asarray(getattr(orbit, "time", None), dtype=np.float64)
    values = np.asarray(getattr(orbit, field, None), dtype=np.float64)
    if time.ndim != 1 or values.ndim != 2 or values.shape != (time.size, 3):
        return None
    return np.array(
        [np.interp(seconds_since_reference, time, values[:, i]) for i in range(3)], dtype=np.float64
    )


def _interpolate_orbit_acceleration(
    orbit: Any,
    seconds_since_reference: float,
) -> np.ndarray | None:
    """Differentiate velocity samples to estimate ARP acceleration."""
    time = np.asarray(getattr(orbit, "time", None), dtype=np.float64)
    vel = np.asarray(getattr(orbit, "velocity", None), dtype=np.float64)
    if time.ndim != 1 or vel.ndim != 2 or vel.shape != (time.size, 3) or time.size < 2:
        return None
    idx = int(np.clip(np.searchsorted(time, seconds_since_reference), 1, time.size - 1))
    t0 = float(time[idx - 1])
    t1 = float(time[idx])
    if t1 == t0:
        return None
    return cast(np.ndarray, (vel[idx] - vel[idx - 1]) / (t1 - t0))


def _build_nisar_scpcoa(
    source_meta: NISARMetadata,
    rows: int,
    cols: int,
    ctx: dict[str, Any],
    side_of_track: str | None,
    collect_start: str,
) -> SICDSCPCOA:
    """Build SICD SCPCOA from NISAR orbit and geolocation-grid metadata."""
    center_row = (rows - 1) / 2.0
    center_col = (cols - 1) / 2.0

    scp_time_abs = _interpolate_axis_value(
        ctx["time_axis"],
        ctx["row_axis"],
        center_row,
    )
    slant_range = _interpolate_axis_value(
        ctx["range_axis"],
        ctx["col_axis"],
        center_col,
    )
    time_ref = _time_reference_from_source(source_meta)
    collect_start_seconds = _seconds_from_reference(collect_start, time_ref)

    if scp_time_abs is not None and collect_start_seconds is not None:
        scp_time = float(scp_time_abs - collect_start_seconds)
        orbit_time = float(scp_time_abs)
    else:
        duration = _collect_duration_from_source(source_meta)
        if duration is not None and rows > 1:
            scp_time = float(duration * (center_row / (rows - 1)))
        else:
            scp_time = 0.0
        orbit_time = (
            float(collect_start_seconds + scp_time)
            if collect_start_seconds is not None
            else scp_time
        )

    orbit = source_meta.orbit
    arp_pos = (
        _interpolate_orbit_vector(orbit, orbit_time, "position") if orbit is not None else None
    )
    arp_vel = (
        _interpolate_orbit_vector(orbit, orbit_time, "velocity") if orbit is not None else None
    )
    arp_acc = _interpolate_orbit_acceleration(orbit, orbit_time) if orbit is not None else None

    incidence = None
    if ctx["inc_grid"] is not None:
        incidence = _bilinear_interpolate(
            ctx["inc_grid"],
            ctx["row_axis"],
            ctx["col_axis"],
            center_row,
            center_col,
        )
    elevation = None
    if ctx["ele_grid"] is not None:
        elevation = _bilinear_interpolate(
            ctx["ele_grid"],
            ctx["row_axis"],
            ctx["col_axis"],
            center_row,
            center_col,
        )

    graze = None
    if incidence is not None and np.isfinite(incidence):
        graze = float(90.0 - incidence)
    elif elevation is not None and np.isfinite(elevation):
        graze = float(elevation)

    return SICDSCPCOA(
        scp_time=float(scp_time),
        arp_pos=XYZ.from_array(arp_pos) if arp_pos is not None else None,
        arp_vel=XYZ.from_array(arp_vel) if arp_vel is not None else None,
        arp_acc=XYZ.from_array(arp_acc) if arp_acc is not None else None,
        side_of_track=side_of_track,
        slant_range=float(slant_range) if slant_range is not None else None,
        incidence_ang=float(incidence) if incidence is not None else None,
        graze_ang=graze,
    )


def _build_nisar_sicd_sections(
    source_meta: NISARMetadata,
    rows: int,
    cols: int,
    side_of_track: str | None,
    collect_start: str,
) -> dict[str, Any]:
    """Build SICD geometry sections from NISAR RSLC metadata."""
    ctx = _build_nisar_geometry_context(source_meta, rows, cols)
    if ctx is None:
        return {}

    scpcoa = _build_nisar_scpcoa(
        source_meta,
        rows,
        cols,
        ctx,
        side_of_track,
        collect_start,
    )
    return {
        "geo_data": _build_nisar_geo_data(rows, cols, ctx),
        "grid": _build_nisar_grid(
            source_meta,
            rows,
            cols,
            ctx,
            scpcoa.scp_time or 0.0,
        ),
        "position": _build_nisar_position(source_meta, collect_start),
        "timeline": SICDTimeline(
            collect_start=collect_start,
            collect_duration=_collect_duration_from_source(source_meta),
        ),
        "scpcoa": scpcoa,
    }


def _side_of_track_from_source(source_meta: object) -> str | None:
    """Infer SICD SCPCOA.SideOfTrack from source metadata when available."""
    scpcoa = getattr(source_meta, "scpcoa", None)
    side = getattr(scpcoa, "side_of_track", None)
    if isinstance(side, str):
        side = side.strip().upper()
        if side in {"L", "R"}:
            return side

    identification = getattr(source_meta, "identification", None)
    look_direction = getattr(identification, "look_direction", None)
    if isinstance(look_direction, str):
        token = look_direction.strip().upper()
        if token.startswith("L"):
            return "L"
        if token.startswith("R"):
            return "R"

    for attr in ("look_direction", "side_of_track"):
        val = getattr(source_meta, attr, None)
        if isinstance(val, str):
            token = val.strip().upper()
            if token.startswith("L"):
                return "L"
            if token.startswith("R"):
                return "R"

    extras = getattr(source_meta, "extras", {}) or {}
    for key in ("look_direction", "side_of_track"):
        val = extras.get(key)
        if isinstance(val, str):
            token = val.strip().upper()
            if token.startswith("L"):
                return "L"
            if token.startswith("R"):
                return "R"
    return None
