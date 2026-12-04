# -*- coding: utf-8 -*-
"""
SIDD Reader - Sensor Independent Derived Data format.

NGA standard for derived SAR products in NITF containers.  Uses sarkit
as the primary backend with sarpy as fallback.  Populates all SIDD
metadata sections as nested dataclasses via ``SIDDMetadata``.

JPEG 2000 compressed products (NITF image compression ``IC=C8`` or
``M8``, per NGA.STND.0025-2 Appendix B / BPJ2K01.00 profile) are
supported.  sarkit's own ``NitfReader.read_image()`` reads image
segments as uncompressed raw bytes and does **not** decode J2K, so
the reader automatically switches to sarpy when a compressed segment
is detected.  If sarpy is unavailable, the reader falls back to a
``glymur``-based raw-codestream decoder.

Dependencies
------------
sarkit (primary) or sarpy (fallback, required for J2K)
glymur (optional, fallback J2K decoder when sarpy is missing)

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
2026-06-01
"""

# Standard library
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import xml.etree.ElementTree as ET

# Third-party
import numpy as np

# GRDL internal
from grdl.IO.base import ImageReader
from grdl.IO.models import (
    SIDDMetadata,
    SIDDProductCreation,
    SIDDProcessorInformation,
    SIDDClassification,
    SIDDDisplay,
    SIDDDynamicRangeAdjustment,
    SIDDDRAParameters,
    SIDDDRAOverrides,
    SIDDGeoData,
    SIDDMeasurement,
    SIDDPlaneProjection,
    SIDDReferencePoint,
    SIDDProductPlane,
    SIDDExploitationFeatures,
    SIDDInputROI,
    SIDDCollectionInfo,
    SIDDRadarMode,
    SIDDTxRcvPolarization,
    SIDDCollectionGeometry,
    SIDDCollectionPhenomenology,
    SIDDAngleMagnitude,
    SIDDExploitationFeaturesProduct,
    SIDDProductResolution,
    SIDDGeographicProjection,
    SIDDCylindricalProjection,
    SIDDPolynomialProjection,
    SIDDDownstreamReprocessing,
    SIDDGeometricChip,
    SIDDProcessingEvent,
    SIDDCompression,
    SIDDJPEG2000Subtype,
    SIDDDigitalElevationData,
    SIDDGeographicCoordinates,
    SIDDGeopositioning,
    SIDDPositionalAccuracy,
    SIDDProductProcessing,
    SIDDProcessingModule,
    SIDDAnnotations,
    SIDDAnnotation,
)
from grdl.IO.models.common import (
    XYZ,
    LatLon,
    RowCol,
    Poly2D,
    XYZPoly,
    Poly1D,
)
from grdl.IO.models.sicd import (
    SICDErrorStatistics,
    SICDRadiometric,
    SICDMatchInfo,
    SICDCompositeSCPError,
    SICDPosVelErr,
    SICDCorrCoefs,
    SICDRadarSensorError,
    SICDErrorDecorrFunc,
    SICDNoiseLevel,
    SICDMatchType,
    SICDMatchCollection,
)
from grdl.IO.sar._backend import _HAS_SARPY, require_sar_backend

# Ensure OpenJPEG DLLs are discoverable on Windows
try:
    from grdl.IO._dll_discovery import ensure_openjp2_loaded
    ensure_openjp2_loaded()
except ImportError:
    pass

try:
    import glymur
    _HAS_GLYMUR = True
except (ImportError, AttributeError):
    _HAS_GLYMUR = False

logger = logging.getLogger(__name__)

# SIDD NITF Image Compression codes per NGA.STND.0025-2 §2.4.5.2 / Table 2-3.
# NC  = uncompressed
# C8  = JPEG 2000 codestream (BPJ2K01.00 profile, Appendix B)
# M8  = JPEG 2000 of masked image
_IC_UNCOMPRESSED = 'NC'
_IC_J2K = {'C8', 'M8'}


# Pixel-type → dtype mapping shared by both backends
_PIXEL_DTYPE_MAP = {
    'MONO8I': 'uint8',
    'MONO8LU': 'uint8',
    'MONO16I': 'uint16',
    'RGB24I': 'uint8',
    'RGB8LU': 'uint8',
}


# ===================================================================
# XML extraction helpers (sarkit backend)
# ===================================================================

def _xml_float(elem: Optional[ET.Element], path: str) -> Optional[float]:
    val = elem.findtext(path) if elem is not None else None
    return float(val) if val is not None else None


def _xml_int(elem: Optional[ET.Element], path: str) -> Optional[int]:
    val = elem.findtext(path) if elem is not None else None
    return int(val) if val is not None else None


def _xml_str(elem: Optional[ET.Element], path: str) -> Optional[str]:
    return elem.findtext(path) if elem is not None else None


def _xml_xyz(elem: Optional[ET.Element], path: str) -> Optional[XYZ]:
    if elem is None:
        return None
    sub = elem.find(path)
    if sub is None:
        return None
    x = _xml_float(sub, '{*}X')
    y = _xml_float(sub, '{*}Y')
    z = _xml_float(sub, '{*}Z')
    if x is None and y is None and z is None:
        return None
    return XYZ(x=x or 0.0, y=y or 0.0, z=z or 0.0)


def _xml_rowcol(elem: Optional[ET.Element], path: str) -> Optional[RowCol]:
    if elem is None:
        return None
    sub = elem.find(path)
    if sub is None:
        return None
    row = _xml_float(sub, '{*}Row')
    col = _xml_float(sub, '{*}Col')
    if row is None:
        return None
    return RowCol(row=row, col=col or 0.0)


def _xml_latlon(elem: Optional[ET.Element], path: str) -> Optional[LatLon]:
    if elem is None:
        return None
    sub = elem.find(path)
    if sub is None:
        return None
    lat = _xml_float(sub, '{*}Lat')
    lon = _xml_float(sub, '{*}Lon')
    if lat is None:
        return None
    return LatLon(lat=lat, lon=lon or 0.0)


def _xml_image_corners(geo: Optional[ET.Element]) -> Optional[List[LatLon]]:
    """Extract GeoData/ImageCorners ICP vertices, ordered by index.

    Corners are ``<ICP index="1:FRFC"><Lat/><Lon/></ICP>`` and are returned
    sorted by the numeric index prefix (FRFC, FRLC, LRLC, LRFC).
    """
    if geo is None:
        return None
    ic = geo.find('{*}ImageCorners')
    if ic is None:
        return None
    icps = ic.findall('{*}ICP')
    if not icps:
        return None

    def _order(el: ET.Element) -> int:
        idx = el.get('index', '0')
        return int(idx.split(':', 1)[0]) if idx else 0

    corners: List[LatLon] = []
    for icp in sorted(icps, key=_order):
        lat = _xml_float(icp, '{*}Lat')
        lon = _xml_float(icp, '{*}Lon')
        if lat is not None:
            corners.append(LatLon(lat=lat, lon=lon or 0.0))
    return corners or None


def _xml_valid_vertices_latlon(
    parent: Optional[ET.Element],
) -> Optional[List[LatLon]]:
    """Extract a ValidData lat/lon polygon, ordered by Vertex index."""
    if parent is None:
        return None
    vd = parent.find('{*}ValidData')
    if vd is None:
        return None
    verts = vd.findall('{*}Vertex')
    if not verts:
        return None
    out: List[LatLon] = []
    for v in sorted(verts, key=lambda e: int(e.get('index', '0'))):
        lat = _xml_float(v, '{*}Lat')
        lon = _xml_float(v, '{*}Lon')
        if lat is not None:
            out.append(LatLon(lat=lat, lon=lon or 0.0))
    return out or None


def _xml_poly1d(elem: Optional[ET.Element]) -> Optional[Poly1D]:
    if elem is None:
        return None
    order = int(elem.get('order1', '0'))
    coefs = np.zeros(order + 1)
    for coef_el in elem.findall('{*}Coef'):
        exp = int(coef_el.get('exponent1', '0'))
        coefs[exp] = float(coef_el.text)
    return Poly1D(coefs=coefs)


def _xml_poly2d(elem: Optional[ET.Element]) -> Optional[Poly2D]:
    if elem is None:
        return None
    order1 = int(elem.get('order1', '0'))
    order2 = int(elem.get('order2', '0'))
    coefs = np.zeros((order1 + 1, order2 + 1))
    for coef_el in elem.findall('{*}Coef'):
        exp1 = int(coef_el.get('exponent1', '0'))
        exp2 = int(coef_el.get('exponent2', '0'))
        coefs[exp1, exp2] = float(coef_el.text)
    return Poly2D(coefs=coefs)


def _xml_poly2d_at(
    elem: Optional[ET.Element], path: str,
) -> Optional[Poly2D]:
    if elem is None:
        return None
    return _xml_poly2d(elem.find(path))


def _xml_xyzpoly(
    elem: Optional[ET.Element], path: str,
) -> Optional[XYZPoly]:
    if elem is None:
        return None
    sub = elem.find(path)
    if sub is None:
        return None
    x = _xml_poly1d(sub.find('{*}X'))
    y = _xml_poly1d(sub.find('{*}Y'))
    z = _xml_poly1d(sub.find('{*}Z'))
    return XYZPoly(x=x, y=y, z=z)


# ===================================================================
# sarpy attribute helper
# ===================================================================

def _safe_get(obj: Any, attr: str) -> Any:
    """Safely get an attribute from a sarpy object."""
    if obj is None:
        return None
    return getattr(obj, attr, None)


def _sarpy_poly2d(obj: Any) -> Optional[Poly2D]:
    """Convert sarpy Poly2DType to Poly2D."""
    if obj is None:
        return None
    coefs = getattr(obj, 'Coefs', None)
    if coefs is None:
        return None
    return Poly2D(coefs=np.array(coefs))


def _sarpy_poly1d(obj: Any) -> Optional[Poly1D]:
    """Convert sarpy Poly1DType to Poly1D."""
    if obj is None:
        return None
    coefs = getattr(obj, 'Coefs', None)
    if coefs is None:
        return None
    return Poly1D(coefs=np.array(coefs))


def _sarpy_xyzpoly(obj: Any) -> Optional[XYZPoly]:
    """Convert sarpy XYZPolyType to XYZPoly."""
    if obj is None:
        return None
    return XYZPoly(
        x=_sarpy_poly1d(_safe_get(obj, 'X')),
        y=_sarpy_poly1d(_safe_get(obj, 'Y')),
        z=_sarpy_poly1d(_safe_get(obj, 'Z')),
    )


# ===================================================================
# Section extractors — sarkit (XML)
# ===================================================================

def _extract_product_creation(
    xml: ET.Element,
) -> Optional[SIDDProductCreation]:
    """Extract ProductCreation from SIDD XML."""
    pc = xml.find('{*}ProductCreation')
    if pc is None:
        return None

    proc_info = None
    pi = pc.find('{*}ProcessorInformation')
    if pi is not None:
        proc_info = SIDDProcessorInformation(
            application=_xml_str(pi, '{*}Application'),
            processing_date_time=_xml_str(pi, '{*}ProcessingDateTime'),
            site=_xml_str(pi, '{*}Site'),
            profile=_xml_str(pi, '{*}Profile'),
        )

    classification = None
    cls_elem = pc.find('{*}Classification')
    if cls_elem is not None:
        classification = SIDDClassification(
            classification=cls_elem.get('classification'),
            owner_producer=cls_elem.get('ownerProducer'),
            des_version=_xml_int(cls_elem, '{*}DESVersion'),
            create_date=cls_elem.get('createDate'),
            sar_identifier=cls_elem.get('SARIdentifier'),
            sci_controls=cls_elem.get('SCIcontrols'),
            dissemination_controls=cls_elem.get('disseminationControls'),
            releasable_to=cls_elem.get('releasableTo'),
            classified_by=cls_elem.get('classifiedBy'),
            derived_from=cls_elem.get('derivedFrom'),
            declass_date=cls_elem.get('declassDate'),
            declass_event=cls_elem.get('declassEvent'),
        )
        if classification.classification is None:
            classification.classification = _xml_str(
                cls_elem, '{*}SecurityClassification'
            )

    return SIDDProductCreation(
        processor_information=proc_info,
        classification=classification,
        product_name=_xml_str(pc, '{*}ProductName'),
        product_class=_xml_str(pc, '{*}ProductClass'),
        product_type=_xml_str(pc, '{*}ProductType'),
    )


def _extract_display(xml: ET.Element) -> Optional[SIDDDisplay]:
    """Extract Display from SIDD XML."""
    disp = xml.find('{*}Display')
    if disp is None:
        return None

    dra = None
    ip_list = disp.findall('{*}InteractiveProcessing')
    if ip_list:
        dra_elem = ip_list[0].find('{*}DynamicRangeAdjustment')
        if dra_elem is not None:
            dra_params = None
            dp = dra_elem.find('{*}DRAParameters')
            if dp is not None:
                dra_params = SIDDDRAParameters(
                    pmin=_xml_float(dp, '{*}Pmin'),
                    pmax=_xml_float(dp, '{*}Pmax'),
                    emin_modifier=_xml_float(dp, '{*}EminModifier'),
                    emax_modifier=_xml_float(dp, '{*}EmaxModifier'),
                )
            dra_overrides = None
            do = dra_elem.find('{*}DRAOverrides')
            if do is not None:
                dra_overrides = SIDDDRAOverrides(
                    subtractor=_xml_float(do, '{*}Subtractor'),
                    multiplier=_xml_float(do, '{*}Multiplier'),
                )
            dra = SIDDDynamicRangeAdjustment(
                algorithm_type=_xml_str(dra_elem, '{*}AlgorithmType'),
                band_stats_source=_xml_int(dra_elem, '{*}BandStatsSource'),
                dra_parameters=dra_params,
                dra_overrides=dra_overrides,
            )

    return SIDDDisplay(
        pixel_type=_xml_str(disp, '{*}PixelType'),
        num_bands=_xml_int(disp, '{*}NumBands'),
        default_band_display=_xml_int(disp, '{*}DefaultBandDisplay'),
        dynamic_range_adjustment=dra,
    )


def _extract_geo_data(xml: ET.Element) -> Optional[SIDDGeoData]:
    """Extract GeoData from SIDD XML."""
    geo = xml.find('{*}GeoData')
    if geo is None:
        return None

    return SIDDGeoData(
        earth_model=_xml_str(geo, '{*}EarthModel') or 'WGS_84',
        image_corners=_xml_image_corners(geo),
        valid_data=_xml_valid_vertices_latlon(geo),
    )


def _xml_reference_point(
    parent: Optional[ET.Element],
) -> Optional[SIDDReferencePoint]:
    """Extract a projection ReferencePoint from SIDD XML."""
    if parent is None:
        return None
    rp = parent.find('{*}ReferencePoint')
    if rp is None:
        return None
    return SIDDReferencePoint(
        ecef=_xml_xyz(rp, '{*}ECEF') or _xml_xyz(rp, '{*}ECF'),
        point=_xml_rowcol(rp, '{*}Point'),
        name=rp.get('name'),
    )


def _xml_valid_pixels(
    parent: Optional[ET.Element],
) -> Optional[List[RowCol]]:
    """Extract a pixel-coordinate valid data polygon from SIDD XML.

    Vertices are returned in ``index`` attribute order when present,
    matching the clockwise ordering the SIDD schema requires.
    """
    if parent is None:
        return None
    vd = parent.find('{*}ValidData')
    if vd is None:
        return None

    verts = []
    for v in vd.findall('{*}Vertex'):
        row = _xml_float(v, '{*}Row')
        col = _xml_float(v, '{*}Col')
        if row is None or col is None:
            continue
        verts.append((int(v.get('index', '0')), RowCol(row=row, col=col)))
    if not verts:
        return None
    verts.sort(key=lambda pair: pair[0])
    return [rc for _, rc in verts]


def _extract_measurement(xml: ET.Element) -> Optional[SIDDMeasurement]:
    """Extract Measurement from SIDD XML.

    Handles all four SIDD projection types.  Exactly one is present in
    a valid product; ``projection_type`` names which, and the matching
    dataclass is populated.
    """
    meas = xml.find('{*}Measurement')
    if meas is None:
        return None

    proj_type = None
    plane_proj = None
    geo_proj = None
    cyl_proj = None
    poly_proj = None

    pp = meas.find('{*}PlaneProjection')
    gp = meas.find('{*}GeographicProjection')
    cp = meas.find('{*}CylindricalProjection')
    yp = meas.find('{*}PolynomialProjection')

    if pp is not None:
        proj_type = 'PlaneProjection'

        product_plane = None
        pplane = pp.find('{*}ProductPlane')
        if pplane is not None:
            product_plane = SIDDProductPlane(
                row_unit_vector=_xml_xyz(pplane, '{*}RowUnitVector'),
                col_unit_vector=_xml_xyz(pplane, '{*}ColUnitVector'),
            )

        plane_proj = SIDDPlaneProjection(
            reference_point=_xml_reference_point(pp),
            sample_spacing=_xml_rowcol(pp, '{*}SampleSpacing'),
            time_coa_poly=_xml_poly2d_at(pp, '{*}TimeCOAPoly'),
            product_plane=product_plane,
        )
    elif gp is not None:
        proj_type = 'GeographicProjection'
        geo_proj = SIDDGeographicProjection(
            reference_point=_xml_reference_point(gp),
            sample_spacing=_xml_rowcol(gp, '{*}SampleSpacing'),
            time_coa_poly=_xml_poly2d_at(gp, '{*}TimeCOAPoly'),
            row_col_to_lat=_xml_poly2d_at(gp, '{*}RowColToLat'),
            row_col_to_lon=_xml_poly2d_at(gp, '{*}RowColToLon'),
            row_col_to_alt=_xml_poly2d_at(gp, '{*}RowColToAlt'),
            lat_lon_to_row=_xml_poly2d_at(gp, '{*}LatLonToRow'),
            lat_lon_to_col=_xml_poly2d_at(gp, '{*}LatLonToCol'),
        )
    elif cp is not None:
        proj_type = 'CylindricalProjection'

        product_plane = None
        pplane = cp.find('{*}ProductPlane')
        if pplane is not None:
            product_plane = SIDDProductPlane(
                row_unit_vector=_xml_xyz(pplane, '{*}RowUnitVector'),
                col_unit_vector=_xml_xyz(pplane, '{*}ColUnitVector'),
            )

        cyl_proj = SIDDCylindricalProjection(
            reference_point=_xml_reference_point(cp),
            sample_spacing=_xml_rowcol(cp, '{*}SampleSpacing'),
            time_coa_poly=_xml_poly2d_at(cp, '{*}TimeCOAPoly'),
            product_plane=product_plane,
            stripmap_direction=_xml_xyz(cp, '{*}StripmapDirection'),
            curvature_radius=_xml_float(cp, '{*}CurvatureRadius'),
        )
    elif yp is not None:
        proj_type = 'PolynomialProjection'
        poly_proj = SIDDPolynomialProjection(
            reference_point=_xml_reference_point(yp),
            row_col_to_lat=_xml_poly2d_at(yp, '{*}RowColToLat'),
            row_col_to_lon=_xml_poly2d_at(yp, '{*}RowColToLon'),
            row_col_to_alt=_xml_poly2d_at(yp, '{*}RowColToAlt'),
            lat_lon_to_row=_xml_poly2d_at(yp, '{*}LatLonToRow'),
            lat_lon_to_col=_xml_poly2d_at(yp, '{*}LatLonToCol'),
        )

    return SIDDMeasurement(
        projection_type=proj_type,
        plane_projection=plane_proj,
        geographic_projection=geo_proj,
        cylindrical_projection=cyl_proj,
        polynomial_projection=poly_proj,
        pixel_footprint=_xml_rowcol(meas, '{*}PixelFootprint'),
        arp_flag=_xml_str(meas, '{*}ARPFlag'),
        arp_poly=_xml_xyzpoly(meas, '{*}ARPPoly'),
        valid_data=_xml_valid_pixels(meas),
    )


def _xml_input_roi(
    info: Optional[ET.Element],
) -> Optional[SIDDInputROI]:
    """Extract the InputROI block from a Collection/Information.

    Parameters
    ----------
    info : ET.Element or None
        The Information element.

    Returns
    -------
    SIDDInputROI or None
        None when the element is absent.
    """
    if info is None:
        return None
    roi = info.find('{*}InputROI')
    if roi is None:
        return None
    return SIDDInputROI(
        size=_xml_rowcol(roi, '{*}Size'),
        upper_left=_xml_rowcol(roi, '{*}UpperLeft'),
    )


def _sarpy_input_roi(obj: Any) -> Optional[SIDDInputROI]:
    """Convert a sarpy InputROIType to the GRDL type.

    Parameters
    ----------
    obj : InputROIType or None
        Sarpy input ROI.

    Returns
    -------
    SIDDInputROI or None
        None when the input is None.
    """
    if obj is None:
        return None
    return SIDDInputROI(
        size=_sarpy_rowcol_obj(_safe_get(obj, 'Size')),
        upper_left=_sarpy_rowcol_obj(_safe_get(obj, 'UpperLeft')),
    )


def _extract_exploitation_features(
    xml: ET.Element,
) -> Optional[SIDDExploitationFeatures]:
    """Extract ExploitationFeatures from SIDD XML."""
    ef = xml.find('{*}ExploitationFeatures')
    if ef is None:
        return None

    collections = None
    coll_elems = ef.findall('{*}Collection')
    if coll_elems:
        collections = []
        for coll in coll_elems:
            info = coll.find('{*}Information')

            radar_mode = None
            rm = info.find('{*}RadarMode') if info is not None else None
            if rm is not None:
                radar_mode = SIDDRadarMode(
                    mode_type=_xml_str(rm, '{*}ModeType'),
                    mode_id=_xml_str(rm, '{*}ModeID'),
                )

            polarizations = None
            pol_elems = (
                # info.findall('{*}Polarizations/{*}Polarization')
                # SIDD 3.0 places Polarization directly under Information;
                # also accept a Polarization wrapper.
                info.findall('{*}Polarization') + info.findall('{*}Polarizations/{*}Polarization')
                if info is not None else []
            )
            if pol_elems:
                polarizations = []
                for pol in pol_elems:
                    polarizations.append(SIDDTxRcvPolarization(
                        tx_polarization=_xml_str(pol, '{*}TxPolarization'),
                        rcv_polarization=_xml_str(
                            pol, '{*}RcvPolarization'
                        ),
                    ))

            geometry = None
            geom = coll.find('{*}Geometry')
            if geom is not None:
                geometry = SIDDCollectionGeometry(
                    azimuth=_xml_float(geom, '{*}Azimuth'),
                    slope=_xml_float(geom, '{*}Slope'),
                    squint=_xml_float(geom, '{*}Squint'),
                    graze=_xml_float(geom, '{*}Graze'),
                    tilt=_xml_float(geom, '{*}Tilt'),
                    doppler_cone_angle=_xml_float(
                        geom, '{*}DopplerConeAngle'
                    ),
                )

            phenomenology = None
            phenom = coll.find('{*}Phenomenology')
            if phenom is not None:
                shadow = None
                sh = phenom.find('{*}Shadow')
                if sh is not None:
                    shadow = SIDDAngleMagnitude(
                        angle=_xml_float(sh, '{*}Angle'),
                        magnitude=_xml_float(sh, '{*}Magnitude'),
                    )
                layover = None
                lo = phenom.find('{*}Layover')
                if lo is not None:
                    layover = SIDDAngleMagnitude(
                        angle=_xml_float(lo, '{*}Angle'),
                        magnitude=_xml_float(lo, '{*}Magnitude'),
                    )
                phenomenology = SIDDCollectionPhenomenology(
                    shadow=shadow,
                    layover=layover,
                    multi_path=_xml_float(phenom, '{*}MultiPath'),
                    ground_track=_xml_float(phenom, '{*}GroundTrack'),
                )

            res_range = (
                _xml_float(info, '{*}Resolution/{*}Range')
                if info is not None else None
            )
            res_az = (
                _xml_float(info, '{*}Resolution/{*}Azimuth')
                if info is not None else None
            )

            collections.append(SIDDCollectionInfo(
                sensor_name=(
                    _xml_str(info, '{*}SensorName')
                    if info is not None else None
                ),
                radar_mode=radar_mode,
                collection_date_time=(
                    _xml_str(info, '{*}CollectionDateTime')
                    if info is not None else None
                ),
                collection_duration=(
                    _xml_float(info, '{*}CollectionDuration')
                    if info is not None else None
                ),
                resolution_range=res_range,
                resolution_azimuth=res_az,
                polarizations=polarizations,
                geometry=geometry,
                phenomenology=phenomenology,
                input_roi=_xml_input_roi(info),
                identifier=coll.get('identifier'),
            ))

    products = None
    prod_elems = ef.findall('{*}Product')
    if prod_elems:
        products = []
        for prod in prod_elems:
            resolution = None
            res = prod.find('{*}Resolution')
            if res is not None:
                resolution = SIDDProductResolution(
                    row=_xml_float(res, '{*}Row'),
                    col=_xml_float(res, '{*}Col'),
                )
            polarizations = [
                SIDDTxRcvPolarization(
                    tx_polarization=_xml_str(pol, '{*}TxPolarizationProc'),
                    rcv_polarization=_xml_str(pol, '{*}RcvPolarizationProc'),
                )
                for pol in (
                    prod.findall('{*}Polarization') + prod.findall('{*}Polarizations/{*}Polarization')
                )
            ] or None
            products.append(SIDDExploitationFeaturesProduct(
                resolution=resolution,
                ellipticity=_xml_float(prod, '{*}Ellipticity'),
                polarizations=polarizations,
                north=_xml_float(prod, '{*}North'),
            ))

    return SIDDExploitationFeatures(
        collections=collections,
        products=products,
    )


def _extract_downstream_reprocessing(
    xml: ET.Element,
) -> Optional[SIDDDownstreamReprocessing]:
    """Extract DownstreamReprocessing from SIDD XML."""
    dr = xml.find('{*}DownstreamReprocessing')
    if dr is None:
        return None

    geo_chip = None
    gc = dr.find('{*}GeometricChip')
    if gc is not None:
        geo_chip = SIDDGeometricChip(
            chip_size=_xml_rowcol(gc, '{*}ChipSize'),
            original_upper_left=_xml_rowcol(
                gc, '{*}OriginalUpperLeftCoordinate'
            ),
            original_upper_right=_xml_rowcol(
                gc, '{*}OriginalUpperRightCoordinate'
            ),
            original_lower_left=_xml_rowcol(
                gc, '{*}OriginalLowerLeftCoordinate'
            ),
            original_lower_right=_xml_rowcol(
                gc, '{*}OriginalLowerRightCoordinate'
            ),
        )

    events = None
    pe_elems = dr.findall('{*}ProcessingEvents/{*}ProcessingEvent')
    if pe_elems:
        events = []
        for pe in pe_elems:
            descriptors = None
            d_elems = pe.findall('{*}Descriptor')
            if d_elems:
                descriptors = {
                    d.get('name', ''): (d.text or '') for d in d_elems
                }
            events.append(SIDDProcessingEvent(
                application_name=_xml_str(pe, '{*}ApplicationName'),
                applied_date_time=_xml_str(pe, '{*}AppliedDateTime'),
                interpolation_method=_xml_str(
                    pe, '{*}InterpolationMethod'
                ),
                descriptors=descriptors,
            ))

    return SIDDDownstreamReprocessing(
        geometric_chip=geo_chip,
        processing_events=events,
    )


def _extract_compression(
    xml: ET.Element,
) -> Optional[SIDDCompression]:
    """Extract Compression from SIDD XML."""
    comp = xml.find('{*}Compression')
    if comp is None:
        return None

    def _j2k_subtype(parent: ET.Element, tag: str) -> Optional[SIDDJPEG2000Subtype]:
        sub = parent.find('{*}' + tag)
        if sub is None:
            return None
        return SIDDJPEG2000Subtype(
            num_wavelet_levels=_xml_int(sub, '{*}NumWaveletLevels'),
            num_bands=_xml_int(sub, '{*}NumBands'),
        )

    j2k = comp.find('{*}J2K')
    if j2k is not None:
        return SIDDCompression(
            original=_j2k_subtype(j2k, 'Original'),
            parsed=_j2k_subtype(j2k, 'Parsed'),
        )

    return SIDDCompression()


def _extract_digital_elevation_data(
    xml: ET.Element,
) -> Optional[SIDDDigitalElevationData]:
    """Extract DigitalElevationData from SIDD XML."""
    ded = xml.find('{*}DigitalElevationData')
    if ded is None:
        return None

    geo_coords = None
    gc = ded.find('{*}GeographicCoordinates')
    if gc is not None:
        geo_coords = SIDDGeographicCoordinates(
            longitude_density=_xml_float(gc, '{*}LongitudeDensity'),
            latitude_density=_xml_float(gc, '{*}LatitudeDensity'),
            reference_origin=_xml_latlon(gc, '{*}ReferenceOrigin'),
        )

    geopositioning = None
    gp = ded.find('{*}Geopositioning')
    if gp is not None:
        geopositioning = SIDDGeopositioning(
            coordinate_system_type=_xml_str(gp, '{*}CoordinateSystemType'),
            geodetic_datum=_xml_str(gp, '{*}GeodeticDatum'),
            reference_ellipsoid=_xml_str(gp, '{*}ReferenceEllipsoid'),
            vertical_datum=_xml_str(gp, '{*}VerticalDatum'),
            sounding_datum=_xml_str(gp, '{*}SoundingDatum'),
            false_origin=_xml_int(gp, '{*}FalseOrigin'),
            utm_grid_zone_number=_xml_int(gp, '{*}UTMGridZoneNumber'),
        )

    positional_accuracy = None
    pa = ded.find('{*}PositionalAccuracy')
    if pa is not None:
        num_regions = _xml_int(pa, '{*}NumRegions')
        abs_h_list = []
        abs_v_list = []
        p2p_h_list = []
        p2p_v_list = []
        for region in pa.findall('{*}AbsoluteAccuracy/{*}Region'):
            h = _xml_float(region, '{*}Horizontal')
            v = _xml_float(region, '{*}Vertical')
            if h is not None:
                abs_h_list.append(h)
            if v is not None:
                abs_v_list.append(v)
        for region in pa.findall('{*}PointToPointAccuracy/{*}Region'):
            h = _xml_float(region, '{*}Horizontal')
            v = _xml_float(region, '{*}Vertical')
            if h is not None:
                p2p_h_list.append(h)
            if v is not None:
                p2p_v_list.append(v)
        positional_accuracy = SIDDPositionalAccuracy(
            num_regions=num_regions,
            absolute_horizontal=abs_h_list or None,
            absolute_vertical=abs_v_list or None,
            point_to_point_horizontal=p2p_h_list or None,
            point_to_point_vertical=p2p_v_list or None,
        )

    return SIDDDigitalElevationData(
        geographic_coordinates=geo_coords,
        geopositioning=geopositioning,
        positional_accuracy=positional_accuracy,
        null_value=_xml_int(ded, '{*}NullValue'),
    )


def _extract_product_processing(
    xml: ET.Element,
) -> Optional[SIDDProductProcessing]:
    """Extract ProductProcessing from SIDD XML."""
    pp = xml.find('{*}ProductProcessing')
    if pp is None:
        return None

    modules = None
    pm_elems = pp.findall('{*}ProcessingModule')
    if pm_elems:
        modules = []
        for pm in pm_elems:
            # The schema names each parameter element ModuleParameter,
            # as a direct child of ProcessingModule.  The other two
            # spellings are tolerated for metadata written by other
            # producers.
            params = None
            p_elems = pm.findall('{*}ModuleParameter')
            if not p_elems:
                p_elems = pm.findall('{*}ModuleParameters/{*}Parameter')
            if not p_elems:
                p_elems = pm.findall('{*}Parameter')
            if p_elems:
                params = {
                    p.get('name', ''): (p.text or '') for p in p_elems
                }
            # ModuleName is a ParameterType: its text is the algorithm
            # name and its name attribute identifies the module.
            mn = pm.find('{*}ModuleName')
            modules.append(SIDDProcessingModule(
                module_name=_xml_str(pm, '{*}ModuleName'),
                name=(mn.get('name') if mn is not None else None)
                or pm.get('name'),
                parameters=params,
            ))

    return SIDDProductProcessing(processing_modules=modules)


def _extract_annotations(
    xml: ET.Element,
) -> Optional[SIDDAnnotations]:
    """Extract Annotations from SIDD XML."""
    ann = xml.find('{*}Annotations')
    if ann is None:
        return None

    annotations = None
    ann_elems = ann.findall('{*}Annotation')
    if ann_elems:
        annotations = []
        for a in ann_elems:
            annotations.append(SIDDAnnotation(
                identifier=a.get('identifier') or _xml_str(
                    a, '{*}Identifier'
                ),
                spatial_reference_system=_xml_str(
                    a, '{*}SpatialReferenceSystem'
                ),
            ))

    return SIDDAnnotations(annotations=annotations)


def _extract_error_statistics_xml(
    xml: ET.Element,
) -> Optional[SICDErrorStatistics]:
    """Extract ErrorStatistics from SIDD XML (shared with SICD)."""
    es = xml.find('{*}ErrorStatistics')
    if es is None:
        return None

    composite_scp = None
    cs = es.find('{*}CompositeSCP')
    if cs is not None:
        composite_scp = SICDCompositeSCPError(
            rg=_xml_float(cs, '{*}Rg'),
            az=_xml_float(cs, '{*}Az'),
            rg_az=_xml_float(cs, '{*}RgAz'),
        )

    return SICDErrorStatistics(
        composite_scp=composite_scp,
    )


def _extract_radiometric_xml(
    xml: ET.Element,
) -> Optional[SICDRadiometric]:
    """Extract Radiometric from SIDD XML (shared with SICD)."""
    rad = xml.find('{*}Radiometric')
    if rad is None:
        return None

    noise_level = None
    nl = rad.find('{*}NoiseLevel')
    if nl is not None:
        noise_level = SICDNoiseLevel(
            noise_level_type=_xml_str(nl, '{*}NoiseLevelType'),
            noise_poly=_xml_poly2d(nl.find('{*}NoisePoly')),
        )

    return SICDRadiometric(
        noise_level=noise_level,
        rcs_sf_poly=_xml_poly2d(rad.find('{*}RCSSFPoly')),
        sigma_zero_sf_poly=_xml_poly2d(rad.find('{*}SigmaZeroSFPoly')),
        beta_zero_sf_poly=_xml_poly2d(rad.find('{*}BetaZeroSFPoly')),
        gamma_zero_sf_poly=_xml_poly2d(rad.find('{*}GammaZeroSFPoly')),
    )


def _extract_match_info_xml(
    xml: ET.Element,
) -> Optional[SICDMatchInfo]:
    """Extract MatchInfo from SIDD XML (shared with SICD)."""
    mi = xml.find('{*}MatchInfo')
    if mi is None:
        return None

    match_types = None
    mt_elems = mi.findall('{*}MatchType')
    if mt_elems:
        match_types = []
        for mt in mt_elems:
            collections = None
            mc_elems = mt.findall('{*}MatchCollection')
            if mc_elems:
                collections = []
                for mc in mc_elems:
                    collections.append(SICDMatchCollection(
                        core_name=_xml_str(mc, '{*}CoreName'),
                        match_index=_xml_int(mc, '{*}MatchIndex'),
                    ))
            match_types.append(SICDMatchType(
                type_id=_xml_str(mt, '{*}TypeID'),
                current_index=_xml_int(mt, '{*}CurrentIndex'),
                num_match_collections=_xml_int(
                    mt, '{*}NumMatchCollections'
                ),
                match_collections=collections,
            ))

    return SICDMatchInfo(match_types=match_types)


# ===================================================================
# Section extractors — sarpy
# ===================================================================

def _extract_product_creation_sarpy(
    sm: Any,
) -> Optional[SIDDProductCreation]:
    """Extract ProductCreation from sarpy SIDDType."""
    pc = _safe_get(sm, 'ProductCreation')
    if pc is None:
        return None

    proc_info = None
    pi = _safe_get(pc, 'ProcessorInformation')
    if pi is not None:
        proc_info = SIDDProcessorInformation(
            application=_safe_get(pi, 'Application'),
            processing_date_time=str(_safe_get(pi, 'ProcessingDateTime'))
            if _safe_get(pi, 'ProcessingDateTime') is not None else None,
            site=_safe_get(pi, 'Site'),
            profile=_safe_get(pi, 'Profile'),
        )

    classification = None
    cls_obj = _safe_get(pc, 'Classification')
    if cls_obj is not None:
        classification = SIDDClassification(
            classification=_safe_get(cls_obj, 'classification'),
            owner_producer=_safe_get(cls_obj, 'ownerProducer'),
            des_version=_safe_get(cls_obj, 'DESVersion'),
            create_date=_safe_get(cls_obj, 'createDate'),
        )

    return SIDDProductCreation(
        processor_information=proc_info,
        classification=classification,
        product_name=_safe_get(pc, 'ProductName'),
        product_class=_safe_get(pc, 'ProductClass'),
        product_type=_safe_get(pc, 'ProductType'),
    )


def _extract_display_sarpy(sm: Any) -> Optional[SIDDDisplay]:
    """Extract Display from sarpy SIDDType."""
    disp = _safe_get(sm, 'Display')
    if disp is None:
        return None

    pixel_type = _safe_get(disp, 'PixelType')
    num_bands = _safe_get(disp, 'NumBands')

    dra = None
    ip_list = _safe_get(disp, 'InteractiveProcessing')
    if ip_list and len(ip_list) > 0:
        dra_obj = _safe_get(ip_list[0], 'DynamicRangeAdjustment')
        if dra_obj is not None:
            dra_params = None
            dp = _safe_get(dra_obj, 'DRAParameters')
            if dp is not None:
                dra_params = SIDDDRAParameters(
                    pmin=_safe_get(dp, 'Pmin'),
                    pmax=_safe_get(dp, 'Pmax'),
                    emin_modifier=_safe_get(dp, 'EminModifier'),
                    emax_modifier=_safe_get(dp, 'EmaxModifier'),
                )
            dra_overrides = None
            do = _safe_get(dra_obj, 'DRAOverrides')
            if do is not None:
                dra_overrides = SIDDDRAOverrides(
                    subtractor=_safe_get(do, 'Subtractor'),
                    multiplier=_safe_get(do, 'Multiplier'),
                )
            dra = SIDDDynamicRangeAdjustment(
                algorithm_type=_safe_get(dra_obj, 'AlgorithmType'),
                band_stats_source=_safe_get(dra_obj, 'BandStatsSource'),
                dra_parameters=dra_params,
                dra_overrides=dra_overrides,
            )

    return SIDDDisplay(
        pixel_type=pixel_type,
        num_bands=num_bands,
        default_band_display=_safe_get(disp, 'DefaultBandDisplay'),
        dynamic_range_adjustment=dra,
    )


def _sarpy_valid_latlon(vd: Any) -> Optional[List[LatLon]]:
    """Convert a sarpy ValidDataType (lat/lon vertices) to List[LatLon]."""
    if vd is None:
        return None
    verts = getattr(vd, 'Vertices', None)
    if verts is None:
        verts = vd
    out: List[LatLon] = []
    try:
        for v in verts:
            lat = getattr(v, 'Lat', None)
            lon = getattr(v, 'Lon', None)
            if lat is not None:
                out.append(LatLon(lat=float(lat), lon=float(lon or 0.0)))
    except (TypeError, AttributeError):
        return None
    return out or None


def _extract_geo_data_sarpy(sm: Any) -> Optional[SIDDGeoData]:
    """Extract GeoData from sarpy SIDDType."""
    geo = _safe_get(sm, 'GeoData')
    if geo is None:
        return None

    corners = None
    ic = _safe_get(geo, 'ImageCorners')
    if ic is not None:
        try:
            corners = []
            for c in ic:
                lat = getattr(c, 'Lat', None)
                lon = getattr(c, 'Lon', None)
                if lat is not None:
                    corners.append(LatLon(lat=float(lat), lon=float(lon or 0.0)))
        except (TypeError, AttributeError):
            corners = None

    return SIDDGeoData(
        earth_model=_safe_get(geo, 'EarthModel') or 'WGS_84',
        image_corners=corners if corners else None,
        valid_data=_sarpy_valid_latlon(_safe_get(geo, 'ValidData')),
    )


def _sarpy_xyz_arr(obj: Any) -> Optional[XYZ]:
    """Convert a sarpy XYZType (or 3-array) to XYZ."""
    if obj is None:
        return None
    arr = obj.get_array() if hasattr(obj, 'get_array') else obj
    try:
        return XYZ(x=float(arr[0]), y=float(arr[1]), z=float(arr[2]))
    except (TypeError, IndexError, ValueError):
        return None


def _sarpy_rowcol_obj(obj: Any) -> Optional[RowCol]:
    """Convert a sarpy RowCol-style object to RowCol."""
    if obj is None:
        return None
    row = _safe_get(obj, 'Row')
    col = _safe_get(obj, 'Col')
    if row is None and col is None:
        return None
    return RowCol(row=float(row or 0), col=float(col or 0))


def _sarpy_reference_point(obj: Any) -> Optional[SIDDReferencePoint]:
    """Convert a sarpy ReferencePointType to SIDDReferencePoint."""
    if obj is None:
        return None
    return SIDDReferencePoint(
        ecef=_sarpy_xyz_arr(_safe_get(obj, 'ECEF')),
        point=_sarpy_rowcol_obj(_safe_get(obj, 'Point')),
        name=_safe_get(obj, 'name'),
    )


def _sarpy_product_plane(obj: Any) -> Optional[SIDDProductPlane]:
    """Convert a sarpy ProductPlaneType to SIDDProductPlane."""
    if obj is None:
        return None
    return SIDDProductPlane(
        row_unit_vector=_sarpy_xyz_arr(_safe_get(obj, 'RowUnitVector')),
        col_unit_vector=_sarpy_xyz_arr(_safe_get(obj, 'ColUnitVector')),
    )


def _sarpy_valid_pixels(obj: Any) -> Optional[List[RowCol]]:
    """Convert a sarpy Measurement ValidData array to RowCol vertices."""
    if obj is None:
        return None
    verts = []
    for v in obj:
        rc = _sarpy_rowcol_obj(v)
        if rc is not None:
            verts.append(rc)
    return verts or None


def _extract_measurement_sarpy(sm: Any) -> Optional[SIDDMeasurement]:
    """Extract Measurement from sarpy SIDDType.

    Handles all four SIDD projection types; see
    :func:`_extract_measurement` for the XML-backend equivalent.
    """
    meas = _safe_get(sm, 'Measurement')
    if meas is None:
        return None

    proj_type = None
    plane_proj = None
    geo_proj = None
    cyl_proj = None
    poly_proj = None

    pp = _safe_get(meas, 'PlaneProjection')
    gp = _safe_get(meas, 'GeographicProjection')
    cp = _safe_get(meas, 'CylindricalProjection')
    yp = _safe_get(meas, 'PolynomialProjection')

    if pp is not None:
        proj_type = 'PlaneProjection'
        plane_proj = SIDDPlaneProjection(
            reference_point=_sarpy_reference_point(
                _safe_get(pp, 'ReferencePoint'),
            ),
            sample_spacing=_sarpy_rowcol_obj(
                _safe_get(pp, 'SampleSpacing'),
            ),
            time_coa_poly=_sarpy_poly2d(_safe_get(pp, 'TimeCOAPoly')),
            product_plane=_sarpy_product_plane(
                _safe_get(pp, 'ProductPlane'),
            ),
        )
    elif gp is not None:
        proj_type = 'GeographicProjection'
        geo_proj = SIDDGeographicProjection(
            reference_point=_sarpy_reference_point(
                _safe_get(gp, 'ReferencePoint'),
            ),
            sample_spacing=_sarpy_rowcol_obj(
                _safe_get(gp, 'SampleSpacing'),
            ),
            time_coa_poly=_sarpy_poly2d(_safe_get(gp, 'TimeCOAPoly')),
        )
    elif cp is not None:
        proj_type = 'CylindricalProjection'
        cyl_proj = SIDDCylindricalProjection(
            reference_point=_sarpy_reference_point(
                _safe_get(cp, 'ReferencePoint'),
            ),
            sample_spacing=_sarpy_rowcol_obj(
                _safe_get(cp, 'SampleSpacing'),
            ),
            time_coa_poly=_sarpy_poly2d(_safe_get(cp, 'TimeCOAPoly')),
            product_plane=_sarpy_product_plane(
                _safe_get(cp, 'ProductPlane'),
            ),
            stripmap_direction=_sarpy_xyz_arr(
                _safe_get(cp, 'StripmapDirection'),
            ),
            curvature_radius=_safe_get(cp, 'CurvatureRadius'),
        )
    elif yp is not None:
        proj_type = 'PolynomialProjection'
        poly_proj = SIDDPolynomialProjection(
            reference_point=_sarpy_reference_point(
                _safe_get(yp, 'ReferencePoint'),
            ),
            row_col_to_lat=_sarpy_poly2d(_safe_get(yp, 'RowColToLat')),
            row_col_to_lon=_sarpy_poly2d(_safe_get(yp, 'RowColToLon')),
            row_col_to_alt=_sarpy_poly2d(_safe_get(yp, 'RowColToAlt')),
            lat_lon_to_row=_sarpy_poly2d(_safe_get(yp, 'LatLonToRow')),
            lat_lon_to_col=_sarpy_poly2d(_safe_get(yp, 'LatLonToCol')),
        )

    return SIDDMeasurement(
        projection_type=proj_type,
        plane_projection=plane_proj,
        geographic_projection=geo_proj,
        cylindrical_projection=cyl_proj,
        polynomial_projection=poly_proj,
        pixel_footprint=_sarpy_rowcol_obj(_safe_get(meas, 'PixelFootprint')),
        arp_flag=_safe_get(meas, 'ARPFlag'),
        arp_poly=_sarpy_xyzpoly(_safe_get(meas, 'ARPPoly')),
        valid_data=_sarpy_valid_pixels(_safe_get(meas, 'ValidData')),
    )


def _extract_exploitation_features_sarpy(
    sm: Any,
) -> Optional[SIDDExploitationFeatures]:
    """Extract ExploitationFeatures from sarpy SIDDType."""
    ef = _safe_get(sm, 'ExploitationFeatures')
    if ef is None:
        return None

    collections = None
    coll_list = _safe_get(ef, 'Collections')
    if coll_list:
        collections = []
        for coll in coll_list:
            info = _safe_get(coll, 'Information')

            radar_mode = None
            rm = _safe_get(info, 'RadarMode') if info is not None else None
            if rm is not None:
                radar_mode = SIDDRadarMode(
                    mode_type=_safe_get(rm, 'ModeType'),
                    mode_id=_safe_get(rm, 'ModeID'),
                )

            polarizations = None
            pol_list = (
                _safe_get(info, 'Polarizations')
                if info is not None else None
            )
            if pol_list:
                polarizations = []
                for pol in pol_list:
                    polarizations.append(SIDDTxRcvPolarization(
                        tx_polarization=_safe_get(pol, 'TxPolarization'),
                        rcv_polarization=_safe_get(pol, 'RcvPolarization'),
                    ))

            geometry = None
            geom = _safe_get(coll, 'Geometry')
            if geom is not None:
                geometry = SIDDCollectionGeometry(
                    azimuth=_safe_get(geom, 'Azimuth'),
                    slope=_safe_get(geom, 'Slope'),
                    squint=_safe_get(geom, 'Squint'),
                    graze=_safe_get(geom, 'Graze'),
                    tilt=_safe_get(geom, 'Tilt'),
                    doppler_cone_angle=_safe_get(geom, 'DopplerConeAngle'),
                )

            phenomenology = None
            phenom = _safe_get(coll, 'Phenomenology')
            if phenom is not None:
                shadow = None
                sh = _safe_get(phenom, 'Shadow')
                if sh is not None:
                    shadow = SIDDAngleMagnitude(
                        angle=_safe_get(sh, 'Angle'),
                        magnitude=_safe_get(sh, 'Magnitude'),
                    )
                layover = None
                lo = _safe_get(phenom, 'Layover')
                if lo is not None:
                    layover = SIDDAngleMagnitude(
                        angle=_safe_get(lo, 'Angle'),
                        magnitude=_safe_get(lo, 'Magnitude'),
                    )
                phenomenology = SIDDCollectionPhenomenology(
                    shadow=shadow,
                    layover=layover,
                    multi_path=_safe_get(phenom, 'MultiPath'),
                    ground_track=_safe_get(phenom, 'GroundTrack'),
                )

            res = _safe_get(info, 'Resolution') if info is not None else None

            collections.append(SIDDCollectionInfo(
                sensor_name=(
                    _safe_get(info, 'SensorName')
                    if info is not None else None
                ),
                radar_mode=radar_mode,
                collection_date_time=(
                    str(_safe_get(info, 'CollectionDateTime'))
                    if info is not None and _safe_get(
                        info, 'CollectionDateTime'
                    ) is not None
                    else None
                ),
                collection_duration=(
                    _safe_get(info, 'CollectionDuration')
                    if info is not None else None
                ),
                input_roi=_sarpy_input_roi(
                    _safe_get(info, 'InputROI')
                    if info is not None else None
                ),
                resolution_range=(
                    _safe_get(res, 'Range') if res is not None else None
                ),
                resolution_azimuth=(
                    _safe_get(res, 'Azimuth') if res is not None else None
                ),
                polarizations=polarizations,
                geometry=geometry,
                phenomenology=phenomenology,
                identifier=_safe_get(coll, 'identifier'),
            ))

    products = None
    prod_list = _safe_get(ef, 'Products')
    if prod_list:
        products = []
        for prod in prod_list:
            resolution = None
            res = _safe_get(prod, 'Resolution')
            if res is not None:
                resolution = SIDDProductResolution(
                    row=_safe_get(res, 'Row'),
                    col=_safe_get(res, 'Col'),
                )
            polarizations = [
                SIDDTxRcvPolarization(
                    tx_polarization=_safe_get(pol, 'TxPolarizationProc'),
                    rcv_polarization=_safe_get(pol, 'RcvPolarizationProc'),
                )
                for pol in (_safe_get(prod, 'Polarization') or [])
            ] or None
            products.append(SIDDExploitationFeaturesProduct(
                resolution=resolution,
                ellipticity=_safe_get(prod, 'Ellipticity'),
                north=_safe_get(prod, 'North'),
            ))

    return SIDDExploitationFeatures(
        collections=collections,
        products=products,
    )


def _extract_downstream_reprocessing_sarpy(
    sm: Any,
) -> Optional[SIDDDownstreamReprocessing]:
    """Extract DownstreamReprocessing from sarpy SIDDType."""
    dr = _safe_get(sm, 'DownstreamReprocessing')
    if dr is None:
        return None

    geo_chip = None
    gc = _safe_get(dr, 'GeometricChip')
    if gc is not None:
        def _rc(obj):
            if obj is None:
                return None
            return RowCol(
                row=float(_safe_get(obj, 'Row') or 0),
                col=float(_safe_get(obj, 'Col') or 0),
            )
        geo_chip = SIDDGeometricChip(
            chip_size=_rc(_safe_get(gc, 'ChipSize')),
            original_upper_left=_rc(
                _safe_get(gc, 'OriginalUpperLeftCoordinate')
            ),
            original_upper_right=_rc(
                _safe_get(gc, 'OriginalUpperRightCoordinate')
            ),
            original_lower_left=_rc(
                _safe_get(gc, 'OriginalLowerLeftCoordinate')
            ),
            original_lower_right=_rc(
                _safe_get(gc, 'OriginalLowerRightCoordinate')
            ),
        )

    events = None
    pe_obj = _safe_get(dr, 'ProcessingEvents')
    if pe_obj:
        events = []
        pe_list = pe_obj if isinstance(pe_obj, (list, tuple)) else [pe_obj]
        for pe in pe_list:
            events.append(SIDDProcessingEvent(
                application_name=_safe_get(pe, 'ApplicationName'),
                applied_date_time=str(_safe_get(pe, 'AppliedDateTime'))
                if _safe_get(pe, 'AppliedDateTime') is not None else None,
                interpolation_method=_safe_get(pe, 'InterpolationMethod'),
            ))

    return SIDDDownstreamReprocessing(
        geometric_chip=geo_chip,
        processing_events=events,
    )


def _extract_compression_sarpy(sm: Any) -> Optional[SIDDCompression]:
    """Extract Compression from sarpy SIDDType."""
    comp = _safe_get(sm, 'Compression')
    if comp is None:
        return None

    def _j2k(parent, attr):
        sub = _safe_get(parent, attr)
        if sub is None:
            return None
        return SIDDJPEG2000Subtype(
            num_wavelet_levels=_safe_get(sub, 'NumWaveletLevels'),
            num_bands=_safe_get(sub, 'NumBands'),
        )

    j2k = _safe_get(comp, 'J2K')
    if j2k is not None:
        return SIDDCompression(
            original=_j2k(j2k, 'Original'),
            parsed=_j2k(j2k, 'Parsed'),
        )

    return SIDDCompression()


def _extract_digital_elevation_data_sarpy(
    sm: Any,
) -> Optional[SIDDDigitalElevationData]:
    """Extract DigitalElevationData from sarpy SIDDType."""
    ded = _safe_get(sm, 'DigitalElevationData')
    if ded is None:
        return None

    geo_coords = None
    gc = _safe_get(ded, 'GeographicCoordinates')
    if gc is not None:
        ref_origin = _safe_get(gc, 'ReferenceOrigin')
        origin = None
        if ref_origin is not None:
            origin = LatLon(
                lat=float(_safe_get(ref_origin, 'Lat') or 0),
                lon=float(_safe_get(ref_origin, 'Lon') or 0),
            )
        geo_coords = SIDDGeographicCoordinates(
            longitude_density=_safe_get(gc, 'LongitudeDensity'),
            latitude_density=_safe_get(gc, 'LatitudeDensity'),
            reference_origin=origin,
        )

    geopositioning = None
    gp = _safe_get(ded, 'Geopositioning')
    if gp is not None:
        geopositioning = SIDDGeopositioning(
            coordinate_system_type=_safe_get(gp, 'CoordinateSystemType'),
            geodetic_datum=_safe_get(gp, 'GeodeticDatum'),
            reference_ellipsoid=_safe_get(gp, 'ReferenceEllipsoid'),
            vertical_datum=_safe_get(gp, 'VerticalDatum'),
            sounding_datum=_safe_get(gp, 'SoundingDatum'),
            false_origin=_safe_get(gp, 'FalseOrigin'),
            utm_grid_zone_number=_safe_get(gp, 'UTMGridZoneNumber'),
        )

    return SIDDDigitalElevationData(
        geographic_coordinates=geo_coords,
        geopositioning=geopositioning,
        null_value=_safe_get(ded, 'NullValue'),
    )


def _extract_product_processing_sarpy(
    sm: Any,
) -> Optional[SIDDProductProcessing]:
    """Extract ProductProcessing from sarpy SIDDType."""
    pp = _safe_get(sm, 'ProductProcessing')
    if pp is None:
        return None

    modules = None
    pm_list = _safe_get(pp, 'ProcessingModules')
    if pm_list:
        modules = []
        for pm in pm_list:
            params = _safe_get(pm, 'ModuleParameters')
            collection = None
            if params is not None and hasattr(params, 'get_collection'):
                collection = params.get_collection()
            modules.append(SIDDProcessingModule(
                module_name=_safe_get(pm, 'ModuleName'),
                name=_safe_get(pm, 'name'),
                parameters=dict(collection) if collection else None,
            ))

    return SIDDProductProcessing(processing_modules=modules)


def _sarpy_error_decorr(obj: Any) -> Optional[SICDErrorDecorrFunc]:
    """Convert a sarpy ErrorDecorrFuncType to the GRDL type.

    Parameters
    ----------
    obj : ErrorDecorrFuncType or None
        Sarpy decorrelation function.

    Returns
    -------
    SICDErrorDecorrFunc or None
        None when the input is None.
    """
    if obj is None:
        return None
    return SICDErrorDecorrFunc(
        corr_coef_zero=_safe_get(obj, 'CorrCoefZero'),
        decorr_rate=_safe_get(obj, 'DecorrRate'),
    )


def _extract_error_statistics_sarpy(
    sm: Any,
) -> Optional[SICDErrorStatistics]:
    """Extract ErrorStatistics from sarpy SIDDType (shared type)."""
    es = _safe_get(sm, 'ErrorStatistics')
    if es is None:
        return None

    composite_scp = None
    cs = _safe_get(es, 'CompositeSCP')
    if cs is not None:
        composite_scp = SICDCompositeSCPError(
            rg=_safe_get(cs, 'Rg'),
            az=_safe_get(cs, 'Az'),
            rg_az=_safe_get(cs, 'RgAz'),
        )

    monostatic = None
    radar_sensor = None
    components = _safe_get(es, 'Components')
    if components is not None:
        pv = _safe_get(components, 'PosVelErr')
        if pv is not None:
            corr_coefs = None
            cc = _safe_get(pv, 'CorrCoefs')
            if cc is not None:
                corr_coefs = SICDCorrCoefs(
                    p1p2=_safe_get(cc, 'P1P2'),
                    p1p3=_safe_get(cc, 'P1P3'),
                    p1v1=_safe_get(cc, 'P1V1'),
                    p1v2=_safe_get(cc, 'P1V2'),
                    p1v3=_safe_get(cc, 'P1V3'),
                    p2p3=_safe_get(cc, 'P2P3'),
                    p2v1=_safe_get(cc, 'P2V1'),
                    p2v2=_safe_get(cc, 'P2V2'),
                    p2v3=_safe_get(cc, 'P2V3'),
                    p3v1=_safe_get(cc, 'P3V1'),
                    p3v2=_safe_get(cc, 'P3V2'),
                    p3v3=_safe_get(cc, 'P3V3'),
                    v1v2=_safe_get(cc, 'V1V2'),
                    v1v3=_safe_get(cc, 'V1V3'),
                    v2v3=_safe_get(cc, 'V2V3'),
                )
            monostatic = SICDPosVelErr(
                frame=_safe_get(pv, 'Frame'),
                p1=_safe_get(pv, 'P1'),
                p2=_safe_get(pv, 'P2'),
                p3=_safe_get(pv, 'P3'),
                v1=_safe_get(pv, 'V1'),
                v2=_safe_get(pv, 'V2'),
                v3=_safe_get(pv, 'V3'),
                corr_coefs=corr_coefs,
                position_decorr=_sarpy_error_decorr(
                    _safe_get(pv, 'PositionDecorr'),
                ),
            )

        rs = _safe_get(components, 'RadarSensor')
        if rs is not None:
            radar_sensor = SICDRadarSensorError(
                range_bias=_safe_get(rs, 'RangeBias'),
                clock_freq_sf=_safe_get(rs, 'ClockFreqSF'),
                transmit_freq_sf=_safe_get(rs, 'TransmitFreqSF'),
                range_bias_decorr=_sarpy_error_decorr(
                    _safe_get(rs, 'RangeBiasDecorr'),
                ),
            )

    return SICDErrorStatistics(
        composite_scp=composite_scp,
        monostatic=monostatic,
        radar_sensor=radar_sensor,
    )


def _extract_radiometric_sarpy(
    sm: Any,
) -> Optional[SICDRadiometric]:
    """Extract Radiometric from sarpy SIDDType (shared type)."""
    rad = _safe_get(sm, 'Radiometric')
    if rad is None:
        return None

    noise_level = None
    nl = _safe_get(rad, 'NoiseLevel')
    if nl is not None:
        noise_level = SICDNoiseLevel(
            noise_level_type=_safe_get(nl, 'NoiseLevelType'),
            noise_poly=_sarpy_poly2d(_safe_get(nl, 'NoisePoly')),
        )

    return SICDRadiometric(
        noise_level=noise_level,
        rcs_sf_poly=_sarpy_poly2d(_safe_get(rad, 'RCSSFPoly')),
        sigma_zero_sf_poly=_sarpy_poly2d(
            _safe_get(rad, 'SigmaZeroSFPoly')
        ),
        beta_zero_sf_poly=_sarpy_poly2d(
            _safe_get(rad, 'BetaZeroSFPoly')
        ),
        gamma_zero_sf_poly=_sarpy_poly2d(
            _safe_get(rad, 'GammaZeroSFPoly')
        ),
    )


def _extract_match_info_sarpy(sm: Any) -> Optional[SICDMatchInfo]:
    """Extract MatchInfo from sarpy SIDDType (shared type)."""
    mi = _safe_get(sm, 'MatchInfo')
    if mi is None:
        return None

    match_types = None
    mt_list = _safe_get(mi, 'MatchTypes') or _safe_get(mi, 'MatchType')
    if mt_list:
        if not isinstance(mt_list, (list, tuple)):
            mt_list = [mt_list]
        match_types = []
        for mt in mt_list:
            collections = None
            mc_list = _safe_get(mt, 'MatchCollections')
            if mc_list:
                collections = []
                for mc in mc_list:
                    collections.append(SICDMatchCollection(
                        core_name=_safe_get(mc, 'CoreName'),
                        match_index=_safe_get(mc, 'MatchIndex'),
                    ))
            match_types.append(SICDMatchType(
                type_id=_safe_get(mt, 'TypeID'),
                current_index=_safe_get(mt, 'CurrentIndex'),
                num_match_collections=_safe_get(mt, 'NumMatchCollections'),
                match_collections=collections,
            ))

    return SICDMatchInfo(match_types=match_types)


# ===================================================================
# NITF image compression (J2K) helpers
# ===================================================================

def _product_image_segment_ic(
    sarkit_reader: Any, image_index: int
) -> Tuple[str, int, int]:
    """Return (IC, byte_offset, byte_size) for a SIDD product's image data.

    Per NGA.STND.0025-2 §2.4.5.2 compressed SIDD products are always a
    single image segment, so this returns one tuple covering the whole
    product image.  For uncompressed products the offset/size point at
    the first SAR image segment of the product.
    """
    from sarkit.sidd._io import product_image_segment_mapping
    seg_key = f'SIDD{image_index + 1:03d}'
    idxs = product_image_segment_mapping(sarkit_reader.jbp)[seg_key]
    seg = sarkit_reader.jbp['ImageSegments'][idxs[0]]
    ic = seg['subheader']['IC'].value.strip()
    return ic, seg['Data'].get_offset(), seg['Data'].size


def _decode_j2k_segment(
    file_handle: Any, offset: int, size: int,
) -> np.ndarray:
    """Decode a single raw J2K codestream from a byte range in a file.

    SIDD stores the codestream raw (not JP2-wrapped) inside a single
    NITF image segment.  glymur auto-detects ``.j2k`` suffix as a raw
    codestream, so we write the bytes to a temporary file and read
    them back.  In-memory decode is not exposed by the glymur API.
    """
    if not _HAS_GLYMUR:
        raise ImportError(
            "J2K-compressed SIDD requires sarpy or glymur; neither "
            "is installed.  Install with `pip install grdl[eo]` or "
            "`pip install glymur`."
        )
    import tempfile
    file_handle.seek(offset)
    codestream = file_handle.read(size)
    with tempfile.NamedTemporaryFile(
        suffix='.j2k', delete=False,
    ) as tmp:
        tmp.write(codestream)
        tmp_path = tmp.name
    try:
        return np.asarray(glymur.Jp2k(tmp_path)[:])
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ===================================================================
# SIDDReader
# ===================================================================

class SIDDReader(ImageReader):
    """Read SIDD (Sensor Independent Derived Data) format.

    SIDD is the NGA standard for derived SAR products (processed
    imagery) in NITF containers.  A single file may contain multiple
    product images.  Uses sarkit as the primary backend with sarpy as
    fallback.

    Parameters
    ----------
    filepath : str or Path
        Path to the SIDD file (NITF container).
    image_index : int, optional
        Index of the product image to read (default 0).

    Attributes
    ----------
    filepath : Path
        Path to the SIDD file.
    metadata : SIDDMetadata
        Complete typed metadata with all SIDD sections.
    image_index : int
        Active product image index.
    backend : str
        Active backend (``'sarkit'`` or ``'sarpy'``).

    Raises
    ------
    ImportError
        If neither sarkit nor sarpy is installed.
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not valid SIDD.

    Examples
    --------
    >>> from grdl.IO.sar import SIDDReader
    >>> with SIDDReader('derived.nitf') as reader:
    ...     chip = reader.read_chip(0, 512, 0, 512)
    ...     print(reader.metadata.display.pixel_type)
    """

    def __init__(
        self,
        filepath: Union[str, Path],
        image_index: int = 0,
    ) -> None:
        self.backend = require_sar_backend('SIDD')
        logger.info("SIDD backend selected: %s", self.backend)
        self.image_index = image_index
        self._cached_image: Optional[np.ndarray] = None
        self._ic: str = _IC_UNCOMPRESSED
        self._j2k_offset: int = 0
        self._j2k_size: int = 0
        super().__init__(filepath)

    def _load_metadata(self) -> None:
        """Load SIDD metadata using the active backend.

        If sarkit is selected but fails at runtime, falls back to sarpy
        when available.
        """
        if self.backend == 'sarkit':
            try:
                self._load_metadata_sarkit()
            except Exception as e:
                if _HAS_SARPY:
                    logger.warning(
                        "sarkit failed for %s, falling back to sarpy: %s",
                        self.filepath.name, e,
                    )
                    self.backend = 'sarpy'
                    self._load_metadata_sarpy()
                else:
                    raise
        else:
            self._load_metadata_sarpy()

    def _load_metadata_sarkit(self) -> None:
        """Load metadata via sarkit — all sections."""
        import sarkit.sidd

        try:
            self._file_handle = open(str(self.filepath), 'rb')
            self._reader = sarkit.sidd.NitfReader(self._file_handle)

            num_images = len(self._reader.metadata.images)

            if self.image_index >= num_images:
                raise ValueError(
                    f"image_index {self.image_index} out of range, "
                    f"file contains {num_images} product image(s)"
                )

            img_meta = self._reader.metadata.images[self.image_index]
            xml = img_meta.xmltree

            num_rows = xml.findtext(
                '{*}Measurement/{*}PixelFootprint/{*}Row'
            )
            num_cols = xml.findtext(
                '{*}Measurement/{*}PixelFootprint/{*}Col'
            )
            pixel_type = xml.findtext('{*}Display/{*}PixelType')
            dtype_str = _PIXEL_DTYPE_MAP.get(pixel_type, 'uint8')
            num_bands = _xml_int(xml, '{*}Display/{*}NumBands')
            if num_bands is None:
                num_bands = 3 if pixel_type == 'RGB24I' else 1

            self.metadata = SIDDMetadata(
                format='SIDD',
                rows=int(num_rows) if num_rows else 0,
                cols=int(num_cols) if num_cols else 0,
                bands=num_bands,
                axis_order='CYX' if num_bands > 1 else 'YX',
                dtype=dtype_str,
                backend='sarkit',
                num_images=num_images,
                image_index=self.image_index,
                product_creation=_extract_product_creation(xml),
                display=_extract_display(xml),
                geo_data=_extract_geo_data(xml),
                measurement=_extract_measurement(xml),
                exploitation_features=_extract_exploitation_features(xml),
                downstream_reprocessing=(
                    _extract_downstream_reprocessing(xml)
                ),
                error_statistics=_extract_error_statistics_xml(xml),
                radiometric=_extract_radiometric_xml(xml),
                match_info=_extract_match_info_xml(xml),
                compression=_extract_compression(xml),
                digital_elevation_data=(
                    _extract_digital_elevation_data(xml)
                ),
                product_processing=_extract_product_processing(xml),
                annotations=_extract_annotations(xml),
            )

            self._xmltree = xml

            # Detect NITF image compression on the product's image
            # segment.  sarkit's NitfReader.read_image() does not
            # decode J2K, so route compressed products to sarpy when
            # available, otherwise flag for the glymur fallback.
            try:
                self._ic, self._j2k_offset, self._j2k_size = (
                    _product_image_segment_ic(
                        self._reader, self.image_index,
                    )
                )
            except Exception as ic_err:
                logger.debug(
                    "Could not probe image segment IC: %s", ic_err,
                )
                self._ic = _IC_UNCOMPRESSED

            if self._ic in _IC_J2K:
                if _HAS_SARPY:
                    logger.info(
                        "SIDD %s uses J2K (IC=%s); switching to sarpy "
                        "backend for pixel decode.",
                        self.filepath.name, self._ic,
                    )
                    self._reader.close() if hasattr(
                        self._reader, 'close') else None
                    if getattr(self, '_file_handle', None) is not None:
                        self._file_handle.close()
                        self._file_handle = None
                    self.backend = 'sarpy'
                    self._load_metadata_sarpy()
                    return
                elif not _HAS_GLYMUR:
                    raise ValueError(
                        f"SIDD {self.filepath.name} uses J2K "
                        f"(IC={self._ic}) but neither sarpy nor glymur "
                        f"is installed to decode it."
                    )
                else:
                    logger.info(
                        "SIDD %s uses J2K (IC=%s); using glymur "
                        "fallback decoder.",
                        self.filepath.name, self._ic,
                    )

            logger.info(
                "Loaded SIDD %s (%d x %d) via sarkit, image %d of %d, IC=%s",
                self.filepath.name,
                int(num_rows) if num_rows else 0,
                int(num_cols) if num_cols else 0,
                self.image_index,
                num_images,
                self._ic,
            )

        except Exception as e:
            raise ValueError(f"Failed to load SIDD metadata: {e}") from e

    def _load_metadata_sarpy(self) -> None:
        """Load metadata via sarpy (fallback) — all sections."""
        from sarpy.io.product.sidd import SIDDReader as _SarpySIDDReader

        try:
            self._reader = _SarpySIDDReader(str(self.filepath))

            sidd_metas = self._reader.get_sidds_as_tuple()
            num_images = len(sidd_metas)

            if self.image_index >= num_images:
                raise ValueError(
                    f"image_index {self.image_index} out of range, "
                    f"file contains {num_images} product image(s)"
                )

            sm = sidd_metas[self.image_index]
            self._sarpy_meta = sm

            # Get dimensions from data_size
            data_sizes = self._reader.get_data_size_as_tuple()
            shape = data_sizes[self.image_index]
            num_rows = int(shape[0])
            num_cols = int(shape[1])

            pixel_type = _safe_get(
                _safe_get(sm, 'Display'), 'PixelType'
            )
            dtype_str = _PIXEL_DTYPE_MAP.get(pixel_type, 'uint8')
            num_bands = _safe_get(_safe_get(sm, 'Display'), 'NumBands')
            if num_bands is None:
                num_bands = 3 if pixel_type == 'RGB24I' else 1

            self.metadata = SIDDMetadata(
                format='SIDD',
                rows=num_rows,
                cols=num_cols,
                bands=num_bands,
                axis_order='CYX' if num_bands > 1 else 'YX',
                dtype=dtype_str,
                backend='sarpy',
                num_images=num_images,
                image_index=self.image_index,
                product_creation=_extract_product_creation_sarpy(sm),
                display=_extract_display_sarpy(sm),
                geo_data=_extract_geo_data_sarpy(sm),
                measurement=_extract_measurement_sarpy(sm),
                exploitation_features=(
                    _extract_exploitation_features_sarpy(sm)
                ),
                downstream_reprocessing=(
                    _extract_downstream_reprocessing_sarpy(sm)
                ),
                error_statistics=_extract_error_statistics_sarpy(sm),
                radiometric=_extract_radiometric_sarpy(sm),
                match_info=_extract_match_info_sarpy(sm),
                compression=_extract_compression_sarpy(sm),
                digital_elevation_data=(
                    _extract_digital_elevation_data_sarpy(sm)
                ),
                product_processing=_extract_product_processing_sarpy(sm),
            )

            logger.info(
                "Loaded SIDD %s (%d x %d) via sarpy, image %d of %d",
                self.filepath.name, num_rows, num_cols,
                self.image_index, num_images,
            )

        except Exception as e:
            raise ValueError(f"Failed to load SIDD metadata: {e}") from e

    @staticmethod
    def _to_bands(data: np.ndarray) -> np.ndarray:
        """Convert backend pixels to canonical channel-first arrays.

        NITF stores ``RGB24I`` products band-interleaved by pixel,
        and the backends surface that as a structured array with
        one field per band or a plain channel-last array.  Both
        become ``(bands, rows, cols)``, preserving band order.

        Parameters
        ----------
        data : np.ndarray
            Raw pixel data from the backend.

        Returns
        -------
        np.ndarray
            Unstructured channel-first array.  Single-band input
            remains two-dimensional.
        """
        if data.dtype.names is None:
            if data.ndim == 3:
                return np.moveaxis(data, -1, 0)
            return data
        fields = data.dtype.names
        if len(fields) == 1:
            return data[fields[0]]
        return np.stack([data[name] for name in fields], axis=0)

    def read_chip(
        self,
        row_start: int,
        row_end: int,
        col_start: int,
        col_end: int,
        bands: Optional[List[int]] = None,
    ) -> np.ndarray:
        """Read a spatial chip from the SIDD product image.

        Parameters
        ----------
        row_start : int
            Starting row index (inclusive).
        row_end : int
            Ending row index (exclusive).
        col_start : int
            Starting column index (inclusive).
        col_end : int
            Ending column index (exclusive).
        bands : Optional[List[int]]
            Ignored for SIDD.

        Returns
        -------
        np.ndarray
            Image chip data.  Shape ``(rows, cols)`` for a single-band
            product, ``(bands, rows, cols)`` for a multi-band one such
            as ``RGB24I``.

        Raises
        ------
        ValueError
            If indices are out of bounds.
        """
        if row_start < 0 or col_start < 0:
            raise ValueError("Start indices must be non-negative")
        if row_end > self.metadata['rows'] or col_end > self.metadata['cols']:
            raise ValueError("End indices exceed image dimensions")

        if self.backend == 'sarkit':
            if self._cached_image is None:
                self._cached_image = self._to_bands(
                    self._read_image_sarkit(),
                )
            return self._cached_image[
                ..., row_start:row_end, col_start:col_end,
            ]
        else:
            return self._to_bands(
                self._reader[row_start:row_end, col_start:col_end,
                             self.image_index]
            )

    def read_full(self, bands: Optional[List[int]] = None) -> np.ndarray:
        """Read the full SIDD product image.

        Parameters
        ----------
        bands : Optional[List[int]]
            Ignored for SIDD.

        Returns
        -------
        np.ndarray
            Full product image data.  Shape ``(rows, cols)`` for a
            single-band product, ``(bands, rows, cols)`` for a
            multi-band one such as ``RGB24I``.
        """
        if self.backend == 'sarkit':
            if self._cached_image is None:
                self._cached_image = self._to_bands(
                    self._read_image_sarkit(),
                )
            return self._cached_image
        else:
            return self._to_bands(self._reader[:, :, self.image_index])

    def _read_image_sarkit(self) -> np.ndarray:
        """Read the SIDD pixel array via sarkit, decoding J2K if needed.

        sarkit's own ``read_image()`` treats each image segment as a
        raw byte buffer and does not decode J2K codestreams.  When the
        product's image segment uses ``IC=C8`` or ``M8``, we bypass it
        and decode the codestream with glymur instead.  Uncompressed
        products go through ``sarkit.sidd.NitfReader.read_image`` as
        before.
        """
        if self._ic in _IC_J2K:
            return _decode_j2k_segment(
                self._file_handle,
                self._j2k_offset,
                self._j2k_size,
            )
        return self._reader.read_image(self.image_index)

    def get_shape(self) -> Tuple[int, ...]:
        """Get image dimensions.

        Returns
        -------
        Tuple[int, ...]
            ``(rows, cols)``.
        """
        return (self.metadata['rows'], self.metadata['cols'])

    def get_dtype(self) -> np.dtype:
        """Get data type.

        Returns
        -------
        np.dtype
            Data type of the product image.
        """
        return np.dtype(self.metadata['dtype'])

    def close(self) -> None:
        """Close the reader and release resources."""
        self._cached_image = None
        if self.backend == 'sarkit':
            if hasattr(self, '_file_handle') and self._file_handle is not None:
                try:
                    self._file_handle.close()
                except Exception:
                    pass
                self._file_handle = None
        else:
            if hasattr(self, '_reader') and self._reader is not None:
                self._reader.close()
