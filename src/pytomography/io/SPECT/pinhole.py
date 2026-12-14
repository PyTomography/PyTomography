"""Readers for STIR PinholeSPECTUB geometry files and Interfile pinhole SPECT data.

STIR's ``PinholeSPECTUB`` files store lengths in cm, linear attenuation coefficients in 1/cm and intrinsic detector
PSFs as Gaussian standard deviations in cm. Every value is converted here to PyTomography's units (mm, 1/mm, FWHM in
mm) and LPS object axes.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

import pytomography
from pytomography.metadata import ObjectMeta
from pytomography.metadata.SPECT.pinhole_metadata import (
    PinholeAperture,
    PinholeSPECTProjMeta,
)

_SIGMA_TO_FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))


def _colon_tokens(path: str | Path) -> list[str]:
    """Extracts the value after ``:`` from every non-comment line containing a colon, matching STIR's parser."""
    values: list[str] = []
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith((';', '#')):
                continue
            if ':' in line:
                _, after = line.split(':', 1)
                val = after.strip()
                if val:
                    values.append(val)
    return values


def _parse_interfile_header(path: str | Path) -> dict[str, str]:
    """Parses key := value pairs from a STIR Interfile ``.hs`` or ``.hv`` header."""
    header: dict[str, str] = {}
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith(';'):
                continue
            if ':=' in line:
                key, val = line.split(':=', 1)
                norm_key = key.strip().lstrip('!').strip().lower()
                header[norm_key] = val.strip()
    return header


def _interfile_dtype(header: dict[str, str]) -> np.dtype:
    """Resolves numpy dtype from STIR Interfile number format, bytes per pixel and byte order."""
    fmt = header.get('number format', 'float').lower()
    nbytes = int(header.get('number of bytes per pixel', '4'))
    endian = '<' if 'little' in header.get('imagedata byte order', 'littleendian').lower() else '>'
    if 'float' in fmt:
        return np.dtype(f'{endian}f{nbytes}')
    if 'unsigned' in fmt:
        return np.dtype(f'{endian}u{nbytes}')
    if 'signed' in fmt or 'int' in fmt:
        return np.dtype(f'{endian}i{nbytes}')
    raise ValueError(f'unsupported Interfile number format {fmt!r} ({nbytes} bytes)')


def read_stir_pinhole_geometry(
    detector_file: str | Path,
    collimator_file: str | Path,
    projection_shape: Sequence[int],
    dr: Sequence[float],
    detector_radius: float | Sequence[float],
    *,
    frame_duration: float | Sequence[float] | None = None,
    nuclide: str | None = None,
    units: str | None = 'counts',
) -> PinholeSPECTProjMeta:
    """Reads STIR ``PinholeSPECTUB`` ``detector.txt`` and ``collimator.txt`` files into :class:`PinholeSPECTProjMeta`.

    Converts STIR's ``cm`` lengths to ``mm``, ``1/cm`` crystal attenuation to ``1/mm``, and intrinsic PSF ``Sigma(cm)``
    to ``intrinsic_fwhm`` in ``mm``. Supports polygonal (``pol``) and cylindrical (``cyl``) collimators, single- and
    multi-ring detectors, and single- and multi-pinhole layouts (including ``collimator27_pol.txt``,
    ``collimator27_cyl.txt`` and ``collimator27_pol_MPH.txt`` from STIR's sample files).

    Args:
        detector_file (str | Path): Path to STIR's ``detector.txt`` file.
        collimator_file (str | Path): Path to STIR's ``collimator.txt`` file.
        projection_shape (Sequence[int]): ``(Lr, Lz)``, number of detector pixels along transaxial and axial axes.
        dr (Sequence[float]): ``(dr, dz)``, detector pixel sizes in mm.
        detector_radius (float | Sequence[float]): Distance from the rotation axis to the detector entrance face, in
            mm (one number for a circular orbit, or one per view).
        frame_duration (float | Sequence[float] | None, optional): Frame duration per view, in s. Defaults to None.
        nuclide (str | None, optional): Radionuclide name. Defaults to None.
        units (str | None, optional): Projection units. Defaults to ``'counts'``.

    Returns:
        PinholeSPECTProjMeta: Projection metadata in PyTomography units (mm, degrees, 1/mm).
    """
    det_vals = _colon_tokens(detector_file)
    if len(det_vals) < 8:
        raise ValueError(f'detector file {detector_file} has too few colon-delimited parameters ({len(det_vals)})')
    n_rings = int(det_vals[0])
    if n_rings < 1:
        raise ValueError(f'number of rings must be >= 1, got {n_rings}')
    sigma_cm = float(det_vals[1])
    crystal_thickness_mm = float(det_vals[2]) * 10.0
    crystal_attenuation_per_mm = float(det_vals[3]) / 10.0
    intrinsic_fwhm_mm = sigma_cm * 10.0 * _SIGMA_TO_FWHM

    angles: list[float] = []
    z_offsets: list[float] = []
    cursor = 4
    for ring_idx in range(n_rings):
        if cursor + 4 > len(det_vals):
            raise ValueError(f'detector file {detector_file} ended unexpectedly while reading ring {ring_idx}')
        n_ang = int(det_vals[cursor])
        ang0 = float(det_vals[cursor + 1])
        incr = float(det_vals[cursor + 2])
        z0_mm = float(det_vals[cursor + 3]) * 10.0
        cursor += 4
        if n_ang < 1:
            raise ValueError(f'ring {ring_idx} has invalid Nangles={n_ang}')
        for j in range(n_ang):
            angles.append(ang0 + j * incr)
            z_offsets.append(z0_mm)

    col_vals = _colon_tokens(collimator_file)
    if len(col_vals) < 4:
        raise ValueError(f'collimator file {collimator_file} has too few parameters ({len(col_vals)})')
    collimator_model = col_vals[0].strip().lower()
    if collimator_model not in ('pol', 'cyl'):
        raise ValueError(f'unsupported STIR collimator model {collimator_model!r}; expected "pol" or "cyl"')
    collimator_radius_mm = float(col_vals[1]) * 10.0
    wall_thickness_mm = float(col_vals[2]) * 10.0
    n_holes_expected = int(col_vals[3])

    apertures: list[PinholeAperture] = []
    for row in col_vals[4:]:
        parts = row.split()
        if len(parts) not in (9, 11):
            raise ValueError(
                f'expected 9 or 11 hole fields in {collimator_file}, got {len(parts)}: {row!r}'
            )
        view_idx = int(parts[0]) - 1
        if not (0 <= view_idx < len(angles)):
            raise ValueError(f'hole references detector element {view_idx + 1}, outside 1..{len(angles)}')
        coord1 = float(parts[1])
        yd_mm = float(parts[2]) * 10.0
        z_mm = float(parts[3]) * 10.0
        shape = parts[4].strip().lower()
        dx_mm = float(parts[5]) * 10.0
        dz_mm = float(parts[6]) * 10.0
        if len(parts) == 11:
            angx_deg = float(parts[7])
            angz_deg = float(parts[8])
            accx_deg = float(parts[9])
            accz_deg = float(parts[10])
        else:
            angx_deg = 0.0
            angz_deg = 0.0
            accx_deg = float(parts[7])
            accz_deg = float(parts[8])

        if collimator_model == 'cyl':
            apertures.append(
                PinholeAperture.from_cylindrical(
                    view_index=view_idx,
                    collimator_radius=collimator_radius_mm,
                    view_angle=angles[view_idx],
                    aperture_angle=coord1,
                    radial_offset=yd_mm,
                    z=z_mm,
                    shape=shape,
                    diameter_r=dx_mm,
                    diameter_z=dz_mm,
                    tilt_r=angx_deg,
                    tilt_z=angz_deg,
                    acceptance_r=accx_deg,
                    acceptance_z=accz_deg,
                )
            )
        else:
            apertures.append(
                PinholeAperture(
                    view_index=view_idx,
                    x=coord1 * 10.0,
                    y=yd_mm,
                    z=z_mm,
                    shape=shape,
                    diameter_r=dx_mm,
                    diameter_z=dz_mm,
                    tilt_r=angx_deg,
                    tilt_z=angz_deg,
                    acceptance_r=accx_deg,
                    acceptance_z=accz_deg,
                )
            )

    if len(apertures) != n_holes_expected:
        raise ValueError(
            f'collimator file {collimator_file} declares {n_holes_expected} holes but lists {len(apertures)}'
        )

    return PinholeSPECTProjMeta(
        projection_shape=projection_shape,
        dr=dr,
        angles=angles,
        detector_radii=detector_radius,
        collimator_radius=collimator_radius_mm,
        apertures=apertures,
        z_offsets=z_offsets,
        intrinsic_fwhm=intrinsic_fwhm_mm,
        crystal_thickness=crystal_thickness_mm,
        crystal_attenuation=crystal_attenuation_per_mm,
        collimator_model=collimator_model,
        wall_thickness=wall_thickness_mm,
        frame_duration=frame_duration,
        nuclide=nuclide,
        units=units,
    )


def read_stir_interfile_volume(
    header_file: str | Path,
    *,
    is_attenuation: bool = False,
) -> tuple[torch.Tensor, ObjectMeta]:
    """Reads a 3D STIR Interfile ``.hv``/``.v`` volume into PyTomography's LPS ``[Lx, Ly, Lz]`` layout.

    STIR stores 3D Interfile volumes in ``[z, y_stir, x_stir]`` order with ``y_stir = -y_LPS``; this reader
    transposes to ``[x, y, z]`` and flips the ``y`` axis so the object shares PyTomography's LPS frame and aligns
    directly with :class:`~pytomography.projectors.SPECT.PinholeSPECTSystemMatrix`. When ``is_attenuation=True``,
    values are converted from STIR's ``1/cm`` to ``1/mm``.

    Args:
        header_file (str | Path): Path to the Interfile ``.hv`` header file.
        is_attenuation (bool, optional): Convert voxel values from 1/cm to 1/mm. Defaults to False.

    Returns:
        tuple[torch.Tensor, ObjectMeta]: ``(volume, object_meta)`` with ``volume`` of shape ``[Lx, Ly, Lz]`` on
        ``pytomography.device`` and ``object_meta`` in mm.
    """
    header_path = Path(header_file)
    hdr = _parse_interfile_header(header_path)
    data_name = hdr.get('name of data file')
    if data_name is None:
        raise ValueError(f'Interfile header {header_path} does not specify "name of data file"')
    data_path = header_path.parent / data_name
    lx = int(hdr['matrix size [1]'])
    ly = int(hdr['matrix size [2]'])
    lz = int(hdr['matrix size [3]'])
    dx = float(hdr['scaling factor (mm/pixel) [1]'])
    dy = float(hdr['scaling factor (mm/pixel) [2]'])
    dz = float(hdr['scaling factor (mm/pixel) [3]'])
    offset = int(hdr.get('data offset in bytes', '0'))
    dtype = _interfile_dtype(hdr)
    raw = np.fromfile(data_path, dtype=dtype, offset=offset)
    expected = lx * ly * lz
    if raw.size != expected:
        raise ValueError(f'{data_path} has {raw.size} values, expected {expected} ({lx}x{ly}x{lz})')
    vol = raw.reshape(lz, ly, lx).transpose(2, 1, 0)[:, ::-1, :].copy()
    if is_attenuation:
        vol = vol / 10.0
    tensor = torch.as_tensor(vol, dtype=pytomography.dtype, device=pytomography.device)
    meta = ObjectMeta(
        dr=(dx, dy, dz),
        shape=(lx, ly, lz),
        frame='scanner',
        units='1/mm' if is_attenuation else 'counts',
        modality='NM',
    )
    return tensor, meta


def read_stir_pinhole(
    projection_header: str | Path,
    detector_file: str | Path,
    collimator_file: str | Path,
    *,
    object_header: str | Path | None = None,
    nuclide: str | None = None,
) -> tuple[torch.Tensor, ObjectMeta | None, PinholeSPECTProjMeta]:
    """Reads a STIR ``PinholeSPECTUB`` projection dataset into PyTomography's standard form.

    Loads the Interfile ``.hs``/``.s`` sinogram (transposing STIR's ``[views, Lz, Lr]`` layout to PyTomography's
    ``[views, Lr, Lz]``), parses ``detector.txt`` and ``collimator.txt`` in mm / degrees / 1/mm / FWHM, and
    optionally reads an object ``.hv`` header for ``object_meta``.

    Args:
        projection_header (str | Path): Path to the Interfile ``.hs`` projection header.
        detector_file (str | Path): Path to STIR's ``detector.txt`` file.
        collimator_file (str | Path): Path to STIR's ``collimator.txt`` file.
        object_header (str | Path | None, optional): Optional Interfile ``.hv`` volume header used to build
            ``object_meta`` in mm. Defaults to None.
        nuclide (str | None, optional): Radionuclide name. Defaults to None.

    Returns:
        tuple[torch.Tensor, ObjectMeta | None, PinholeSPECTProjMeta]: ``(projections, object_meta, proj_meta)``
        where ``projections`` has shape ``[views, Lr, Lz]`` on ``pytomography.device`` in counts.
    """
    hs_path = Path(projection_header)
    hdr = _parse_interfile_header(hs_path)
    data_name = hdr.get('name of data file')
    if data_name is None:
        raise ValueError(f'Interfile header {hs_path} does not specify "name of data file"')
    data_path = hs_path.parent / data_name
    lr = int(hdr['matrix size [1]'])
    lz = int(hdr['matrix size [2]'])
    dr_r = float(hdr['scaling factor (mm/pixel) [1]'])
    dr_z = float(hdr['scaling factor (mm/pixel) [2]'])
    n_proj = int(hdr['number of projections'])
    radius_mm = float(hdr['radius'])
    offset = int(hdr.get('data offset in bytes', '0'))
    dtype = _interfile_dtype(hdr)
    raw = np.fromfile(data_path, dtype=dtype, offset=offset)
    expected = n_proj * lz * lr
    if raw.size != expected:
        raise ValueError(f'{data_path} has {raw.size} values, expected {expected} ({n_proj}x{lz}x{lr})')
    # STIR Interfile stores [views, z, r]; PyTomography uses [views, r, z]
    proj_np = raw.reshape(n_proj, lz, lr).transpose(0, 2, 1).copy()
    projections = torch.as_tensor(proj_np, dtype=pytomography.dtype, device=pytomography.device)

    proj_meta = read_stir_pinhole_geometry(
        detector_file=detector_file,
        collimator_file=collimator_file,
        projection_shape=(lr, lz),
        dr=(dr_r, dr_z),
        detector_radius=radius_mm,
        nuclide=nuclide,
    )
    if proj_meta.num_projections != n_proj:
        raise ValueError(
            f'projection header {hs_path} has {n_proj} projections, but {detector_file} defines '
            f'{proj_meta.num_projections} detector views'
        )

    object_meta: ObjectMeta | None = None
    if object_header is not None:
        ohdr = _parse_interfile_header(object_header)
        object_meta = ObjectMeta(
            dr=(
                float(ohdr['scaling factor (mm/pixel) [1]']),
                float(ohdr['scaling factor (mm/pixel) [2]']),
                float(ohdr['scaling factor (mm/pixel) [3]']),
            ),
            shape=(
                int(ohdr['matrix size [1]']),
                int(ohdr['matrix size [2]']),
                int(ohdr['matrix size [3]']),
            ),
            frame='scanner',
            units='counts',
            modality='NM',
        )

    return projections, object_meta, proj_meta
