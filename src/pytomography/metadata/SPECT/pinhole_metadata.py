"""Projection metadata of single-pinhole and multi-pinhole SPECT systems.

All lengths are in mm, angles in degrees, linear attenuation coefficients in 1/mm, and times in s, matching
PyTomography's conventions. Gaussians are given by their full width at half maximum (FWHM) in mm.
"""
from __future__ import annotations

import datetime
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

import pytomography

from ..metadata import ProjMeta
from .spect_metadata import EnergyWindow

VALID_APERTURE_SHAPES = ('round', 'rect')
VALID_COLLIMATOR_MODELS = ('pol', 'cyl')


@dataclass(frozen=True)
class PinholeAperture:
    r"""Geometry of one pinhole aperture belonging to a detector view (immutable).

    Positions are expressed in the view's rotated detector frame ``(u_r, u_n, u_z)``: ``u_r`` runs along the
    detector's transaxial axis :math:`(\cos\beta, -\sin\beta, 0)`, ``u_n`` along the outward detector normal
    :math:`(-\sin\beta, -\cos\beta, 0)`, and ``u_z`` along superior :math:`(0, 0, 1)`. The aperture centre sits at
    ``(x, collimator_radius + y, z_offset + z)`` in that frame.

    Args:
        view_index (int): Zero-based index of the detector view this aperture projects onto.
        x (float, optional): Transaxial position of the aperture centre in the view's detector frame, in mm.
            Defaults to 0.0.
        y (float, optional): Radial offset of the aperture centre from ``collimator_radius`` along the detector
            normal (positive towards the detector), in mm. Defaults to 0.0.
        z (float, optional): Axial offset of the aperture centre from the view's axial centre ``z_offsets[view_index]``,
            in mm. Defaults to 0.0.
        shape (str, optional): Aperture cross-section, ``'round'`` (circular or elliptical) or ``'rect'``
            (rectangular). Defaults to ``'round'``.
        diameter_r (float, optional): Transaxial aperture width or diameter, in mm. Defaults to 1.0.
        diameter_z (float, optional): Axial aperture height or diameter, in mm. Defaults to 1.0.
        tilt_r (float, optional): Transaxial tilt angle of the pinhole axis relative to the detector normal, in
            degrees. Defaults to 0.0.
        tilt_z (float, optional): Axial tilt angle of the pinhole axis relative to the detector normal, in degrees.
            Defaults to 0.0.
        acceptance_r (float, optional): Transaxial acceptance half-angle around ``tilt_r``, in degrees (must lie in
            ``(0, 90)``). Defaults to 45.0.
        acceptance_z (float, optional): Axial acceptance half-angle around ``tilt_z``, in degrees (must lie in
            ``(0, 90)``). Defaults to 45.0.
    """

    view_index: int
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    shape: str = 'round'
    diameter_r: float = 1.0
    diameter_z: float = 1.0
    tilt_r: float = 0.0
    tilt_z: float = 0.0
    acceptance_r: float = 45.0
    acceptance_z: float = 45.0

    def __post_init__(self) -> None:
        if not isinstance(self.view_index, (int, np.integer)) or int(self.view_index) < 0:
            raise ValueError(f'view_index must be a non-negative integer, got {self.view_index!r}')
        object.__setattr__(self, 'view_index', int(self.view_index))
        for field in ('x', 'y', 'z', 'diameter_r', 'diameter_z', 'tilt_r', 'tilt_z', 'acceptance_r', 'acceptance_z'):
            object.__setattr__(self, field, float(getattr(self, field)))
        if self.shape not in VALID_APERTURE_SHAPES:
            raise ValueError(f'aperture shape must be one of {VALID_APERTURE_SHAPES}, got {self.shape!r}')
        if self.diameter_r <= 0.0 or self.diameter_z <= 0.0:
            raise ValueError(
                f'aperture diameters must be positive, got ({self.diameter_r}, {self.diameter_z}) mm'
            )
        if not (0.0 < self.acceptance_r < 90.0) or not (0.0 < self.acceptance_z < 90.0):
            raise ValueError(
                f'acceptance half-angles must lie in (0, 90) degrees, got ({self.acceptance_r}, {self.acceptance_z})'
            )

    @classmethod
    def from_cylindrical(
        cls,
        view_index: int,
        collimator_radius: float,
        view_angle: float,
        aperture_angle: float,
        radial_offset: float = 0.0,
        z: float = 0.0,
        shape: str = 'round',
        diameter_r: float = 1.0,
        diameter_z: float = 1.0,
        tilt_r: float = 0.0,
        tilt_z: float = 0.0,
        acceptance_r: float = 45.0,
        acceptance_z: float = 45.0,
    ) -> PinholeAperture:
        """Creates an aperture placed on a cylindrical collimator shell.

        Follows STIR's cylindrical ``PinholeSPECTUB`` convention: the aperture sits at polar angle
        ``aperture_angle`` on a cylinder of radius ``collimator_radius + radial_offset``, converted into the view's
        rotated detector frame via ``rel = aperture_angle - view_angle``, ``x = r * sin(rel)``,
        ``y = r * cos(rel) - collimator_radius``.

        Args:
            view_index (int): Zero-based index of the detector view.
            collimator_radius (float): Nominal radius of the cylindrical collimator, in mm.
            view_angle (float): Angle of the detector view, in degrees.
            aperture_angle (float): Azimuthal angle of the pinhole on the cylindrical collimator, in degrees.
            radial_offset (float, optional): Offset along the collimator wall thickness from ``collimator_radius``, in
                mm. Defaults to 0.0.
            z (float, optional): Axial offset from the view's axial centre, in mm. Defaults to 0.0.
            shape (str, optional): ``'round'`` or ``'rect'``. Defaults to ``'round'``.
            diameter_r (float, optional): Transaxial aperture width or diameter, in mm. Defaults to 1.0.
            diameter_z (float, optional): Axial aperture height or diameter, in mm. Defaults to 1.0.
            tilt_r (float, optional): Transaxial pinhole axis tilt angle, in degrees. Defaults to 0.0.
            tilt_z (float, optional): Axial pinhole axis tilt angle, in degrees. Defaults to 0.0.
            acceptance_r (float, optional): Transaxial acceptance half-angle, in degrees. Defaults to 45.0.
            acceptance_z (float, optional): Axial acceptance half-angle, in degrees. Defaults to 45.0.

        Returns:
            PinholeAperture: Aperture with detector-frame ``(x, y, z)`` coordinates in mm.
        """
        rel = math.radians(float(aperture_angle) - float(view_angle))
        r_eff = float(collimator_radius) + float(radial_offset)
        x = r_eff * math.sin(rel)
        y = r_eff * math.cos(rel) - float(collimator_radius)
        return cls(
            view_index=view_index,
            x=x,
            y=y,
            z=z,
            shape=shape,
            diameter_r=diameter_r,
            diameter_z=diameter_z,
            tilt_r=tilt_r,
            tilt_z=tilt_z,
            acceptance_r=acceptance_r,
            acceptance_z=acceptance_z,
        )


class PinholeSPECTProjMeta(ProjMeta):
    r"""Projection space of a single-pinhole or multi-pinhole SPECT acquisition.

    Projections have shape ``[views, Lr, Lz]`` for one energy window, with ``z`` rows running foot to head and
    view angles :math:`\beta` in degrees following PyTomography's LPS convention (:class:`SPECTProjMeta`):
    :math:`\beta = 0^\circ` puts the detector anterior (:math:`-y`) and :math:`\beta = 90^\circ` at the patient's
    right (:math:`-x`), with transaxial axis :math:`\hat{r} = (\cos\beta, -\sin\beta, 0)` and outward normal
    :math:`\hat{n} = (-\sin\beta, -\cos\beta, 0)`.

    Multiple :class:`PinholeAperture` entries may reference the same ``view_index`` to describe multi-pinhole
    collimators (including overlapping / multiplexed projections).

    Args:
        projection_shape (Sequence[int]): ``(Lr, Lz)``, number of detector pixels along transaxial and axial axes.
        dr (Sequence[float]): ``(dr, dz)``, detector pixel size in mm.
        angles (Sequence[float]): View angle :math:`\beta` of every detector element, in degrees.
        detector_radii (float | Sequence[float]): Distance from the rotation axis to the detector entrance face of
            every view, in mm (one number for a circular orbit, or one per view).
        collimator_radius (float): Distance from the rotation axis to the pinhole plane or collimator cylinder, in mm.
        apertures (Sequence[PinholeAperture]): Pinhole apertures attached to the views.
        z_offsets (float | Sequence[float], optional): Axial centre :math:`z_0` of each detector view, in mm (one
            number for a single ring, or one per view for multi-ring / helical acquisitions). Defaults to 0.0.
        intrinsic_fwhm (float, optional): Intrinsic detector spatial resolution FWHM, in mm. Defaults to 0.0.
        crystal_thickness (float, optional): Scintillator crystal thickness, in mm. Defaults to 0.0.
        crystal_attenuation (float, optional): Linear attenuation coefficient of the detector crystal, in 1/mm.
            Defaults to 0.0.
        collimator_model (str, optional): ``'pol'`` (polygonal / flat per-view pinhole plate) or ``'cyl'``
            (cylindrical collimator shell). Defaults to ``'pol'``.
        wall_thickness (float, optional): Collimator wall thickness, in mm. Defaults to 0.0.
        energy_windows (Sequence[EnergyWindow] | None, optional): Energy windows of the acquisition, in keV.
            Defaults to None.
        frame_duration (float | Sequence[float] | None, optional): Acquisition time of each view, in s (one number is
            used for every view). Defaults to None.
        acquisition_start (datetime.datetime | None, optional): When the acquisition started. Defaults to None.
        nuclide (str | None, optional): The radionuclide, as the source names it. Defaults to None.
        units (str | None, optional): The units of the projections' values. Defaults to ``'counts'``.
    """

    def __init__(
        self,
        projection_shape: Sequence[int],
        dr: Sequence[float],
        angles: Sequence[float],
        detector_radii: float | Sequence[float],
        collimator_radius: float,
        apertures: Sequence[PinholeAperture],
        *,
        z_offsets: float | Sequence[float] = 0.0,
        intrinsic_fwhm: float = 0.0,
        crystal_thickness: float = 0.0,
        crystal_attenuation: float = 0.0,
        collimator_model: str = 'pol',
        wall_thickness: float = 0.0,
        energy_windows: Sequence[EnergyWindow] | None = None,
        frame_duration: float | Sequence[float] | None = None,
        acquisition_start: datetime.datetime | None = None,
        nuclide: str | None = None,
        units: str | None = 'counts',
    ) -> None:
        if len(projection_shape) != 2 or int(projection_shape[0]) < 1 or int(projection_shape[1]) < 1:
            raise ValueError(f'projection_shape must be two positive integers (Lr, Lz), got {projection_shape!r}')
        if len(dr) != 2 or float(dr[0]) <= 0 or float(dr[1]) <= 0:
            raise ValueError(f'dr must be two positive pixel sizes (dr, dz) in mm, got {dr!r}')
        angles_arr = np.asarray(angles, dtype=np.float64).ravel()
        if angles_arr.size < 1:
            raise ValueError('angles must contain at least one view')
        n_views = int(angles_arr.size)

        if np.ndim(detector_radii) == 0:
            radii_arr = np.full(n_views, float(detector_radii), dtype=np.float64)
        else:
            radii_arr = np.asarray(detector_radii, dtype=np.float64).ravel()
            if radii_arr.size != n_views:
                raise ValueError(
                    f'detector_radii must have {n_views} entries (one per view), got {radii_arr.size}'
                )

        collimator_radius_f = float(collimator_radius)
        if collimator_radius_f <= 0.0:
            raise ValueError(f'collimator_radius must be positive, got {collimator_radius_f} mm')
        if np.any(radii_arr <= 0.0):
            raise ValueError('detector_radii must all be positive')

        if np.ndim(z_offsets) == 0:
            z_arr = np.full(n_views, float(z_offsets), dtype=np.float64)
        else:
            z_arr = np.asarray(z_offsets, dtype=np.float64).ravel()
            if z_arr.size != n_views:
                raise ValueError(f'z_offsets must have {n_views} entries (one per view), got {z_arr.size}')

        if collimator_model not in VALID_COLLIMATOR_MODELS:
            raise ValueError(f'collimator_model must be one of {VALID_COLLIMATOR_MODELS}, got {collimator_model!r}')
        if float(intrinsic_fwhm) < 0.0:
            raise ValueError(f'intrinsic_fwhm must be non-negative, got {intrinsic_fwhm}')
        if float(crystal_thickness) < 0.0:
            raise ValueError(f'crystal_thickness must be non-negative, got {crystal_thickness}')
        if float(crystal_attenuation) < 0.0:
            raise ValueError(f'crystal_attenuation must be non-negative, got {crystal_attenuation}')
        if float(wall_thickness) < 0.0:
            raise ValueError(f'wall_thickness must be non-negative, got {wall_thickness}')

        apertures_tuple = tuple(apertures)
        if not apertures_tuple:
            raise ValueError('apertures must contain at least one PinholeAperture')
        for ap in apertures_tuple:
            if not isinstance(ap, PinholeAperture):
                raise TypeError(f'every entry of apertures must be a PinholeAperture, got {type(ap).__name__}')
            if ap.view_index >= n_views:
                raise ValueError(f'aperture view_index {ap.view_index} is out of range for {n_views} views')
            if collimator_radius_f + ap.y >= radii_arr[ap.view_index]:
                raise ValueError(
                    f'aperture on view {ap.view_index} sits at radial distance {collimator_radius_f + ap.y:.3f} mm, '
                    f'which is not strictly inside detector_radii[{ap.view_index}] = {radii_arr[ap.view_index]:.3f} mm'
                )

        self.angles = torch.as_tensor(angles_arr).to(pytomography.dtype).to(pytomography.device)
        self.dr = (float(dr[0]), float(dr[1]))
        self.detector_radii = radii_arr
        self.radii = radii_arr
        self.collimator_radius = collimator_radius_f
        self.apertures = apertures_tuple
        self.z_offsets = z_arr
        self.intrinsic_fwhm = float(intrinsic_fwhm)
        self.crystal_thickness = float(crystal_thickness)
        self.crystal_attenuation = float(crystal_attenuation)
        self.collimator_model = collimator_model
        self.wall_thickness = float(wall_thickness)
        self.num_projections = n_views
        self.shape = (n_views, int(projection_shape[0]), int(projection_shape[1]))
        self.energy_windows = list(energy_windows) if energy_windows is not None else None
        if frame_duration is not None and np.ndim(frame_duration) == 0:
            frame_duration = np.full(n_views, float(frame_duration), dtype=np.float64)
        self.frame_duration = None if frame_duration is None else np.asarray(frame_duration, dtype=np.float64)
        if self.frame_duration is not None and self.frame_duration.size != n_views:
            raise ValueError(f'frame_duration must have {n_views} entries, got {self.frame_duration.size}')
        self.acquisition_start = acquisition_start
        self.nuclide = nuclide
        self.units = units

        by_view: list[list[PinholeAperture]] = [[] for _ in range(n_views)]
        for ap in apertures_tuple:
            by_view[ap.view_index].append(ap)
        self._apertures_by_view = tuple(tuple(v) for v in by_view)

    def apertures_for_view(self, view_index: int) -> tuple[PinholeAperture, ...]:
        """All pinhole apertures projecting onto ``view_index``.

        Args:
            view_index (int): Zero-based view index.

        Returns:
            tuple[PinholeAperture, ...]: Apertures belonging to that view.
        """
        return self._apertures_by_view[int(view_index)]

    @classmethod
    def single_pinhole(
        cls,
        projection_shape: Sequence[int],
        dr: Sequence[float],
        angles: Sequence[float],
        detector_radii: float | Sequence[float],
        collimator_radius: float,
        diameter: float | Sequence[float] = 1.0,
        *,
        shape: str = 'round',
        acceptance_angle: float | Sequence[float] = 45.0,
        tilt_angle: float | Sequence[float] = 0.0,
        aperture_offset: Sequence[float] = (0.0, 0.0, 0.0),
        z_offsets: float | Sequence[float] = 0.0,
        intrinsic_fwhm: float = 0.0,
        crystal_thickness: float = 0.0,
        crystal_attenuation: float = 0.0,
        wall_thickness: float = 0.0,
        energy_windows: Sequence[EnergyWindow] | None = None,
        frame_duration: float | Sequence[float] | None = None,
        acquisition_start: datetime.datetime | None = None,
        nuclide: str | None = None,
        units: str | None = 'counts',
    ) -> PinholeSPECTProjMeta:
        """Convenience constructor for a rotating single-pinhole camera with identical aperture geometry at every view.

        Args:
            projection_shape (Sequence[int]): ``(Lr, Lz)``, number of detector pixels.
            dr (Sequence[float]): ``(dr, dz)``, detector pixel size in mm.
            angles (Sequence[float]): View angles :math:`\\beta`, in degrees.
            detector_radii (float | Sequence[float]): Axis-to-detector distance(s), in mm.
            collimator_radius (float): Axis-to-pinhole distance, in mm.
            diameter (float | Sequence[float], optional): Aperture width/diameter in mm (one number for symmetric
                apertures, or ``(diameter_r, diameter_z)``). Defaults to 1.0.
            shape (str, optional): ``'round'`` or ``'rect'``. Defaults to ``'round'``.
            acceptance_angle (float | Sequence[float], optional): Acceptance half-angle in degrees (one number, or
                ``(acceptance_r, acceptance_z)``). Defaults to 45.0.
            tilt_angle (float | Sequence[float], optional): Pinhole axis tilt angle in degrees (one number, or
                ``(tilt_r, tilt_z)``). Defaults to 0.0.
            aperture_offset (Sequence[float], optional): Local ``(x, y, z)`` offset of the pinhole in mm. Defaults to
                ``(0.0, 0.0, 0.0)``.
            z_offsets (float | Sequence[float], optional): Axial centre of each view, in mm. Defaults to 0.0.
            intrinsic_fwhm (float, optional): Intrinsic detector spatial resolution FWHM, in mm. Defaults to 0.0.
            crystal_thickness (float, optional): Detector crystal thickness, in mm. Defaults to 0.0.
            crystal_attenuation (float, optional): Crystal linear attenuation coefficient, in 1/mm. Defaults to 0.0.
            wall_thickness (float, optional): Collimator wall thickness, in mm. Defaults to 0.0.
            energy_windows (Sequence[EnergyWindow] | None, optional): Energy windows, in keV. Defaults to None.
            frame_duration (float | Sequence[float] | None, optional): Frame duration per view, in s. Defaults to None.
            acquisition_start (datetime.datetime | None, optional): Acquisition start time. Defaults to None.
            nuclide (str | None, optional): Radionuclide name. Defaults to None.
            units (str | None, optional): Projection units. Defaults to ``'counts'``.

        Returns:
            PinholeSPECTProjMeta: Single-pinhole projection metadata.
        """
        diam_r, diam_z = (float(diameter), float(diameter)) if np.ndim(diameter) == 0 else (float(diameter[0]), float(diameter[1]))
        acc_r, acc_z = (
            (float(acceptance_angle), float(acceptance_angle))
            if np.ndim(acceptance_angle) == 0
            else (float(acceptance_angle[0]), float(acceptance_angle[1]))
        )
        t_r, t_z = (
            (float(tilt_angle), float(tilt_angle))
            if np.ndim(tilt_angle) == 0
            else (float(tilt_angle[0]), float(tilt_angle[1]))
        )
        ox, oy, oz = (float(aperture_offset[0]), float(aperture_offset[1]), float(aperture_offset[2]))
        n_views = len(angles)
        apertures = [
            PinholeAperture(
                view_index=v,
                x=ox,
                y=oy,
                z=oz,
                shape=shape,
                diameter_r=diam_r,
                diameter_z=diam_z,
                tilt_r=t_r,
                tilt_z=t_z,
                acceptance_r=acc_r,
                acceptance_z=acc_z,
            )
            for v in range(n_views)
        ]
        return cls(
            projection_shape=projection_shape,
            dr=dr,
            angles=angles,
            detector_radii=detector_radii,
            collimator_radius=collimator_radius,
            apertures=apertures,
            z_offsets=z_offsets,
            intrinsic_fwhm=intrinsic_fwhm,
            crystal_thickness=crystal_thickness,
            crystal_attenuation=crystal_attenuation,
            collimator_model='pol',
            wall_thickness=wall_thickness,
            energy_windows=energy_windows,
            frame_duration=frame_duration,
            acquisition_start=acquisition_start,
            nuclide=nuclide,
            units=units,
        )
