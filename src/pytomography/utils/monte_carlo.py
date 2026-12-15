"""PyTomography's link to spectmc, the library it reaches out to for everything Monte Carlo in SPECT.

spectmc is told the camera as numbers: :func:`monte_carlo_camera` makes them from PyTomography's description of a camera
(:func:`pytomography.io.SPECT.collimator`, :func:`~pytomography.io.SPECT.detector` and
:func:`~pytomography.io.SPECT.camera`). The Monte Carlo system matrices
(:mod:`pytomography.projectors.SPECT.monte_carlo_system_matrix`) and the PSF kernels
(:class:`~pytomography.transforms.SPECT.SPECTMonteCarloPSFTransform`) use it.
"""
from __future__ import annotations


def spectmc_module():
    """The spectmc module, or an ImportError that says how to install it."""
    try:
        import spectmc
    except ImportError as error:
        raise ImportError('SPECT Monte Carlo and its PSF kernels need spectmc (see the Installation page of the docs)') \
            from error
    return spectmc


def energy_window(window) -> tuple[float, float]:
    """(lower, upper) keV of a window given as a pair or as one of ``proj_meta.energy_windows``."""
    if hasattr(window, 'lower'):
        return float(window.lower), float(window.upper)
    lower, upper = window
    return float(lower), float(upper)


def monte_carlo_camera(collimator: dict, detector: dict, camera: dict):
    """spectmc's camera from PyTomography's description of it.

    Args:
        collimator (dict): :func:`pytomography.io.SPECT.collimator` (a hexagonal-hole parallel collimator).
        detector (dict): :func:`pytomography.io.SPECT.detector`.
        camera (dict): :func:`pytomography.io.SPECT.camera` (its energy resolution and intrinsic resolution).

    Returns:
        spectmc.Camera: the camera, in numbers.

    Raises:
        NotImplementedError: If the collimator's holes are not hexagonal.
    """
    spectmc = spectmc_module()
    if collimator.get('hole_shape', 'hex') != 'hex':
        raise NotImplementedError(f'{collimator.get("code", "the collimator")} has {collimator["hole_shape"]} holes: '
                                  'spectmc models hexagonal holes only')
    resolution = camera['energy_resolution']
    return spectmc.Camera(
        spectmc.Collimator(collimator['hole_diameter'], collimator['septal_thickness'], collimator['hole_length'],
                           material=collimator['material'],
                           lattice_angle_deg=0.0 if collimator.get('rotated') else 90.0),
        crystal_mm=detector['crystal_thickness'], crystal_material=detector['crystal_material'],
        cover_mm=detector['cover_thickness'], cover_material=detector['cover_material'],
        backscatter_mm=detector['backscatter_thickness'], backscatter_material=detector['backscatter_material'],
        energy_resolution=spectmc.energy_resolution(resolution['a'], resolution['b'], resolution['c']),
        intrinsic_fwhm_mm=camera['intrinsic_fwhm_140keV'],
        name=f'{collimator.get("code", "custom")}_{detector["crystal_material"]}-{detector["crystal_thickness"]:.1f}mm')
