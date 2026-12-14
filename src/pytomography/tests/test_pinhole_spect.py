"""Tests for pinhole and multi-pinhole SPECT metadata, STIR geometry readers, and PinholeSPECTSystemMatrix.

Covers the SystemMatrixContract (exact adjointness, subset partitioning, non-negativity) for both single-pinhole
and multi-pinhole geometries, analytic physics checks (pinhole inversion and magnification, cos^3/b^2 sensitivity,
acceptance cones, multi-pinhole superposition, uniform-slab attenuation, DOI parallax shift, intrinsic Gaussian PSF),
STIR PinholeSPECTUB polygonal/cylindrical/multi-pinhole geometry parsing, iterative reconstructions (OSEM, CGLS,
BSREM with RelativeDifferencePrior), and memory estimation.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from contracts import SystemMatrixContract

import pytomography
from pytomography.algorithms import BSREM, CGLS, OSEM
from pytomography.io.SPECT import (
    read_stir_interfile_volume,
    read_stir_pinhole,
    read_stir_pinhole_geometry,
)
from pytomography.likelihoods import NegativeMSELikelihood, PoissonLogLikelihood
from pytomography.metadata import ObjectMeta
from pytomography.metadata.SPECT import PinholeAperture, PinholeSPECTProjMeta
from pytomography.priors import RelativeDifferencePrior
from pytomography.projectors.SPECT import PinholeSPECTSystemMatrix
from pytomography.transforms.SPECT import AdditiveTermTransform, CutOffTransform

DEV = pytomography.device


def _tiny_single_pinhole(
    *,
    shape: str = 'round',
    intrinsic_fwhm: float = 0.8,
    crystal_thickness: float = 3.0,
    crystal_attenuation: float = 0.4,
    psf_correction: bool = True,
    doi_correction: bool = False,
    with_attenuation: bool = False,
    cache_views: bool = True,
    frame_duration: float | list[float] | None = None,
    seed: int = 0,
):
    gen = torch.Generator().manual_seed(seed)
    object_meta = ObjectMeta(dr=(1.0, 1.0, 1.0), shape=(16, 16, 12))
    angles = np.linspace(0.0, 360.0, 12, endpoint=False)
    proj_meta = PinholeSPECTProjMeta.single_pinhole(
        projection_shape=(24, 18),
        dr=(1.2, 1.2),
        angles=angles,
        detector_radii=55.0,
        collimator_radius=28.0,
        diameter=1.2,
        shape=shape,
        acceptance_angle=45.0,
        intrinsic_fwhm=intrinsic_fwhm,
        crystal_thickness=crystal_thickness,
        crystal_attenuation=crystal_attenuation,
        frame_duration=frame_duration,
    )
    att_map = (0.015 * torch.rand(16, 16, 12, generator=gen)) if with_attenuation else None
    sm = PinholeSPECTSystemMatrix(
        object_meta,
        proj_meta,
        attenuation_map=att_map,
        object_radius=7.5,
        psf_correction=psf_correction,
        doi_correction=doi_correction,
        cache_views=cache_views,
    )
    f = torch.rand(16, 16, 12, generator=gen, dtype=pytomography.dtype).to(DEV)
    g = torch.rand(12, 24, 18, generator=gen, dtype=pytomography.dtype).to(DEV)
    return sm, f, g


def _tiny_multi_pinhole(*, seed: int = 1, collimator_model: str = 'pol'):
    gen = torch.Generator().manual_seed(seed)
    object_meta = ObjectMeta(dr=(1.0, 1.0, 1.0), shape=(16, 16, 12))
    angles = np.linspace(0.0, 360.0, 12, endpoint=False)
    collimator_radius = 28.0
    apertures: list[PinholeAperture] = []
    if collimator_model == 'pol':
        offsets = [(-4.0, 0.0), (4.0, 0.0), (0.0, -3.5), (0.0, 3.5)]
        for v in range(len(angles)):
            for ox, oz in offsets:
                apertures.append(
                    PinholeAperture(
                        view_index=v,
                        x=ox,
                        y=0.0,
                        z=oz,
                        shape='rect',
                        diameter_r=1.1,
                        diameter_z=1.1,
                        acceptance_r=38.0,
                        acceptance_z=38.0,
                    )
                )
    else:
        for v, ang in enumerate(angles):
            for rel_deg in (-12.0, 12.0):
                apertures.append(
                    PinholeAperture.from_cylindrical(
                        view_index=v,
                        collimator_radius=collimator_radius,
                        view_angle=float(ang),
                        aperture_angle=float(ang) + rel_deg,
                        shape='round',
                        diameter_r=1.2,
                        diameter_z=1.2,
                        acceptance_r=40.0,
                        acceptance_z=40.0,
                    )
                )
    proj_meta = PinholeSPECTProjMeta(
        projection_shape=(28, 22),
        dr=(1.2, 1.2),
        angles=angles,
        detector_radii=55.0,
        collimator_radius=collimator_radius,
        apertures=apertures,
        intrinsic_fwhm=0.8,
        crystal_thickness=3.0,
        crystal_attenuation=0.4,
        collimator_model=collimator_model,
    )
    sm = PinholeSPECTSystemMatrix(
        object_meta,
        proj_meta,
        object_radius=7.5,
        psf_correction=True,
    )
    f = torch.rand(16, 16, 12, generator=gen, dtype=pytomography.dtype).to(DEV)
    g = torch.rand(12, 28, 22, generator=gen, dtype=pytomography.dtype).to(DEV)
    return sm, f, g


# ------------------------------------------------------------------ SystemMatrixContract
class TestPinholeSystemMatrix(SystemMatrixContract):
    n_subsets = 3
    # Sparse transpose + symmetric conv_transpose1d are exact to float32 rounding (~1e-6).
    adjoint_rtol = 1e-5

    def make(self):
        return _tiny_single_pinhole(with_attenuation=True, psf_correction=True)


class TestMultiPinholeSystemMatrix(SystemMatrixContract):
    n_subsets = 4
    adjoint_rtol = 1e-5

    def make(self):
        return _tiny_multi_pinhole(collimator_model='pol')


class TestCylindricalMultiPinholeSystemMatrix(SystemMatrixContract):
    n_subsets = 3
    adjoint_rtol = 1e-5

    def make(self):
        return _tiny_multi_pinhole(collimator_model='cyl')


# ------------------------------------------------------------------ Adjointness across all modes
@pytest.mark.parametrize('shape', ['round', 'rect'])
@pytest.mark.parametrize('doi_correction', [False, True])
@pytest.mark.parametrize('cache_views', [True, False])
def test_exact_adjoint_across_physics_and_caching(shape, doi_correction, cache_views):
    sm, f, g = _tiny_single_pinhole(
        shape=shape,
        doi_correction=doi_correction,
        with_attenuation=True,
        cache_views=cache_views,
        frame_duration=np.linspace(0.5, 1.5, 12).tolist(),
    )
    sm.set_n_subsets(3)
    for subset_idx in (None, 1):
        gs = g if subset_idx is None else sm.get_projection_subset(g, subset_idx)
        lhs = (sm.forward(f, subset_idx).cpu().double() * gs.cpu().double()).sum()
        rhs = (f.cpu().double() * sm.backward(gs, subset_idx).cpu().double()).sum()
        assert lhs.item() > 0.0
        assert abs(lhs.item() - rhs.item()) <= 1e-5 * abs(lhs.item())


def test_cached_and_streaming_modes_match_exactly():
    sm_cached, f, g = _tiny_single_pinhole(with_attenuation=True, doi_correction=True, cache_views=True)
    sm_stream, _, _ = _tiny_single_pinhole(with_attenuation=True, doi_correction=True, cache_views=False)
    # single precision: the two modes add the same terms in a different order (a few 1e-6 apart on CUDA)
    torch.testing.assert_close(sm_cached.forward(f), sm_stream.forward(f), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sm_cached.backward(g), sm_stream.backward(g), rtol=1e-5, atol=1e-6)


def test_double_precision_adjoint_to_machine_precision():
    if torch.device(DEV).type == 'mps':
        pytest.skip('Apple MPS does not support float64')
    prev = pytomography.dtype
    pytomography.set_dtype(torch.float64)
    try:
        sm, f, g = _tiny_single_pinhole(shape='round', doi_correction=True, with_attenuation=True)
        lhs = (sm.forward(f) * g).sum()
        rhs = (f * sm.backward(g)).sum()
        assert abs(lhs.item() - rhs.item()) <= 1e-12 * abs(lhs.item())
    finally:
        pytomography.set_dtype(prev)


# ------------------------------------------------------------------ Analytic pinhole physics checks
def test_pinhole_inversion_and_magnification_match_geometry():
    """An off-axis point source at (x, y, z) projects through a centred pinhole with exact inversion and
    magnification m = (R_det - R_col) / (R_col - u_n) across all detector angles."""
    object_meta = ObjectMeta(dr=(1.0, 1.0, 1.0), shape=(21, 21, 21))
    r_col = 30.0
    r_det = 75.0  # focal length f = 45 mm -> m = 1.5 at centre
    dr_r, dr_z = 0.5, 0.5
    lr, lz = 121, 121
    angles = [0.0, 90.0, 180.0, 270.0]
    proj_meta = PinholeSPECTProjMeta.single_pinhole(
        projection_shape=(lr, lz),
        dr=(dr_r, dr_z),
        angles=angles,
        detector_radii=r_det,
        collimator_radius=r_col,
        diameter=0.4,
        shape='rect',
        acceptance_angle=60.0,
        intrinsic_fwhm=0.0,
    )
    sm = PinholeSPECTSystemMatrix(object_meta, proj_meta, psf_correction=False)

    # Single voxel at (ix=15, iy=7, iz=13) -> (x=+5, y=-3, z=+3) mm in LPS
    obj = torch.zeros((21, 21, 21), dtype=pytomography.dtype, device=DEV)
    obj[15, 7, 13] = 1.0
    vx, vy, vz = 5.0, -3.0, 3.0

    proj = sm.forward(obj).cpu().numpy()
    r_coords = (np.arange(lr) - (lr - 1) / 2.0) * dr_r
    z_coords = (np.arange(lz) - (lz - 1) / 2.0) * dr_z

    for idx, beta in enumerate(angles):
        b = math.radians(beta)
        u_r = vx * math.cos(b) - vy * math.sin(b)
        u_n = -vx * math.sin(b) - vy * math.cos(b)
        mag = (r_det - r_col) / (r_col - u_n)
        expected_r = -mag * u_r
        expected_z = -mag * vz

        view = proj[idx]
        total = view.sum()
        assert total > 0.0
        centroid_r = (view.sum(axis=1) * r_coords).sum() / total
        centroid_z = (view.sum(axis=0) * z_coords).sum() / total
        assert centroid_r == pytest.approx(expected_r, abs=0.05)
        assert centroid_z == pytest.approx(expected_z, abs=0.05)


def test_geometric_sensitivity_follows_cos_cubed_over_distance_squared():
    """Total projected counts of an isolated voxel follow d_ref^2 * cos(psi) / d_vh^2 = d_ref^2 * cos^3(psi) / b^2."""
    object_meta = ObjectMeta(dr=(1.0, 1.0, 1.0), shape=(21, 21, 21))
    r_col = 30.0
    r_det = 60.0
    proj_meta = PinholeSPECTProjMeta.single_pinhole(
        projection_shape=(121, 121),
        dr=(1.0, 1.0),
        angles=[0.0],
        detector_radii=r_det,
        collimator_radius=r_col,
        diameter=1.0,
        shape='round',
        acceptance_angle=60.0,
        intrinsic_fwhm=0.0,
    )
    sm = PinholeSPECTSystemMatrix(object_meta, proj_meta, object_radius=10.0, psf_correction=False)

    # Compare on-axis voxel (0, 0, 0) vs off-axis voxel (+6, -4, +3) mm (both strictly inside 10mm cylinder)
    # At beta=0: u_r = x, u_n = -y, u_z = z
    for (ix, iy, iz), (vx, vy, vz) in [((10, 10, 10), (0.0, 0.0, 0.0)), ((16, 6, 13), (6.0, -4.0, 3.0))]:
        obj = torch.zeros((21, 21, 21), dtype=pytomography.dtype, device=DEV)
        obj[ix, iy, iz] = 1.0
        total = float(sm.forward(obj).sum().item())
        u_r, u_n, u_z = vx, -vy, vz
        b = r_col - u_n
        d_vh_sq = u_r**2 + b**2 + u_z**2
        cos_psi = b / math.sqrt(d_vh_sq)
        expected = ((r_col - 10.0) ** 2 / d_vh_sq) * cos_psi
        assert total == pytest.approx(expected, rel=1e-4)


def test_acceptance_cone_excludes_voxels_outside_pinhole_fov():
    object_meta = ObjectMeta(dr=(1.0, 1.0, 1.0), shape=(21, 21, 21))
    proj_meta = PinholeSPECTProjMeta.single_pinhole(
        projection_shape=(64, 64),
        dr=(1.0, 1.0),
        angles=[0.0],
        detector_radii=60.0,
        collimator_radius=30.0,
        diameter=1.0,
        acceptance_angle=10.0,
    )
    sm = PinholeSPECTSystemMatrix(object_meta, proj_meta, psf_correction=False)
    # Voxel at x=+9 mm, y=0 -> atan2(-9, 30) = -16.7 deg, outside +-10 deg
    outside = torch.zeros((21, 21, 21), dtype=pytomography.dtype, device=DEV)
    outside[19, 10, 10] = 1.0
    assert float(sm.forward(outside).sum().item()) == 0.0
    # Voxel at x=+3 mm, y=0 -> atan2(-3, 30) = -5.7 deg, inside +-10 deg
    inside = torch.zeros((21, 21, 21), dtype=pytomography.dtype, device=DEV)
    inside[13, 10, 10] = 1.0
    assert float(sm.forward(inside).sum().item()) > 0.0


def test_multi_pinhole_projection_is_exact_sum_of_individual_apertures():
    object_meta = ObjectMeta(dr=(1.0, 1.0, 1.0), shape=(15, 15, 11))
    angles = [0.0, 90.0, 180.0, 270.0]
    offsets = [(-4.0, 0.0), (4.0, 0.0), (0.0, 3.0)]
    all_aps = [
        PinholeAperture(view_index=v, x=ox, z=oz, shape='rect', diameter_r=1.0, diameter_z=1.0, acceptance_r=40.0, acceptance_z=40.0)
        for v in range(len(angles))
        for (ox, oz) in offsets
    ]
    mph_meta = PinholeSPECTProjMeta(
        projection_shape=(32, 24),
        dr=(1.0, 1.0),
        angles=angles,
        detector_radii=55.0,
        collimator_radius=28.0,
        apertures=all_aps,
        intrinsic_fwhm=0.8,
    )
    sm_mph = PinholeSPECTSystemMatrix(object_meta, mph_meta, object_radius=6.5, psf_correction=True)
    f = torch.rand((15, 15, 11), generator=torch.Generator().manual_seed(9), dtype=pytomography.dtype).to(DEV)
    proj_sum = torch.zeros((len(angles), 32, 24), device=DEV, dtype=pytomography.dtype)
    for ox, oz in offsets:
        single_meta = PinholeSPECTProjMeta.single_pinhole(
            projection_shape=(32, 24),
            dr=(1.0, 1.0),
            angles=angles,
            detector_radii=55.0,
            collimator_radius=28.0,
            diameter=1.0,
            shape='rect',
            acceptance_angle=40.0,
            aperture_offset=(ox, 0.0, oz),
            intrinsic_fwhm=0.8,
        )
        proj_sum += PinholeSPECTSystemMatrix(object_meta, single_meta, object_radius=6.5, psf_correction=True).forward(f)
    torch.testing.assert_close(sm_mph.forward(f), proj_sum, rtol=1e-5, atol=1e-6)


def test_uniform_attenuation_matches_analytic_beer_lambert():
    """A central voxel in a uniform attenuating cube experiences exp(-mu * L) along the normal ray."""
    object_meta = ObjectMeta(dr=(1.0, 1.0, 1.0), shape=(15, 15, 15))
    mu_val = 0.02  # 1/mm
    att_map = torch.full((15, 15, 15), mu_val, dtype=pytomography.dtype)
    proj_meta = PinholeSPECTProjMeta.single_pinhole(
        projection_shape=(31, 31),
        dr=(1.0, 1.0),
        angles=[0.0],
        detector_radii=60.0,
        collimator_radius=30.0,
        diameter=1.0,
        shape='rect',
    )
    sm_no_att = PinholeSPECTSystemMatrix(object_meta, proj_meta, psf_correction=False)
    sm_att = PinholeSPECTSystemMatrix(object_meta, proj_meta, attenuation_map=att_map, psf_correction=False)
    obj = torch.zeros((15, 15, 15), dtype=pytomography.dtype, device=DEV)
    obj[7, 7, 7] = 1.0
    # From centre of 15 mm cube to front face (-y edge) is exactly 7.5 mm.
    ratio = float(sm_att.forward(obj).sum().item()) / float(sm_no_att.forward(obj).sum().item())
    assert ratio == pytest.approx(math.exp(-mu_val * 7.5), rel=1e-5)


def test_doi_correction_shifts_oblique_centroid_with_crystal_attenuation():
    """For an oblique ray entering a thick crystal, higher crystal attenuation shifts the mean interaction depth
    closer to the entrance face, pulling the projected centroid inward toward the detector centre."""
    object_meta = ObjectMeta(dr=(1.0, 1.0, 1.0), shape=(15, 15, 15))
    r_coords = (np.arange(81) - 40.0) * 0.5
    obj = torch.zeros((15, 15, 15), dtype=pytomography.dtype, device=DEV)
    obj[13, 7, 7] = 1.0  # x = +6 mm -> oblique ray through centred pinhole

    centroids = []
    for mu_cr in (0.01, 0.8):
        proj_meta = PinholeSPECTProjMeta.single_pinhole(
            projection_shape=(81, 41),
            dr=(0.5, 0.5),
            angles=[0.0],
            detector_radii=50.0,
            collimator_radius=25.0,
            diameter=0.8,
            shape='rect',
            crystal_thickness=12.0,
            crystal_attenuation=mu_cr,
        )
        sm = PinholeSPECTSystemMatrix(object_meta, proj_meta, psf_correction=False, doi_correction=True, doi_samples=9)
        view = sm.forward(obj)[0].cpu().numpy()
        centroids.append(float((view.sum(axis=1) * r_coords).sum() / view.sum()))

    # Ray projects to negative r; stronger attenuation shifts interaction shallower -> smaller |centroid|
    assert centroids[0] < centroids[1] < 0.0


def test_intrinsic_psf_conserves_counts_and_matches_expected_fwhm():
    object_meta = ObjectMeta(dr=(1.0, 1.0, 1.0), shape=(9, 9, 9))
    fwhm_mm = 3.0
    dr_det = 0.5
    proj_meta = PinholeSPECTProjMeta.single_pinhole(
        projection_shape=(65, 65),
        dr=(dr_det, dr_det),
        angles=[0.0],
        detector_radii=60.0,
        collimator_radius=30.0,
        diameter=0.05,  # negligible geometric aperture relative to 3 mm intrinsic FWHM
        shape='rect',
        intrinsic_fwhm=fwhm_mm,
    )
    sm_no_psf = PinholeSPECTSystemMatrix(object_meta, proj_meta, psf_correction=False)
    sm_psf = PinholeSPECTSystemMatrix(object_meta, proj_meta, psf_correction=True, n_sigmas=4.0)
    obj = torch.zeros((9, 9, 9), dtype=pytomography.dtype, device=DEV)
    obj[4, 4, 4] = 1.0
    p0 = sm_no_psf.forward(obj)[0].cpu().numpy()
    p1 = sm_psf.forward(obj)[0].cpu().numpy()
    assert p1.sum() == pytest.approx(p0.sum(), rel=1e-4)
    profile = p1.sum(axis=1)
    r_coords = (np.arange(65) - 32.0) * dr_det
    var = float(((r_coords**2) * profile).sum() / profile.sum())
    measured_fwhm = math.sqrt(var) * (2.0 * math.sqrt(2.0 * math.log(2.0)))
    assert measured_fwhm == pytest.approx(fwhm_mm, rel=0.03)


def test_projection_transforms_are_applied():
    sm, f, g = _tiny_single_pinhole()
    mask = torch.ones(24, 18, device=DEV, dtype=pytomography.dtype)
    mask[:4] = 0
    mask[:, -3:] = 0
    sm_t = PinholeSPECTSystemMatrix(
        sm.object_meta,
        sm.proj_meta,
        object_radius=7.5,
        proj2proj_transforms=[CutOffTransform(mask), AdditiveTermTransform(1.5)],
    )
    sm.set_n_subsets(3)
    sm_t.set_n_subsets(3)
    for subset_idx in (None, 1):
        gs = g if subset_idx is None else sm.get_projection_subset(g, subset_idx)
        torch.testing.assert_close(sm_t.forward(f, subset_idx), sm.forward(f, subset_idx) * mask + 1.5)
        torch.testing.assert_close(sm_t.backward(gs, subset_idx), sm.backward(gs * mask, subset_idx))


# ------------------------------------------------------------------ STIR PinholeSPECTUB geometry & Interfile IO
def test_read_stir_pinhole_geometry_pol_cyl_and_mph(tmp_path):
    det_txt = tmp_path / 'detector.txt'
    det_txt.write_text(
        '; STIR sample detector\n'
        'number of rings: 1\n'
        'Sigma(cm): 0.12\n'
        'Crystal thickness (cm): 0.8\n'
        'Crystal attenuation coefficient: 2.22\n'
        'Nangles: 4\n'
        'ang0(deg): 0.\n'
        'incr(deg): 90.\n'
        'z0(cm): 0.\n',
        encoding='utf-8',
    )

    # 1. Polygonal multi-pinhole (2 holes per view = 8 holes)
    col_mph = tmp_path / 'collimator_mph.txt'
    rows = []
    for v in range(1, 5):
        rows.append(f'h{2*v-1}: {v} -0.5 0.0 0.0 rect 0.113 0.113 0. 0. 26.5 26.5')
        rows.append(f'h{2*v}: {v} 0.5 0.0 0.2 round 0.12 0.10 5. -3. 30. 25.')
    col_mph.write_text(
        'Model (cyl/pol): pol\n'
        'Collimator radius(cm): 15.\n'
        'Wall thickness (cm): 1.0\n'
        'Number of holes: 8\n' + '\n'.join(rows) + '\n',
        encoding='utf-8',
    )
    meta_mph = read_stir_pinhole_geometry(det_txt, col_mph, projection_shape=(32, 24), dr=(2.0, 2.0), detector_radius=250.0)
    assert meta_mph.num_projections == 4
    assert len(meta_mph.apertures) == 8
    assert len(meta_mph.apertures_for_view(0)) == 2
    assert meta_mph.collimator_radius == pytest.approx(150.0)
    assert meta_mph.crystal_thickness == pytest.approx(8.0)
    assert meta_mph.crystal_attenuation == pytest.approx(0.222)
    assert meta_mph.intrinsic_fwhm == pytest.approx(1.2 * 2.0 * math.sqrt(2.0 * math.log(2.0)))
    ap0, ap1 = meta_mph.apertures_for_view(0)
    assert ap0.x == pytest.approx(-5.0) and ap0.shape == 'rect' and ap0.diameter_r == pytest.approx(1.13)
    assert ap1.x == pytest.approx(5.0) and ap1.z == pytest.approx(2.0) and ap1.shape == 'round'
    assert ap1.tilt_r == pytest.approx(5.0) and ap1.tilt_z == pytest.approx(-3.0)

    # 2. Cylindrical collimator (11-field format with explicit tilt angles)
    col_cyl = tmp_path / 'collimator_cyl.txt'
    cyl_rows = [f'h{v}: {v} {90.0 * (v - 1) + 10.0} 0.0 0.0 round 0.1 0.1 0. 0. 35. 35.' for v in range(1, 5)]
    col_cyl.write_text(
        'Model (cyl/pol): cyl\n'
        'Collimator radius(cm): 15.\n'
        'Wall thickness (cm): 1.0\n'
        'Number of holes: 4\n' + '\n'.join(cyl_rows) + '\n',
        encoding='utf-8',
    )
    meta_cyl = read_stir_pinhole_geometry(det_txt, col_cyl, projection_shape=(32, 24), dr=(2.0, 2.0), detector_radius=250.0)
    assert meta_cyl.collimator_model == 'cyl'
    ap_c0 = meta_cyl.apertures_for_view(0)[0]
    assert ap_c0.x == pytest.approx(150.0 * math.sin(math.radians(10.0)))
    assert ap_c0.y == pytest.approx(150.0 * math.cos(math.radians(10.0)) - 150.0)

    # 3. Legacy 9-field cylindrical collimator (matching STIR sample collimator27_cyl.txt without angx/angz)
    col_cyl9 = tmp_path / 'collimator_cyl9.txt'
    cyl9_rows = [f'h{v}: {v} {90.0 * (v - 1)} 0.0 0.0 rect 0.113 0.113 26.5 26.5' for v in range(1, 5)]
    col_cyl9.write_text(
        'Model (cyl/pol): cyl\n'
        'Collimator radius(cm): 15.\n'
        'Wall thickness (cm): 1.0\n'
        'Number of holes: 4\n' + '\n'.join(cyl9_rows) + '\n',
        encoding='utf-8',
    )
    meta_cyl9 = read_stir_pinhole_geometry(
        det_txt, col_cyl9, projection_shape=(32, 24), dr=(2.0, 2.0), detector_radius=250.0
    )
    ap_9 = meta_cyl9.apertures_for_view(0)[0]
    assert ap_9.tilt_r == 0.0 and ap_9.tilt_z == 0.0
    assert ap_9.acceptance_r == pytest.approx(26.5) and ap_9.acceptance_z == pytest.approx(26.5)


def test_read_stir_pinhole_interfile_round_trip(tmp_path):
    det_txt = tmp_path / 'detector.txt'
    det_txt.write_text(
        'number of rings: 1\nSigma(cm): 0.0\nCrystal thickness (cm): 0.3\n'
        'Crystal attenuation coefficient: 4.0\nNangles: 2\nang0(deg): 0.\nincr(deg): 90.\nz0(cm): 0.\n',
        encoding='utf-8',
    )
    col_txt = tmp_path / 'collimator.txt'
    col_txt.write_text(
        'Model (cyl/pol): pol\nCollimator radius(cm): 3.0\nWall thickness (cm): 0.5\nNumber of holes: 2\n'
        'h1: 1 0. 0. 0. round 0.1 0.1 0. 0. 45. 45.\n'
        'h2: 2 0. 0. 0. round 0.1 0.1 0. 0. 45. 45.\n',
        encoding='utf-8',
    )
    # Create synthetic [views=2, Lz=6, Lr=8] binary .s and [Lz=4, Ly=5, Lx=6] .v
    s_data = np.arange(2 * 6 * 8, dtype='<f4').reshape(2, 6, 8)
    (tmp_path / 'proj.s').write_bytes(s_data.tobytes())
    (tmp_path / 'proj.hs').write_text(
        '!INTERFILE :=\nname of data file := proj.s\n!matrix size [1] := 8\n!matrix size [2] := 6\n'
        'scaling factor (mm/pixel) [1] := 1.0\nscaling factor (mm/pixel) [2] := 1.0\n'
        '!number of projections := 2\nradius := 60.0\n!number format := float\n!number of bytes per pixel := 4\n'
        'imagedata byte order := LITTLEENDIAN\n!END OF INTERFILE :=\n',
        encoding='utf-8',
    )
    v_data = np.full((4, 5, 6), 0.15, dtype='<f4')  # 0.15 /cm -> 0.015 /mm
    (tmp_path / 'att.v').write_bytes(v_data.tobytes())
    (tmp_path / 'att.hv').write_text(
        '!INTERFILE :=\n!name of data file := att.v\n!matrix size [1] := 6\n!matrix size [2] := 5\n'
        '!matrix size [3] := 4\nscaling factor (mm/pixel) [1] := 0.5\nscaling factor (mm/pixel) [2] := 0.5\n'
        'scaling factor (mm/pixel) [3] := 0.5\n!number format := float\n!number of bytes per pixel := 4\n'
        'imagedata byte order := LITTLEENDIAN\n!END OF INTERFILE :=\n',
        encoding='utf-8',
    )
    proj, obj_meta, proj_meta = read_stir_pinhole(tmp_path / 'proj.hs', det_txt, col_txt, object_header=tmp_path / 'att.hv')
    assert tuple(proj.shape) == (2, 8, 6)
    np.testing.assert_allclose(proj.cpu().numpy(), s_data.transpose(0, 2, 1))
    assert obj_meta is not None and obj_meta.shape == (6, 5, 4) and obj_meta.dr == (0.5, 0.5, 0.5)
    assert proj_meta.detector_radii[0] == pytest.approx(60.0)
    att, att_meta = read_stir_interfile_volume(tmp_path / 'att.hv', is_attenuation=True)
    assert tuple(att.shape) == (6, 5, 4) and att_meta.units == '1/mm'
    assert float(att.mean().item()) == pytest.approx(0.015, rel=1e-5)


# ------------------------------------------------------------------ End-to-end reconstructions & memory
@pytest.mark.parametrize('algorithm_name', ['OSEM', 'BSREM', 'CGLS'])
def test_phantom_reconstruction_converges(algorithm_name):
    object_meta = ObjectMeta(dr=(1.0, 1.0, 1.0), shape=(16, 16, 12))
    angles = np.linspace(0.0, 360.0, 12, endpoint=False)
    proj_meta = PinholeSPECTProjMeta.single_pinhole(
        projection_shape=(24, 18),
        dr=(1.2, 1.2),
        angles=angles,
        detector_radii=55.0,
        collimator_radius=28.0,
        diameter=1.2,
        shape='round',
        intrinsic_fwhm=0.6,
    )
    sm = PinholeSPECTSystemMatrix(object_meta, proj_meta, object_radius=7.0)
    # Build a synthetic two-sphere phantom inside the 7 mm cylinder
    xs = (np.arange(16) - 7.5)
    ys = (np.arange(16) - 7.5)
    zs = (np.arange(12) - 5.5)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    phantom = np.zeros((16, 16, 12), dtype=np.float32)
    phantom[(gx - 2.5) ** 2 + gy**2 + gz**2 <= 2.0**2] = 50.0
    phantom[(gx + 2.5) ** 2 + (gy - 1.5) ** 2 + gz**2 <= 1.8**2] = 35.0
    truth = torch.as_tensor(phantom, dtype=pytomography.dtype, device=DEV)
    projections = sm.forward(truth)

    if algorithm_name == 'OSEM':
        recon = OSEM(PoissonLogLikelihood(sm, projections))(n_iters=8, n_subsets=3)
    elif algorithm_name == 'BSREM':
        prior = RelativeDifferencePrior(beta=0.01, gamma=2.0)
        recon = BSREM(PoissonLogLikelihood(sm, projections), prior=prior)(n_iters=8, n_subsets=3)
    else:
        recon = CGLS(NegativeMSELikelihood(sm, projections))(n_iters=15)

    assert recon.shape == truth.shape and torch.isfinite(recon).all()
    corr = float(np.corrcoef(recon.cpu().numpy().ravel(), truth.cpu().numpy().ravel())[0, 1])
    assert corr > 0.90, f'{algorithm_name} phantom correlation {corr:.4f} too low'


def test_estimate_memory_and_validation_errors():
    sm, _, _ = _tiny_single_pinhole()
    est = sm.estimate_memory(n_subsets=3)
    assert (est.ram_gb + est.gpu_gb) > 0.0
    with pytest.raises(ValueError, match='acceptance half-angles'):
        PinholeAperture(view_index=0, acceptance_r=95.0)
    with pytest.raises(ValueError, match='strictly inside'):
        PinholeSPECTProjMeta.single_pinhole((16, 16), (1.0, 1.0), [0.0], detector_radii=25.0, collimator_radius=30.0)
    with pytest.raises(ValueError, match='object_radius'):
        PinholeSPECTSystemMatrix(sm.object_meta, sm.proj_meta, object_radius=30.0)
