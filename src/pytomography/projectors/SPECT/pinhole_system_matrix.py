"""System matrix for single-pinhole and multi-pinhole SPECT (:class:`PinholeSPECTSystemMatrix`).

Models the 3D pinhole projection geometry (polygonal or cylindrical collimators, rectangular or round apertures,
single- or multi-pinhole views including multiplexing), inverse-square and :math:`\\cos\\psi` geometric sensitivity,
optional depth-of-interaction (DOI) integration through the scintillator crystal, exact-adjoint intrinsic detector
PSF blurring, and optional 3D ray-traced attenuation. Back projection uses the exact sparse transpose of the forward
operator.
"""
from __future__ import annotations

import inspect
import math
from collections.abc import Sequence

import numba
import numpy as np
import torch
import torch.nn.functional as F

import pytomography
from pytomography.metadata import ObjectMeta
from pytomography.metadata.SPECT.pinhole_metadata import (
    PinholeAperture,
    PinholeSPECTProjMeta,
)
from pytomography.projectors.system_matrix import SystemMatrix, on_device
from pytomography.transforms import Transform
from pytomography.utils.memory import PLAN_MAX_SUBSETS, MemoryPart

_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
_EPS = 1e-12
_ROUND_CDF_GRID = 256
_ROUND_CDF_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _round_aperture_cdf(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Precomputed 2D cumulative distribution function of the unit-diameter disk on ``[-0.5, 0.5]^2``.

    Built once per ``(device, dtype)`` with 4x4 sub-cell supersampling on a 256x256 grid (257x257 cumulative nodes),
    normalized so ``cdf[-1, -1] == 1.0`` and ``cdf[0, :] == cdf[:, 0] == 0.0``. Bilinear interpolation on this
    monotone CDF preserves non-negativity and exact telescoping over arbitrary detector pixel grids.
    """
    key = (str(device), dtype)
    cached = _ROUND_CDF_CACHE.get(key)
    if cached is not None:
        return cached
    n = _ROUND_CDF_GRID
    sub = 4
    coords = np.linspace(-0.5 + 0.5 / (n * sub), 0.5 - 0.5 / (n * sub), n * sub, dtype=np.float64)
    u2 = coords[:, None] ** 2 + coords[None, :] ** 2
    inside = (u2 <= 0.25).astype(np.float64).reshape(n, sub, n, sub).mean(axis=(1, 3))
    cdf = np.zeros((n + 1, n + 1), dtype=np.float64)
    cdf[1:, 1:] = np.cumsum(np.cumsum(inside, axis=0), axis=1)
    cdf /= cdf[-1, -1]
    tensor = torch.as_tensor(cdf, dtype=dtype, device=device)
    _ROUND_CDF_CACHE[key] = tensor
    return tensor


def _eval_cdf_2d(cdf: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Bilinearly evaluates a ``[N+1, N+1]`` 2D CDF table at normalized coordinates ``u, v`` in ``[-0.5, 0.5]``."""
    n = cdf.shape[0] - 1
    uf = ((u.clamp(-0.5, 0.5) + 0.5) * n)
    vf = ((v.clamp(-0.5, 0.5) + 0.5) * n)
    u0 = uf.floor().to(torch.long).clamp(0, n - 1)
    v0 = vf.floor().to(torch.long).clamp(0, n - 1)
    du = uf - u0.to(uf.dtype)
    dv = vf - v0.to(vf.dtype)
    c00 = cdf[u0, v0]
    c10 = cdf[u0 + 1, v0]
    c01 = cdf[u0, v0 + 1]
    c11 = cdf[u0 + 1, v0 + 1]
    return (1.0 - du) * ((1.0 - dv) * c00 + dv * c01) + du * ((1.0 - dv) * c10 + dv * c11)


@numba.njit(cache=True)
def _siddon_attenuation_rays(
    attmap: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    vix: np.ndarray,
    viy: np.ndarray,
    viz: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    bz: np.ndarray,
    x0: float,
    y0: float,
    z0: float,
    dx: float,
    dy: float,
    dz: float,
) -> np.ndarray:
    """Exact 3D Amanatides-Woo / Siddon DDA line integral through ``attmap`` (in 1/mm), returning ``exp(-integral)``.

    Starts at each voxel centre ``(vx, vy, vz)`` (index ``(vix, viy, viz)``) and marches toward detector point
    ``(bx, by, bz)`` until leaving the attenuation volume or reaching the detector, matching STIR's ``calc_att_mph``.
    """
    lx, ly, lz = attmap.shape
    x_min = x0 - 0.5 * dx
    x_max = x_min + lx * dx
    y_min = y0 - 0.5 * dy
    y_max = y_min + ly * dy
    z_min = z0 - 0.5 * dz
    z_max = z_min + lz * dz

    n_rays = vx.shape[0]
    out = np.ones(n_rays, dtype=np.float64)
    inf = 1e30

    for idx in range(n_rays):
        ux = bx[idx] - vx[idx]
        uy = by[idx] - vy[idx]
        uz = bz[idx] - vz[idx]
        dist = math.sqrt(ux * ux + uy * uy + uz * uz)
        if dist <= _EPS:
            continue
        ux /= dist
        uy /= dist
        uz /= dist

        ix = int(vix[idx])
        iy = int(viy[idx])
        iz = int(viz[idx])

        if abs(ux) > _EPS:
            sx = 1 if ux > 0.0 else -1
            next_x = x0 + (ix + (0.5 if sx > 0 else -0.5)) * dx
            tx = (next_x - vx[idx]) / ux
            inc_x = dx / abs(ux)
            t_last_x = ((x_max if sx > 0 else x_min) - vx[idx]) / ux
        else:
            sx = 0
            tx = inf
            inc_x = inf
            t_last_x = inf

        if abs(uy) > _EPS:
            sy = 1 if uy > 0.0 else -1
            next_y = y0 + (iy + (0.5 if sy > 0 else -0.5)) * dy
            ty = (next_y - vy[idx]) / uy
            inc_y = dy / abs(uy)
            t_last_y = ((y_max if sy > 0 else y_min) - vy[idx]) / uy
        else:
            sy = 0
            ty = inf
            inc_y = inf
            t_last_y = inf

        if abs(uz) > _EPS:
            sz = 1 if uz > 0.0 else -1
            next_z = z0 + (iz + (0.5 if sz > 0 else -0.5)) * dz
            tz = (next_z - vz[idx]) / uz
            inc_z = dz / abs(uz)
            t_last_z = ((z_max if sz > 0 else z_min) - vz[idx]) / uz
        else:
            sz = 0
            tz = inf
            inc_z = inf
            t_last_z = inf

        t_last = min(min(t_last_x, t_last_y), min(t_last_z, dist))
        t_prev = 0.0
        acc = 0.0

        while True:
            if tx <= ty and tx <= tz:
                if tx >= t_last:
                    if t_last > t_prev and 0 <= ix < lx and 0 <= iy < ly and 0 <= iz < lz:
                        acc += (t_last - t_prev) * attmap[ix, iy, iz]
                    break
                if tx > t_prev and 0 <= ix < lx and 0 <= iy < ly and 0 <= iz < lz:
                    acc += (tx - t_prev) * attmap[ix, iy, iz]
                t_prev = tx
                ix += sx
                tx += inc_x
                if ix < 0 or ix >= lx:
                    break
            elif ty <= tz:
                if ty >= t_last:
                    if t_last > t_prev and 0 <= ix < lx and 0 <= iy < ly and 0 <= iz < lz:
                        acc += (t_last - t_prev) * attmap[ix, iy, iz]
                    break
                if ty > t_prev and 0 <= ix < lx and 0 <= iy < ly and 0 <= iz < lz:
                    acc += (ty - t_prev) * attmap[ix, iy, iz]
                t_prev = ty
                iy += sy
                ty += inc_y
                if iy < 0 or iy >= ly:
                    break
            else:
                if tz >= t_last:
                    if t_last > t_prev and 0 <= ix < lx and 0 <= iy < ly and 0 <= iz < lz:
                        acc += (t_last - t_prev) * attmap[ix, iy, iz]
                    break
                if tz > t_prev and 0 <= ix < lx and 0 <= iy < ly and 0 <= iz < lz:
                    acc += (tz - t_prev) * attmap[ix, iy, iz]
                t_prev = tz
                iz += sz
                tz += inc_z
                if iz < 0 or iz >= lz:
                    break

        out[idx] = math.exp(-acc)

    return out


class PinholeSPECTSystemMatrix(SystemMatrix):
    r"""System matrix for single-pinhole and multi-pinhole SPECT reconstruction.

    Each view :math:`\theta` has one or more :class:`~pytomography.metadata.SPECT.PinholeAperture` pinholes. For every
    active voxel within an aperture's acceptance cone, rays through the aperture centre project a magnified
    ``'round'`` or ``'rect'`` shadow onto the detector plane with geometric sensitivity
    :math:`\mathrm{eff} = d_{\mathrm{ref}}^2 \cos\psi / d_{vh}^2`, where :math:`d_{vh}` is the voxel-to-pinhole
    distance, :math:`\psi` is the angle from the detector normal, and :math:`d_{\mathrm{ref}}` is the reference
    distance (``collimator_radius - object_radius`` when ``object_radius`` is set, matching STIR's ``PinholeSPECTUB``,
    or ``collimator_radius`` otherwise).

    Optional physics models include:

    * **Intrinsic detector PSF** (``psf_correction=True`` with ``proj_meta.intrinsic_fwhm > 0``): separable 2D
      Gaussian convolution applied on a geometric projection buffer padded by the kernel half-width, so detector
      boundaries match per-voxel PSF convolution while remaining exact-adjoint via ``conv_transpose1d``.
    * **Depth of interaction (DOI)** (``doi_correction=True`` with ``proj_meta.crystal_thickness > 0``): midpoint
      quadrature across crystal depth weighted by :math:`\exp(-\mu_{\mathrm{cr}} s / \cos\psi)`.
    * **Attenuation** (``attenuation_map`` in 1/mm): exact 3D Siddon ray-traced transmission factor
      :math:`\exp(-\int \mu\,ds)` along each voxel-to-detector ray.

    Back projection applies the exact sparse transpose of the forward operator, so
    :math:`\langle Hf, g \rangle = \langle f, H^T g \rangle` holds to floating-point precision on CPU and GPU.

    Args:
        object_meta (ObjectMeta): The object grid, in mm.
        proj_meta (PinholeSPECTProjMeta): Pinhole or multi-pinhole projection geometry, in mm and degrees.
        obj2obj_transforms (list[Transform], optional): Object-to-object transforms applied before forward projection
            (and their adjoints after back projection). Defaults to none.
        proj2proj_transforms (list[Transform], optional): Projection-to-projection transforms applied after forward
            projection (and their adjoints before back projection). Defaults to none.
        attenuation_map (torch.Tensor | None, optional): Linear attenuation map, ``[Lx, Ly, Lz]``, in 1/mm.
            Defaults to None.
        object_radius (float | None, optional): Cylindrical field-of-view radius around the rotation axis, in mm.
            Voxels outside this cylinder are excluded from projection, and the geometric sensitivity reference
            distance is set to ``collimator_radius - object_radius`` (matching STIR's ``object radius``). Must be
            strictly smaller than ``proj_meta.collimator_radius``. Defaults to None.
        mask (torch.Tensor | None, optional): Optional active-voxel mask, ``[Lx, Ly, Lz]`` (boolean or non-zero
            values mark active voxels). Intersected with ``object_radius`` when both are given. Defaults to None.
        psf_correction (bool, optional): Apply intrinsic detector Gaussian PSF when ``proj_meta.intrinsic_fwhm > 0``.
            Defaults to True.
        doi_correction (bool, optional): Integrate projections across ``proj_meta.crystal_thickness`` with
            ``proj_meta.crystal_attenuation`` instead of placing the detection plane at half crystal depth.
            Defaults to False.
        doi_samples (int, optional): Number of crystal-depth quadrature samples when ``doi_correction=True``.
            Defaults to 5.
        n_sigmas (float, optional): Half-width of the intrinsic detector Gaussian PSF kernel, in standard deviations
            (matching STIR's ``maximum number of sigmas``). Defaults to 2.0.
        min_weight (float, optional): Minimum sparse matrix weight retained (dimensionless). Defaults to 0.0.
        cache_views (bool, optional): Lazily cache each view's sparse geometric matrix on ``pytomography.device`` for
            fast iterative reconstructions; set False to stream view chunks with minimal memory. Defaults to True.
        voxel_chunk_size (int, optional): Maximum number of active voxels processed per vectorized batch when
            assembling a view. Defaults to 65536.
    """

    def __init__(
        self,
        object_meta: ObjectMeta,
        proj_meta: PinholeSPECTProjMeta,
        obj2obj_transforms: Sequence[Transform] = (),
        proj2proj_transforms: Sequence[Transform] = (),
        *,
        attenuation_map: torch.Tensor | None = None,
        object_radius: float | None = None,
        mask: torch.Tensor | None = None,
        psf_correction: bool = True,
        doi_correction: bool = False,
        doi_samples: int = 5,
        n_sigmas: float = 2.0,
        min_weight: float = 0.0,
        cache_views: bool = True,
        voxel_chunk_size: int = 65536,
    ) -> None:
        if not isinstance(proj_meta, PinholeSPECTProjMeta):
            raise TypeError(f'proj_meta must be a PinholeSPECTProjMeta, got {type(proj_meta).__name__}')
        if object_radius is not None:
            object_radius = float(object_radius)
            if object_radius <= 0.0 or object_radius >= proj_meta.collimator_radius:
                raise ValueError(
                    f'object_radius must lie in (0, collimator_radius={proj_meta.collimator_radius}) mm, '
                    f'got {object_radius} mm'
                )
        if doi_samples < 1:
            raise ValueError(f'doi_samples must be >= 1, got {doi_samples}')
        if n_sigmas <= 0.0:
            raise ValueError(f'n_sigmas must be positive, got {n_sigmas}')
        if min_weight < 0.0:
            raise ValueError(f'min_weight must be non-negative, got {min_weight}')
        if voxel_chunk_size < 1:
            raise ValueError(f'voxel_chunk_size must be >= 1, got {voxel_chunk_size}')

        super().__init__(object_meta, proj_meta, list(obj2obj_transforms), list(proj2proj_transforms))

        self.object_radius = object_radius
        self.psf_correction = bool(psf_correction)
        self.doi_correction = bool(doi_correction)
        self.doi_samples = int(doi_samples)
        self.n_sigmas = float(n_sigmas)
        self.min_weight = float(min_weight)
        self.cache_views = bool(cache_views)
        self.voxel_chunk_size = int(voxel_chunk_size)

        if attenuation_map is not None:
            if tuple(attenuation_map.shape) != tuple(object_meta.shape):
                raise ValueError(
                    f'attenuation_map shape {tuple(attenuation_map.shape)} does not match '
                    f'object_meta.shape {tuple(object_meta.shape)}'
                )
            self.attenuation_map_np: np.ndarray | None = np.ascontiguousarray(
                attenuation_map.detach().cpu().numpy(), dtype=np.float64
            )
        else:
            self.attenuation_map_np = None

        if mask is not None and tuple(mask.shape) != tuple(object_meta.shape):
            raise ValueError(f'mask shape {tuple(mask.shape)} does not match object_meta.shape {tuple(object_meta.shape)}')

        self.reference_distance = (
            proj_meta.collimator_radius - object_radius
            if object_radius is not None
            else proj_meta.collimator_radius
        )
        self.reference_distance_sq = self.reference_distance ** 2

        if proj_meta.frame_duration is not None:
            self.frame_duration: torch.Tensor | None = torch.as_tensor(
                proj_meta.frame_duration, dtype=pytomography.dtype, device=pytomography.device
            ).reshape(-1, 1, 1)
        else:
            self.frame_duration = None

        # Precompute voxel centre coordinates (in mm, centred on the scanner rotation axis) and active voxel indices.
        lx, ly, lz = object_meta.shape
        dx, dy, dz = object_meta.dr
        self._x0 = -0.5 * lx * dx + 0.5 * dx
        self._y0 = -0.5 * ly * dy + 0.5 * dy
        self._z0 = -0.5 * lz * dz + 0.5 * dz

        xs = self._x0 + np.arange(lx, dtype=np.float64) * dx
        ys = self._y0 + np.arange(ly, dtype=np.float64) * dy
        zs = self._z0 + np.arange(lz, dtype=np.float64) * dz
        gx, gy, _gz = np.meshgrid(xs, ys, zs, indexing='ij')

        active = np.ones((lx, ly, lz), dtype=bool)
        if object_radius is not None:
            active &= (gx * gx + gy * gy) <= (object_radius * object_radius)
        if mask is not None:
            active &= mask.detach().cpu().numpy() != 0

        ai, aj, ak = np.nonzero(active)
        self._active_i_np = ai.astype(np.int64)
        self._active_j_np = aj.astype(np.int64)
        self._active_k_np = ak.astype(np.int64)
        self._active_flat_np = (ai * (ly * lz) + aj * lz + ak).astype(np.int64)
        self._active_x_np = xs[ai]
        self._active_y_np = ys[aj]
        self._active_z_np = zs[ak]

        self._active_flat = torch.as_tensor(self._active_flat_np, dtype=torch.long, device=pytomography.device)
        self._active_mask = torch.as_tensor(active, dtype=pytomography.dtype, device=pytomography.device)
        self._active_x = torch.as_tensor(self._active_x_np, dtype=pytomography.dtype, device=pytomography.device)
        self._active_y = torch.as_tensor(self._active_y_np, dtype=pytomography.dtype, device=pytomography.device)
        self._active_z = torch.as_tensor(self._active_z_np, dtype=pytomography.dtype, device=pytomography.device)

        self._host_angles = proj_meta.angles.detach().cpu().to(torch.float64).tolist()
        self._psf_kr, self._psf_kz, self._pad_r, self._pad_z = self._build_intrinsic_psf_kernels()
        self._view_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.subset_indices_array: list[torch.Tensor] = []

    def _build_intrinsic_psf_kernels(self) -> tuple[torch.Tensor | None, torch.Tensor | None, int, int]:
        """Builds normalized separable 1D Gaussian intrinsic detector PSF kernels and matching padding half-widths."""
        if not self.psf_correction or self.proj_meta.intrinsic_fwhm <= 0.0:
            return None, None, 0, 0
        sigma = self.proj_meta.intrinsic_fwhm * _FWHM_TO_SIGMA
        dr_r, dr_z = self.proj_meta.dr
        pad_r = math.ceil(self.n_sigmas * sigma / dr_r)
        pad_z = math.ceil(self.n_sigmas * sigma / dr_z)
        if pad_r == 0 and pad_z == 0:
            return None, None, 0, 0
        r_pts = np.arange(-pad_r, pad_r + 1, dtype=np.float64) * dr_r
        z_pts = np.arange(-pad_z, pad_z + 1, dtype=np.float64) * dr_z
        kr = np.exp(-0.5 * (r_pts / sigma) ** 2)
        kr /= kr.sum()
        kz = np.exp(-0.5 * (z_pts / sigma) ** 2)
        kz /= kz.sum()
        kr_t = torch.as_tensor(kr, dtype=pytomography.dtype, device=pytomography.device).reshape(1, 1, -1)
        kz_t = torch.as_tensor(kz, dtype=pytomography.dtype, device=pytomography.device).reshape(1, 1, -1)
        return kr_t, kz_t, pad_r, pad_z

    def _apply_intrinsic_psf_forward(self, padded_proj: torch.Tensor) -> torch.Tensor:
        """Applies separable 2D intrinsic Gaussian PSF ``[V, Lr+2pr, Lz+2pz] -> [V, Lr, Lz]``."""
        if self._psf_kr is None:
            return padded_proj
        v, lr_p, lz_p = padded_proj.shape
        kr = self._psf_kr.to(device=padded_proj.device, dtype=padded_proj.dtype)
        kz = self._psf_kz.to(device=padded_proj.device, dtype=padded_proj.dtype)
        # Convolve along r (valid)
        x = padded_proj.permute(0, 2, 1).reshape(v * lz_p, 1, lr_p)
        x = F.conv1d(x, kr, padding=0)
        lr = x.shape[-1]
        # Convolve along z (valid)
        x = x.reshape(v, lz_p, lr).permute(0, 2, 1).reshape(v * lr, 1, lz_p)
        x = F.conv1d(x, kz, padding=0)
        lz = x.shape[-1]
        return x.reshape(v, lr, lz)

    def _apply_intrinsic_psf_backward(self, proj: torch.Tensor) -> torch.Tensor:
        """Exact adjoint of :meth:`_apply_intrinsic_psf_forward`: ``[V, Lr, Lz] -> [V, Lr+2pr, Lz+2pz]``."""
        if self._psf_kr is None:
            return proj
        v, lr, lz = proj.shape
        kr = self._psf_kr.to(device=proj.device, dtype=proj.dtype)
        kz = self._psf_kz.to(device=proj.device, dtype=proj.dtype)
        # Transpose of valid conv1d along z
        x = proj.reshape(v * lr, 1, lz)
        x = F.conv_transpose1d(x, kz, padding=0)
        lz_p = x.shape[-1]
        # Transpose of valid conv1d along r
        x = x.reshape(v, lr, lz_p).permute(0, 2, 1).reshape(v * lz_p, 1, lr)
        x = F.conv_transpose1d(x, kr, padding=0)
        lr_p = x.shape[-1]
        return x.reshape(v, lz_p, lr_p).permute(0, 2, 1)

    def _projection_transforms(self, proj: torch.Tensor, backward: bool = False) -> torch.Tensor:
        """Applies ``proj2proj_transforms`` in order (forward) or reverse order (backward), with ``padded=False``."""
        for transform in (self.proj2proj_transforms[::-1] if backward else self.proj2proj_transforms):
            method = transform.backward if backward else transform.forward
            proj = method(proj, padded=False) if 'padded' in inspect.signature(method).parameters else method(proj)
        return proj

    def _apply_obj2obj(self, obj: torch.Tensor, backward: bool = False) -> torch.Tensor:
        """Applies view-independent ``obj2obj_transforms`` in order (forward) or reverse order (backward)."""
        for transform in (self.obj2obj_transforms[::-1] if backward else self.obj2obj_transforms):
            method = transform.backward if backward else transform.forward
            obj = method(obj)
        return obj

    def _aperture_entries_for_chunk(
        self,
        view_idx: int,
        aperture: PinholeAperture,
        v_flat: torch.Tensor,
        vx: torch.Tensor,
        vy: torch.Tensor,
        vz: torch.Tensor,
        chunk_slice: slice,
        cos_b: float,
        sin_b: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Computes sparse ``(pix_idx, vox_idx, weight)`` triplets for one aperture over a chunk of active voxels."""
        device = vx.device
        dtype = vx.dtype
        lr, lz = self.proj_meta.shape[1], self.proj_meta.shape[2]
        lz_p = lz + 2 * self._pad_z
        dr_r, dr_z = self.proj_meta.dr
        fov_r_half = 0.5 * lr * dr_r
        fov_z_half = 0.5 * lz * dr_z
        z0 = float(self.proj_meta.z_offsets[view_idx])

        # Rotate voxel positions into the view's detector frame (u_r, u_n, u_z).
        # u_r = x cos(b) - y sin(b), u_n = -x sin(b) - y cos(b), u_z = z.
        u_r = vx * cos_b - vy * sin_b
        u_n = -vx * sin_b - vy * cos_b
        u_z = vz

        h_r = aperture.x
        h_n = self.proj_meta.collimator_radius + aperture.y
        h_z = z0 + aperture.z

        dr_vh = h_r - u_r
        dn_vh = h_n - u_n
        dz_vh = h_z - u_z

        # Voxel must lie strictly in front of the pinhole and inside both acceptance cones.
        valid = dn_vh > _EPS
        if not bool(valid.any()):
            return None
        ang_r = torch.atan2(dr_vh, dn_vh)
        ang_z = torch.atan2(dz_vh, dn_vh)
        r_lo = math.radians(aperture.tilt_r - aperture.acceptance_r)
        r_hi = math.radians(aperture.tilt_r + aperture.acceptance_r)
        z_lo = math.radians(aperture.tilt_z - aperture.acceptance_z)
        z_hi = math.radians(aperture.tilt_z + aperture.acceptance_z)
        valid = valid & (ang_r >= r_lo) & (ang_r <= r_hi) & (ang_z >= z_lo) & (ang_z <= z_hi)
        if not bool(valid.any()):
            return None

        sel = torch.nonzero(valid, as_tuple=False).flatten()
        v_flat = v_flat[sel]
        u_r = u_r[sel]
        u_n = u_n[sel]
        u_z = u_z[sel]
        dr_vh = dr_vh[sel]
        dn_vh = dn_vh[sel]
        dz_vh = dz_vh[sel]

        d_vh_sq = dr_vh * dr_vh + dn_vh * dn_vh + dz_vh * dz_vh
        d_vh = torch.sqrt(d_vh_sq)
        unit_r = dr_vh / d_vh
        unit_n = dn_vh / d_vh
        unit_z = dz_vh / d_vh

        # Geometric efficiency: reference_distance^2 * cos(psi) / d_vh^2, matching STIR PinholeSPECTUB.
        eff = (self.reference_distance_sq / d_vh_sq) * unit_n.abs()

        r_front = float(self.proj_meta.detector_radii[view_idx])
        crth = self.proj_meta.crystal_thickness
        mu_cr = self.proj_meta.crystal_attenuation

        if self.doi_correction and crth > 0.0:
            q = self.doi_samples
            depths = [(idx + 0.5) * crth / q for idx in range(q)]
            r_planes = [r_front + s for s in depths]
            # Exponential crystal attenuation weights exp(-mu_cr * s / cos(psi)), normalized across depth samples.
            depth_t = torch.tensor(depths, dtype=dtype, device=device).unsqueeze(1)  # [Q, 1]
            if mu_cr > 0.0:
                raw_w = torch.exp(-mu_cr * depth_t / unit_n.clamp_min(_EPS).unsqueeze(0))
                doi_weights = raw_w / raw_w.sum(dim=0, keepdim=True)
            else:
                doi_weights = torch.full((q, u_n.shape[0]), 1.0 / q, dtype=dtype, device=device)
        else:
            r_planes = [r_front + 0.5 * crth]
            doi_weights = torch.ones((1, u_n.shape[0]), dtype=dtype, device=device)

        # Optional 3D Siddon attenuation along the voxel-to-mid-plane detector ray (matches STIR simple attenuation).
        if self.attenuation_map_np is not None:
            r_att_plane = r_front + 0.5 * crth
            d_vd_att = (r_att_plane - u_n) / unit_n
            det_r_att = (u_r + d_vd_att * unit_r).detach().cpu().numpy().astype(np.float64)
            det_z_att = (u_z + d_vd_att * unit_z).detach().cpu().numpy().astype(np.float64)
            bx = det_r_att * cos_b - r_att_plane * sin_b
            by = -det_r_att * sin_b - r_att_plane * cos_b
            bz = det_z_att
            sel_np = sel.detach().cpu().numpy()
            vx_np = self._active_x_np[chunk_slice][sel_np]
            vy_np = self._active_y_np[chunk_slice][sel_np]
            vz_np = self._active_z_np[chunk_slice][sel_np]
            vix_np = self._active_i_np[chunk_slice][sel_np]
            viy_np = self._active_j_np[chunk_slice][sel_np]
            viz_np = self._active_k_np[chunk_slice][sel_np]
            att_np = _siddon_attenuation_rays(
                self.attenuation_map_np,
                vx_np,
                vy_np,
                vz_np,
                vix_np,
                viy_np,
                viz_np,
                bx,
                by,
                bz,
                self._x0,
                self._y0,
                self._z0,
                float(self.object_meta.dx),
                float(self.object_meta.dy),
                float(self.object_meta.dz),
            )
            eff = eff * torch.as_tensor(att_np, dtype=dtype, device=device)

        cdf_round = _round_aperture_cdf(device, dtype) if aperture.shape == 'round' else None
        pix_parts: list[torch.Tensor] = []
        vox_parts: list[torch.Tensor] = []
        w_parts: list[torch.Tensor] = []

        for q_idx, r_det in enumerate(r_planes):
            d_vd = (r_det - u_n) / unit_n
            x_det = u_r + d_vd * unit_r
            z_det = u_z + d_vd * unit_z

            # Magnified aperture shadow widths on the detector plane: d_hole * (d_vd / d_vh).
            mag_scale = d_vd / d_vh
            w_r = aperture.diameter_r * mag_scale
            w_z = aperture.diameter_z * mag_scale

            xc = x_det + fov_r_half
            zc = (z_det - z0) + fov_z_half

            i0 = torch.floor((xc - 0.5 * w_r) / dr_r).to(torch.long)
            i1 = torch.floor((xc + 0.5 * w_r) / dr_r).to(torch.long)
            j0 = torch.floor((zc - 0.5 * w_z) / dr_z).to(torch.long)
            j1 = torch.floor((zc + 0.5 * w_z) / dr_z).to(torch.long)

            # Quick cull: footprint must intersect padded detector [-pad_r, Lr+pad_r) x [-pad_z, Lz+pad_z).
            in_fov = (i1 >= -self._pad_r) & (i0 < lr + self._pad_r) & (j1 >= -self._pad_z) & (j0 < lz + self._pad_z)
            if not bool(in_fov.any()):
                continue

            sub_sel = torch.nonzero(in_fov, as_tuple=False).flatten()
            i0_s = i0[sub_sel]
            i1_s = i1[sub_sel]
            j0_s = j0[sub_sel]
            j1_s = j1[sub_sel]
            xc_s = xc[sub_sel]
            zc_s = zc[sub_sel]
            wr_s = w_r[sub_sel]
            wz_s = w_z[sub_sel]
            eff_s = eff[sub_sel] * doi_weights[q_idx, sub_sel]
            vf_s = v_flat[sub_sel]

            # Clamp bin ranges to padded detector bounds while keeping shadow normalization exact over R^2.
            ib_start = i0_s.clamp(min=-self._pad_r)
            ib_end = i1_s.clamp(max=lr + self._pad_r - 1)
            jb_start = j0_s.clamp(min=-self._pad_z)
            jb_end = j1_s.clamp(max=lz + self._pad_z - 1)

            k_r = int((ib_end - ib_start).max().item()) + 1
            k_z = int((jb_end - jb_start).max().item()) + 1
            max_voxels_per_step = max(1, 1_500_000 // max(1, k_r * k_z))

            off_r = torch.arange(k_r, dtype=torch.long, device=device).reshape(1, k_r, 1)
            off_z = torch.arange(k_z, dtype=torch.long, device=device).reshape(1, 1, k_z)

            for start in range(0, vf_s.shape[0], max_voxels_per_step):
                end = min(start + max_voxels_per_step, vf_s.shape[0])
                ibs = ib_start[start:end].reshape(-1, 1, 1)
                ibe = ib_end[start:end].reshape(-1, 1, 1)
                jbs = jb_start[start:end].reshape(-1, 1, 1)
                jbe = jb_end[start:end].reshape(-1, 1, 1)

                ib = ibs + off_r  # [M, k_r, 1]
                jb = jbs + off_z  # [M, 1, k_z]
                in_box = (ib <= ibe) & (jb <= jbe)

                xc_m = xc_s[start:end].reshape(-1, 1, 1)
                zc_m = zc_s[start:end].reshape(-1, 1, 1)
                wr_m = wr_s[start:end].reshape(-1, 1, 1)
                wz_m = wz_s[start:end].reshape(-1, 1, 1)

                u1 = (ib.to(dtype) * dr_r - xc_m) / wr_m
                u2 = ((ib + 1).to(dtype) * dr_r - xc_m) / wr_m
                v1 = (jb.to(dtype) * dr_z - zc_m) / wz_m
                v2 = ((jb + 1).to(dtype) * dr_z - zc_m) / wz_m

                if aperture.shape == 'rect':
                    ov_r = (u2.clamp(max=0.5) - u1.clamp(min=-0.5)).clamp(min=0.0)
                    ov_z = (v2.clamp(max=0.5) - v1.clamp(min=-0.5)).clamp(min=0.0)
                    area = ov_r * ov_z
                else:
                    assert cdf_round is not None
                    u1_b, v1_b = torch.broadcast_tensors(u1, v1)
                    u2_b, v2_b = torch.broadcast_tensors(u2, v2)
                    area = (
                        _eval_cdf_2d(cdf_round, u2_b, v2_b)
                        - _eval_cdf_2d(cdf_round, u1_b, v2_b)
                        - _eval_cdf_2d(cdf_round, u2_b, v1_b)
                        + _eval_cdf_2d(cdf_round, u1_b, v1_b)
                    ).clamp(min=0.0)

                weights = area * eff_s[start:end].reshape(-1, 1, 1)
                keep = in_box & (weights > self.min_weight)
                if not bool(keep.any()):
                    continue

                ib_b, jb_b = torch.broadcast_tensors(ib, jb)
                vox_b = vf_s[start:end].reshape(-1, 1, 1).expand_as(keep)
                pix = (ib_b[keep] + self._pad_r) * lz_p + (jb_b[keep] + self._pad_z)
                pix_parts.append(pix)
                vox_parts.append(vox_b[keep])
                w_parts.append(weights[keep])

        if not pix_parts:
            return None
        return torch.cat(pix_parts), torch.cat(vox_parts), torch.cat(w_parts)

    def _iter_view_chunks(self, view_idx: int):
        """Yields ``(pix_idx, vox_idx, weights)`` batches for one view (all apertures attached to ``view_idx``)."""
        apertures = self.proj_meta.apertures_for_view(view_idx)
        if not apertures:
            return
        angle_rad = math.radians(self._host_angles[view_idx])
        cos_b = math.cos(angle_rad)
        sin_b = math.sin(angle_rad)
        n_active = self._active_flat.shape[0]
        for start in range(0, n_active, self.voxel_chunk_size):
            end = min(start + self.voxel_chunk_size, n_active)
            sl = slice(start, end)
            v_flat = self._active_flat[sl]
            vx = self._active_x[sl]
            vy = self._active_y[sl]
            vz = self._active_z[sl]
            for ap in apertures:
                entry = self._aperture_entries_for_chunk(view_idx, ap, v_flat, vx, vy, vz, sl, cos_b, sin_b)
                if entry is not None:
                    yield entry

    def _get_cached_view(self, view_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns cached ``(pix_idx, vox_idx, weights)`` for ``view_idx``, building it lazily on first access."""
        cached = self._view_cache.get(view_idx)
        if cached is not None:
            return cached
        pix_list, vox_list, w_list = [], [], []
        for pix, vox, w in self._iter_view_chunks(view_idx):
            pix_list.append(pix)
            vox_list.append(vox)
            w_list.append(w)
        if pix_list:
            pix_all = torch.cat(pix_list)
            vox_all = torch.cat(vox_list)
            w_all = torch.cat(w_list)
        else:
            pix_all = torch.empty(0, dtype=torch.long, device=pytomography.device)
            vox_all = torch.empty(0, dtype=torch.long, device=pytomography.device)
            w_all = torch.empty(0, dtype=pytomography.dtype, device=pytomography.device)
        result = (pix_all, vox_all, w_all)
        self._view_cache[view_idx] = result
        return result

    def _view_indices(self, subset_idx: int | None) -> list[int]:
        """Host list of view indices for ``subset_idx`` (or all views when None)."""
        if subset_idx is None:
            return list(range(self.proj_meta.num_projections))
        return self.subset_indices_array[subset_idx].detach().cpu().tolist()

    @torch.no_grad()
    def forward(
        self,
        object: torch.Tensor,
        subset_idx: int | None = None,
    ) -> torch.Tensor:
        r"""Forward projection :math:`g_m = H_m f` of an object through the pinhole apertures.

        Args:
            object (torch.Tensor): The object, ``[Lx, Ly, Lz]``.
            subset_idx (int | None, optional): Subset index :math:`m` (project onto the subset's views only).
                Defaults to None: all views.

        Returns:
            torch.Tensor: Projections, ``[views, Lr, Lz]`` (only the subset's views when ``subset_idx`` is set), on
            ``pytomography.device``.
        """
        obj = self._apply_obj2obj(object.to(device=pytomography.device, dtype=pytomography.dtype), backward=False)
        obj_flat = obj.reshape(-1)
        view_ids = self._view_indices(subset_idx)
        lr, lz = self.proj_meta.shape[1], self.proj_meta.shape[2]
        lr_p = lr + 2 * self._pad_r
        lz_p = lz + 2 * self._pad_z
        n_pix_p = lr_p * lz_p

        padded = torch.zeros((len(view_ids), n_pix_p), dtype=obj.dtype, device=obj.device)
        for pos, vid in enumerate(view_ids):
            if self.cache_views:
                pix, vox, w = self._get_cached_view(vid)
                if pix.numel() > 0:
                    padded[pos].index_add_(0, pix, obj_flat[vox] * w.to(obj.dtype))
            else:
                for pix, vox, w in self._iter_view_chunks(vid):
                    padded[pos].index_add_(0, pix, obj_flat[vox] * w.to(obj.dtype))

        proj = self._apply_intrinsic_psf_forward(padded.reshape(len(view_ids), lr_p, lz_p))
        if self.frame_duration is not None:
            idx_t = torch.as_tensor(view_ids, dtype=torch.long, device=proj.device)
            proj = proj * self.frame_duration.to(device=proj.device, dtype=proj.dtype)[idx_t]
        return self._projection_transforms(proj, backward=False)

    @torch.no_grad()
    def backward(
        self,
        proj: torch.Tensor,
        subset_idx: int | None = None,
    ) -> torch.Tensor:
        r"""Back projection :math:`H_m^T g_m`, the exact sparse transpose of :meth:`forward`.

        Args:
            proj (torch.Tensor): Projections, ``[views, Lr, Lz]`` (only the subset's views when ``subset_idx`` is
                set).
            subset_idx (int | None, optional): Subset index :math:`m`. Defaults to None: all views.

        Returns:
            torch.Tensor: Back-projected object, ``[Lx, Ly, Lz]``, on ``pytomography.device``.
        """
        proj = proj.to(device=pytomography.device, dtype=pytomography.dtype)
        proj = self._projection_transforms(proj, backward=True)
        view_ids = self._view_indices(subset_idx)
        if self.frame_duration is not None:
            idx_t = torch.as_tensor(view_ids, dtype=torch.long, device=proj.device)
            proj = proj * self.frame_duration.to(device=proj.device, dtype=proj.dtype)[idx_t]

        padded = self._apply_intrinsic_psf_backward(proj).reshape(len(view_ids), -1)
        n_vox = math.prod(self.object_meta.shape)
        obj_flat = torch.zeros(n_vox, dtype=proj.dtype, device=proj.device)

        for pos, vid in enumerate(view_ids):
            g_v = padded[pos]
            if self.cache_views:
                pix, vox, w = self._get_cached_view(vid)
                if pix.numel() > 0:
                    obj_flat.index_add_(0, vox, g_v[pix] * w.to(proj.dtype))
            else:
                for pix, vox, w in self._iter_view_chunks(vid):
                    obj_flat.index_add_(0, vox, g_v[pix] * w.to(proj.dtype))

        obj = obj_flat.reshape(self.object_meta.shape)
        return self._apply_obj2obj(obj, backward=True)

    def set_n_subsets(self, n_subsets: int) -> None:
        """Partitions the views into ``n_subsets`` interleaved subsets: view ``i`` goes into subset ``i % n_subsets``.

        Args:
            n_subsets (int): Number of subsets, from 1 to ``proj_meta.num_projections``.

        Raises:
            ValueError: If ``n_subsets`` is less than 1 or greater than the number of views.
        """
        n_views = self.proj_meta.num_projections
        self._check_n_subsets(n_subsets, n_views)
        self.subset_indices_array = [
            torch.arange(i, n_views, n_subsets, dtype=torch.long, device=pytomography.device)
            for i in range(n_subsets)
        ]

    def get_projection_subset(self, projections: torch.Tensor, subset_idx: int) -> torch.Tensor:
        """The projections :math:`g_m` of subset :math:`m`.

        Args:
            projections (torch.Tensor): All projections, ``[..., views, Lr, Lz]``.
            subset_idx (int): Subset index :math:`m`.

        Returns:
            torch.Tensor: Subset projections, ``[..., subset_views, Lr, Lz]``.
        """
        return projections[..., self.subset_indices_array[subset_idx], :, :]

    def get_weighting_subset(self, subset_idx: int | None) -> float:
        """Fraction of views belonging to ``subset_idx`` (used by algorithms to scale priors).

        Args:
            subset_idx (int | None): Subset index, or None for all views.

        Returns:
            float: Share of views in ``(0, 1]`` (dimensionless).
        """
        if subset_idx is None:
            return 1.0
        return float(len(self.subset_indices_array[subset_idx])) / float(self.proj_meta.num_projections)

    def _get_object_initial(self, device=None) -> torch.Tensor:
        """Initial object estimate: ones inside the active mask (``object_radius`` / ``mask``), zeros outside."""
        if device is None:
            device = pytomography.device
        return self._active_mask.to(device=device, dtype=pytomography.dtype).clone()

    def _get_prior_FOV_scale(self) -> torch.Tensor:
        """Prior FOV scaling: ones inside the active mask, zeros outside."""
        return self._active_mask.to(device=pytomography.device, dtype=pytomography.dtype).clone()

    def compute_normalization_factor(self, subset_idx: int | None = None) -> torch.Tensor:
        r"""The sensitivity image :math:`H_m^T 1` (back projection of ones over the views of subset :math:`m`).

        Args:
            subset_idx (int | None, optional): Subset index :math:`m`. Defaults to None: all views.

        Returns:
            torch.Tensor: Sensitivity image :math:`H_m^T 1`, ``[Lx, Ly, Lz]``.
        """
        n_views = (
            self.proj_meta.num_projections
            if subset_idx is None
            else len(self.subset_indices_array[subset_idx])
        )
        ones = torch.ones((n_views, *self.proj_meta.shape[1:]), dtype=pytomography.dtype, device=pytomography.device)
        return self.backward(ones, subset_idx)

    def _max_subsets(self) -> int:
        return max(1, min(PLAN_MAX_SUBSETS, self.proj_meta.num_projections))

    def _memory_parts(self, n_subsets: int, N_splits: int | None = None) -> list[MemoryPart]:
        """Estimates peak memory for reconstructions using this pinhole system matrix."""
        n = max(1, int(n_subsets))
        device = pytomography.device
        elem = 8 if pytomography.dtype == torch.float64 else 4
        image = elem * math.prod(self.object_meta.shape)
        n_views = self.proj_meta.num_projections
        subset_views = -(-n_views // n)
        view_bytes = elem * math.prod(self.proj_meta.shape[1:])
        padded_view_bytes = elem * (self.proj_meta.shape[1] + 2 * self._pad_r) * (self.proj_meta.shape[2] + 2 * self._pad_z)
        n_active = int(self._active_flat.shape[0])
        active_coords = n_active * (8 + 3 * elem)
        # Conservative estimate of ~9 sparse entries per active voxel per aperture (2x int64 + 1x float)
        nnz_per_view = n_active * max(1, len(self.proj_meta.apertures) / n_views) * 9.0
        entry_bytes = 16 + elem
        parts = [
            MemoryPart('image', **on_device(device, image)),
            MemoryPart(f'H_m^T 1 of {n} subset{"s" if n > 1 else ""}', **on_device(device, n * image)),
            MemoryPart('images of an update', **on_device(device, 3 * image)),
            MemoryPart('active voxel coordinates', **on_device(device, active_coords)),
        ]
        if self.cache_views:
            parts.append(
                MemoryPart(
                    'cached per-view sparse pinhole matrices (estimated)',
                    **on_device(device, n_views * nnz_per_view * entry_bytes),
                )
            )
        if self.attenuation_map_np is not None:
            parts.append(MemoryPart('attenuation map (CPU)', ram_bytes=float(self.attenuation_map_np.nbytes)))
        parts.append(
            MemoryPart(
                'projections of a subset (measured, expected, padded)',
                **on_device(device, max(4 * subset_views * view_bytes, n_views * view_bytes) + subset_views * padded_view_bytes),
                scope='subset',
            )
        )
        chunk_bytes = min(n_active, self.voxel_chunk_size) * 16 * elem
        parts.append(MemoryPart('pinhole projection chunk workspace', **on_device(device, chunk_bytes), scope='chunk'))
        return parts
