"""Energy window scatter estimates of SPECT projections, and their smoothing.

:func:`pytomography.io.SPECT.energy_window_scatter` computes these estimates from the energy windows the readers give.
"""
from __future__ import annotations
from collections.abc import Sequence
from .misc import get_1d_gaussian_kernel   # from its module: importing it from pytomography.utils, which imports this module, is a cycle
from pytomography.metadata import ProjMeta
from ._renamed import renamed_arguments, sigma_from_fwhm, sigma_renamed
import numpy as np
import pytomography
import torch
import torch.nn.functional as F

_SIGMAS_RENAMED = dict(sigma_theta=sigma_renamed('fwhm_theta', 'degrees'), sigma_r=sigma_renamed('fwhm_r', 'mm'),
                       sigma_z=sigma_renamed('fwhm_z', 'mm'))


def _conv1d_axis(x: torch.Tensor, k: torch.nn.Conv1d, axis: int, adjoint: bool = False) -> torch.Tensor:
    x = x.swapaxes(axis, 2)
    flat = x.flatten(end_dim=-2).unsqueeze(1)
    if not adjoint:
        out = k(flat)
    else:
        weight = k.weight.to(device=x.device, dtype=x.dtype)
        p = weight.shape[-1] // 2
        if k.padding_mode == 'circular':
            out = F.conv1d(F.pad(flat, (p, p), mode='circular'), weight.flip(-1))
        else:
            length = flat.shape[-1]
            full = F.conv_transpose1d(flat, weight, padding=0)
            out = full[..., p:p + length].clone()
            if p > 0:
                out[..., 0] = out[..., 0] + full[..., :p].sum(dim=-1)
                out[..., -1] = out[..., -1] + full[..., p + length:].sum(dim=-1)
    return out.reshape(x.shape).swapaxes(axis, 2)


def _prepare_smoothing(shape, device, dtype, proj_meta, fwhm_theta, fwhm_r, fwhm_z, N_sigmas, FOV_mask):
    sigma_theta, sigma_r, sigma_z = (sigma_from_fwhm(f) for f in (fwhm_theta, fwhm_r, fwhm_z))
    dr, dz = proj_meta.dr
    if sigma_theta > pytomography.delta:
        # angle between neighbouring views, whichever way they turn and across 0/360 degrees
        step = abs(torch.diff(proj_meta.angles)[0].item())
        dtheta = step if step <= 180 else 360 - step
    else:
        dtheta = 1.0
    kernels = []
    for axis, (sigma, ds, mode) in enumerate(zip((sigma_theta, sigma_r, sigma_z), (dtheta, dr, dz),
                                                 ('circular', 'replicate', 'replicate'))):
        if sigma > pytomography.delta:
            ksize = 2 * int(np.ceil(N_sigmas * sigma / ds)) + 1
            k = get_1d_gaussian_kernel(sigma / ds, ksize, mode).to(device=device, dtype=dtype)
            k.requires_grad_(False)
            kernels.append((axis, k))
    if FOV_mask is None:
        return kernels, None, None
    mask = torch.ones(shape, device=device, dtype=dtype) * FOV_mask.to(device=device, dtype=dtype)
    mask_blur = mask.clone()
    for axis, k in kernels:
        mask_blur = _conv1d_axis(mask_blur, k, axis)
    return kernels, mask, mask / (mask_blur + pytomography.delta)


def _apply_smoothing(x, kernels, mask, scale, adjoint: bool = False) -> torch.Tensor:
    pre, post = (scale, mask) if adjoint else (mask, scale)
    out = x * pre.to(device=x.device, dtype=x.dtype) if pre is not None else x
    for axis, k in (reversed(kernels) if adjoint else kernels):
        out = _conv1d_axis(out, k, axis, adjoint=adjoint)
    if post is not None:
        return out * post.to(device=x.device, dtype=x.dtype)
    return out.clone() if out is x else out


@renamed_arguments(**_SIGMAS_RENAMED)
@torch.no_grad()
def get_smoothed_scatter(
    scatter: torch.Tensor,
    proj_meta: ProjMeta,
    fwhm_theta: float = 0,
    fwhm_r: float = 0,
    fwhm_z: float = 0,
    N_sigmas: int = 3,
    FOV_mask: torch.tensor | None = None,
) -> torch.Tensor:
    """Smooths SPECT projections with Gaussians along the views, r and z, normalised at the edge of the field of view.

    Each dimension whose FWHM is positive is convolved with a Gaussian kernel truncated at ``N_sigmas``
    standard deviations (a standard deviation is the FWHM / 2.355), wrapping around along the views and repeating the
    edge values along r and z. With ``FOV_mask``, the projections are multiplied by the mask before smoothing so counts
    outside it do not bleed across the edge; the same smoothing is applied to the mask, and the smoothed projections
    are divided by the smoothed mask and multiplied by the mask (normalised convolution: uniform values inside the
    field of view are preserved, and the result is 0 outside it). The view spacing is the angle between the first two
    views, whichever way the views turn and across 0/360 degrees.

    Args:
        scatter (torch.Tensor): Projections [θ, r, z].
        proj_meta (ProjMeta): Their metadata (:class:`~pytomography.metadata.SPECT.SPECTProjMeta`), for the pixel size
            ``dr`` and the ``angles``.
        fwhm_theta (float, optional): FWHM of the Gaussian along the views, in degrees. Defaults to 0 (none).
        fwhm_r (float, optional): FWHM of the Gaussian along r, in mm. Defaults to 0 (none).
        fwhm_z (float, optional): FWHM of the Gaussian along z, in mm. Defaults to 0 (none).
        N_sigmas (int, optional): Half-width of the kernels, in standard deviations. Defaults to 3.
        FOV_mask (torch.Tensor | None, optional): Mask [r, z] of the detector's field of view. Defaults to None.

    Returns:
        torch.Tensor: The smoothed projections [θ, r, z].
    """
    kernels, mask, scale = _prepare_smoothing(
        scatter.shape, scatter.device, scatter.dtype,
        proj_meta, fwhm_theta, fwhm_r, fwhm_z, N_sigmas, FOV_mask,
    )
    return _apply_smoothing(scatter, kernels, mask, scale)

@renamed_arguments(**_SIGMAS_RENAMED)
def compute_EW_scatter(
    projection_lower: torch.Tensor,
    projection_upper: torch.Tensor | None,
    width_lower: float,
    width_upper: float | None,
    width_peak: float,
    weighting_lower: float = 0.5,
    weighting_upper: float = 0.5,
    proj_meta = None,
    fwhm_theta: float = 0,
    fwhm_r: float = 0,
    fwhm_z: float = 0,
    N_sigmas: int = 3,
    return_scatter_variance_estimate: bool = False,
    fov_mask: torch.tensor | None = None
    ) -> torch.Tensor | Sequence[torch.Tensor]:
    r"""Dual or triple energy window scatter estimate of the photopeak window of SPECT projections, optionally smoothed.

    The estimate is

    .. math::

        s = \left(w_l \frac{p_l}{\Delta_l} + w_u \frac{p_u}{\Delta_u}\right) \Delta_p,

    with :math:`p_l` and :math:`p_u` the projections of the lower and upper scatter windows, :math:`\Delta_l`,
    :math:`\Delta_u` and :math:`\Delta_p` the widths of the lower, upper and photopeak windows, and :math:`w_l` and
    :math:`w_u` the weights (0.5 each for the triple energy window method). Without an upper window (the dual energy
    window method) its term is left out. If any of ``fwhm_theta``, ``fwhm_r`` and ``fwhm_z`` is positive, the
    estimate is then smoothed with :func:`get_smoothed_scatter`. :func:`pytomography.io.SPECT.energy_window_scatter`
    calls this function with the widths of ``proj_meta.energy_windows``.

    Args:
        projection_lower (torch.Tensor): Projections of the lower scatter window [θ, r, z], in counts (any shape
            without smoothing).
        projection_upper (torch.Tensor | None): Projections of the upper scatter window, of the same shape, or None for
            the dual energy window method.
        width_lower (float): Width of the lower window, in keV.
        width_upper (float | None): Width of the upper window, in keV, or None without an upper window.
        width_peak (float): Width of the photopeak window, in keV.
        weighting_lower (float, optional): Weight :math:`w_l` of the lower window (no units). Defaults to 0.5.
        weighting_upper (float, optional): Weight :math:`w_u` of the upper window (no units). Defaults to 0.5.
        proj_meta (SPECTProjMeta | None, optional): Metadata of the projections, needed only to smooth (for the pixel
            size and the angles). Defaults to None.
        fwhm_theta (float, optional): FWHM of the Gaussian smoothing along the views, in degrees. Defaults to 0
            (none).
        fwhm_r (float, optional): FWHM of the Gaussian smoothing along r, in mm. Defaults to 0 (none).
        fwhm_z (float, optional): FWHM of the Gaussian smoothing along z, in mm. Defaults to 0 (none).
        N_sigmas (int, optional): Half-width of the smoothing kernels, in standard deviations. Defaults to 3.
        return_scatter_variance_estimate (bool, optional): Also return the variance of the estimate, as a function (see
            Returns). Defaults to False.
        fov_mask (torch.Tensor | None, optional): Mask [r, z] of the detector's field of view
            (:func:`pytomography.io.SPECT.fov_mask`), so that smoothing does not blur across its edge. Defaults to None.

    Returns:
        torch.Tensor | Sequence[torch.Tensor]: The scatter estimate [θ, r, z]. With
        ``return_scatter_variance_estimate``, the tuple (estimate, variance), where variance is a function that maps a
        tensor :math:`x` [θ, r, z] to
        :math:`F^T(x)\,v\,F^T(x)` (element by element), with :math:`F^T` the adjoint of the smoothing (the identity
        without smoothing) and :math:`v = (w_l \Delta_p / \Delta_l)^2 p_l + (w_u \Delta_p / \Delta_u)^2 p_u` the
        variance of the unsmoothed estimate.

    Raises:
        ValueError: Smoothing is asked for without ``proj_meta``.
    """
    projection_upper = 0 if projection_upper is None else projection_upper
    width_upper = 1 if width_upper is None else width_upper
    scatter_estimate = (projection_lower/width_lower*weighting_lower + projection_upper/width_upper*weighting_upper)*width_peak
    smooth = (fwhm_r > 0) + (fwhm_theta > 0) + (fwhm_z > 0)

    if smooth:
        if proj_meta is None:
            raise ValueError("proj_meta must be provided if scatter is to be smoothed")
        with torch.no_grad():
            kernels, mask, scale = _prepare_smoothing(
                scatter_estimate.shape, scatter_estimate.device, scatter_estimate.dtype,
                proj_meta, fwhm_theta, fwhm_r, fwhm_z, N_sigmas, fov_mask,
            )
            scatter_estimate = _apply_smoothing(scatter_estimate, kernels, mask, scale)

    if return_scatter_variance_estimate:
        scatter_variance_estimate_diag = (width_peak / width_lower * weighting_lower) ** 2 * projection_lower + (width_peak / width_upper *weighting_upper) ** 2 * projection_upper
        # Returns an operator x -> (F^T x) * v * (F^T x) where F is the scatter smoothing operator
        if smooth:
            @torch.no_grad()
            def scatter_variance_estimate(x):
                x_adj = _apply_smoothing(x, kernels, mask, scale, adjoint=True)
                return x_adj * scatter_variance_estimate_diag.to(device=x.device, dtype=x.dtype) * x_adj
        else:
            scatter_variance_estimate = lambda x: x * scatter_variance_estimate_diag * x
        return scatter_estimate, scatter_variance_estimate
    else:
        return scatter_estimate