"""SPECT system matrices that project by Monte Carlo simulation, with the library spectmc.

A Monte Carlo problem is set up as sources and energy windows. Each source is one image: a nuclide, alone or with its
daughters, named in words. Every source can be counted in every window. The object is ``[source, x, y, z]`` and the
projections are ``[window, view, r, z]``, in the order of the two lists; one source and one window is the smallest
case. A source is named

* ``"Lu-177"``: the nuclide alone;
* ``"Ac-225 + daughters"``: the nuclide and every daughter in equilibrium with it;
* ``"Ac-225 + daughters before Bi-213"``: the same, up to and not including Bi-213 (Ac-225, Fr-221, At-217);
* ``"Bi-213 + daughters"``: Bi-213 and every daughter in equilibrium with it.

``"Ac-225 + daughters before Bi-213"`` and ``"Bi-213 + daughters"`` share Ac-225's chain between them, so two images
from the 218 and 440 keV windows show where Bi-213 is apart from its parent. A source's image is the decays of its
first nuclide in each voxel, in MBq s (activity x time).

* :class:`MonteCarloHybridSPECTSystemMatrix`: Monte Carlo forward projection; analytic back projection with the
  attenuation and the camera's response to a point in air, both from the same simulation.
* :class:`MonteCarloSPECTSystemMatrix`: Monte Carlo forward and back projection.

What spectmc needs is taken from what PyTomography already has: the scan (``object_meta``, ``proj_meta``), an
attenuation map and the camera's description (:func:`pytomography.io.SPECT.collimator`,
:func:`~pytomography.io.SPECT.detector`, :func:`~pytomography.io.SPECT.camera`). Its conventions stay here: its view
angle is PyTomography's + 180 degrees, its source is in decays, and its patient is water of each voxel's density: the
attenuation map divided by water's attenuation at the map's energy, with air where the map is empty.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np
import torch

import pytomography
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.transforms import Transform
from pytomography.transforms.SPECT import CutOffTransform, SPECTAttenuationTransform, SPECTKernelPSFTransform
from pytomography.utils.memory import MemoryPart
from .dualhead_system_matrix import SPECTSystemMatrix

#: The density given to voxels the attenuation map leaves empty (air), g/cm3.
AIR_DENSITY = 0.0012
#: Decays in one MBq s: spectmc works in decays, PyTomography's Monte Carlo images in MBq s.
DECAYS_PER_MBQ_S = 1e6
#: A source's analytic back projection into a window is left out where its sensitivity there (in air) is below this
#: share of the window's most sensitive source.
MIN_BLOCK_SENSITIVITY = 0.01


def _spectmc():
    try:
        import spectmc
    except ImportError as error:
        raise ImportError('Monte Carlo projection needs spectmc (see the Installation page of the docs)') from error
    return spectmc


def monte_carlo_camera(collimator: dict, detector: dict, camera: dict):
    """spectmc's camera from PyTomography's description of it.

    Args:
        collimator (dict): :func:`pytomography.io.SPECT.collimator` (a hexagonal-hole parallel collimator).
        detector (dict): :func:`pytomography.io.SPECT.detector`.
        camera (dict): :func:`pytomography.io.SPECT.camera` (its energy resolution and intrinsic resolution).

    Returns:
        spectmc.Camera: the camera, in numbers.
    """
    spectmc = _spectmc()
    if collimator.get('hole_shape', 'hex') != 'hex':
        raise NotImplementedError(f'{collimator["code"]} has {collimator["hole_shape"]} holes: spectmc models hexagonal '
                                  'holes only')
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
        name=f'{collimator["code"]}_{detector["crystal_material"]}-{detector["crystal_thickness"]:.1f}mm')


def _kev(window) -> tuple[float, float]:
    """(lower, upper) keV of a window given as a pair or as one of ``proj_meta.energy_windows``."""
    if hasattr(window, 'lower'):
        return float(window.lower), float(window.upper)
    lower, upper = window
    return float(lower), float(upper)


class _MonteCarloSPECTSystemMatrix(SPECTSystemMatrix):
    """What the two system matrices share: the simulator, the forward projection and the initial object."""

    def __init__(
        self,
        object_meta: SPECTObjectMeta,
        proj_meta: SPECTProjMeta,
        sources: Sequence[str],
        windows: Sequence,
        attenuation_map: torch.Tensor,
        collimator: dict,
        detector: dict,
        camera: dict,
        attenuation_map_energy: float = 140.5,
        proj2proj_transforms: Sequence[Transform] = (),
        n_events: float = 2e6,
    ) -> None:
        super().__init__(obj2obj_transforms=[], proj2proj_transforms=list(proj2proj_transforms),
                         object_meta=object_meta, proj_meta=proj_meta, object_initial_based_on_camera_path=True)
        if isinstance(windows, (tuple, list)) and len(windows) == 2 and all(isinstance(w, (int, float)) for w in windows):
            raise TypeError(f'windows is a list, one window per entry: [{tuple(windows)}]')
        spectmc = _spectmc()
        self.camera_model = monte_carlo_camera(collimator, detector, camera)
        mu = attenuation_map.detach().cpu().numpy() if torch.is_tensor(attenuation_map) else np.asarray(attenuation_map)
        water = float(spectmc.mass_attenuation('water', float(attenuation_map_energy))) / 10.0     # 1/mm at 1 g/cm3
        self.density = np.maximum(mu / water, AIR_DENSITY).astype(np.float32)
        angles = np.asarray(proj_meta.angles.cpu() if torch.is_tensor(proj_meta.angles) else proj_meta.angles,
                            np.float64)
        self.simulator = spectmc.Simulator(
            self.camera_model, list(sources), [_kev(w) for w in windows],
            angles_deg=(angles + 180.0) % 360.0, radii_mm=np.asarray(proj_meta.radii, np.float64),
            density=self.density, voxel_mm=float(object_meta.dr[0]))
        self.n_events = float(n_events)

    @property
    def sources(self) -> list[str]:
        """The sources' names, in the order of the object's first axis."""
        return [s.name for s in self.simulator.sources]

    @property
    def windows(self) -> list[tuple[float, float]]:
        """The energy windows (keV), in the order of the projections' first axis."""
        return list(self.simulator.windows)

    @property
    def mc_seconds(self) -> float:
        """Seconds spent in Monte Carlo forward projections so far."""
        return self.simulator.seconds

    def _views(self, subset_idx: int | None) -> np.ndarray:
        if subset_idx is None:
            return np.arange(self.simulator.n_views)
        return np.asarray(torch.as_tensor(self.subset_indices_array[subset_idx]).cpu())

    def _ones(self, subset_idx: int | None) -> torch.Tensor:
        """Projections of ones for the views of a subset, [window, view, r, z]."""
        shape = (self.simulator.n_windows, len(self._views(subset_idx)), *self.proj_meta.shape[-2:])
        return torch.ones(shape, dtype=torch.float32, device=pytomography.device)

    def _get_object_initial(self, device=None) -> torch.Tensor:
        """Ones for every source where the camera can see: inside its path and, with a field-of-view cut-off, in the
        slices it covers. [source, x, y, z]."""
        obj = super()._get_object_initial(device)
        for transform in self.proj2proj_transforms:
            if isinstance(transform, CutOffTransform):
                rows = transform.mask.reshape(-1, *transform.mask.shape[-2:]).amax(dim=0).amax(dim=0) > 0     # [z]
                obj = obj * rows.to(device=obj.device, dtype=obj.dtype)
        return obj[None].repeat(self.simulator.n_sources, 1, 1, 1)

    def forward(self, object: torch.Tensor, subset_idx: int | None = None) -> torch.Tensor:
        """The expected counts of the sources, simulated: [source, x, y, z] in MBq s -> [window, view, r, z].

        Args:
            object (torch.Tensor): The sources' images, [source, x, y, z], in MBq s per voxel.
            subset_idx (int | None, optional): Subset index; None for every view. Defaults to None.

        Returns:
            torch.Tensor: The projections of the subset's views, [window, view, r, z].
        """
        p = self.simulator.project(object, self.n_events, views=self._views(subset_idx)) * DECAYS_PER_MBQ_S
        for transform in self.proj2proj_transforms:
            p = transform.forward(p, padded=False)
        return p

    def compute_normalization_factor(self, subset_idx: int | None = None) -> torch.Tensor:
        """:math:`H_m^T 1`, [source, x, y, z]."""
        return self.backward(self._ones(subset_idx), subset_idx).contiguous()

    def _memory_parts(self, n_subsets: int, N_splits: int | None = None) -> list[MemoryPart]:
        """The images and projections a reconstruction keeps, and what the simulation keeps on the GPU: the camera's
        table, the patient and the simulated views."""
        sim = self.simulator
        image = 4.0 * sim.n_sources * math.prod(self.object_meta.shape)
        proj = 4.0 * sim.n_windows * math.prod(self.proj_meta.shape)
        where = 'gpu_bytes' if torch.device(pytomography.device).type == 'cuda' else 'ram_bytes'
        return [MemoryPart('projections and their prediction', **{where: 3 * proj}, scope='held'),
                MemoryPart('images: the estimate, its update and the normalization', **{where: 4 * image},
                           scope='held'),
                MemoryPart('Monte Carlo camera table', gpu_bytes=float(sim.table_bytes), scope='held'),
                MemoryPart('Monte Carlo patient and simulated views', gpu_bytes=4.0 * sim.density.size + 250e6,
                           scope='held')]


class MonteCarloHybridSPECTSystemMatrix(_MonteCarloSPECTSystemMatrix):
    r"""Monte Carlo forward projection and analytic back projection, for sources and energy windows.

    The forward projection simulates every source (spectmc): photons of each emission line through the patient
    (attenuation, Compton and coherent scattering) to the camera, scored with the camera's full response (septal
    penetration, collimator scatter and lead x-rays, the crystal, backscatter, energy and spatial resolution). Each window
    counts every photon that ends in it, from any source and any line.

    The back projection is analytic: for each source and each window it sees, attenuation at the energy of the line that
    gives that window most of the source's counts, and the camera's response to a point of the source in air at every
    distance (``spectmc.psf_kernels``, the same camera table as the simulation). Its kernels are in counts per decay, so
    the windows are weighted by the camera's sensitivity to each source. Scatter in the patient is in the forward
    projection only.

    Args:
        object_meta (SPECTObjectMeta): The object grid.
        proj_meta (SPECTProjMeta): The scan: every view's own angle and radius is simulated.
        sources (Sequence[str]): One name per image, e.g. ``['Lu-177']`` or
            ``['Ac-225 + daughters before Bi-213', 'Bi-213 + daughters']`` (the module's docstring explains the names).
        windows (Sequence): One entry per window: ``(lower, upper)`` keV, or an entry of ``proj_meta.energy_windows``.
        attenuation_map (torch.Tensor): An attenuation map, 1/mm (``io.attenuation_map``): the simulation's patient,
            water of the density it gives.
        collimator, detector, camera (dict): :func:`pytomography.io.SPECT.collimator`, ``detector`` and ``camera``.
        attenuation_map_energy (float, optional): The photon energy of the attenuation map, keV. Defaults to 140.5.
        proj2proj_transforms (Sequence[Transform], optional): Applied to the simulated projections and before back
            projection, e.g. the camera's field of view (:class:`~pytomography.transforms.SPECT.CutOffTransform`).
        n_events (float, optional): Photons simulated per view in each forward projection, shared among the sources.
            Defaults to 2e6.
    """

    def __init__(self, object_meta, proj_meta, sources, windows, attenuation_map, collimator, detector, camera,
                 attenuation_map_energy=140.5, proj2proj_transforms=(), n_events=2e6) -> None:
        super().__init__(object_meta, proj_meta, sources, windows, attenuation_map, collimator, detector, camera,
                         attenuation_map_energy, proj2proj_transforms, n_events)
        spectmc, sim = _spectmc(), self.simulator
        sensitivity = sim.sensitivity                                              # [source, window], counts/decay
        t0 = time.perf_counter()
        self.blocks = []                                                           # (source, window, system matrix)
        for s, source in enumerate(sim.sources):
            kernels = spectmc.psf_kernels(self.camera_model, source.name, sim.windows)
            lines = sim.line_table(s)
            for w in range(sim.n_windows):
                if sensitivity[s, w] < MIN_BLOCK_SENSITIVITY * sensitivity[:, w].max():
                    continue
                energy = float(lines['keV'][np.argmax(lines['p'] * lines['s'][:, w])])
                mu = torch.as_tensor(self.density * sim.water_mu(energy) / 10.0, dtype=torch.float32,
                                     device=pytomography.device)                   # 1/mm at the line's energy
                self.blocks.append((s, w, SPECTSystemMatrix(
                    obj2obj_transforms=[SPECTAttenuationTransform(attenuation_map=mu),
                                        SPECTKernelPSFTransform(kernels[w])],
                    proj2proj_transforms=list(proj2proj_transforms), object_meta=object_meta, proj_meta=proj_meta)))
        self.kernel_seconds = time.perf_counter() - t0

    def set_n_subsets(self, n_subsets: int) -> None:
        super().set_n_subsets(n_subsets)
        for _, _, block in self.blocks:
            block.set_n_subsets(n_subsets)

    def backward(self, proj: torch.Tensor, subset_idx: int | None = None) -> torch.Tensor:
        """Analytic back projection: [window, view, r, z] -> [source, x, y, z].

        Args:
            proj (torch.Tensor): Projections of the subset's views, [window, view, r, z].
            subset_idx (int | None, optional): Subset index; None for every view. Defaults to None.

        Returns:
            torch.Tensor: [source, x, y, z].
        """
        out = torch.zeros((self.simulator.n_sources, *self.object_meta.shape), dtype=torch.float32,
                          device=pytomography.device)
        for s, w, block in self.blocks:
            out[s] += block.backward(proj[w], subset_idx)
        return out * DECAYS_PER_MBQ_S

    def _memory_parts(self, n_subsets: int, N_splits: int | None = None) -> list[MemoryPart]:
        parts = super()._memory_parts(n_subsets, N_splits)
        for _, _, block in self.blocks[:1]:      # the analytic back projections run one at a time
            parts += [MemoryPart(f'analytic back projection: {p.name}', p.ram_bytes, p.gpu_bytes, p.scope)
                      for p in block._memory_parts(n_subsets, N_splits) if p.scope == 'chunk']
        return parts


class MonteCarloSPECTSystemMatrix(_MonteCarloSPECTSystemMatrix):
    r"""Monte Carlo forward and back projection, for sources and energy windows.

    The forward projection is :class:`MonteCarloHybridSPECTSystemMatrix`'s. The back projection is its transpose,
    simulated too (``spectmc.BackProjector``): each source's complete response, scatter in the patient included, at a
    grid of points every 8th voxel, interpolated between them. It is built once for the scan (under a minute per
    source) and kept on disk. No analytic attenuation, PSF or scatter model is involved.

    Its back projection carries the broad response of photons that scattered in the patient, mostly low spatial
    frequencies, so OSEM needs more iterations than with the hybrid to sharpen an image as much.

    Args:
        The same as :class:`MonteCarloHybridSPECTSystemMatrix`.
    """

    def __init__(self, object_meta, proj_meta, sources, windows, attenuation_map, collimator, detector, camera,
                 attenuation_map_energy=140.5, proj2proj_transforms=(), n_events=2e6) -> None:
        super().__init__(object_meta, proj_meta, sources, windows, attenuation_map, collimator, detector, camera,
                         attenuation_map_energy, proj2proj_transforms, n_events)
        self.back_projector = self.simulator.backprojector()

    def backward(self, proj: torch.Tensor, subset_idx: int | None = None) -> torch.Tensor:
        """Monte Carlo back projection: [window, view, r, z] -> [source, x, y, z].

        Args:
            proj (torch.Tensor): Projections of the subset's views, [window, view, r, z].
            subset_idx (int | None, optional): Subset index; None for every view. Defaults to None.

        Returns:
            torch.Tensor: [source, x, y, z].
        """
        for transform in self.proj2proj_transforms[::-1]:
            proj = transform.backward(proj, padded=False)
        return self.back_projector(proj, views=self._views(subset_idx)) * DECAYS_PER_MBQ_S

    def _memory_parts(self, n_subsets: int, N_splits: int | None = None) -> list[MemoryPart]:
        return super()._memory_parts(n_subsets, N_splits) + [
            MemoryPart('Monte Carlo back projector', gpu_bytes=float(self.back_projector.nbytes), scope='held')]
