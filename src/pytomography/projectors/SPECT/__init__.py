"""SPECT system matrices, which project by rotating the object and summing it along the detector's normal, or by
Monte Carlo simulation.

* :class:`SPECTSystemMatrix`: parallel-hole cameras (dual-head and others), with attenuation, PSF and other
  transforms;
* :class:`MonteCarloHybridSPECTSystemMatrix`: Monte Carlo forward projection (spectmc), analytic back projection,
  for sources and energy windows;
* :class:`MonteCarloSPECTSystemMatrix`: Monte Carlo forward and back projection (spectmc);
* :class:`StarGuideSystemMatrix`: the GE StarGuide's 12 swivelling heads;
* :class:`PinholeSPECTSystemMatrix`: single-pinhole and multi-pinhole collimators.
"""
from .dualhead_system_matrix import SPECTSystemMatrix
from .monte_carlo_system_matrix import MonteCarloHybridSPECTSystemMatrix, MonteCarloSPECTSystemMatrix, monte_carlo_camera
from .starguide_system_matrix import StarGuideSystemMatrix
from .pinhole_system_matrix import PinholeSPECTSystemMatrix
