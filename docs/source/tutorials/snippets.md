# Code snippets

Short recipes that come up often when working with PyTomography.

## Open several SIMIND regions or energy windows at once

```{literalinclude} ../notebooks/p_simind_multiorgan.py
:language: python
```

## Resample projection data before reconstruction

```{literalinclude} ../notebooks/p_subsample_data.py
:language: python
```

## Reconstruct dynamic PETSIRD time frames

The static [PETSIRD tutorial](../notebooks/t_PETSIRD.ipynb) reads an acquisition
in PyTomography's standard form. For functional PET, use the same reader's
dynamic-frame iterator, which retains the scanner's geometry and sensitivity
weights just once and yields one frame's events at a time.

```python
from pytomography import io

for frame in io.PET.iter_petsird_frames(
    path, [0, 600, 1200, 1800, 2400, 3000, 3600],
    include_delayeds=True, half_life=109.77 * 60, reference_time=0,
):
    print(frame.start, frame.stop, len(frame.events), len(frame.delayeds))
    # Pass frame.events, frame.object_meta and frame.proj_meta to your
    # usual reconstruction workflow. Estimate randoms from frame.delayeds.
    # For a complete frame, if reconstructed values are integrated counts:
    # corrected_rate = reconstructed_image / frame.duration * frame.decay_factor
    del frame
```

The edges, half-life and reference time are in seconds. The iterator reads
whole time blocks by their start in half-open intervals; time blocks are not
split into individual event timestamps, so align edges with the acquisition's
blocks. Seconds-to-millisecond conversion also preserves exact decimal
millisecond boundaries (for example, 2.007 s becomes 2007 ms, not 2008).
It returns empty frames rather than dropping them. The requested
duration is not a verified live time. Shared scanner metadata and weights
must not be modified in place.

For decay constant $\lambda=\log(2)/T_{1/2}$, the factor converting an
average rate over $[a,b)$ to a reference time $r$ is

$$
f=\frac{\lambda(b-a)e^{\lambda(a-r)}}{1-e^{-\lambda(b-a)}}.
$$

It is evaluated with `expm1` for short frames. This corrects physical decay
alone and does not model tracer uptake, motion, dead time, or a gap in
acquisition. Do not apply it to already decay-corrected values.

The runnable [dynamic NEMA example](https://github.com/PyTomography/PyTomography/blob/development/examples/pet/10_petsird_dynamic_frames.py)
uses the public PETSIRD mMR phantom (Thomas & Sanderson,
[original dataset](https://doi.org/10.5281/zenodo.1304454);
[PETSIRD conversion](https://doi.org/10.5281/zenodo.23898949)).
The default schedule is six ten-minute frames, and the F-18 half-life
is 109.77 minutes ([IAEA SSG-26, Appendix II](https://nucleus.iaea.org/sites/nss-oui/Published%20Chunks/m_90476d00-8869-4813-845d-ede86bec015d/c_e1473c89-e86d-4e40-b7eb-10bb37657ff1__1_0.Html)).
The example saves a CSV and a plot of uncorrected and decay-corrected
regional reconstructed rates. It uses attenuation, detector normalization
and per-frame randoms, but not scatter correction or absolute activity
calibration. The output is a relative rate, not Bq, and should not be
used for clinical decisions.

```bash
python examples/pet/10_petsird_dynamic_frames.py --fetch --ram-gb 25
```

A GPU and substantial RAM are recommended; the download is about 4.25 GB.
The automated tests exercise synthetic PETSIRD files produced with the
ETSI writer and compare every frame with independent single-interval
reads, not the large clinical-scanner phantom reconstruction.
