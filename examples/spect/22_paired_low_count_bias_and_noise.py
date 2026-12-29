"""Paired low-count bias and noise

Compare OSEM and conjugate-gradient reconstructions using paired Poisson draws, known source volumes, and independent ensemble noise.

Script version of the tutorial at https://pytomography.readthedocs.io/en/latest/notebooks/t_jaszczak_low_count.html
It computes and saves the results; the plots, what only they need, and the explanations are in the notebook.
Generated from the notebook by docs/tools/export_scripts.py: edit the notebook, not this file.
"""
# %% Run the study
from datetime import datetime, timezone
from pytomography import datasets
from pytomography.utils.jaszczak_study import main

folder = datasets.fetch("SPECT/SIMIND-Jaszak")
output = datasets.output_dir("SPECT/SIMIND-Jaszak") / datetime.now(timezone.utc).strftime("low_count_pilot_%Y%m%dT%H%M%S")
main(["--data", str(folder), "--output", str(output), "--fractions", "1", ".01",
      "--repeats", "2", "--iterations", "1", "2", "--subsets", "2", "--view-stride", "32", "--grid-factor", "2"])
print(output)

import json
for case in ("Lu177", "Ac225"):
    print(json.dumps(json.loads((output / f"{case}_geometry.json").read_text()), indent=2))
