# BASIN

Reference implementation accompanying **BASIN: A budget-aware heterogeneous multi-basin memetic optimizer with application to photovoltaic diode and frequency-modulated wave identification**.

Authors: Wenbiao Yang, Kewen Xia, Wenli Shang, and Zheng Zhou.

BASIN coordinates persistent trust-region and CMA-ES specialists with evaluation-normalized scheduling, evaluated-point handoffs, and budget-phase cross-basin challenges. The optimizer and included examples run on a CPU using NumPy.

## Installation

Python 3.11 or newer is recommended.

```bash
git clone https://github.com/N2308490G/BASIN-code.git
cd BASIN-code
python -m pip install -r requirements.txt
```

## Quick start

The objective accepts an array of shape `(n_points, dimension)` and returns one objective value per row. Each row counts as one function evaluation.

```python
import numpy as np
from basin_optimizer import optimize_basin, BasinConfig

def sphere(x):
    return np.sum(x * x, axis=1)

result = optimize_basin(
    sphere,
    lower=np.full(10, -5.0),
    upper=np.full(10, 5.0),
    budget=10000,
    seed=42,
    config=BasinConfig(),
)
print(result["best_f"], result["best_x"], result["nfev"])
```

## Application examples

```bash
python reproduce_demo.py
```

This script runs one fixed seed for three photovoltaic model/dataset combinations and the noisy FM6 task. Both clean and noisy FM6 evaluators are included. The example runs verify execution; they do not reproduce the manuscript's full multi-seed statistical tables.

| File | Purpose |
| --- | --- |
| `basin_optimizer.py` | Complete optimizer, configuration, and six ablation configurations |
| `evaluators.py` | Photovoltaic single/double-diode models, clean/noisy FM6 objectives, and evaluation ledger |
| `reproduce_demo.py` | Four application examples using seed 20261601 |
| `data/rtc_france.csv` | 26 measured RTC France voltage/current pairs |
| `data/photowatt_pwp201.csv` | 25 measured Photowatt-PWP201 voltage/current pairs |
| `archive/basin_v03_final.py` | Unmodified frozen v0.3.1 research source |
| `SOURCE_MANIFEST.json` | Source provenance and SHA-256 checksums |

The release API uses `optimize_basin` and `BasinConfig`. The archived research API uses `optimize_basin_v03` and `BasinV3Config`. The release changes API names, module documentation, and the version label; its algorithm syntax tree matches the frozen source after those names and labels are normalized.

The measured photovoltaic data and application evaluators are copied from the manuscript's existing code artifact. CEC benchmark definitions and full multi-seed experiment logs are not included in this compact release.

No software license has been selected for this repository.
