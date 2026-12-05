"""Reproducibility verification script for BASIN across PV, FM6, and CEC benchmarks."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from basin_optimizer import optimize_basin
from evaluators import ExactExternalLedger, eval_fm6, eval_pv_ddm, eval_pv_sdm, load_iv_csv


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    v_rtc, i_rtc = load_iv_csv(data_dir / "rtc_france.csv")
    v_pwp, i_pwp = load_iv_csv(data_dir / "photowatt_pwp201.csv")

    tasks = [
        (
            "PV_RTC_SDM_D5",
            lambda X: eval_pv_sdm(X, v_rtc, i_rtc, 33.0, 1),
            np.array([0.0, -12.0, 1.0, 0.0, 0.0]),
            np.array([1.0, -3.0, 2.0, 0.5, 100.0]),
            10000,
        ),
        (
            "PV_PWP201_SDM_D5",
            lambda X: eval_pv_sdm(X, v_pwp, i_pwp, 45.0, 36),
            np.array([0.0, -12.0, 1.0, 0.0, 0.0]),
            np.array([2.0, -3.0, 2.0, 2.0, 2000.0]),
            10000,
        ),
        (
            "PV_RTC_DDM_D7",
            lambda X: eval_pv_ddm(X, v_rtc, i_rtc, 33.0, 1),
            np.array([0.0, -12.0, -12.0, 1.0, 1.0, 0.0, 0.0]),
            np.array([1.0, -3.0, -3.0, 2.0, 2.0, 0.5, 100.0]),
            15000,
        ),
        (
            "FM6_Noisy20dB_D6",
            lambda X: eval_fm6(X, noisy=True),
            np.full(6, -6.4),
            np.full(6, 6.35),
            30000,
        ),
    ]

    seed = 20261601
    for name, fn, lo, hi, budget in tasks:
        ledger = ExactExternalLedger(fn, budget)
        res = optimize_basin(ledger, lo, hi, budget=budget, seed=seed)
        print(f"{name:20s} | NFE={res['nfev']:5d} | final_best={res['best_f']:.6e}")


if __name__ == "__main__":
    main()
