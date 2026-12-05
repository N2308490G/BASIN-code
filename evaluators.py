"""Reference physical & signal-identification evaluators and exact external FE ledger.

Includes:
  - Implicit Shockley Single-Diode Model (SDM) via safeguarded Newton-Raphson solver
  - Implicit Shockley Double-Diode Model (DDM) via safeguarded Newton-Raphson solver
  - CEC 2011 6D Frequency-Modulated (FM6) sound-wave synthesis (clean & SNR=20 dB)
  - Exact external scalar function-evaluation (FE) ledger with 100-checkpoint logging
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

Q_E = 1.602176634e-19
K_B = 1.380649e-23

_FM_T = np.arange(1, 101, dtype=np.float64)
_FM_THETA = 2.0 * np.pi / 100.0
_FM_TARGET_CLEAN = np.sin(
    5.0 * _FM_T * _FM_THETA
    + 1.5 * np.sin(4.8 * _FM_T * _FM_THETA + 2.0 * np.sin(4.9 * _FM_T * _FM_THETA))
)
_FM_SIG_PWR = float(np.mean(_FM_TARGET_CLEAN ** 2))
_FM_NOISE_STD = math.sqrt(_FM_SIG_PWR / (10.0 ** (20.0 / 10.0)))
_FM_TARGET_NOISY20 = _FM_TARGET_CLEAN + np.random.default_rng(20261203).normal(0.0, _FM_NOISE_STD, size=100)


def load_iv_csv(path: str | Path):
    """Load measured (voltage_V, current_A) photovoltaic I-V curve CSV."""
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append((float(row["voltage_V"]), float(row["current_A"])))
    arr = np.asarray(rows, dtype=np.float64)
    return arr[:, 0], arr[:, 1]


def eval_pv_sdm(X, voltage, measured_current, temp_c, series_cells, max_iter=80, tol=1e-12):
    """Implicit 5-parameter Single-Diode Model: [Iph, log10_I0, n, Rs, Rsh]."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    out = np.full(X.shape[0], np.inf, dtype=np.float64)
    valid = np.all(np.isfinite(X), axis=1)
    Iph, logI0, n_id, Rs, Rsh = [X[:, i] for i in range(5)]
    valid &= (Iph >= 0.0) & (n_id > 0.0) & (Rs >= 0.0) & (Rsh > 0.0) & (logI0 >= -12.0) & (logI0 <= -3.0)
    idx0 = np.flatnonzero(valid)
    if idx0.size == 0:
        return out
    temp_k = float(temp_c) + 273.15
    thermal = n_id[idx0] * int(series_cells) * K_B * temp_k / Q_E
    i0 = np.power(10.0, logI0[idx0])
    v = voltage[None, :]
    im = measured_current[None, :]
    cur = np.broadcast_to(Iph[idx0, None], (idx0.size, voltage.size)).copy()
    converged = np.zeros(idx0.size, dtype=bool)
    bad = np.zeros(idx0.size, dtype=bool)
    for _ in range(max_iter):
        active = np.flatnonzero(~converged & ~bad)
        if active.size == 0:
            break
        gidx = idx0[active]
        arg = (v + cur[active] * Rs[gidx, None]) / thermal[active, None]
        if np.any(arg > 700.0):
            ov = np.any(arg > 700.0, axis=1)
            bad[active[ov]] = True
            active = active[~ov]
            if active.size == 0:
                continue
            gidx = idx0[active]
            arg = (v + cur[active] * Rs[gidx, None]) / thermal[active, None]
        exp_arg = np.exp(arg)
        sv = v + cur[active] * Rs[gidx, None]
        f = Iph[gidx, None] - i0[active, None] * np.expm1(arg) - sv / Rsh[gidx, None] - cur[active]
        df = -i0[active, None] * exp_arg * Rs[gidx, None] / thermal[active, None] - Rs[gidx, None] / Rsh[gidx, None] - 1.0
        delta = f / df
        new_cur = cur[active] - delta
        fin = np.all(np.isfinite(new_cur), axis=1)
        if np.any(~fin):
            bad[active[~fin]] = True
        if np.any(fin):
            fa = active[fin]
            cur[fa] = new_cur[fin]
            converged[fa[np.max(np.abs(delta[fin]), axis=1) <= tol]] = True
    active = np.flatnonzero(converged & ~bad)
    if active.size:
        gidx = idx0[active]
        arg = (v + cur[active] * Rs[gidx, None]) / thermal[active, None]
        safe = np.all(np.isfinite(arg) & (arg <= 700.0), axis=1)
        active = active[safe]
        if active.size:
            gidx = idx0[active]
            arg = (v + cur[active] * Rs[gidx, None]) / thermal[active, None]
            res = Iph[gidx, None] - i0[active, None] * np.expm1(arg) - (v + cur[active] * Rs[gidx, None]) / Rsh[gidx, None] - cur[active]
            ok = np.max(np.abs(res), axis=1) <= 1e-10
            if np.any(ok):
                gl = active[ok]
                err = cur[gl] - im
                out[idx0[gl]] = np.sqrt(np.mean(err * err, axis=1))
    return out


def eval_pv_ddm(X, voltage, measured_current, temp_c, series_cells=1, max_iter=80, tol=1e-12):
    """Implicit 7-parameter Double-Diode Model: [Iph, log10_I01, log10_I02, n1, n2, Rs, Rsh]."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    out = np.full(X.shape[0], np.inf, dtype=np.float64)
    valid = np.all(np.isfinite(X), axis=1)
    Iph, l1, l2, n1, n2, Rs, Rsh = [X[:, i] for i in range(7)]
    valid &= (Iph >= 0.0) & (n1 > 0.0) & (n2 > 0.0) & (Rs >= 0.0) & (Rsh > 0.0)
    valid &= (l1 >= -12.0) & (l1 <= -3.0) & (l2 >= -12.0) & (l2 <= -3.0)
    idx0 = np.flatnonzero(valid)
    if idx0.size == 0:
        return out
    temp_k = float(temp_c) + 273.15
    vt_base = int(series_cells) * K_B * temp_k / Q_E
    th1 = n1[idx0] * vt_base
    th2 = n2[idx0] * vt_base
    i01 = np.power(10.0, l1[idx0])
    i02 = np.power(10.0, l2[idx0])
    v = voltage[None, :]
    im = measured_current[None, :]
    cur = np.broadcast_to(Iph[idx0, None], (idx0.size, voltage.size)).copy()
    converged = np.zeros(idx0.size, dtype=bool)
    bad = np.zeros(idx0.size, dtype=bool)
    for _ in range(max_iter):
        active = np.flatnonzero(~converged & ~bad)
        if active.size == 0:
            break
        gidx = idx0[active]
        sv = v + cur[active] * Rs[gidx, None]
        a1, a2 = sv / th1[active, None], sv / th2[active, None]
        ov = np.any((a1 > 700.0) | (a2 > 700.0), axis=1)
        if np.any(ov):
            bad[active[ov]] = True
            active = active[~ov]
            if active.size == 0:
                continue
            gidx = idx0[active]
            sv = v + cur[active] * Rs[gidx, None]
            a1, a2 = sv / th1[active, None], sv / th2[active, None]
        e1, e2 = np.exp(a1), np.exp(a2)
        f = Iph[gidx, None] - i01[active, None] * np.expm1(a1) - i02[active, None] * np.expm1(a2) - sv / Rsh[gidx, None] - cur[active]
        df = -i01[active, None] * e1 * Rs[gidx, None] / th1[active, None] - i02[active, None] * e2 * Rs[gidx, None] / th2[active, None] - Rs[gidx, None] / Rsh[gidx, None] - 1.0
        delta = f / df
        new_cur = cur[active] - delta
        fin = np.all(np.isfinite(new_cur), axis=1)
        if np.any(~fin):
            bad[active[~fin]] = True
        if np.any(fin):
            fa = active[fin]
            cur[fa] = new_cur[fin]
            converged[fa[np.max(np.abs(delta[fin]), axis=1) <= tol]] = True
    active = np.flatnonzero(converged & ~bad)
    if active.size:
        gidx = idx0[active]
        sv = v + cur[active] * Rs[gidx, None]
        a1, a2 = sv / th1[active, None], sv / th2[active, None]
        safe = np.all(np.isfinite(a1) & np.isfinite(a2) & (a1 <= 700.0) & (a2 <= 700.0), axis=1)
        active = active[safe]
        if active.size:
            gidx = idx0[active]
            sv = v + cur[active] * Rs[gidx, None]
            a1, a2 = sv / th1[active, None], sv / th2[active, None]
            res = Iph[gidx, None] - i01[active, None] * np.expm1(a1) - i02[active, None] * np.expm1(a2) - sv / Rsh[gidx, None] - cur[active]
            ok = np.max(np.abs(res), axis=1) <= 1e-10
            if np.any(ok):
                gl = active[ok]
                err = cur[gl] - im
                out[idx0[gl]] = np.sqrt(np.mean(err * err, axis=1))
    return out


def eval_fm6(X, noisy: bool = False):
    """CEC 2011 6D Frequency-Modulated sound-wave synthesis SSE objective."""
    target = _FM_TARGET_NOISY20 if noisy else _FM_TARGET_CLEAN
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    a1, w1, a2, w2, a3, w3 = (X[:, i:i + 1] for i in range(6))
    pred = a1 * np.sin(w1 * _FM_T * _FM_THETA + a2 * np.sin(w2 * _FM_T * _FM_THETA + a3 * np.sin(w3 * _FM_T * _FM_THETA)))
    return np.sum(np.square(pred - target[None, :]), axis=1, dtype=np.float64)


class ExactExternalLedger:
    """Strict external scalar-FE meter recording 100 evenly spaced budget checkpoints."""

    def __init__(self, eval_fn, budget: int):
        self._fn = eval_fn
        self.budget = int(budget)
        self.checkpoints = [(self.budget * i + 99) // 100 for i in range(1, 101)]
        self._next_cp = 0
        self.nfev = 0
        self.best_f = float("inf")
        self.cp_vals = np.full(100, np.nan, dtype=np.float64)

    def __call__(self, X):
        X = np.asarray(X, dtype=np.float64)
        single = (X.ndim == 1)
        if single:
            X = X[None, :]
        vals = np.asarray(self._fn(X), dtype=np.float64).ravel()
        for y in vals:
            if self.nfev >= self.budget:
                break
            self.nfev += 1
            if np.isfinite(y) and y < self.best_f:
                self.best_f = float(y)
            while self._next_cp < 100 and self.nfev >= self.checkpoints[self._next_cp]:
                self.cp_vals[self._next_cp] = self.best_f
                self._next_cp += 1
        return float(vals[0]) if single else vals
