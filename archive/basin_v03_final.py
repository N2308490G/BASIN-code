"""BASIN v0.3-rc5: Budget-Aware Heterogeneous Multi-Basin Memetic Optimizer.

Unified SWEVO-aligned Memetic Portfolio Architecture (Zero Metaphors, Zero Magic Thresholds):
  1. Heterogeneous Active Basin Portfolio (K=4 basins sharing an exact scalar-FE ledger
     and a zero-FE global observation archive):
     - Type-T Basins (Model-Based Trust-Region Specialists): Minimum-change Powell-Broyden
       quadratic surrogate in a rank-aware rotation-invariant SPD metric L_k, with
       heavy-ridge macro-bowl backup and infeasible soft barrier. Delivers rapid local
       convergence on smooth, curved, ill-conditioned, and physics landscapes.
     - Type-C Basins (CSA-CMA-ES Specialists): Full canonical cumulative step-size
       adaptation + rank-1/rank-mu covariance adaptation with scale-adaptive boundary
       ranking and IPOP population doubling on rebirth. Glides across high-frequency
       rugged and multimodal landscapes without corrupting Type-T surrogate geometry.
  2. Unified FE-Normalized Bandit Scheduler (Quantum-Synchronized):
     - Both Type-T (burst up to lam FEs) and Type-C (1 generation of lam FEs) operate on
       a comparable FE quantum, competing purely via measured log-relative gain per FE.
     - Automatically routes budget to Type-T on smooth/curved problems and to Type-C on
       rugged/multimodal problems without any hand-tuned smoothness threshold.
  3. Cross-Basin Memetic Handoff & Screened Evolutionary Challenge:
     - Memetic Handoff: When a Type-C basin discovers a distinct promising region or
       restarts, a Type-T specialist inherits the anchor for rapid local polishing.
     - Screened Challenge: Cycles between overflow-safe Hessian soft-subspace escapes,
       inter-basin DE/best/1 + opposition batches, and maximin global repelled batches
       with successive-halving early pruning.

Pure NumPy, strict exact-FE accounting, zero RuntimeWarnings.
"""
from dataclasses import asdict, dataclass
import math
import time
import numpy as np

VERSION = "0.3.1"

_TRIU_CACHE = {}
_SQRT2 = math.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2


def _triu(d):
    res = _TRIU_CACHE.get(d)
    if res is None:
        res = np.triu_indices(d, k=1)
        _TRIU_CACHE[d] = res
    return res


@dataclass(frozen=True)
class BasinV3Config:
    challenge_cap_fraction: float = 0.30
    challenge_start_progress: float = 0.25
    challenge_depth_per_dimension: int = 8
    enable_tr_basins: bool = True           # M1: Type-T Powell-Broyden TR specialists
    enable_cma_basins: bool = True          # M2: Type-C CSA-CMA-ES specialists
    enable_tr_precond: bool = True          # M1b: Rotation-invariant SPD curvature preconditioning
    enable_challenge: bool = True           # M3: Screened cross-basin challenge & memetic handoff
    enable_bandit_control: bool = True      # M4: FE-normalized UCB portfolio bandit
    enable_shared_archive: bool = True      # M5: Zero-FE global observation archive


V3_ABLATION_CONFIGS = {
    "v03_full": BasinV3Config(),
    "v03_tr_only": BasinV3Config(enable_cma_basins=False),
    "v03_cma_only": BasinV3Config(enable_tr_basins=False),
    "v03_no_precond": BasinV3Config(enable_tr_precond=False),
    "v03_no_challenge": BasinV3Config(challenge_cap_fraction=0.0, enable_challenge=False),
    "v03_no_bandit": BasinV3Config(enable_bandit_control=False),
}


def _reflect(z):
    t = np.mod(np.asarray(z, dtype=np.float64), 2.0)
    return np.where(t <= 1.0, t, 2.0 - t)


def _rand_orthonormal(rng, d, count):
    blocks = []
    rem = int(count)
    while rem > 0:
        q, r = np.linalg.qr(rng.normal(size=(d, d)))
        q = q * np.where(np.diag(r) >= 0.0, 1.0, -1.0)[None, :]
        take = min(d, rem)
        blocks.append(q[:, :take].T)
        rem -= take
    return np.vstack(blocks)


def _quad_features(s):
    d = s.shape[1]
    i, j = _triu(d)
    return np.concatenate(
        (s, 0.5 * s * s, (s[:, i] * s[:, j]) * _INV_SQRT2), axis=1
    )


def _unpack_quad(theta, d):
    g = theta[:d].copy()
    H = np.diag(theta[d:2 * d])
    i, j = _triu(d)
    off = theta[2 * d:] * _INV_SQRT2
    H[i, j] = off
    H[j, i] = off
    return g, H


def _pack_hessian(H):
    d = H.shape[0]
    i, j = _triu(d)
    return np.concatenate((np.diag(H), H[i, j] * _SQRT2))


def _model_val(g, H, s):
    s = np.asarray(s, dtype=np.float64)
    return s @ g + 0.5 * np.sum((s @ H) * s, axis=-1)


def _safe_frob_disagreement(H1, H2):
    scale = max(float(np.max(np.abs(H1))), float(np.max(np.abs(H2))), 1e-300)
    if not math.isfinite(scale):
        return 2.0
    a = H1 / scale
    b = H2 / scale
    denom = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), 1e-15)
    return float(np.linalg.norm(a - b) / denom)


def _trust_step_with_eigh(g, H):
    try:
        evals, vecs = np.linalg.eigh(H)
    except np.linalg.LinAlgError:
        gn = math.sqrt(float(np.dot(g, g)))
        d = g.size
        return -g / max(gn, 1.0), np.ones(d), np.eye(d), g
    proj = vecs.T @ g
    p2 = proj * proj
    spec = max(1.0, float(np.max(np.abs(evals))))
    floor = 1e-12 * spec
    low = max(0.0, -float(evals[0]) + floor)

    # Since vecs is orthogonal, ||vecs @ (proj / denom)||^2 == sum(p2 / denom^2)!
    denom_low = np.maximum(evals + low, floor)
    sn2 = float(np.sum(p2 / (denom_low * denom_low)))
    if sn2 <= 1.0:
        step = -(vecs @ (proj / denom_low))
        if evals[0] < 0.0:
            v = vecs[:, 0]
            dot = float(np.dot(step, v))
            root = math.sqrt(max(0.0, dot * dot + 1.0 - sn2))
            alts = np.stack((step + (-dot + root) * v, step + (-dot - root) * v))
            vals = _model_val(g, H, alts)
            best = int(np.argmin(vals))
            if vals[best] < _model_val(g, H, step):
                step = alts[best]
        return step, evals, vecs, proj

    high = max(1.0, 2.0 * low, math.sqrt(float(np.sum(p2))))
    for _ in range(60):
        dh = np.maximum(evals + high, floor)
        if float(np.sum(p2 / (dh * dh))) <= 1.0:
            break
        high *= 2.0
    for _ in range(36):
        mid = 0.5 * (low + high)
        dm = np.maximum(evals + mid, floor)
        if float(np.sum(p2 / (dm * dm))) > 1.0:
            low = mid
        else:
            high = mid
    step = -(vecs @ (proj / np.maximum(evals + high, floor)))
    return step, evals, vecs, proj


# ---------------- Exact Independent Internal Ledger ----------------
class _LedgerV3:
    def __init__(self, evaluate, lower, upper, budget, seed, name, config, callback=None):
        lo, hi = np.broadcast_arrays(
            np.atleast_1d(np.asarray(lower, dtype=np.float64)),
            np.atleast_1d(np.asarray(upper, dtype=np.float64)),
        )
        self.evaluate = evaluate
        self.lo, self.hi = lo.copy(), hi.copy()
        self.width = self.hi - self.lo
        self.d = lo.size
        self.budget = int(budget)
        self.seed = int(seed)
        self.name = str(name)
        self.config = config
        self.callback = callback
        self.rng = np.random.default_rng(self.seed)
        self.nfev = 0
        self.invalid_values = 0
        self.best_f = float("inf")
        self.best_z = None
        self.best_x = None
        self.start = time.perf_counter()
        self.arch_cap = max(300, 20 * self.d)
        self._arch_buf_cap = 2 * self.arch_cap + 64
        self._arch_z_buf = np.empty((self._arch_buf_cap, self.d), dtype=np.float64)
        self._arch_f_buf = np.empty(self._arch_buf_cap, dtype=np.float64)
        self._arch_len = 0

    @property
    def arch_z(self):
        return self._arch_z_buf[:self._arch_len]

    @property
    def arch_f(self):
        return self._arch_f_buf[:self._arch_len]

    @property
    def left(self):
        return self.budget - self.nfev

    def query(self, z):
        z = np.asarray(z, dtype=np.float64)
        if z.ndim == 1:
            z = z[None, :]
        z = z[:self.left].copy()
        if not z.shape[0]:
            return z, np.empty(0, dtype=np.float64)
        z = np.clip(z, 0.0, 1.0)
        x = np.clip(self.lo + z * self.width, self.lo, self.hi)
        self.nfev += z.shape[0]
        vals = np.asarray(self.evaluate(x.copy()), dtype=np.float64).reshape(-1)
        inv = ~np.isfinite(vals)
        self.invalid_values += int(np.sum(inv))
        vals = np.where(inv, np.inf, vals)
        idx = int(np.argmin(vals))
        if self.best_z is None or vals[idx] < self.best_f:
            self.best_f = float(vals[idx])
            self.best_z = z[idx].copy()
            self.best_x = x[idx].copy()
        if self.config.enable_shared_archive:
            m = z.shape[0]
            if self._arch_len + m > self._arch_buf_cap:
                # Compact amortized O(1): keep top half + most recent half
                cur_z = self._arch_z_buf[:self._arch_len]
                cur_f = self._arch_f_buf[:self._arch_len]
                half = self.arch_cap // 2
                best_idx = np.argpartition(cur_f, min(half, len(cur_f) - 1))[:half]
                recent_idx = np.arange(max(0, len(cur_f) - (self.arch_cap - half)), len(cur_f))
                keep = np.unique(np.concatenate((best_idx, recent_idx)))
                k = len(keep)
                self._arch_z_buf[:k] = cur_z[keep]
                self._arch_f_buf[:k] = cur_f[keep]
                self._arch_len = k
            take = min(m, self._arch_buf_cap - self._arch_len)
            self._arch_z_buf[self._arch_len:self._arch_len + take] = z[:take]
            self._arch_f_buf[self._arch_len:self._arch_len + take] = vals[:take]
            self._arch_len += take
        return z, vals


class _SubQuota:
    def __init__(self, ledger, cap):
        self._l = ledger
        self._end = ledger.nfev + min(int(cap), ledger.left)

    def __getattr__(self, name):
        return getattr(self._l, name)

    @property
    def left(self):
        return max(0, min(self._l.left, self._end - self._l.nfev))

    def query(self, z):
        arr = np.asarray(z, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        return self._l.query(arr[:self.left])


# ---------------- Type-T Basin: Preconditioned Powell-Broyden TR ----------------
def _new_tr_basin(ledger, z, f, tick, radius=None, inherit_L=None, inherit_Linv=None):
    d = ledger.d
    r0 = radius if radius is not None else 0.20 * math.sqrt(d)
    pts = z[None, :].copy()
    vals = np.array([float(f)], dtype=np.float64)
    if ledger.config.enable_shared_archive and len(ledger.arch_f) > 0:
        dist = np.linalg.norm(ledger.arch_z - z[None, :], axis=1)
        near = np.argsort(dist)[:min(2 * d + 8, len(dist))]
        mask = dist[near] > 1e-12
        if np.any(mask):
            pts = np.vstack((pts, ledger.arch_z[near][mask]))
            vals = np.concatenate((vals, ledger.arch_f[near][mask]))
    use_p = ledger.config.enable_tr_precond
    L = inherit_L.copy() if (use_p and inherit_L is not None) else np.eye(d, dtype=np.float64)
    Linv = inherit_Linv.copy() if (use_p and inherit_Linv is not None) else np.eye(d, dtype=np.float64)
    return {
        "kind": "T",
        "z": z.copy(),
        "f": float(f),
        "radius": float(r0),
        "L": L,
        "L_inv": Linv,
        "H_phys": None,
        "points": pts,
        "values": vals,
        "visits": 0,
        "last": tick,
        "stalled": 0,
        "bad_model": 0,
        "model_error": 0.25,
        "gain_per_fe": 0.0,
        "allocated_fe": 0,
    }


def _remember(basin, pts, vals):
    m = len(pts)
    if not m:
        return
    cur_p, cur_v = basin["points"], basin["values"]
    if len(cur_p):
        # Vectorized duplicate filter against existing basin points
        diff = cur_p[:, None, :] - pts[None, :, :]
        d2 = np.min(np.sum(diff * diff, axis=2), axis=0)
        keep_new = np.flatnonzero(d2 > 1e-24)
        if not keep_new.size:
            return
        pts = pts[keep_new]
        vals = vals[keep_new]
    if len(pts) > 1:
        # Filter duplicates within the incoming batch
        diff_b = pts[:, None, :] - pts[None, :, :]
        d2_b = np.sum(diff_b * diff_b, axis=2)
        d2_b[np.triu_indices(len(pts))] = 1.0
        keep_b = np.min(d2_b, axis=1) > 1e-24
        pts = pts[keep_b]
        vals = vals[keep_b]
        if not len(pts):
            return
    all_p = np.vstack((cur_p, pts)) if len(cur_p) else pts.copy()
    all_v = np.concatenate((cur_v, vals)) if len(cur_v) else vals.copy()
    d = all_p.shape[1]
    limit = max(48, 4 * d + 20)
    if len(all_v) > limit:
        disp = ((all_p - basin["z"]) @ basin["L_inv"].T) / max(basin["radius"], 1e-15)
        dist2 = np.sum(disp * disp, axis=1)
        k_close = int(0.75 * limit)
        close_idx = np.argpartition(dist2, k_close)[:k_close]
        best_idx = np.argpartition(all_v, limit - k_close)[:limit - k_close]
        keep = np.unique(np.concatenate((close_idx, best_idx)))
        all_p, all_v = all_p[keep], all_v[keep]
    basin["points"], basin["values"] = all_p, all_v


def _set_metric_spd(basin, L_cand, max_sv):
    try:
        U, sv, _ = np.linalg.svd(L_cand, full_matrices=False)
        sv = np.maximum(sv, 1e-12)
        sv /= math.exp(float(np.mean(np.log(sv))))
        sv = np.clip(sv, 1.0 / max_sv, max_sv)
        sv /= math.exp(float(np.mean(np.log(sv))))
        L_new = (U * sv[None, :]) @ U.T
        Linv_new = (U * (1.0 / sv)[None, :]) @ U.T
        if np.all(np.isfinite(L_new)) and np.all(np.isfinite(Linv_new)):
            basin["L"] = 0.5 * (L_new + L_new.T)
            basin["L_inv"] = 0.5 * (Linv_new + Linv_new.T)
    except np.linalg.LinAlgError:
        pass


def _fit_quad(basin, need_macro=False, use_prior=True):
    center, center_f, radius = basin["z"], basin["f"], basin["radius"]
    L, L_inv = basin["L"], basin["L_inv"]
    d = len(center)
    if not math.isfinite(center_f):
        return None
    pts, vals = basin["points"], basin["values"]
    steps_all = ((pts - center) @ L_inv.T) / max(radius, 1e-15)
    dists = np.linalg.norm(steps_all, axis=1)

    fin_idx = np.flatnonzero(np.isfinite(vals) & (dists > 1e-11) & (dists < 5.0))
    if fin_idx.size < d + 1:
        return None
    max_pts = min(3 * d + 10, fin_idx.size)
    fin_idx = fin_idx[np.argsort(dists[fin_idx])[:max_pts]]

    inf_idx = np.flatnonzero((~np.isfinite(vals)) & (dists > 1e-11) & (dists < 2.5))
    if inf_idx.size > 0:
        inf_idx = inf_idx[np.argsort(dists[inf_idx])[:max(1, d // 2)]]

    fin_targets = vals[fin_idx] - center_f
    y_scale = max(float(np.median(np.abs(fin_targets))),
                  float(np.max(np.abs(fin_targets))) * 1e-4, 1e-280)
    if not math.isfinite(y_scale):
        return None

    if inf_idx.size > 0:
        keep = np.concatenate((fin_idx, inf_idx))
        pen_val = max(float(np.max(fin_targets)), 0.0) + 5.0 * y_scale
        targets = np.concatenate((fin_targets, np.full(inf_idx.size, pen_val, dtype=np.float64)))
    else:
        keep = fin_idx
        targets = fin_targets

    steps = steps_all[keep]
    d_keep = dists[keep]
    Phi = _quad_features(steps)
    w = 1.0 / np.sqrt(1.0 + 0.25 * (d_keep ** 4))
    A = Phi * w[:, None]
    y_norm = targets / y_scale

    H_prior = np.zeros((d, d), dtype=np.float64)
    if use_prior and basin["H_phys"] is not None:
        H_cand = (radius * radius / y_scale) * (L.T @ basin["H_phys"] @ L)
        max_h = float(np.max(np.abs(H_cand)))
        if math.isfinite(max_h) and max_h < 1e5:
            H_prior = 0.75 * 0.5 * (H_cand + H_cand.T)

    def solve_ridge(lg, lH, apply_prior):
        pen = np.full(A.shape[1], lH, dtype=np.float64)
        pen[:d] = lg
        if apply_prior:
            pq = _pack_hessian(H_prior)
            rhs = (y_norm - Phi[:, d:] @ pq) * w
        else:
            rhs = y_norm * w
        try:
            if A.shape[0] < A.shape[1]:
                inv_p = 1.0 / pen
                gram = (A * inv_p[None, :]) @ A.T
                gram.flat[::gram.shape[0] + 1] += 1.0
                theta = inv_p * (A.T @ np.linalg.solve(gram, rhs))
            else:
                gram = A.T @ A
                gram.flat[::gram.shape[0] + 1] += pen
                theta = np.linalg.solve(gram, A.T @ rhs)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(theta)):
            return None
        g, H = _unpack_quad(theta, d)
        if apply_prior:
            H = H + H_prior
        return g, 0.5 * (H + H.T)

    m_fine = solve_ridge(1e-9, 1e-6, use_prior)
    if m_fine is None:
        return None
    m_macro = solve_ridge(1e-4, 1e-1, False) if need_macro else None
    return m_fine, m_macro, y_scale, fin_idx.size


def _update_precond_from_hessian(basin, H, evals, vecs, y_scale, n_fin, enable_precond):
    r = basin["radius"]
    L, Linv = basin["L"], basin["L_inv"]
    H_phys = (y_scale / max(r * r, 1e-30)) * (Linv.T @ H @ Linv)
    if np.all(np.isfinite(H_phys)):
        basin["H_phys"] = 0.5 * (H_phys + H_phys.T)

    if not enable_precond:
        return
    d = len(evals)
    if n_fin < 2 * d + 2:
        return
    pos_ev = np.maximum(evals, 0.0)
    nz = pos_ev[pos_ev > 1e-18]
    if nz.size < max(2, d // 2):
        return
    med = float(np.median(nz))
    dof = 0.5 * d * (d + 1)
    coverage = min(1.0, n_fin / max(dof, 1.0))
    eff_ev = np.where(pos_ev >= med, pos_ev,
                      (1.0 - 0.5 * coverage) * med + 0.5 * coverage * np.maximum(pos_ev, 0.05 * med))
    rel = np.clip(eff_ev / med, 1e-3, 1e4)
    fac = np.power(rel, -0.12 * (0.4 + 0.6 * coverage))
    fac /= math.exp(float(np.mean(np.log(fac))))
    max_sv = 25.0 if coverage < 0.6 else 100.0
    _set_metric_spd(basin, L @ ((vecs * fac[None, :]) @ vecs.T), max_sv)


def _deficient_dirs(basin, rng, count):
    d = len(basin["z"])
    offsets = ((basin["points"] - basin["z"]) @ basin["L_inv"].T) / max(basin["radius"], 1e-15)
    dists = np.linalg.norm(offsets, axis=1)
    nearby = offsets[(dists > 1e-10) & (dists < 3.0)]
    if len(nearby) < 2:
        return _rand_orthonormal(rng, d, count), 0.0
    info = nearby.T @ nearby
    try:
        ev, vecs = np.linalg.eigh(info)
        ratio = float(ev[0]) / max(float(ev[-1]), 1e-15)
        return vecs[:, :count].T, ratio
    except np.linalg.LinAlgError:
        return _rand_orthonormal(rng, d, count), 0.0


def _tr_single_step(log, basin):
    d, rng = log.d, log.rng
    enable_p = log.config.enable_tr_precond
    need_macro = (basin["bad_model"] >= 1)
    fit = _fit_quad(basin, need_macro=need_macro, use_prior=enable_p)
    need_probe = (fit is None) or (basin["bad_model"] >= 2)
    if not need_probe and (basin["visits"] % max(6, d // 2) == 0):
        _, c_ratio = _deficient_dirs(basin, rng, 1)
        if c_ratio < 5e-4:
            need_probe = True

    if need_probe and log.left:
        if fit is None:
            fin_cnt = int(np.sum(np.isfinite(basin["values"])))
            n_dirs = max(2, min(d, (d + 2 - fin_cnt + 1) // 2))
        else:
            n_dirs = max(1, min(3, d // 4))
        rays_s, _ = _deficient_dirs(basin, rng, n_dirs)
        offsets = 0.65 * basin["radius"] * (rays_s @ basin["L"].T)
        if fit is None or basin["bad_model"] >= 3:
            props = np.stack((basin["z"] + offsets, basin["z"] - offsets), axis=1).reshape(-1, d)
        else:
            signs = rng.choice([-1.0, 1.0], size=(len(rays_s), 1))
            props = basin["z"] + signs * offsets
        tz, tf = log.query(np.clip(props, 0.0, 1.0))
        _remember(basin, tz, tf)
        if len(tf):
            w = int(np.argmin(tf))
            if tf[w] < basin["f"]:
                basin["z"], basin["f"] = tz[w].copy(), float(tf[w])
        fit = _fit_quad(basin, need_macro=need_macro, use_prior=enable_p)

    if fit is not None and log.left:
        (g0, H0), m_macro, y_scale, n_fin = fit
        center, center_f, r = basin["z"].copy(), basin["f"], basin["radius"]
        L, Linv = basin["L"], basin["L_inv"]
        step0, evals, vecs, proj = _trust_step_with_eigh(g0, H0)
        cands = [step0]
        if m_macro is not None and log.left >= 2:
            step_m, _, _, _ = _trust_step_with_eigh(*m_macro)
            if np.linalg.norm(step0 - step_m) > 0.15:
                cands.append(step_m)
        elif log.left >= 2:
            spec = max(1.0, float(np.max(np.abs(evals))))
            lam_lm = max(0.30 * spec, -float(evals[0]) + 0.1 * spec)
            step_lm = -(vecs @ (proj / np.maximum(evals + lam_lm, 1e-12 * spec)))
            sn = float(np.linalg.norm(step_lm))
            if sn > 1.0:
                step_lm /= sn
            if np.linalg.norm(step0 - step_lm) > 0.2:
                cands.append(step_lm)

        prop_z = np.clip(center + r * (np.asarray(cands) @ L.T), 0.0, 1.0)
        prop_s = ((prop_z - center) @ Linv.T) / max(r, 1e-15)
        keep_c = np.linalg.norm(prop_s, axis=1) > 1e-11
        if not np.any(keep_c):
            ray_s = _rand_orthonormal(rng, d, 1)[0]
            prop_z = np.clip(center + 0.5 * r * (L @ ray_s), 0.0, 1.0)[None, :]
            prop_s = ((prop_z - center) @ Linv.T) / max(r, 1e-15)
        else:
            prop_z = prop_z[keep_c]
            prop_s = prop_s[keep_c]

        preds = _model_val(g0, H0, prop_s)
        tz, tf = log.query(prop_z)
        _remember(basin, tz, tf)
        if len(tf):
            preds = preds[:len(tf)]
            obs = (tf - center_f) / y_scale
            fin = np.isfinite(obs)
            err = float(np.median(np.abs(obs[fin] - preds[fin]))) if np.any(fin) else 100.0
            basin["model_error"] = 0.7 * basin["model_error"] + 0.3 * min(100.0, err)
            w = int(np.argmin(tf))
            pred_gain = -float(preds[w])
            act_gain = (center_f - float(tf[w])) / y_scale
            ratio = act_gain / max(pred_gain, 1e-15)
            if tf[w] < center_f:
                basin["z"], basin["f"] = tz[w].copy(), float(tf[w])
                if pred_gain > 0.0 and 0.15 <= ratio <= 3.0:
                    basin["bad_model"] = 0
                    if ratio > 0.7 and float(np.linalg.norm(prop_s[w])) > 0.7:
                        basin["radius"] *= 1.5
                    _update_precond_from_hessian(basin, H0, evals, vecs, y_scale, n_fin, enable_p)
                else:
                    basin["bad_model"] += 1
                    basin["radius"] *= 0.85
            else:
                basin["radius"] *= 0.55
                basin["bad_model"] += 1
    elif log.left:
        ray_s = _rand_orthonormal(rng, d, 1)[0]
        tz, tf = log.query(np.clip(basin["z"] + basin["radius"] * (basin["L"] @ ray_s), 0.0, 1.0))
        _remember(basin, tz, tf)
        if len(tf) and tf[0] < basin["f"]:
            basin["z"], basin["f"] = tz[0].copy(), float(tf[0])
        else:
            basin["radius"] *= 0.65
    basin["radius"] = float(np.clip(basin["radius"], 1e-11 * math.sqrt(d), 0.6 * math.sqrt(d)))


# ---------------- Type-C Basin: Full Canonical CSA-CMA-ES (Hansen 2016) ----------------
def _new_cma_basin(ledger, z, f, tick, sigma=0.28, lam=None, restarts=0, mean=None):
    d = ledger.d
    lam0 = 4 + int(3.0 * math.log(d))
    lam_cur = int(lam) if lam is not None else lam0
    mu = max(2, lam_cur // 2)
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=np.float64))
    w /= np.sum(w)
    mueff = 1.0 / float(np.sum(w * w))
    cc = (4.0 + mueff / d) / (d + 4.0 + 2.0 * mueff / d)
    cs = (mueff + 2.0) / (d + mueff + 5.0)
    c1 = 2.0 / ((d + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((d + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (d + 1.0)) - 1.0) + cs
    chiN = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))
    return {
        "kind": "C",
        "z": z.copy(),
        "f": float(f),
        "mean": mean.copy() if mean is not None else z.copy(),
        "sigma": float(sigma),
        "lam": lam_cur,
        "lam0": lam0,
        "mu": mu,
        "weights": w,
        "mueff": mueff,
        "cc": cc,
        "cs": cs,
        "c1": c1,
        "cmu": cmu,
        "damps": damps,
        "chiN": chiN,
        "pc": np.zeros(d, dtype=np.float64),
        "ps": np.zeros(d, dtype=np.float64),
        "B": np.eye(d, dtype=np.float64),
        "D": np.ones(d, dtype=np.float64),
        "C": np.eye(d, dtype=np.float64),
        "eig_gen": 0,
        "gen": 0,
        "restarts": int(restarts),
        "hist_best": [float(f)],
        "visits": 0,
        "last": tick,
        "stalled": 0,
        "gain_per_fe": 0.0,
        "allocated_fe": 0,
    }


def _cma_one_generation(log, b):
    d, rng = log.d, log.rng
    lam = min(b["lam"], log.left)
    if lam < 2:
        if log.left:
            tz, tf = log.query(np.clip(b["mean"] + b["sigma"] * rng.normal(size=d), 0.0, 1.0))
            if len(tf) and tf[0] < b["f"]:
                b["z"], b["f"] = tz[0].copy(), float(tf[0])
        return

    # Antithetic Gaussian sampling for lower variance
    half = (lam + 1) // 2
    Z_half = rng.normal(size=(half, d))
    Z = np.vstack((Z_half, -Z_half))[:lam]
    Y = (Z * b["D"][None, :]) @ b["B"].T
    X_raw = b["mean"][None, :] + b["sigma"] * Y
    X_clip = np.clip(X_raw, 0.0, 1.0)

    tz, tf = log.query(X_clip)
    n = len(tf)
    if n < 2:
        if n == 1 and tf[0] < b["f"]:
            b["z"], b["f"] = tz[0].copy(), float(tf[0])
        return

    X_raw = X_raw[:n]
    Y = Y[:n]
    Z = Z[:n]
    # Update true best anchor strictly from unpenalized feasible evaluations
    best_i = int(np.argmin(tf))
    if tf[best_i] < b["f"]:
        b["z"] = tz[best_i].copy()
        b["f"] = float(tf[best_i])

    # Scale-adaptive soft quadratic box penalty for CMA ranking ONLY (Hansen boundary handling)
    fin_tf = tf[np.isfinite(tf)]
    if fin_tf.size >= 2:
        iqr = float(np.percentile(fin_tf, 75) - np.percentile(fin_tf, 25))
        spread = max(iqr, 1e-6 * max(1.0, abs(float(np.median(fin_tf)))), 1e-12)
    else:
        spread = 1.0
    viol = np.sum((X_raw - tz) ** 2, axis=1)
    rank_vals = np.where(np.isfinite(tf), tf + spread * d * viol, np.inf)
    order = np.argsort(rank_vals, kind="stable")

    k_mu = min(b["mu"], n)
    w = b["weights"][:k_mu]
    w = w / np.sum(w)
    mueff = 1.0 / float(np.sum(w * w))

    sel = order[:k_mu]
    y_w = w @ Y[sel]
    z_w = w @ Z[sel]
    new_mean = b["mean"] + b["sigma"] * y_w
    # Keep mean safely near box
    b["mean"] = np.clip(new_mean, -0.05, 1.05)

    # CSA evolution path p_sigma
    cs, cc, c1, cmu, damps, chiN = b["cs"], b["cc"], b["c1"], b["cmu"], b["damps"], b["chiN"]
    c_invsqrt_y = b["B"] @ z_w
    b["ps"] = (1.0 - cs) * b["ps"] + math.sqrt(cs * (2.0 - cs) * mueff) * c_invsqrt_y
    ps_norm = float(np.linalg.norm(b["ps"]))
    b["gen"] += 1
    hsig = 1.0 if (ps_norm / math.sqrt(max(1e-15, 1.0 - (1.0 - cs) ** (2 * b["gen"])))) < (1.4 + 2.0 / (d + 1.0)) * chiN else 0.0

    # Covariance evolution path p_c
    b["pc"] = (1.0 - cc) * b["pc"] + hsig * math.sqrt(cc * (2.0 - cc) * mueff) * y_w

    # Rank-1 + Rank-mu covariance update
    c1a = c1 * (1.0 - (1.0 - hsig * hsig) * cc * (2.0 - cc))
    C_mu = (Y[sel] * w[:, None]).T @ Y[sel]
    b["C"] = (1.0 - c1a - cmu) * b["C"] + c1 * np.outer(b["pc"], b["pc"]) + cmu * C_mu
    b["C"] = 0.5 * (b["C"] + b["C"].T)

    # Step-size adaptation
    step_exp = np.clip((cs / damps) * (ps_norm / chiN - 1.0), -1.0, 1.0)
    b["sigma"] = float(np.clip(b["sigma"] * math.exp(step_exp), 1e-11, 2.0))

    # Eigendecomposition refresh
    eig_interval = max(1, int(0.5 / max(1e-9, (c1 + cmu) * d * 5.0)))
    if (b["gen"] - b["eig_gen"]) >= eig_interval:
        b["eig_gen"] = b["gen"]
        try:
            ev, B = np.linalg.eigh(b["C"])
            ev = np.maximum(ev, 1e-24)
            b["D"] = np.sqrt(ev)
            b["B"] = B
        except np.linalg.LinAlgError:
            b["C"] = np.eye(d, dtype=np.float64)
            b["B"] = np.eye(d, dtype=np.float64)
            b["D"] = np.ones(d, dtype=np.float64)

    b["hist_best"].append(float(tf[best_i]))
    if len(b["hist_best"]) > 25:
        b["hist_best"] = b["hist_best"][-25:]


def _cma_needs_restart(b, d):
    if b["sigma"] < 1e-9 or b["sigma"] > 1.5:
        return True
    cond = float(np.max(b["D"]) / max(float(np.min(b["D"])), 1e-15))
    if cond > 1e7:
        return True
    if len(b["hist_best"]) >= 20:
        span = max(b["hist_best"][-20:]) - min(b["hist_best"][-20:])
        if span < 1e-11 * max(1.0, abs(b["f"])):
            return True
    if b["stalled"] >= max(16, 2 * d):
        return True
    return False


# ---------------- Unified Quantum Visit & FE-Normalized Bandit ----------------
def _quantum_visit(log, basin, active_scale, quantum_fe):
    basin["visits"] += 1
    start_f, before_fe = basin["f"], log.nfev

    if basin["kind"] == "T":
        sub = _SubQuota(log, quantum_fe)
        max_steps = max(3, quantum_fe // 2)
        for _ in range(max_steps):
            if not sub.left:
                break
            prev_f = basin["f"]
            _tr_single_step(sub, basin)
            if basin["radius"] < 1e-10 * math.sqrt(log.d):
                break
            if basin["bad_model"] >= 3 and basin["f"] >= prev_f:
                break
    else:
        _cma_one_generation(log, basin)

    used = log.nfev - before_fe
    improved = basin["f"] < start_f - 1e-14 * max(1.0, abs(start_f))
    basin["stalled"] = 0 if improved else basin["stalled"] + 1

    if used > 0 and math.isfinite(start_f) and math.isfinite(basin["f"]):
        gain = max(0.0, start_f - basin["f"])
        scale = max(active_scale, 1e-12 * max(1.0, abs(basin["f"])), 1e-280)
        credit = min(1.0, math.log1p(gain / scale)) / used
    else:
        credit = 0.0
    basin["gain_per_fe"] = 0.70 * basin["gain_per_fe"] + 0.30 * credit
    basin["allocated_fe"] += used
    return start_f, used


def _select_basin(basins, tick, d, progress, adaptive):
    K = len(basins)
    if not adaptive:
        return tick % K
    # Warm-start every basin cleanly once
    if tick < K:
        return tick
    if tick % (3 * K) == 0:
        return min(range(K), key=lambda i: basins[i]["last"])
    order = np.argsort([b["f"] for b in basins], kind="stable")
    qual = np.empty(K)
    qual[order] = 1.0 - np.arange(K) / max(1, K - 1)
    gmax = max(max(b["gain_per_fe"] for b in basins), 1e-15)
    w_exp = 0.12 + 0.20 * progress
    w_qual = 0.42 * (1.0 - 0.45 * progress)
    w_gain = 1.0 - w_exp - w_qual
    scores = []
    for i, b in enumerate(basins):
        stag_decay = math.exp(-0.14 * b["stalled"])
        ucb = math.sqrt(math.log(tick + 2.0) / (1.0 + b["allocated_fe"] / max(1, d)))
        scores.append(w_qual * qual[i] * stag_decay + w_gain * (b["gain_per_fe"] / gmax) + w_exp * ucb)
    return int(np.argmax(scores))


def _maximin_point(rng, basins, d, n_pool=None):
    n_p = n_pool if n_pool is not None else max(32, 4 * d)
    pool = rng.uniform(0.05, 0.95, size=(n_p, d))
    ref = np.asarray([b["z"] for b in basins], dtype=np.float64)
    dists = np.min(np.linalg.norm(pool[:, None, :] - ref[None, :, :], axis=2), axis=1)
    return pool[int(np.argmax(dists))]


def _memetic_handoff_to_tr(log, basins, src_z, src_f, tick):
    """Hand off a distinct Type-C discovery to the weakest Type-T basin for fast local polish."""
    tr_idx = [i for i, b in enumerate(basins) if b["kind"] == "T"]
    if not tr_idx:
        return False
    min_d = min(float(np.linalg.norm(src_z - basins[i]["z"])) for i in tr_idx)
    if min_d < 0.02 * math.sqrt(log.d):
        return False
    worst_t = max(tr_idx, key=lambda i: basins[i]["f"])
    if src_f < basins[worst_t]["f"]:
        basins[worst_t] = _new_tr_basin(log, src_z, src_f, tick, radius=0.08 * math.sqrt(log.d))
        return True
    return False


# ---------------- Screened Cross-Basin Evolutionary Challenge ----------------
def _challenge_rc5(log, basins, tick, ch_idx, active_scale, quantum_fe):
    d, rng, cfg = log.d, log.rng, log.config
    if log.left < max(8, 2 * d):
        return False
    best_i = int(np.argmin([b["f"] for b in basins]))
    base = basins[best_i]
    tr_idx = [i for i, b in enumerate(basins) if b["kind"] == "T"]
    target_pool = tr_idx if tr_idx else list(range(len(basins)))
    worst_t = max(target_pool, key=lambda i: basins[i]["f"])
    worst_f = basins[worst_t]["f"]

    regime = ch_idx % 3
    if regime == 0 and base["kind"] == "T":
        # Overflow-safe Hessian soft-subspace ridge escape
        hop = math.sqrt(d) * (0.03 if (ch_idx % 6 == 0) else 0.09)
        direction = rng.normal(size=d)
        fit = _fit_quad(base, need_macro=True, use_prior=cfg.enable_tr_precond)
        if fit is not None and fit[1] is not None and base["model_error"] < 1.0:
            H1, H2 = fit[0][1], fit[1][1]
            if _safe_frob_disagreement(H1, H2) < 0.6:
                try:
                    ev, vecs = np.linalg.eigh(H1)
                    soft = np.argsort(np.abs(ev))[:max(1, d // 3)]
                    proj_z = base["L"] @ (vecs[:, soft] @ rng.normal(size=len(soft)))
                    pn = float(np.linalg.norm(proj_z))
                    dn = float(np.linalg.norm(direction))
                    if pn > 1e-15 and dn > 1e-15:
                        direction = 0.85 * (proj_z / pn) + 0.15 * (direction / dn)
                except np.linalg.LinAlgError:
                    pass
        direction /= max(float(np.linalg.norm(direction)), 1e-15)
        props = _reflect(base["z"] + np.array([-1.0, 1.0])[:, None] * hop * direction)
        r_init = max(1e-3 * math.sqrt(d), min(0.15 * math.sqrt(d), 0.5 * hop))
        inh_L, inh_Li = base["L"], base["L_inv"]
    elif regime == 1 and len(basins) >= 3:
        # Screened inter-basin DE/best/1 + opposition batch
        cands = []
        others = [i for i in range(len(basins)) if i != best_i]
        for _ in range(4):
            a, b = rng.choice(others, size=2, replace=False)
            F = float(rng.uniform(0.4, 1.2))
            cands.append(_reflect(base["z"] + F * (basins[a]["z"] - basins[b]["z"])))
        cands.append(_reflect(1.0 - base["z"] + rng.normal(0.0, 0.08, size=d)))
        cands.append(rng.uniform(0.0, 1.0, size=d))
        props = np.asarray(cands, dtype=np.float64)
        r_init = 0.16 * math.sqrt(d)
        inh_L, inh_Li = None, None
    else:
        # Screened maximin global batch repelled from active basins
        pool = rng.uniform(0.0, 1.0, size=(max(48, 5 * d), d))
        ref_pts = np.asarray([b["z"] for b in basins], dtype=np.float64)
        dists = np.min(np.linalg.norm(pool[:, None, :] - ref_pts[None, :, :], axis=2), axis=1)
        props = pool[np.argsort(dists)[-6:]]
        r_init = 0.20 * math.sqrt(d)
        inh_L, inh_Li = None, None

    inner_cap = min(cfg.challenge_depth_per_dimension * d, log.left)
    quota = _SubQuota(log, inner_cap)
    pts, vals = quota.query(props)
    if not len(vals):
        return False
    j = int(np.argmin(vals))

    # Descend with Type-T if available, else Type-C
    if cfg.enable_tr_basins:
        cand = _new_tr_basin(log, pts[j], vals[j], tick, radius=r_init, inherit_L=inh_L, inherit_Linv=inh_Li)
    else:
        cand = _new_cma_basin(log, pts[j], vals[j], tick, sigma=0.20)

    pruned = False
    start_q = log.nfev
    prune_fe = max(12, 3 * d)
    while quota.left:
        _, used = _quantum_visit(quota, cand, active_scale, quantum_fe)
        if used == 0:
            break
        if not pruned and (log.nfev - start_q) >= prune_fe:
            pruned = True
            if cand["f"] > worst_f + 3.0 * active_scale and cand["stalled"] >= 2:
                break

    better_best = cand["f"] < base["f"]
    min_dist = min(float(np.linalg.norm(cand["z"] - b["z"])) for b in basins)
    distinct = min_dist > 0.015 * math.sqrt(d)
    if better_best or (distinct and cand["f"] < worst_f):
        rep = best_i if (better_best and basins[best_i]["kind"] == cand["kind"]) else worst_t
        cand["last"] = tick
        basins[rep] = cand
        return True
    return False


# ---------------- Main Entrypoint ----------------
def optimize_basin_v03(evaluate, lower, upper, budget, seed,
                       name="v03_full", config=None, callback=None):
    cfg = config if config is not None else BasinV3Config()
    log = _LedgerV3(evaluate, lower, upper, budget, seed, name, cfg, callback)
    d, rng = log.d, log.rng

    # Stratified Latin Hypercube warm-start
    n0 = min(max(24, min(60, 3 * d)), max(4, log.left // 4), log.left)
    lhs = np.empty((n0, d), dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(n0)
        lhs[:, j] = (perm + rng.random(n0)) / n0
    init_z, init_f = log.query(lhs)
    if not log.left or not np.any(np.isfinite(init_f)):
        return {
            "algorithm": name, "version": VERSION, "seed": seed,
            "best_f": log.best_f,
            "best_x": log.best_x.tolist() if log.best_x is not None else None,
            "nfev": log.nfev, "budget": log.budget,
            "invalid_values": log.invalid_values,
            "elapsed_seconds": time.perf_counter() - log.start,
            "config": asdict(cfg),
        }

    # Select K=4 diverse promising anchors
    K = min(len(init_f), 4)
    order = np.argsort(init_f, kind="stable")
    chosen = [int(order[0])]
    ranks = np.empty(len(order))
    ranks[order] = np.arange(len(order)) / max(1, len(order) - 1)
    while len(chosen) < K:
        dist = np.min(np.linalg.norm(init_z[:, None, :] - init_z[chosen][None, :, :], axis=2), axis=1)
        nov = dist / max(float(np.max(dist)), 1e-12)
        sc = 0.60 * (1.0 - ranks) + 0.40 * nov
        sc[chosen] = -np.inf
        chosen.append(int(np.argmax(sc)))

    # Construct heterogeneous portfolio: [T0, C0, T1, C1] (or homogeneous for ablations)
    basins = []
    for idx_k, ci in enumerate(chosen):
        z_i, f_i = init_z[ci], init_f[ci]
        if cfg.enable_tr_basins and cfg.enable_cma_basins:
            if idx_k % 2 == 0:
                basins.append(_new_tr_basin(log, z_i, f_i, -1))
            else:
                # C0 gets wide global exploration near center+best; C1 explores distant anchor
                m_init = (0.5 * init_z[chosen[0]] + 0.5 * np.full(d, 0.5)) if idx_k == 1 else z_i
                basins.append(_new_cma_basin(log, z_i, f_i, -1, sigma=0.30 if idx_k == 1 else 0.28, mean=m_init))
        elif cfg.enable_tr_basins:
            basins.append(_new_tr_basin(log, z_i, f_i, -1))
        else:
            basins.append(_new_cma_basin(log, z_i, f_i, -1, sigma=0.30))

    quantum_fe = max(8, 4 + int(3.0 * math.log(d)))
    tick = 0
    ch_idx = 0
    ch_fe = 0
    while log.left:
        bf = np.array([b["f"] for b in basins if math.isfinite(b["f"])], dtype=np.float64)
        if len(bf) >= 2:
            active_scale = max(
                float(np.percentile(bf, 75) - np.percentile(bf, 25)),
                float(np.max(bf) - np.min(bf)) * 0.25,
                1e-12 * max(1.0, abs(float(np.min(bf)))),
            )
        else:
            active_scale = 1.0

        progress = log.nfev / max(1, log.budget)
        bid = _select_basin(basins, tick, d, progress, cfg.enable_bandit_control)
        b = basins[bid]
        b["last"] = tick
        prev_best_f = b["f"]
        _, used = _quantum_visit(log, b, active_scale, quantum_fe)

        # Memetic Handoff: when a Type-C basin discovers a new global best, offer it to a Type-T specialist
        if cfg.enable_challenge and b["kind"] == "C" and b["f"] < prev_best_f and b["visits"] % 5 == 0:
            _memetic_handoff_to_tr(log, basins, b["z"], b["f"], tick)

        # Rebirth / IPOP Restart on stagnation or convergence
        if b["kind"] == "T":
            if (b["stalled"] >= max(8, d // 2 + 3) or b["radius"] < 1e-9 * math.sqrt(d)) and log.left:
                # Try handing off best Type-C discovery first, else maximin global point
                handed = False
                if cfg.enable_challenge:
                    c_basins = [cb for cb in basins if cb["kind"] == "C"]
                    if c_basins:
                        best_c = min(c_basins, key=lambda x: x["f"])
                        tr_others = [tb for j, tb in enumerate(basins) if j != bid and tb["kind"] == "T"]
                        min_d = min((float(np.linalg.norm(best_c["z"] - tb["z"])) for tb in tr_others), default=1.0)
                        if min_d > 0.02 * math.sqrt(d) and best_c["f"] < b["f"] + active_scale:
                            basins[bid] = _new_tr_basin(log, best_c["z"], best_c["f"], tick, radius=0.08 * math.sqrt(d))
                            handed = True
                if not handed:
                    pt = _maximin_point(rng, basins, d)
                    z, f = log.query(pt)
                    if len(f):
                        basins[bid] = _new_tr_basin(log, z[0], f[0], tick)
        else:
            if _cma_needs_restart(b, d) and log.left:
                if cfg.enable_challenge:
                    _memetic_handoff_to_tr(log, basins, b["z"], b["f"], tick)
                next_r = b["restarts"] + 1
                next_lam = min(int(round(b["lam"] * 1.8)), 6 * b["lam0"])
                pt = _maximin_point(rng, basins, d)
                z, f = log.query(pt)
                if len(f):
                    basins[bid] = _new_cma_basin(log, z[0], f[0], tick, sigma=0.30, lam=next_lam, restarts=next_r)

        # Periodic Cross-Basin Evolutionary Challenge (gated to mid/late phase to protect tight-budget descent)
        due = cfg.enable_challenge and (progress >= cfg.challenge_start_progress) and (tick % (3 * K) == 0)
        rem_ch = int(cfg.challenge_cap_fraction * log.budget) - ch_fe
        if due and log.left >= 2 * d and rem_ch >= 2 * d:
            before = log.nfev
            _challenge_rc5(_SubQuota(log, rem_ch), basins, tick, ch_idx, active_scale, quantum_fe)
            ch_fe += (log.nfev - before)
            ch_idx += 1

        if used == 0 and log.left:
            log.query(rng.uniform(0.0, 1.0, size=d))
        tick += 1

    return {
        "algorithm": name, "version": VERSION, "seed": seed,
        "best_f": log.best_f,
        "best_x": log.best_x.tolist() if log.best_x is not None else None,
        "nfev": log.nfev, "budget": log.budget,
        "invalid_values": log.invalid_values,
        "elapsed_seconds": time.perf_counter() - log.start,
        "challenge_count": ch_idx, "challenge_fe": ch_fe,
        "config": asdict(cfg),
    }
