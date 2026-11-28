#!/usr/bin/env python3
"""
Wave 87 — First-Order Bottleneck Contact Cutset (`joint_opening`) Force-Unlocked Hopper
+ 4-Core Parallel LNS (`band_angles` / `reseed(band=True)` / `cutset_twist`) `fq quench` & `harden` Metropolis Basin-Hopping
+ Deepening of W85 Active Winners & Sub-0.00022 Transplants + Top-24 Residual Frontier Goldmines (40 Shards, 160 Cores).

Three Orthogonal Root-Cause Breakthroughs Engineered into Wave 87:
  1. Fixes `UnlockedHopper`'s `loose >= 10` Early-Return Bug + Injects Exact Bottleneck Contact Cutset (`CutsetUnlockedHopper`):
     - In `w81`, `if self.applicable() and int(self.loose.sum()) >= 10: return` skipped seam/bar unlocking whenever
       ANY 10 `size <= 2` squares existed anywhere in the packing, leaving load-bearing bars welded rigid on
       `379->340 (+1e-6)`, `934->873 (+4e-6)`, `815->758 (+2.5e-5)`, `995->932 (+3.5e-5)`, `813->756 (+3.9e-5)`, etc.
     - Furthermore, `compute_bottleneck_cutset(P)` solves the exact linearized contact LP (`scipy.optimize.linprog` HiGHS)
       and runs binary-search + greedy pruning (`joint_opening`) to isolate the minimal first-order contact strut cutset
       holding the box open, forcing all cutset squares + 1-hop neighbors into `Compactor(..., singles=singles)` with
       boosted Hopper sampling weights!
  2. Parallel 4-Core Continuous `3N`-DOF `fq quench` + `harden` Metropolis Basin-Hopping (`parallel_lns_fqhop_burst`):
     - Combines 5 surgical move families (`cutset_twist`, `band_angles` sinusoidal/ramp/alternating rung wave,
       `reseed(band=True)` tilted-strip lattice re-nucleation, `fq_hop` local disk kick, and `cluster_rigid_rot` around
       cutset pivots) with compiled Rust `fq quench` (`--loosen 1.005..1.018`) & `harden reharden` under $T = 1.2 \times 10^{-5}$
       Metropolis acceptance (`patience = 18`), plus `n+1 minus 1` and `n+2 minus 2` quench seeds!
  3. Zero-Overlap 40-Shard Allocation (`160` CPU Cores):
     - Shards `0..15` (`16` Shards): W85 still-falling winners (`904, 759, 875, 544`), newly unlocked downward cascades
       (`875->816`, `759->704`), and all 10 sub-`0.00022` W85 near-miss/tie-basin transplants (`340, 873, 758, 932, 756,
       812, 553, 934, 760, 705`).
     - Shards `16..39` (`24` Shards): Dynamic top-24 highest `(cur[n] - L_front) / sqrt(n)` frontier goldmines
       (`234, 367, 491, 738, 456, 730, 261, 962, 414, 332, 804, 914, ...`), testing `cur[n]`, strict sub-boxes, and
       relaxed transplants simultaneously!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed, TimeoutError
import json
import math
import os
import sys
import time
import warnings

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
DS_DIR = os.environ.get("SQ_DS_DIR", HERE)
TOOLS_DIR = os.path.abspath(os.path.join(HERE, "..", "tools"))
for _d in (DS_DIR, TOOLS_DIR, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import sq_engine as E
import kink_polish_and_strip_lifts_w76 as kps
import rust_engines as RE
import w5b_2d_faultdp_gadgetq as f2d
import w32a_fresh_basin_fast_hopper as w32a
import w51d_two_stage_del1_widehopper as w51d
import w51r_residual_contact_continuation as w51r
import w81_unlocked_hopper_quarantined_basin_killshot as w81
import w83_gav8_raw_rescue_and_ribbon_splicer as w83
import w85_full30m_relaxed_twoband_and_chained_cascade as w85

_CORNER = 0.5 * np.array(
    [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], dtype=np.float64
)
_AXIS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float64)
_LP_OPTS = {
    "primal_feasibility_tolerance": 1e-9,
    "dual_feasibility_tolerance": 1e-9,
    "time_limit": 15,
}


# =============================================================================
# 1. Exact First-Order Bottleneck Contact Cutset (`joint_opening` + dual forces)
# =============================================================================
def _rotations(st: np.ndarray):
    c, s = np.cos(st[:, 2]), np.sin(st[:, 2])
    R = np.stack([np.stack([c, -s], axis=1), np.stack([s, c], axis=1)], axis=1)
    D = np.stack([np.stack([-s, -c], axis=1), np.stack([c, -s], axis=1)], axis=1)
    return R, D


def _corners(st: np.ndarray, R: np.ndarray):
    return st[:, None, :2] + np.einsum("nij,kj->nki", R, _CORNER)


def _separations(st: np.ndarray, pairs: np.ndarray):
    R, _ = _rotations(st)
    P = _corners(st, R)
    xy = st[:, :2]
    best = None
    for p, q in ((pairs[:, 0], pairs[:, 1]), (pairs[:, 1], pairs[:, 0])):
        normals = np.einsum("mij,kj->mik", R[p], _AXIS)
        gaps = np.einsum("mci,mik->mck", P[q] - xy[p][:, None, :], normals) - 0.5
        worst = gaps.min(axis=1)
        face = worst.argmax(axis=1)
        at = np.arange(len(face))
        found = (worst[at, face], p, q, face, gaps[at, :, face])
        if best is None:
            best = list(found)
        else:
            better = found[0] > best[0]
            best = [
                np.where(better, a, b)
                if a.ndim == 1
                else np.where(better[:, None], a, b)
                for a, b in zip(found, best)
            ]
    return best


def compute_bottleneck_cutset(
    P_in: np.ndarray, r: float = 1e-6, opening: float = 1e-9
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(cutset_squares, square_force_weights)` via exact linearized contact LP + `joint_opening`."""
    st = RE.normalize_to_origin(P_in)
    n = len(st)
    sq_force = np.zeros(n, dtype=np.float64)
    try:
        pairs = cKDTree(st[:, :2]).query_pairs(
            math.sqrt(2.0) + 0.012, output_type="ndarray"
        )
        if len(pairs) == 0:
            return np.arange(min(24, n), dtype=np.int64), sq_force
        R, D = _rotations(st)
        P = _corners(st, R)
        xy = st[:, :2]
        low_x, low_y = float(P[:, :, 0].min()), float(P[:, :, 1].min())
        length = float(max(np.ptp(P[:, :, 0]), np.ptp(P[:, :, 1])))
        SHIFT_X, SHIFT_Y, GROW = 3 * n, 3 * n + 1, 3 * n + 2

        gap, p, q, face, per_corner = _separations(st, pairs)
        keep = gap <= 6.0 * r
        p, q, face, per_corner = p[keep], q[keep], face[keep], per_corner[keep]
        if len(p) == 0:
            return np.arange(min(24, n), dtype=np.int64), sq_force

        row, corner = np.nonzero(
            per_corner <= per_corner.min(axis=1, keepdims=True) + 8.0 * r
        )
        pp, qq, ff = p[row], q[row], face[row]
        u = np.einsum("mij,mj->mi", R[pp], _AXIS[ff])
        du = np.einsum("mij,mj->mi", D[pp], _AXIS[ff])
        arm = P[qq, corner] - xy[pp]
        turn = np.einsum("mij,mj->mi", D[qq], _CORNER[corner])
        k = len(row)
        rows_l = [np.arange(k)] * 6
        cols_l = [3 * pp, 3 * pp + 1, 3 * pp + 2, 3 * qq, 3 * qq + 1, 3 * qq + 2]
        vals_l = [
            u[:, 0],
            u[:, 1],
            -(du * arm).sum(axis=1),
            -u[:, 0],
            -u[:, 1],
            -(u * turn).sum(axis=1),
        ]
        rhs_l = [per_corner[row, corner] / r]
        pair_row_map: dict[tuple[int, int], list[int]] = {}
        for idx_r in range(k):
            a_i, b_i = int(pp[idx_r]), int(qq[idx_r])
            pair_row_map.setdefault((min(a_i, b_i), max(a_i, b_i)), []).append(idx_r)

        spin = np.einsum("nij,kj->nki", D, _CORNER)
        for dim, (low, shift) in enumerate(((low_x, SHIFT_X), (low_y, SHIFT_Y))):
            val = P[:, :, dim]
            s_idx, c_idx = np.nonzero(val - low < 6.0 * r)
            at = k + np.arange(len(s_idx))
            rows_l += [at] * 3
            cols_l += [3 * s_idx + dim, 3 * s_idx + 2, np.full(len(s_idx), shift)]
            vals_l += [
                -np.ones(len(s_idx)),
                -spin[s_idx, c_idx, dim],
                np.ones(len(s_idx)),
            ]
            rhs_l.append((val[s_idx, c_idx] - low) / r)
            k += len(s_idx)

            s_idx, c_idx = np.nonzero(low + length - val < 6.0 * r)
            at = k + np.arange(len(s_idx))
            rows_l += [at] * 4
            cols_l += [
                3 * s_idx + dim,
                3 * s_idx + 2,
                np.full(len(s_idx), shift),
                np.full(len(s_idx), GROW),
            ]
            vals_l += [
                np.ones(len(s_idx)),
                spin[s_idx, c_idx, dim],
                -np.ones(len(s_idx)),
                -np.ones(len(s_idx)),
            ]
            rhs_l.append((low + length - val[s_idx, c_idx]) / r)
            k += len(s_idx)

        A = coo_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(k, 3 * n + 3),
        ).tocsr()
        b = np.concatenate(rhs_l)
        cost = np.zeros(3 * n + 3, dtype=np.float64)
        cost[GROW] = 1.0
        bounds = [(-1.0, 1.0)] * (3 * n) + [(-8.0, 8.0)] * 3

        res = linprog(
            cost, A_ub=A, b_ub=b, bounds=bounds, method="highs", options=_LP_OPTS
        )
        if res.status != 0 or res.ineqlin is None or res.ineqlin.marginals is None:
            return np.arange(min(24, n), dtype=np.int64), sq_force

        force = -np.asarray(res.ineqlin.marginals, dtype=np.float64)
        pair_forces = []
        for pr, rlist in pair_row_map.items():
            f_sum = float(np.maximum(force[rlist], 0.0).sum())
            if f_sum > 1e-7:
                pair_forces.append((f_sum, pr))
                sq_force[pr[0]] += f_sum
                sq_force[pr[1]] += f_sum
        pair_forces.sort(reverse=True)
        order = [pr for _, pr in pair_forces[:80]]
        if not order:
            return np.arange(min(24, n), dtype=np.int64), sq_force

        room = opening / r
        base_fun = float(res.fun)

        def _rate(sub_pairs: list[tuple[int, int]]) -> float:
            if not sub_pairs:
                return 0.0
            wider = b.copy()
            r_all = [ri for pr in sub_pairs for ri in pair_row_map[pr]]
            wider[r_all] += room
            r2 = linprog(
                cost,
                A_ub=A,
                b_ub=wider,
                bounds=bounds,
                method="highs",
                options=_LP_OPTS,
            )
            if r2.status != 0:
                return 0.0
            return max(0.0, float(base_fun - r2.fun) / room)

        chosen = order[: min(16, len(order))]
        if _rate(order) > 1e-4:
            lo_i, hi_i = 0, len(order)
            while hi_i - lo_i > 1:
                mid = (lo_i + hi_i) // 2
                if _rate(order[:mid]) > 1e-4:
                    hi_i = mid
                else:
                    lo_i = mid
            chosen = list(order[:hi_i])
            if len(chosen) <= 32:
                for pr in reversed(list(chosen)):
                    rest = [o for o in chosen if o != pr]
                    if rest and _rate(rest) > 1e-4:
                        chosen = rest

        cut_mask = np.zeros(n, dtype=bool)
        for a_i, b_i in chosen:
            cut_mask[a_i] = True
            cut_mask[b_i] = True
        for _, (a_i, b_i) in pair_forces[:14]:
            cut_mask[a_i] = True
            cut_mask[b_i] = True
        # 1-hop neighborhood around bottleneck cutset so adjacent crystal rows can shear!
        nb_pairs = cKDTree(st[:, :2]).query_pairs(1.52, output_type="ndarray")
        cut1 = cut_mask.copy()
        for u_i, v_i in nb_pairs:
            if cut_mask[u_i]:
                cut1[v_i] = True
            if cut_mask[v_i]:
                cut1[u_i] = True
        return np.where(cut1)[0].astype(np.int64), sq_force
    except Exception:
        return np.arange(min(24, n), dtype=np.int64), sq_force


class CutsetUnlockedHopper(w81.UnlockedHopper):
    """Always unlocks BOTH the exact `joint_opening` bottleneck contact cutset AND seam/void/core
    squares (eliminating `w81`'s `loose >= 10` early-return weld-lock bug!).
    """

    def __init__(self, P, seed=0, wide=False, force_unlock=True):
        self._force_unlock = bool(force_unlock)
        super().__init__(P, seed=seed, wide=wide)

    def reset(self, P):
        E.Hopper.reset(self, P)
        if not self._force_unlock and self.applicable() and int(self.loose.sum()) >= 28:
            return
        t_st = time.perf_counter()
        P0 = E.to_origin(P)
        n = len(P0)
        max_s = min(156, max(44, int(n * 0.36)))
        cut_sq, sq_force = compute_bottleneck_cutset(P0)
        base_singles, d_nn = w81.select_unlocked_singles(P0)
        stock_loose = (
            np.where(self.loose)[0]
            if hasattr(self, "loose")
            else np.array([], dtype=np.int64)
        )

        prio = np.zeros(n, dtype=np.float64)
        prio[base_singles] += 2.0
        prio[stock_loose] += 2.5
        prio[cut_sq] += 8.0
        if sq_force.max() > 1e-9:
            prio += 4.0 * (sq_force / float(sq_force.max()))
        if d_nn.max() > 1e-9:
            prio += 0.5 * (d_nn / float(d_nn.max()))

        union_idx = np.unique(np.concatenate([cut_sq, base_singles, stock_loose]))
        if len(union_idx) > max_s:
            union_idx = union_idx[np.argsort(-prio[union_idx])[:max_s]]
        singles = np.sort(union_idx).astype(np.int64)

        self.C = E.Compactor(P0, self.tol, singles=singles)
        self.P = self.C.P
        self.S = E.extent(self.P)[1]
        self.loose = np.zeros(n, dtype=bool)
        self.loose[singles] = True
        self.L = E.LocalLP(self.C)
        loads = np.maximum(
            np.nan_to_num(self.L.loads(), nan=0.0, posinf=0.0, neginf=0.0), 0.0
        )
        w_active = loads * self.loose
        f_norm = sq_force / max(1e-9, float(sq_force.max()))
        d_norm = d_nn / max(1e-9, float(d_nn.max()))
        cut_boost = np.zeros(n, dtype=np.float64)
        cut_boost[cut_sq] = 1.0
        floor_w = (0.06 * cut_boost + 0.05 * f_norm + 0.03 * d_norm) * self.loose
        max_ld = max(1e-3, float(w_active.max()))
        self.w = w_active + max_ld * floor_w
        tilts = E.fold(self.P[:, 2])
        tilts = tilts[np.abs(tilts) > 0.02]
        self.palette = np.concatenate([[0.0], np.unique(np.round(tilts, 3))[:8]])
        self.cen = E.body_centres(self.P, self.C.body, self.C.size)
        self.C.direction(self.P, self.S)
        self.C.repair(self.P)
        self.warm = dict(self.C.basis)
        self.clock["reset"] += time.perf_counter() - t_st


def run_cutset_hopper_worker(job):
    P_in, seed, run_sec, use_wide, force_unlock, deadline = job
    rem = deadline - time.time() - 8.0
    sec = min(float(run_sec), rem)
    P0 = w32a.safe_open(P_in)
    if sec < 5.0:
        return seed, use_wide, P0, float(E.side(P0)), (0, 0, 0)
    try:
        H = CutsetUnlockedHopper(
            P0, seed=int(seed), wide=bool(use_wide), force_unlock=bool(force_unlock)
        )
        if not H.applicable():
            return seed, use_wide, P0, float(E.side(P0)), (0, 0, 0)
        Q, S = H.run(sec)
        Q = w32a.safe_open(Q)
        return (
            seed,
            use_wide,
            Q,
            float(E.side(Q)),
            (H.stats["trials"], H.stats["fit"], H.stats["wins"]),
        )
    except Exception:
        return seed, use_wide, P0, float(E.side(P0)), (0, 0, 0)


def parallel_cutset_hopper_burst(
    ex, n: int, P_starts: list[np.ndarray], bseed: int, sec_each: float, deadline: float
):
    jobs = []
    for k in range(4):
        Pk = P_starts[k % len(P_starts)]
        use_w = (k % 2) == 1
        force_un = (
            k < 3
        )  # 3 workers force full cutset+seam unlock; 1 worker allows fast stock loose if >= 28
        jobs.append((Pk, bseed + k * 7919, sec_each, use_w, force_un, deadline))
    futs = [ex.submit(run_cutset_hopper_worker, jb) for jb in jobs]
    results = []
    tot_tr, tot_w = 0, 0
    try:
        for f in as_completed(futs, timeout=sec_each + 55.0):
            sd, uw, Q, S, (tr, ft, wn) = f.result()
            tot_tr += tr
            tot_w += wn
            if Q is not None and math.isfinite(S) and E.min_gap(Q) >= -1e-12:
                results.append((S, wn, tr, uw, Q))
    except TimeoutError:
        for f in futs:
            f.cancel()
    results.sort(key=lambda z: z[0])
    return results, tot_tr, tot_w


# =============================================================================
# 2. LNS (`band_angles` / `reseed_band` / `cutset_twist`) + `fq quench` & `harden` Basin-Hopping
# =============================================================================
def _propose_lns_cutset_move(
    P: np.ndarray, cut_sq: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, int, float]:
    """Generate 1 of 5 surgical perturbations (`cutset_twist`, `band_angles`, `reseed_band`,
    `local_disk_kick`, `cluster_rigid_rot`) and return `(Q_prop, kind, loosen_target)`.
    """
    Q = RE.normalize_to_origin(P)
    n = len(Q)
    S = RE.side_exact(Q)
    x, y, t = Q[:, 0].copy(), Q[:, 1].copy(), Q[:, 2].copy()
    tm = np.abs(((t + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
    tilted = np.where(tm > 0.02)[0]

    u_r = float(rng.random())
    if u_r < 0.30 and len(cut_sq) > 0:
        # Kind 0: Targeted bottleneck cutset twist + 1-hop shear!
        k_pick = min(len(cut_sq), int(rng.integers(1, 5)))
        pivs = rng.choice(cut_sq, size=k_pick, replace=False)
        for pv in pivs:
            d2 = (x - x[pv]) ** 2 + (y - y[pv]) ** 2
            cl = np.argsort(d2)[: int(rng.integers(4, 10))]
            t[pv] += float(rng.choice([-1.0, 1.0])) * math.radians(
                float(rng.uniform(1.5, 16.0))
            )
            x[cl] += rng.normal(0.0, 0.024, len(cl))
            y[cl] += rng.normal(0.0, 0.024, len(cl))
            t[cl] += rng.normal(0.0, 0.025, len(cl))
        loosen = float(rng.choice([1.004, 1.008, 1.014]))
        kind = 0
    elif u_r < 0.55 and len(tilted) >= 4:
        # Kind 1: `lns.py` `band_angles` smooth sinusoidal / ramp / alternating rung wave!
        Pts = np.stack([x[tilted], y[tilted]], axis=1)
        P0 = Pts - Pts.mean(axis=0)
        _, V = np.linalg.eigh(np.cov(P0.T) + 1e-9 * np.eye(2))
        u_ax = P0 @ V[:, 1]
        amp = math.radians(float(rng.uniform(0.4, 4.8)))
        mode = int(rng.integers(4))
        if mode == 0:
            per = float(rng.uniform(2.5, 18.0))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            dt = amp * np.sin(2.0 * math.pi * u_ax / per + ph)
        elif mode == 1:
            dt = amp * (u_ax - u_ax.mean()) / max(float(np.ptp(u_ax)), 1e-6) * 2.0
        elif mode == 2:
            v_ax = P0 @ V[:, 0]
            dt = amp * np.sign(v_ax - np.median(v_ax))
        else:
            dt = rng.normal(0.0, amp, len(tilted))
        t[tilted] += dt
        x[tilted] += rng.normal(0.0, 0.015, len(tilted))
        y[tilted] += rng.normal(0.0, 0.015, len(tilted))
        loosen = float(rng.choice([1.005, 1.010]))
        kind = 1
    elif u_r < 0.75 and len(tilted) >= 5:
        # Kind 2: `lns.py` `reseed(band=True)` regional tilted-strip lattice re-nucleation!
        c = int(tilted[int(rng.integers(len(tilted)))])
        Pts = np.stack([x[tilted], y[tilted]], axis=1)
        d0 = np.hypot(Pts[:, 0] - x[c], Pts[:, 1] - y[c])
        loc = Pts[d0 < 4.0]
        if len(loc) >= 3:
            _, V = np.linalg.eigh(np.cov((loc - loc.mean(axis=0)).T) + 1e-9 * np.eye(2))
            u_dir = V[:, 1]
        else:
            u_dir = np.array([1.0, 1.0]) / math.sqrt(2.0)
        v_perp = np.array([-u_dir[1], u_dir[0]])
        half_len = float(rng.uniform(1.5, 4.6))
        half_w = float(rng.uniform(0.9, 2.0))
        rel = np.stack([x - x[c], y - y[c]], axis=1)
        a1 = rel @ u_dir
        a2 = rel @ v_perp
        sel = np.where((np.abs(a1) < half_len) & (np.abs(a2) < half_w))[0]
        if len(sel) >= 3:
            theta = float(
                np.median(t[tilted[d0 < 4.0]]) if np.any(d0 < 4.0) else t[c]
            ) + float(rng.normal(0.0, 0.11))
            e1 = np.array([math.cos(theta), math.sin(theta)])
            e2 = np.array([-math.sin(theta), math.cos(theta)])
            off = rng.uniform(0.0, 1.0, size=2)
            gx, gy = np.meshgrid(np.arange(-8, 9), np.arange(-8, 9))
            pts = (gx.reshape(-1, 1) + off[0]) * e1 + (gy.reshape(-1, 1) + off[1]) * e2
            mx, my = float(x[sel].mean()), float(y[sel].mean())
            pick = pts[np.argsort(np.hypot(pts[:, 0], pts[:, 1]))[: len(sel)]]
            x[sel] = mx + pick[:, 0]
            y[sel] = my + pick[:, 1]
            t[sel] = theta + rng.normal(0.0, 0.01, len(sel))
        loosen = 1.018
        kind = 2
    elif u_r < 0.90:
        # Kind 3: `fq_hop.py` local disk kick (centered on cutset square 70% of the time)!
        c = (
            int(cut_sq[int(rng.integers(len(cut_sq)))])
            if (len(cut_sq) > 0 and rng.random() < 0.7)
            else int(rng.integers(n))
        )
        rad = float(rng.choice([1.6, 2.4, 3.3]))
        sig = float(rng.choice([0.035, 0.075, 0.14]))
        in_disk = ((x - x[c]) ** 2 + (y - y[c]) ** 2) < (rad * rad)
        s_vec = np.where(in_disk, sig, 0.0015)
        x += rng.normal(0.0, s_vec)
        y += rng.normal(0.0, s_vec)
        t += np.radians(rng.normal(0.0, 20.0 * s_vec))
        loosen = float(rng.choice([1.008, 1.015]))
        kind = 3
    else:
        # Kind 4: Rigid centroid rotation of a cluster around a cutset pivot!
        c = (
            int(cut_sq[int(rng.integers(len(cut_sq)))])
            if len(cut_sq) > 0
            else int(rng.integers(n))
        )
        d2 = (x - x[c]) ** 2 + (y - y[c]) ** 2
        cl = np.argsort(d2)[: int(rng.integers(4, 12))]
        ang = float(rng.normal(0.0, 0.09))
        cx, cy = float(x[cl].mean()), float(y[cl].mean())
        dx, dy = x[cl] - cx, y[cl] - cy
        x[cl] = cx + dx * math.cos(ang) - dy * math.sin(ang)
        y[cl] = cy + dx * math.sin(ang) + dy * math.cos(ang)
        t[cl] += ang
        loosen = 1.012
        kind = 4

    x = np.clip(x, 0.5, max(0.6, S - 0.5))
    y = np.clip(y, 0.5, max(0.6, S - 0.5))
    return np.column_stack([x, y, t]), kind, loosen


def run_lns_fqhop_worker(job):
    """Metropolis `fq quench` + `harden` basin-hopping worker (`T = 1.2e-5`, `patience = 18`)."""
    P_init, P_np1, seed, run_sec, deadline = job
    rng = np.random.default_rng(int(seed))
    t_end = min(deadline - 10.0, time.time() + float(run_sec))

    cur_P = RE.normalize_to_origin(P_init)
    cur_S = RE.side_exact(cur_P)
    # Optional `n+1 minus 1` seed probe on odd chains (`fq_hop.py` lines 81-103)!
    if P_np1 is not None and (int(seed) % 2 == 1) and len(P_np1) == len(cur_P) + 1:
        best_rem = None
        for _ in range(3):
            if time.time() > t_end - 8.0:
                break
            drop_i = int(rng.integers(len(P_np1)))
            Q_sub = np.delete(P_np1, drop_i, axis=0)
            rq = RE.run_fq_quench_args(
                Q_sub,
                [
                    "--loosen",
                    "1.015",
                    "--outer",
                    "16",
                    "--pit",
                    "240",
                    "--finish",
                    "--stag-w",
                    "0",
                    "--rmin",
                    "1e-11",
                    "--deadline",
                    "5.0",
                ],
                timeout_s=8.5,
            )
            if rq is not None and (best_rem is None or rq[0] < best_rem[0]):
                best_rem = (rq[0], rq[1])
        if best_rem is not None and best_rem[0] < cur_S + 0.008:
            cur_S, cur_P = best_rem

    best_S, best_P = cur_S, cur_P.copy()
    cut_sq, _ = compute_bottleneck_cutset(best_P)
    temp_T = 1.2e-5
    patience = 18
    since = 0
    props = 0
    wins = 0

    while time.time() < t_end - 6.0:
        props += 1
        Q_prop, kind, loosen = _propose_lns_cutset_move(cur_P, cut_sq, rng)
        if kind == 2:
            # Soft-disk `harden` pre-relaxation for lattice re-nucleation!
            rh = RE.run_harden_reharden(
                Q_prop,
                s_ref=cur_S * 1.004,
                seed=int(rng.integers(1, 1 << 28)),
                r0=0.14,
                pre=1200,
                hold=4200,
                release=2200,
                settle=1800,
                timeout_s=4.5,
            )
            if rh is not None:
                Q_prop = rh[1]
        dl_q = min(5.5, max(2.0, t_end - time.time() - 2.0))
        rq = RE.run_fq_quench_args(
            Q_prop,
            [
                "--loosen",
                f"{loosen:.5f}",
                "--outer",
                "15",
                "--pit",
                "240",
                "--finish",
                "--stag-w",
                "0",
                "--rmin",
                "1e-11",
                "--deadline",
                f"{dl_q:.1f}",
            ],
            s_ref=cur_S,
            timeout_s=dl_q + 4.0,
        )
        if rq is None:
            continue
        S_new, Q_new, _ = rq
        if S_new < cur_S or float(rng.random()) < math.exp(
            -max(0.0, S_new - cur_S) / temp_T
        ):
            cur_S, cur_P = S_new, Q_new
        if S_new < best_S - 1e-10:
            best_S, best_P = S_new, Q_new.copy()
            wins += 1
            since = 0
            cut_sq, _ = compute_bottleneck_cutset(best_P)
        else:
            since += 1
            if since >= patience:
                cur_S, cur_P = best_S, best_P.copy()
                since = 0

    return best_S, best_P, props, wins


def parallel_lns_fqhop_burst(
    ex,
    P_starts: list[np.ndarray],
    P_np1: np.ndarray | None,
    bseed: int,
    sec_each: float,
    deadline: float,
):
    jobs = []
    for k in range(4):
        Pk = P_starts[k % len(P_starts)]
        jobs.append(
            (Pk, P_np1 if k == 3 else None, bseed + k * 104729 + k, sec_each, deadline)
        )
    futs = [ex.submit(run_lns_fqhop_worker, jb) for jb in jobs]
    out = []
    tot_p, tot_w = 0, 0
    try:
        for f in as_completed(futs, timeout=sec_each + 30.0):
            bs, bp, pr, wn = f.result()
            tot_p += pr
            tot_w += wn
            if bp is not None and math.isfinite(bs):
                out.append((bs, wn, pr, bp))
    except TimeoutError:
        for f in futs:
            f.cancel()
    out.sort(key=lambda z: z[0])
    return out, tot_p, tot_w


# =============================================================================
# 3. Helper: Find Best Relaxed Two-Band Transplant for `(src_hint, tgt_n)`
# =============================================================================
def best_relaxed_transplant_for_target(
    cur: dict[int, tuple[float, np.ndarray]], tgt_n: int, src_hint: int | None = None
) -> tuple[float, int, np.ndarray] | None:
    best = None
    srcs = []
    if src_hint is not None and src_hint in cur and cur[src_hint][1] is not None:
        srcs.append(src_hint)
    # Also scan nearby +-2*(K+1) two-band donors
    K = math.isqrt(tgt_n)
    for delta in (
        2 * K - 3,
        2 * K - 2,
        2 * K - 1,
        2 * K,
        2 * K + 1,
        2 * K + 2,
        2 * K + 3,
        2 * K + 4,
    ):
        for cand_s in (tgt_n + delta, tgt_n - delta):
            if (
                50 <= cand_s <= 1000
                and cand_s not in srcs
                and cand_s in cur
                and cur[cand_s][1] is not None
            ):
                srcs.append(cand_s)

    for sn in srcs:
        P_s = cur[sn][1]
        up_dirs = [sn < tgt_n]
        for up in up_dirs:
            for axf in (1, 0):
                a = w85.change_length_wide(P_s, axf, up)
                if a is None:
                    continue
                b = w85.change_length_wide(a, 1 - axf, up)
                if b is None or len(b) != tgt_n:
                    continue
                Q_raw = RE.normalize_to_origin(b)
                S_raw, mg = w83.fast_side_and_min_gap(Q_raw)
                if mg <= -0.06 or S_raw - cur[tgt_n][0] >= 0.035:
                    continue
                try:
                    Qc, Sc, ov = E.Compactor(Q_raw).compact()
                    if ov <= 2e-9:
                        Qc = RE.normalize_to_origin(Qc)
                        if best is None or Sc < best[0]:
                            best = (float(Sc), sn, Qc)
                except Exception:
                    pass
    return best


# Group A (Shards 0..15): W85 Active Winners + Newly Unlocked Cascades + Sub-0.00022 Stalled Transplants!
GROUP_A_SPECS: list[tuple[int, int | None, str]] = [
    (904, None, "deep_904"),
    (759, None, "deep_759"),
    (875, None, "deep_875"),
    (816, 875, "new_cascade_875_816"),
    (704, 759, "new_cascade_759_704"),
    (340, 379, "near_1um_379_340"),
    (873, 934, "near_4um_934_873"),
    (758, 815, "near_25um_815_758"),
    (932, 995, "near_35um_995_932"),
    (756, 813, "near_39um_813_756"),
    (812, 871, "plunging_871_812"),
    (553, 602, "plunging_602_553"),
    (934, 997, "tiebasin_997_934"),
    (760, 817, "tiebasin_817_760"),
    (705, 760, "tiebasin_760_705"),
    (378, 419, "tiebasin_419_378"),
]


def select_group_b_targets(
    cur: dict[int, tuple[float, np.ndarray]], frontier_json: str, exclude: set[int]
) -> list[int]:
    front = {
        int(x["n"]): float(x["L_front"])
        for x in json.load(open(frontier_json, "r", encoding="utf-8"))
    }
    ranked = []
    for n in range(90, 1001):
        if n in exclude or n not in cur or cur[n][1] is None:
            continue
        if math.isqrt(n) ** 2 == n:
            continue
        L, P = cur[n]
        tilted = int((np.abs(w83.fold_rad(P[:, 2])) > 0.02).sum())
        if tilted < 8:
            continue
        gap_s = (L - front.get(n, L)) / math.sqrt(n)
        ranked.append((gap_s, n))
    ranked.sort(reverse=True)
    return [n for _, n in ranked[:24]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", required=True)
    ap.add_argument("--win-glob", action="append", default=[])
    ap.add_argument("--frontier-json", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-sec", type=int, default=1840)
    ap.add_argument("--seed-off", type=int, default=6450000)
    ap.add_argument("--out-npz", required=True)
    args = ap.parse_args()

    t0 = time.time()
    deadline = t0 + args.budget_sec
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)

    w32a.warm_numba()
    cur, fresh, tot_score, _ = w51r.load_full_closed_frontier(
        args.union_npz, args.win_glob
    )

    wins: dict[int, tuple[float, np.ndarray, np.ndarray, np.ndarray]] = {}
    tot_ds = 0.0

    def save_ckpt():
        pl = {}
        for kn, (Lf, xf, yf, tf) in sorted(wins.items()):
            pl[f"L_{kn}"] = np.array([Lf], dtype=np.float64)
            pl[f"x_{kn}"] = np.asarray(xf, dtype=np.float64)
            pl[f"y_{kn}"] = np.asarray(yf, dtype=np.float64)
            pl[f"t_{kn}"] = np.asarray(tf, dtype=np.float64)
        np.savez_compressed(args.out_npz, **pl)

    def record_win_n(
        n: int, Q_cand: np.ndarray, S_cand: float, src_tag: str, w_cnt: int
    ):
        nonlocal tot_ds
        L_ref = wins[n][0] if n in wins else cur[n][0]
        if S_cand >= L_ref - 1e-9:
            return
        ok, Lf, xf, yf, tf = f2d.stabilize_decimal(n, Q_cand)
        if ok and Lf < L_ref - 1e-9:
            ds = (Lf - L_ref) / math.sqrt(n)
            tot_ds += ds
            wins[n] = (float(Lf), xf, yf, tf)
            cur[n] = (float(Lf), np.column_stack([xf, yf, tf]))
            print(
                f"  [W87 WIN!!] n={n:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
                flush=True,
            )
            save_ckpt()

    def polish_n(n: int, Q_in: np.ndarray, tag: str, w_cnt: int = 0, seed: int = 777):
        p_dl = min(deadline - 6.0, time.time() + 90.0)
        Qp, Sp = w51d.deep_contact_polish(n, Q_in, p_dl, slp_sec=38.0, fq_sec=22)
        Sk, Qk = kps.kink_contact_lp_polish(Qp, rounds=38, seed=seed, max_seconds=12.0)
        if Sk < Sp:
            Qp, Sp = Qk, Sk
        record_win_n(n, Qp, Sp, tag, w_cnt)
        return Qp, Sp

    def polish_ga_safe(
        n: int, Q_ga: np.ndarray | None, tag: str, w_cnt: int, seed: int
    ):
        if Q_ga is None:
            return None
        Qp_raw, Sp_raw = polish_n(n, Q_ga, tag + "_raw", w_cnt, seed=seed)
        rq = RE.run_fq_quench_args(
            Qp_raw,
            [
                "--loosen",
                "1.00015",
                "--outer",
                "18",
                "--pit",
                "320",
                "--finish",
                "--stag-w",
                "0",
                "--rmin",
                "1e-12",
                "--deadline",
                "18.0",
            ],
            timeout_s=32.0,
        )
        if rq is not None and rq[0] < Sp_raw + 0.0005:
            Qp_q, Sp_q = polish_n(n, rq[1], tag + "_fqq", w_cnt, seed=seed + 17)
            if Sp_q < Sp_raw:
                return Sp_q, Qp_q
        return Sp_raw, Qp_raw

    s = args.shard
    bseed = args.seed_off + s * 14741

    if s < 16:
        tgt_n, src_hint, mode_tag = GROUP_A_SPECS[s]
    else:
        excl = {sp[0] for sp in GROUP_A_SPECS}
        gb = select_group_b_targets(cur, args.frontier_json, excl)
        tgt_n = gb[(s - 16) % len(gb)]
        src_hint = None
        mode_tag = f"goldmine_{tgt_n}"

    L0, P0 = cur[tgt_n]
    tx_res = best_relaxed_transplant_for_target(cur, tgt_n, src_hint=src_hint)
    sub_cands = w83.extract_subboxes_for_target(cur, tgt_n, max_cands=2)

    starts_pool: list[tuple[float, str, np.ndarray]] = [(L0, "cur", P0)]
    ga_primary = P0
    ga_nbrs: list[np.ndarray] = []

    if tx_res is not None:
        Sc_tx, sn_tx, Qc_tx = tx_res
        if Sc_tx < L0 - 1e-9:
            Qc_tx, Sc_tx = polish_n(
                tgt_n, Qc_tx, f"instant_tx_{sn_tx}", 0, seed=bseed + 11
            )
        if Sc_tx < L0 + 0.012:
            starts_pool.insert(0, (Sc_tx, f"tx_{sn_tx}", Qc_tx))
            ga_primary = Qc_tx  # Quarantine distinct transplant basin in GA!
        else:
            ga_nbrs.append(Qc_tx)

    for _, _, src_sb, P_sb, _, _ in sub_cands:
        S_sb = RE.side_exact(P_sb)
        if S_sb < L0 + 0.065:
            ga_nbrs.append(P_sb)
            if S_sb < L0 + 0.008:
                starts_pool.append((S_sb, f"sub_{src_sb}", P_sb))

    if (
        tgt_n - 1 >= 1
        and math.isqrt(tgt_n - 1) ** 2 != (tgt_n - 1)
        and cur[tgt_n - 1][1] is not None
    ):
        ga_nbrs.append(cur[tgt_n - 1][1])

    cut0, _ = compute_bottleneck_cutset(starts_pool[0][2])
    print(
        f"[W87 s={s}/40 {mode_tag}] score={tot_score:.10f} n={tgt_n} L0={L0:.7f} "
        f"starts={[f'{tg}:{sv - L0:+.6f}' for sv, tg, _ in starts_pool[:3]]} cutset_len={len(cut0)}",
        flush=True,
    )

    ex = ProcessPoolExecutor(max_workers=args.procs)
    try:
        # Stage 1 (450s): `CutsetUnlockedHopper` across `[primary, cur]`!
        hop1_starts = [x[2] for x in starts_pool[:2]]
        res_h1, tr1, w1 = parallel_cutset_hopper_burst(
            ex, tgt_n, hop1_starts, bseed + 10000, 450.0, deadline
        )
        best_after_h1 = starts_pool[0][2]
        if res_h1:
            Qp1, Sp1 = polish_n(
                tgt_n, res_h1[0][4], f"{mode_tag}_cuthop1", w1, seed=bseed + 101
            )
            best_after_h1 = Qp1
            print(
                f"  [W87 CutHop1] n={tgt_n} trials={tr1} wins={w1} best_dL={Sp1 - L0:+.6f}",
                flush=True,
            )

        # Stage 2 (420s): 4-Core Parallel LNS (`band_angles`/`reseed_band`/`cutset_twist`) + `fq quench`/`harden`!
        P_np1 = (
            cur[tgt_n + 1][1]
            if (tgt_n + 1 <= 1000 and cur[tgt_n + 1][1] is not None)
            else None
        )
        lns_starts = [best_after_h1, cur[tgt_n][1]]
        res_lns, pr_lns, w_lns = parallel_lns_fqhop_burst(
            ex, lns_starts, P_np1, bseed + 30000, 420.0, deadline
        )
        best_after_lns = best_after_h1
        if res_lns:
            Qp_l, Sp_l = polish_n(
                tgt_n, res_lns[0][3], f"{mode_tag}_lnsfq", w_lns, seed=bseed + 202
            )
            if Sp_l < RE.side_exact(best_after_lns):
                best_after_lns = Qp_l
            print(
                f"  [W87 LNS-FQHop] n={tgt_n} props={pr_lns} chain_wins={w_lns} best_dL={Sp_l - L0:+.6f}",
                flush=True,
            )

        # Stage 3 (500s): Quarantined `santa_ga` v8 + `polish_ga_safe`!
        rem_ga = min(500.0, max(120.0, (deadline - time.time()) * 0.56))
        if deadline - time.time() > 200.0:
            ga_seed_in = best_after_lns if tx_res is not None else cur[tgt_n][1]
            Qw, Qc_ga, js = RE.run_santa_ga(
                ga_seed_in,
                nbr_packings=ga_nbrs[:3],
                seed=bseed + 5555,
                sec=rem_ga,
                islands=6,
                pop=14,
                offspring=28,
                steps=125,
                threads=args.procs,
                timeout_s=rem_ga + 90.0,
            )
            print(
                f"  [W87 QuarGAv8] n={tgt_n} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                f"ga_wins={js.get('wins', 0)} s_best={js.get('s_best', L0):.6f} (L0={L0:.6f})",
                flush=True,
            )
            fin_cands = [
                (RE.side_exact(best_after_lns), best_after_lns),
                (cur[tgt_n][0], cur[tgt_n][1]),
            ]
            for Q_ga, tg_ga in (
                (Qw, f"{mode_tag}_gawin"),
                (Qc_ga, f"{mode_tag}_gachamp"),
            ):
                rp = polish_ga_safe(tgt_n, Q_ga, tg_ga, js.get("wins", 0), bseed + 303)
                if rp is not None:
                    fin_cands.append(rp)
            fin_cands.sort(key=lambda z: z[0])
            fin_starts = [x[1] for x in fin_cands[:2]]
        else:
            fin_starts = [best_after_lns, cur[tgt_n][1]]

        # Stage 4 (Remaining budget ~260-320s): Final `CutsetUnlockedHopper` finisher burst!
        rem_fin = deadline - time.time() - 32.0
        if rem_fin >= 70.0:
            res_h2, tr2, w2 = parallel_cutset_hopper_burst(
                ex, tgt_n, fin_starts, bseed + 70000, rem_fin, deadline
            )
            if res_h2:
                Qp2, Sp2 = polish_n(
                    tgt_n, res_h2[0][4], f"{mode_tag}_cuthop2", w2, seed=bseed + 404
                )
                print(
                    f"  [W87 CutHop2] n={tgt_n} trials={tr2} wins={w2} best_dL={Sp2 - L0:+.6f}",
                    flush=True,
                )
    finally:
        w51d.terminate_pool(ex)

    save_ckpt()
    print(
        f"[W87 s={args.shard}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
