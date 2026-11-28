#!/usr/bin/env python3
"""
Wave 83 — Raw `santa_ga` v8 Rescue (`polish_ga_safe`), Piecewise Diagonal-Ribbon Splicer (`k^2+1 / k^2+2`),
and Exhaustive Generalized Two-Band Transplant Compactor + `UnlockedHopper` (40 Shards, 160 Cores).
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
import bidir_transfer_w70 as btr
import w51d_two_stage_del1_widehopper as w51d
import w51r_residual_contact_continuation as w51r
import w73a_exhaustive_nearband_lp_compactor_hopper as w73a
import w78a_unscaled_hole_squeeze_basin_invasion_gav8 as w78a
import w79a_large_trust_fixed_lp_dualwall_unlock_gav8 as w79a
import w81_unlocked_hopper_quarantined_basin_killshot as w81
import w82_strict_subbox_tiptuck_quarantine_gav8 as w82


# Shards 10..27 (18 dedicated Ribbon/Subbox shards!)
RIBBON_SHARD_SPEC = [
    (901, [(842, "up"), (902, "del1"), (963, "down")], 1),
    (901, [(902, "del1"), (842, "up"), (964, "down2")], 1),
    (962, [(902, "up"), (963, "del1"), (964, "del2")], 2),
    (962, [(963, "del1"), (902, "up"), (964, "del2")], 2),
    (785, [(843, "down"), (842, "sub"), (786, "del1")], 0),
    (785, [(842, "sub"), (843, "down"), (786, "del1")], 0),
    (730, [(786, "down"), (785, "sub"), (731, "del1")], 0),
    (730, [(785, "sub"), (786, "down"), (842, "sub")], 0),
    (626, [(678, "down"), (677, "sub"), (627, "del1")], 0),
    (902, [(964, "down"), (842, "up"), (963, "sub")], 0),
    (903, [(965, "down"), (843, "up"), (904, "del1")], 0),
    (842, [(902, "down"), (843, "del1"), (903, "sub")], 0),
    (843, [(785, "up"), (904, "sub"), (844, "del1")], 0),
    (963, [(902, "up"), (964, "del1"), (965, "del2")], 1),
    (677, [(678, "del1"), (730, "sub"), (731, "down")], 0),
    (577, [(626, "sub"), (578, "del1"), (627, "down")], 0),
    (627, [(678, "sub"), (628, "del1"), (626, "up1")], 0),
    (738, [(793, "sub"), (739, "del1"), (737, "up1")], 0),
]


def fold_rad(a: np.ndarray) -> np.ndarray:
    return ((a + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def fast_side_and_min_gap(P: np.ndarray) -> tuple[float, float]:
    h = 0.5 * (np.abs(np.cos(P[:, 2])) + np.abs(np.sin(P[:, 2])))
    xmin, ymin = float((P[:, 0] - h).min()), float((P[:, 1] - h).min())
    xmax, ymax = float((P[:, 0] + h).max()), float((P[:, 1] + h).max())
    S = max(xmax - xmin, ymax - ymin)
    pairs = cKDTree(P[:, :2]).query_pairs(r=1.414215, output_type="ndarray")
    if len(pairs) == 0:
        return S, 1.0
    i, j = pairs[:, 0], pairs[:, 1]
    dx = P[j, 0] - P[i, 0]
    dy = P[j, 1] - P[i, 1]
    ti, tj = P[i, 2], P[j, 2]
    d = tj - ti
    r = 0.5 * (np.abs(np.cos(d)) + np.abs(np.sin(d)))
    g1 = np.abs(dx * np.cos(ti) + dy * np.sin(ti)) - 0.5 - r
    g2 = np.abs(-dx * np.sin(ti) + dy * np.cos(ti)) - 0.5 - r
    g3 = np.abs(dx * np.cos(tj) + dy * np.sin(tj)) - 0.5 - r
    g4 = np.abs(-dx * np.sin(tj) + dy * np.cos(tj)) - 0.5 - r
    g = np.maximum(np.maximum(g1, g2), np.maximum(g3, g4))
    return S, float(g.min())


def extract_subboxes_for_target(
    cur: dict[int, tuple[float, np.ndarray]],
    tgt_n: int,
    max_cands: int = 3,
) -> list[
    tuple[int, float, int, np.ndarray, np.ndarray, list[tuple[str, float, np.ndarray]]]
]:
    """Find best `1..4`-miss same-`D` sub-box donors for `tgt_n`."""
    K_t = math.isqrt(tgt_n)
    D_t = tgt_n - K_t * K_t
    L_tgt = cur[tgt_n][0]
    found = []
    for dk in (1, 2, 3):
        K_s = K_t + dk
        src_n = K_s * K_s + D_t
        if src_n > 1000 or src_n not in cur or cur[src_n][1] is None:
            continue
        L_src = cur[src_n][0]
        sub_L = L_src - dk
        if sub_L >= L_tgt - 1e-4:
            continue
        P_src = RE.normalize_to_origin(cur[src_n][1])
        h_s = 0.5 * (np.abs(np.cos(P_src[:, 2])) + np.abs(np.sin(P_src[:, 2])))
        xlo, xhi = P_src[:, 0] - h_s, P_src[:, 0] + h_s
        ylo, yhi = P_src[:, 1] - h_s, P_src[:, 1] + h_s
        best_c = None
        for ox in np.linspace(0.0, float(dk), 4 * dk + 1):
            over_x = np.maximum(ox - xlo, xhi - (ox + sub_L))
            for oy in np.linspace(0.0, float(dk), 4 * dk + 1):
                over_y = np.maximum(oy - ylo, yhi - (oy + sub_L))
                over = np.maximum(np.maximum(over_x, over_y), 0.0)
                cnt = int((over <= 1e-6).sum())
                miss = tgt_n - cnt
                if 1 <= miss <= 4:
                    mprot = float(np.partition(over, tgt_n - 1)[:tgt_n].max())
                    if mprot < 0.285:
                        ck = (miss, mprot - 0.35 * (L_tgt - sub_L))
                        if best_c is None or ck < best_c[0]:
                            best_c = (
                                ck,
                                src_n,
                                float(ox),
                                float(oy),
                                float(sub_L),
                                int(miss),
                            )
        if best_c is not None:
            ck, sn, ox_b, oy_b, sL_b, ms_b = best_c
            P_str, P_unc, clamped = w82.build_tiptuck_candidates_for_crop(
                cur[sn][1], tgt_n, ox_b, oy_b, sL_b, L_tgt
            )
            found.append((ck, sn, sL_b, ms_b, P_str, P_unc, clamped))
    found.sort(key=lambda z: z[0])
    return [
        (sn, sL_b, ms_b, P_str, P_unc, clamped)
        for _, sn, sL_b, ms_b, P_str, P_unc, clamped in found[:max_cands]
    ]


def generate_piecewise_ribbon_splices(
    P_orig: np.ndarray,
) -> list[tuple[str, np.ndarray]]:
    """D4-equivariant Piecewise Diagonal-Ribbon + Pure-Column Splicer."""
    out = []
    S0, _ = fast_side_and_min_gap(P_orig)
    for rot in range(4):
        P = P_orig.copy()
        for _ in range(rot):
            P = np.column_stack([S0 - P[:, 1], P[:, 0], P[:, 2] + math.pi / 2.0])
        for mir in (False, True):
            Pm = P.copy()
            if mir:
                Pm = np.column_stack([S0 - Pm[:, 0], Pm[:, 1], -Pm[:, 2]])
            Pm = RE.normalize_to_origin(Pm)
            ang = fold_rad(Pm[:, 2])
            deg = np.degrees(ang)
            up = np.abs(deg) < 0.8
            pure_xs = []
            for xc in range(3, int(S0) - 2):
                xf = float(xc)
                if len(np.where(np.abs(Pm[:, 0] - xf) < 0.40)[0]) == 0:
                    strip = np.where(np.abs(Pm[:, 0] - xf) < 1.30)[0]
                    if len(strip) > 0 and np.all(up[strip]):
                        pure_xs.append(xf)
            if not pure_xs:
                continue
            pure_x = pure_xs[len(pure_xs) // 2]
            pos_til = np.where(deg > 8.0)[0]
            if len(pos_til) < 24:
                continue
            th0 = float(np.median(ang[pos_til]))
            u_perp = -Pm[pos_til, 0] * math.sin(th0) + Pm[pos_til, 1] * math.cos(th0)
            order = np.argsort(u_perp)
            bars = []
            for idx in pos_til[order]:
                uv = float(-Pm[idx, 0] * math.sin(th0) + Pm[idx, 1] * math.cos(th0))
                if (
                    not bars
                    or abs(
                        uv
                        - np.mean(
                            [
                                -Pm[j, 0] * math.sin(th0) + Pm[j, 1] * math.cos(th0)
                                for j in bars[-1]
                            ]
                        )
                    )
                    > 0.38
                ):
                    bars.append([idx])
                else:
                    bars[-1].append(idx)
            seen_lens = set()
            for bi in range(2, len(bars) - 3):
                ba = sorted(bars[bi], key=lambda j: Pm[j, 0])
                bb = sorted(bars[bi + 1], key=lambda j: Pm[j, 0])
                if len(ba) != len(bb) or len(ba) < 4 or len(ba) in seen_lens:
                    continue
                dx_ab = float(np.mean(Pm[bb, 0] - Pm[ba, 0]))
                dy_ab = float(np.mean(Pm[bb, 1] - Pm[ba, 1]))
                if abs(dx_ab) > 0.12 or not (0.95 < dy_ab < 1.40):
                    continue
                seen_lens.add(len(ba))
                x_le = float(Pm[ba[0], 0]) - 0.48
                x_re = float(Pm[ba[-1], 0]) + 0.48

                left_cands = np.where(up & (Pm[:, 0] < x_le))[0]
                left_row = []
                for col_x in np.unique(np.round(Pm[left_cands, 0] * 2.0) / 2.0):
                    in_c = left_cands[np.abs(Pm[left_cands, 0] - col_x) < 0.35]
                    below = in_c[Pm[in_c, 1] <= Pm[ba[0], 1] + 0.25]
                    if len(below) > 0:
                        left_row.append(int(below[np.argmax(Pm[below, 1])]))
                left_row = np.array(left_row, dtype=int)

                right_cands = np.where(up & (Pm[:, 0] > x_re))[0]
                right_row = []
                for col_x in np.unique(np.round(Pm[right_cands, 0] * 2.0) / 2.0):
                    in_c = right_cands[np.abs(Pm[right_cands, 0] - col_x) < 0.35]
                    below = in_c[Pm[in_c, 1] <= Pm[ba[-1], 1] + 0.25]
                    if len(below) > 0:
                        right_row.append(int(below[np.argmax(Pm[below, 1])]))
                right_row = np.array(right_row, dtype=int)

                y_L_cut = (
                    float(Pm[left_row, 1].max()) + 0.02
                    if len(left_row) > 0
                    else float(Pm[ba[0], 1])
                )
                y_R_cut = (
                    float(Pm[right_row, 1].max()) + 0.02
                    if len(right_row) > 0
                    else float(Pm[ba[-1], 1])
                )
                u_cut = 0.5 * (
                    float(
                        np.mean(-Pm[ba, 0] * math.sin(th0) + Pm[ba, 1] * math.cos(th0))
                    )
                    + float(
                        np.mean(-Pm[bb, 0] * math.sin(th0) + Pm[bb, 1] * math.cos(th0))
                    )
                )
                above_til = (~up) & (
                    (-Pm[:, 0] * math.sin(th0) + Pm[:, 1] * math.cos(th0)) > u_cut
                )
                above_L = up & (Pm[:, 0] < x_le) & (Pm[:, 1] > y_L_cut)
                above_R = up & (Pm[:, 0] > x_re) & (Pm[:, 1] > y_R_cut)
                above_M = (
                    up
                    & (Pm[:, 0] >= x_le)
                    & (Pm[:, 0] <= x_re)
                    & (Pm[:, 1] > 0.5 * (y_L_cut + y_R_cut))
                )

                Qdt = Pm.copy()
                Qdt[above_L | above_R, 1] -= 1.0
                Qdt[above_til, 1] -= dy_ab
                Qdt[above_M, 1] -= 1.0
                keep = np.ones(len(Pm), bool)
                keep[ba] = False
                keep[left_row] = False
                keep[right_row] = False
                Q1 = Qdt[keep]
                col = np.where((Q1[:, 0] > pure_x - 0.95) & (Q1[:, 0] <= pure_x))[0]
                Q1[Q1[:, 0] > pure_x, 0] -= 1.0
                keep2 = np.ones(len(Q1), bool)
                keep2[col] = False
                Q2 = RE.normalize_to_origin(Q1[keep2])
                out.append((f"down_b{len(ba)}", Q2))

                Qu = Pm.copy()
                Qu[above_L | above_R, 1] += 1.0
                Qu[above_til, 1] += dy_ab
                Qu[above_M, 1] += dy_ab
                nb_bar = Pm[ba].copy()
                nb_bar[:, 1] += dy_ab
                nb_L = Pm[left_row].copy()
                nb_L[:, 1] += 1.0
                nb_R = Pm[right_row].copy()
                nb_R[:, 1] += 1.0
                Q1u = np.vstack([Qu, nb_bar, nb_L, nb_R])
                colu = np.where((Q1u[:, 0] > pure_x - 0.95) & (Q1u[:, 0] <= pure_x))[0]
                nb_col = Q1u[colu].copy()
                nb_col[:, 0] += 1.0
                Q1u[Q1u[:, 0] > pure_x, 0] += 1.0
                Q2u = RE.normalize_to_origin(np.vstack([Q1u, nb_col]))
                out.append((f"up_b{len(ba)}", Q2u))
            if out:
                return out
    return out


def find_cut_relaxed_twoband(
    P: np.ndarray, axis: int, tol_body: float = 4e-3, tol_ptp: float = 0.06
):
    P = E.to_origin(P)
    S = E.side(P)
    body, size, cen, tilt = E.band_summary(P, tol_body)
    other = 1 - axis
    upright = np.abs(E.fold(P[:, 2])) < 0.02
    upright_bodies = np.where(np.abs(tilt) < 0.02, size, 0)
    if upright_bodies.max() == 0:
        return None
    grid_body = int(np.argmax(upright_bodies))
    is_bar = (np.abs(tilt) > 0.02) & (size >= 3)
    loose = (size[body] == 1) & ~upright

    for max_size_ptp in (0, 1):
        best = None
        for y in np.unique(np.round(P[body == grid_body, axis] + 0.5, 4)):
            if y < 2.5 or y > S - 2.5:
                continue
            strip = np.where(np.abs(P[:, axis] - y) < 1.75)[0]
            tl = strip[~upright[strip]]
            if len(tl) == 0 or not np.all(is_bar[body[tl]]):
                continue
            bars = np.unique(body[tl])
            if (
                len(bars) < 2
                or np.ptp(tilt[bars]) > tol_ptp
                or np.ptp(size[bars]) > max_size_ptp
            ):
                continue
            one = np.where(body == bars[0])[0]
            if np.ptp(P[one, other]) < np.ptp(P[one, axis]):
                continue
            above = bars[cen[bars, axis] > y]
            if len(above) == 0:
                continue
            dist = float(np.min(np.abs(P[loose, axis] - y))) if loose.any() else 9.0
            if best is None or dist > best[0]:
                th = float(np.mean(tilt[bars]))
                bar_pick = above[np.argmin(cen[above, axis])]
                n_bars = int(
                    np.sum(
                        is_bar
                        & (np.abs(tilt - th) < tol_ptp)
                        & (np.abs(size - size[bar_pick]) <= 1)
                    )
                )
                best = (
                    dist,
                    float(y),
                    th,
                    np.where(body == bar_pick)[0],
                    n_bars,
                    tol_body,
                    tol_ptp,
                )
        if best is not None:
            return best
    return None


def change_length_relaxed(P: np.ndarray, axis: int, add: bool, gap: float = 2e-4):
    P = E.to_origin(P)
    cut = find_cut_relaxed_twoband(P, axis)
    if cut is None:
        return None
    _, y, th, bar, n_bars, tol_body, tol_ptp = cut
    body, size, cen, tilt = E.band_summary(P, tol_body)
    in_band = ((np.abs(tilt) > 0.02) & (size >= 3) & (np.abs(tilt - th) < tol_ptp))[
        body
    ]
    above = np.where(in_band, cen[body, axis] > y, P[:, axis] > y)
    row = np.where((~in_band) & (P[:, axis] > y - 1.02) & (P[:, axis] <= y))[0]
    Q = P.copy()
    if add:
        Q[above, axis] += 1.0 / math.cos(th) + 2 * gap
        new_bar = P[bar].copy()
        new_bar[:, axis] += gap
        new_row = P[row].copy()
        new_row[:, axis] += 1.0 + gap
        return np.vstack([Q, new_bar, new_row])
    else:
        Q[above, axis] -= 1.0
        keep = np.ones(len(P), bool)
        keep[bar] = False
        keep[row] = False
        return Q[keep]


def collect_clean_relaxed_transplants(
    cur: dict[int, tuple[float, np.ndarray]],
) -> list[tuple[float, int, int, bool, np.ndarray]]:
    cands = []
    for n in range(100, 1001):
        if n not in cur or cur[n][1] is None:
            continue
        P0 = cur[n][1]
        if np.all(np.abs(fold_rad(P0[:, 2])) < 1e-4):
            continue
        for up in (False, True):
            a = change_length_relaxed(P0, 1, up)
            if a is None:
                continue
            b = change_length_relaxed(a, 0, up)
            if b is None:
                continue
            Q = RE.normalize_to_origin(b)
            m = len(Q)
            if not (1 <= m <= 1000) or m not in cur or cur[m][1] is None:
                continue
            S, mg = fast_side_and_min_gap(Q)
            diff = S - cur[m][0]
            if mg > -0.05 and diff < 0.035:
                cands.append((diff, n, m, up, Q))
    cands.sort(key=lambda z: z[0])
    per_m: dict[int, int] = {}
    out = []
    for item in cands:
        m = item[2]
        if per_m.get(m, 0) < 2:
            per_m[m] = per_m.get(m, 0) + 1
            out.append(item)
    return out


def fixed_angle_heal_lp(
    P_in: np.ndarray, rounds: int = 8, trust: float = 0.35, seed: int = 0
) -> tuple[float, np.ndarray]:
    """Exact fixed-angle sparse SciPy HiGHS LP that ALLOWS box expansion (`L + 0.65`) on round 0
    so `-0.07.. -0.10` ribbon-splice seam overlaps legalize cleanly with ZERO crystal angle melt!
    """
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    Q = RE.normalize_to_origin(P_in)
    n = len(Q)
    rng = np.random.default_rng(seed)
    for r_it in range(rounds):
        tr = trust if r_it < 4 else 0.10
        theta = Q[:, 2]
        c = np.cos(theta)
        s = np.sin(theta)
        h = 0.5 * (np.abs(c) + np.abs(s))
        L = float(max((Q[:, 0] + h).max(), (Q[:, 1] + h).max()))
        pairs = cKDTree(Q[:, :2]).query_pairs(
            1.42 + 2.0 * tr * math.sqrt(2.0), output_type="ndarray"
        )
        rows, cols, vals, rhs = [], [], [], []
        if len(pairs) > 0:
            i, j = pairs[:, 0], pairs[:, 1]
            d = Q[j, :2] - Q[i, :2]
            ux = np.column_stack([c[i], -s[i], c[j], -s[j]])
            uy = np.column_stack([s[i], c[i], s[j], c[j]])
            z = d[:, 0:1] * ux + d[:, 1:2] * uy
            k = (np.abs(z) + rng.uniform(-1e-11, 1e-11, size=z.shape)).argmax(axis=1)
            rr = np.arange(len(i))
            sgn = np.where(z[rr, k] >= 0.0, 1.0, -1.0)
            vx = sgn * ux[rr, k]
            vy = sgn * uy[rr, k]
            rad = (
                0.5
                * (
                    1.0
                    + np.abs(np.cos(theta[i] - theta[j]))
                    + np.abs(np.sin(theta[i] - theta[j]))
                )
                + 5e-11
            )
            cc = np.column_stack([2 * i, 2 * i + 1, 2 * j, 2 * j + 1])
            vv = np.column_stack([vx, vy, -vx, -vy])
            rows.extend(np.repeat(rr, 4).tolist())
            cols.extend(cc.ravel().tolist())
            vals.extend(vv.ravel().tolist())
            rhs.extend((-rad).tolist())
        base_r = len(rhs)
        for a in range(n):
            ha = float(h[a])
            r0 = base_r + 2 * a
            rows.extend([r0, r0, r0 + 1, r0 + 1])
            cols.extend([2 * a, 2 * n, 2 * a + 1, 2 * n])
            vals.extend([1.0, -1.0, 1.0, -1.0])
            rhs.extend([-ha, -ha])
        A = coo_matrix((vals, (rows, cols)), shape=(len(rhs), 2 * n + 1)).tocsr()
        obj = np.zeros(2 * n + 1, dtype=np.float64)
        obj[-1] = 1.0
        bounds = [
            (max(float(h[k_i]), float(Q[k_i, dim]) - tr), float(Q[k_i, dim]) + tr)
            for k_i in range(n)
            for dim in (0, 1)
        ] + [(math.sqrt(n), L + 0.65)]
        res = linprog(
            obj,
            A_ub=A,
            b_ub=np.asarray(rhs, dtype=np.float64),
            bounds=bounds,
            method="highs",
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-9,
                "time_limit": 2.5,
            },
        )
        if not res.success or res.x is None:
            break
        Qn = Q.copy()
        Qn[:, :2] = res.x[:-1].reshape(n, 2)
        Q = RE.normalize_to_origin(Qn)
    return RE.side_exact(Q), Q


def heal_raw_packing_job(args):
    tag, Qc_raw, seed = args
    best_S = float("inf")
    best_Q = None
    try:
        S_lp, Q_lp = fixed_angle_heal_lp(Qc_raw, rounds=9, trust=0.35, seed=seed)
        S_chk, mg_chk = fast_side_and_min_gap(Q_lp)
        if mg_chk >= -1e-9:
            best_S, best_Q = float(S_chk), Q_lp
            try:
                S2, Q2 = w51d.compact_deleted(Q_lp, max_iter=18, patience=2)
                if math.isfinite(S2) and S2 < best_S:
                    best_S, best_Q = float(S2), Q2
            except Exception:
                pass
        rq = RE.run_fq_quench_args(
            best_Q if best_Q is not None else Q_lp,
            [
                "--loosen",
                "1.0055",
                "--outer",
                "28",
                "--pit",
                "420",
                "--finish",
                "--stag-w",
                "0",
                "--rmin",
                "1e-12",
                "--seed",
                str(seed),
                "--deadline",
                "14.0",
            ],
            timeout_s=24.0,
        )
        if rq is not None and rq[0] < best_S:
            best_S, best_Q = float(rq[0]), rq[1]
    except Exception:
        pass
    return tag, best_S, best_Q


def build_ribbon_candidates_for_target(
    cur: dict[int, tuple[float, np.ndarray]],
    tgt_n: int,
    spec_list: list[tuple[int, str]],
) -> tuple[list[tuple[str, np.ndarray]], list[np.ndarray]]:
    raw_n_cands: list[tuple[str, np.ndarray]] = []
    strict_nbrs: list[np.ndarray] = []

    for src_n, mode in spec_list:
        if src_n not in cur or cur[src_n][1] is None:
            continue
        Ps = cur[src_n][1]
        if mode in ("up", "down", "down2"):
            want_prefix = "up_" if mode == "up" else "down_"
            for stg, Qs in generate_piecewise_ribbon_splices(Ps):
                if not stg.startswith(want_prefix):
                    continue
                m = len(Qs)
                if m == tgt_n:
                    raw_n_cands.append((f"rib_{src_n}_{stg}", Qs))
                elif m > tgt_n and m - tgt_n <= 3:
                    deg = np.abs(np.degrees(fold_rad(Qs[:, 2])))
                    seam_ids = np.where(deg > 1.0)[0]
                    step = max(1, len(seam_ids) // 8)
                    for k_i, idx in enumerate(seam_ids[::step][:6]):
                        if m - tgt_n == 1:
                            Qd = np.delete(Qs, idx, axis=0)
                            raw_n_cands.append((f"rib_{src_n}_{stg}_d{idx}", Qd))
                        elif m - tgt_n == 2 and k_i + 1 < len(seam_ids):
                            idx2 = seam_ids[
                                (k_i * step + len(seam_ids) // 2) % len(seam_ids)
                            ]
                            if idx2 != idx:
                                Qd = np.delete(Qs, [idx, idx2], axis=0)
                                raw_n_cands.append(
                                    (f"rib_{src_n}_{stg}_d{idx}_{idx2}", Qd)
                                )
                elif tgt_n - 4 <= m < tgt_n:
                    strict_nbrs.append(Qs)
        elif mode == "del1":
            nb_ids = w73a.select_nearband_indices(Ps, max_cands=24)
            for idx in nb_ids[:10]:
                raw_n_cands.append((f"del1_{src_n}_{idx}", np.delete(Ps, idx, axis=0)))
        elif mode == "del2":
            for _, (u, v) in enumerate(
                w79a.gen_orthogonal_del2_pairs(Ps, max_pairs=8, seed=tgt_n + 91)
            ):
                raw_n_cands.append(
                    (f"del2_{src_n}_{u}_{v}", np.delete(Ps, [u, v], axis=0))
                )
        elif mode == "sub":
            crops = extract_subboxes_for_target(cur, tgt_n, max_cands=3)
            for sn, sL_b, ms_b, P_str, _, clamped in crops:
                strict_nbrs.append(P_str)
                for c_tg, _, Qc_cl in clamped[:2]:
                    raw_n_cands.append((f"sub_{sn}_m{ms_b}_{c_tg}", Qc_cl))
        elif mode == "up1":
            strict_nbrs.append(Ps)

    return raw_n_cands[:18], strict_nbrs[:4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", required=True)
    ap.add_argument("--win-glob", action="append", default=[])
    ap.add_argument("--frontier-json", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-sec", type=int, default=1840)
    ap.add_argument("--seed-off", type=int, default=6050000)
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
                f"  [W83 WIN!!] n={n:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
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

    # =========================================================================
    # ARM A: Shards 0..9 — W81 & W82 Proven Breakthrough Replay & Near-Miss Killshots!
    # =========================================================================
    if s < 10:
        arm_a_specs = [
            (
                904,
                "UP_EXACT",
                8100039 + 3 * 10007,
            ),  # Shard 0: W81 Shard 3 replay (`30.553905` vs `30.555042`!)
            (
                904,
                "SUB_EXACT",
                5950000 + 1 * 11003,
            ),  # Shard 1: W82 Shard 1 replay (`30.554637` raw + 900s Hopper!)
            (
                685,
                "SUB_EXACT",
                5950000 + 11 * 11003,
            ),  # Shard 2: Full 30m `685 <- 738` (`+0.00398` in 440s in W82!)
            (
                685,
                "SUB_ALT",
                8300337,
            ),  # Shard 3: Second independent 30m `685 <- 738` shard!
            (
                329,
                "SUB_EXACT",
                5950000 + 19 * 11003,
            ),  # Shard 4: Full 30m `n = 329` (`dL = +0.000008` in W82!!)
            (
                492,
                "SUB_EXACT",
                5950000 + 35 * 11003,
            ),  # Shard 5: Full 30m `n = 492` (`dL = +0.000102` in W82!!)
            (
                401,
                "UP_EXACT",
                8100039 + 5 * 10007,
            ),  # Shard 6: Full 30m `n = 401` (`20.534236` in W81 & W82!)
            (
                234,
                "DOWN_CAV",
                8100039 + 0 * 10007,
            ),  # Shard 7: Full 30m `n = 234` (`+0.000116` in W81!)
            (
                849,
                "UP_SUB",
                8300661,
            ),  # Shard 8: Full 30m `n = 849` (`908 -> 849` + `848 -> 849`)
            (
                977,
                "UP_EXACT",
                8100039 + 27 * 10007,
            ),  # Shard 9: Full 30m `n = 977` (`+0.00697` in W81!)
        ]
        n, mode_a, bseed = arm_a_specs[s]
        L0, P0 = cur[n]
        print(
            f"[W83-ArmA s={s}/40] score={tot_score:.10f} n={n} mode={mode_a} L0={L0:.8f} bseed={bseed}",
            flush=True,
        )

        ex = ProcessPoolExecutor(max_workers=args.procs)
        try:
            if mode_a in ("UP_EXACT", "UP_SUB"):
                Pm1 = cur[n - 1][1]
                ins_cands = btr.insert_holes_candidates(
                    Pm1, P_n_own=P0, seed=bseed + 19, n_holes=4, n_target=2
                )
                futs_i = [
                    ex.submit(
                        btr.eval_bidir_seed_job,
                        ("ins", itg, n, L0 + 0.015, Pi, bseed + 70 + j),
                    )
                    for j, (itg, Pi) in enumerate(ins_cands)
                ]
                healed_up = []
                try:
                    for f in as_completed(futs_i, timeout=36.0):
                        _, tg, _, Si, Qi = f.result()
                        if Qi is not None and math.isfinite(Si):
                            if Si < cur[n][0] - 1e-9:
                                Qi, Si = polish_n(
                                    n, Qi, f"up_ins_{tg}", 0, seed=bseed + 313
                                )
                            healed_up.append((Si, Qi))
                except TimeoutError:
                    w51d.terminate_pool(ex)
                    ex = ProcessPoolExecutor(max_workers=args.procs)

                healed_up.sort(key=lambda z: z[0])
                if healed_up:
                    P_up_in = healed_up[0][1]
                else:
                    Pm1_n = RE.normalize_to_origin(Pm1)
                    Sm1 = RE.side_exact(Pm1_n)
                    P_up_in = np.vstack([Pm1_n, [[Sm1 + 0.501, 0.501, 0.0]]])

                nbr_up = [Pm1]
                if (
                    n >= 6
                    and math.isqrt(n - 2) ** 2 != (n - 2)
                    and cur[n - 2][1] is not None
                ):
                    nbr_up.append(cur[n - 2][1])
                K = math.isqrt(n)
                n_big = n + 2 * K + 1
                if n_big <= 1000 and cur[n_big][1] is not None:
                    if mode_a == "UP_SUB":
                        for _, _, _, P_str, _, _ in extract_subboxes_for_target(
                            cur, n, max_cands=2
                        ):
                            nbr_up.insert(0, P_str)
                    else:
                        for _, P_cp in w78a.center_preserving_frame_peels(
                            cur[n_big][1], n - 1
                        )[:2]:
                            nbr_up.append(P_cp)
                for _, Qi in healed_up[1:3]:
                    nbr_up.append(Qi)

                ga_sec = 680.0 if (n == 904 and mode_a == "UP_EXACT") else 800.0
                Qw, Qc_ga, js = RE.run_santa_ga(
                    P_up_in,
                    nbr_packings=nbr_up,
                    seed=bseed + 4444,
                    sec=ga_sec,
                    islands=6,
                    pop=14,
                    offspring=28,
                    steps=125,
                    threads=args.procs,
                    timeout_s=ga_sec + 95.0,
                )
                print(
                    f"  [W83 ArmA QuarGAv8] n={n:4d} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                    f"ga_wins={js.get('wins', 0)} s_best={js.get('s_best', 0):.6f} (L0={L0:.6f})",
                    flush=True,
                )
                up_starts = []
                for Q_ga, tg_ga in (
                    (Qw, "arma_qgav8_win"),
                    (Qc_ga, "arma_qgav8_champ"),
                ):
                    res_p = polish_ga_safe(
                        n, Q_ga, tg_ga, js.get("wins", 0), bseed + 501
                    )
                    if res_p is not None:
                        up_starts.append(res_p)
                for Si, Qi in healed_up[:2]:
                    up_starts.append((Si, Qi))
                up_starts.sort(key=lambda z: z[0])
                hop_in = [x[1] for x in up_starts[:2]] if up_starts else [P0]

                for b_idx in range(2):
                    rem_b = deadline - time.time() - 30.0
                    if rem_b < 80.0:
                        break
                    sec_b = min(480.0, rem_b if b_idx == 1 else 0.52 * rem_b)
                    res_ub, tru, wu = w81.parallel_uninterrupted_hopper_burst(
                        ex, n, hop_in, bseed + 50000 + b_idx * 30011, sec_b, deadline
                    )
                    if res_ub:
                        Qp_u, Sp_u = polish_n(
                            n,
                            res_ub[0][4],
                            f"arma_uhop{b_idx + 1}",
                            wu,
                            seed=bseed + 900,
                        )
                        hop_in = [Qp_u] + hop_in[:1]
                        print(
                            f"  [W83 ArmA hop{b_idx + 1}] n={n:4d} trials={tru} wins={wu} best_dL={Sp_u - L0:+.6f}",
                            flush=True,
                        )
            elif mode_a in ("SUB_EXACT", "SUB_ALT"):
                crops = extract_subboxes_for_target(cur, n, max_cands=3)
                strict_nbrs = [c[3] for c in crops]
                unclamped = [(RE.side_exact(c[4]), c[4]) for c in crops]
                heal_jobs = []
                for ci, (sn, sL_b, ms_b, _, _, cl_list) in enumerate(crops[:2]):
                    for kj, (ctg, L_bx, Qc) in enumerate(cl_list):
                        heal_jobs.append(
                            (
                                f"s{sn}_m{ms_b}_{ctg}",
                                L_bx,
                                L0,
                                Qc,
                                bseed + 31 + ci * 101 + kj * 17,
                            )
                        )
                healed = []
                futs_h = [ex.submit(w82.eval_tiptuck_heal_job, jb) for jb in heal_jobs]
                try:
                    for f in as_completed(futs_h, timeout=45.0):
                        tg_h, Sh, Qh = f.result()
                        if Qh is not None and math.isfinite(Sh):
                            if Sh < cur[n][0] - 1e-9:
                                Qh, Sh = polish_n(
                                    n, Qh, f"sub_st1_{tg_h}", 0, seed=bseed + 173
                                )
                            healed.append((Sh, Qh))
                except TimeoutError:
                    w51d.terminate_pool(ex)
                    ex = ProcessPoolExecutor(max_workers=args.procs)
                healed.sort(key=lambda z: z[0])
                unclamped.sort(key=lambda z: z[0])
                P_qin = (
                    healed[0][1] if healed else (unclamped[0][1] if unclamped else P0)
                )
                nbrs_q = list(strict_nbrs) + [x[1] for x in healed[1:3]]

                Qw, Qc_ga, js = RE.run_santa_ga(
                    P_qin,
                    nbr_packings=nbrs_q,
                    seed=bseed + 3333,
                    sec=800.0,
                    islands=6,
                    pop=14,
                    offspring=28,
                    steps=125,
                    threads=args.procs,
                    timeout_s=900.0,
                )
                print(
                    f"  [W83 ArmA SUB] n={n:4d} gens={js.get('gens', 0)} ga_wins={js.get('wins', 0)} s_best={js.get('s_best', 0):.6f} (L0={L0:.6f})",
                    flush=True,
                )
                starts = []
                for Q_ga, tg_ga in ((Qw, "sub_win"), (Qc_ga, "sub_champ")):
                    rp = polish_ga_safe(n, Q_ga, tg_ga, js.get("wins", 0), bseed + 601)
                    if rp is not None:
                        starts.append(rp)
                for Sh, Qh in healed[:2]:
                    starts.append((Sh, Qh))
                starts.sort(key=lambda z: z[0])
                hop_in = [x[1] for x in starts[:2]] if starts else [P_qin]
                for b_idx in range(2):
                    rem_b = deadline - time.time() - 30.0
                    if rem_b < 80.0:
                        break
                    sec_b = min(480.0, rem_b if b_idx == 1 else 0.52 * rem_b)
                    res_ub, tru, wu = w81.parallel_uninterrupted_hopper_burst(
                        ex, n, hop_in, bseed + 60000 + b_idx * 29989, sec_b, deadline
                    )
                    if res_ub:
                        Qp_u, Sp_u = polish_n(
                            n,
                            res_ub[0][4],
                            f"sub_uhop{b_idx + 1}",
                            wu,
                            seed=bseed + 911,
                        )
                        hop_in = [Qp_u] + hop_in[:1]
                        print(
                            f"  [W83 ArmA SUB hop{b_idx + 1}] n={n:4d} trials={tru} wins={wu} best_dL={Sp_u - L0:+.6f}",
                            flush=True,
                        )
            else:
                P1 = RE.normalize_to_origin(cur[n + 1][1])
                nb_ids = w73a.select_nearband_indices(P1, max_cands=80)
                jobs = [
                    (P1, (idx,), f"lt1_{idx}", bseed + 10 + i)
                    for i, idx in enumerate(nb_ids[:72])
                ]
                cavs = []
                futs = [ex.submit(w79a.eval_large_trust_cavity_job, jb) for jb in jobs]
                try:
                    for f in as_completed(futs, timeout=55.0):
                        tg, Sc, Qc = f.result()
                        if Qc is not None and math.isfinite(Sc):
                            cavs.append((Sc, tg, Qc))
                except TimeoutError:
                    w51d.terminate_pool(ex)
                    ex = ProcessPoolExecutor(max_workers=args.procs)
                cavs.sort(key=lambda z: z[0])
                starts_c = [c[2] for c in cavs[:2]] if cavs else [P0]
                res_b1, tr1, w1 = w81.parallel_uninterrupted_hopper_burst(
                    ex, n, starts_c, bseed + 10000, 920.0, deadline
                )
                q_pool = [(r[0], r[4]) for r in res_b1[:2]] + [
                    (c[0], c[2]) for c in cavs[:2]
                ]
                q_pool.sort(key=lambda z: z[0])
                if res_b1 and res_b1[0][0] < cur[n][0] + 0.0015:
                    polish_n(n, res_b1[0][4], "down_uhop1", w1, seed=bseed + 701)
                rem_ga = max(140.0, min(520.0, 0.55 * (deadline - time.time())))
                Qw, Qc_ga, js = RE.run_santa_ga(
                    q_pool[0][1],
                    nbr_packings=[x[1] for x in q_pool[1:4]],
                    seed=bseed + 2222,
                    sec=rem_ga,
                    islands=6,
                    pop=14,
                    offspring=28,
                    steps=125,
                    threads=args.procs,
                    timeout_s=rem_ga + 85.0,
                )
                post = []
                for Q_ga, tg_ga in (
                    (Qw, "down_qgav8_win"),
                    (Qc_ga, "down_qgav8_champ"),
                ):
                    rp = polish_ga_safe(n, Q_ga, tg_ga, js.get("wins", 0), bseed + 733)
                    if rp is not None:
                        post.append(rp[1])
                if not post:
                    post = [q_pool[0][1]]
                rem_h2 = deadline - time.time() - 30.0
                if rem_h2 >= 80.0:
                    res_b2, tr2, w2 = w81.parallel_uninterrupted_hopper_burst(
                        ex, n, post, bseed + 80000, rem_h2, deadline
                    )
                    if res_b2:
                        polish_n(n, res_b2[0][4], "down_uhop2", w2, seed=bseed + 799)
        finally:
            w51d.terminate_pool(ex)

    # =========================================================================
    # ARM B: Shards 10..27 — Piecewise Diagonal-Ribbon Splicer (`k^2+1 / k^2+2`)
    # =========================================================================
    elif s < 28:
        r_idx = s - 10
        tgt_n, spec_list, _ = RIBBON_SHARD_SPEC[r_idx]
        L0, P0 = cur[tgt_n]
        bseed = args.seed_off + s * 10007
        raw_cands, strict_nbrs = build_ribbon_candidates_for_target(
            cur, tgt_n, spec_list
        )
        print(
            f"[W83-ArmB-Ribbon s={s}/40] score={tot_score:.10f} n={tgt_n} L0={L0:.8f} raw_cands={len(raw_cands)} strict_nbrs={len(strict_nbrs)}",
            flush=True,
        )

        ex = ProcessPoolExecutor(max_workers=args.procs)
        try:
            futs = [
                ex.submit(heal_raw_packing_job, (tg, Qc, bseed + 50 + j))
                for j, (tg, Qc) in enumerate(raw_cands)
            ]
            healed = []
            try:
                for f in as_completed(futs, timeout=55.0):
                    tg, Sh, Qh = f.result()
                    if Qh is not None and math.isfinite(Sh):
                        if Sh < cur[tgt_n][0] - 1e-9:
                            Qh, Sh = polish_n(
                                tgt_n, Qh, f"rib_heal_{tg}", 0, seed=bseed + 111
                            )
                        healed.append((Sh, tg, Qh))
            except TimeoutError:
                w51d.terminate_pool(ex)
                ex = ProcessPoolExecutor(max_workers=args.procs)

            healed.sort(key=lambda z: z[0])
            if healed:
                S_qin, tg_qin, P_qin = healed[0]
            elif strict_nbrs:
                Pm = RE.normalize_to_origin(strict_nbrs[0])
                Sm = RE.side_exact(Pm)
                need = tgt_n - len(Pm)
                extra = [[Sm + 0.502, 0.502 + k_e * 1.005, 0.0] for k_e in range(need)]
                P_qin = np.vstack([Pm, extra])
                S_qin, tg_qin = RE.side_exact(P_qin), "strict_pad"
            else:
                S_qin, tg_qin, P_qin = L0, "own_fb", P0

            nbrs_q = list(strict_nbrs)
            if (
                tgt_n - 1 >= 1
                and math.isqrt(tgt_n - 1) ** 2 != (tgt_n - 1)
                and cur[tgt_n - 1][1] is not None
            ):
                nbrs_q.append(cur[tgt_n - 1][1])
            for _, _, Qh in healed[1:4]:
                nbrs_q.append(Qh)

            print(
                f"  [W83 Ribbon heal] n={tgt_n:4d} best={tg_qin} dL={S_qin - L0:+.5f} healed={len(healed)}",
                flush=True,
            )

            ga_sec = 760.0
            Qw, Qc_ga, js = RE.run_santa_ga(
                P_qin,
                nbr_packings=nbrs_q,
                seed=bseed + 4444,
                sec=ga_sec,
                islands=6,
                pop=14,
                offspring=28,
                steps=125,
                threads=args.procs,
                timeout_s=ga_sec + 95.0,
            )
            print(
                f"  [W83 Ribbon QuarGAv8] n={tgt_n:4d} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                f"ga_wins={js.get('wins', 0)} s_best={js.get('s_best', 0):.6f} (L0={L0:.6f})",
                flush=True,
            )

            hop_starts = []
            for Q_ga, tg_ga in ((Qw, "rib_qgav8_win"), (Qc_ga, "rib_qgav8_champ")):
                rp = polish_ga_safe(tgt_n, Q_ga, tg_ga, js.get("wins", 0), bseed + 301)
                if rp is not None:
                    hop_starts.append(rp)
            for Sh, _, Qh in healed[:2]:
                hop_starts.append((Sh, Qh))
            hop_starts.sort(key=lambda z: z[0])
            hop_in = [x[1] for x in hop_starts[:2]] if hop_starts else [P_qin]

            rem_h = deadline - time.time() - 30.0
            if rem_h >= 85.0:
                res_ub, tru, wu = w81.parallel_uninterrupted_hopper_burst(
                    ex, tgt_n, hop_in, bseed + 60000, rem_h, deadline
                )
                if res_ub:
                    Qp_u, Sp_u = polish_n(
                        tgt_n, res_ub[0][4], "rib_uhop_fin", wu, seed=bseed + 888
                    )
                    print(
                        f"  [W83 Ribbon hop] n={tgt_n:4d} trials={tru} wins={wu} best_dL={Sp_u - L0:+.6f}",
                        flush=True,
                    )
        finally:
            w51d.terminate_pool(ex)

    # =========================================================================
    # ARM C: Shards 28..39 — Generalized Relaxed Two-Band `Compactor` + Deep Search
    # =========================================================================
    else:
        c_idx = s - 28
        n_c_shards = 12
        all_rel = collect_clean_relaxed_transplants(cur)
        my_slice = all_rel[c_idx::n_c_shards]
        bseed = args.seed_off + 500000 + s * 10007
        print(
            f"[W83-ArmC-RelaxedTransplant s={s}/40] score={tot_score:.10f} total_clean={len(all_rel)} slice={len(my_slice)}",
            flush=True,
        )

        compacted = []
        for diff, src_n, tgt_n, up, Q_raw in my_slice:
            try:
                Qc, Sc, ov = E.Compactor(Q_raw).compact()
                if ov <= 2e-9:
                    Qc = RE.normalize_to_origin(Qc)
                    dL = float(Sc) - cur[tgt_n][0]
                    if dL < -1e-9:
                        Qc, Sc = polish_n(
                            tgt_n,
                            Qc,
                            f"rel_tx_{src_n}_u{int(up)}",
                            0,
                            seed=bseed + tgt_n,
                        )
                        dL = float(Sc) - cur[tgt_n][0]
                    compacted.append((dL, float(Sc), src_n, tgt_n, up, Qc))
            except Exception:
                pass

        compacted.sort(key=lambda z: z[0])
        print(
            f"  [W83 ArmC screen] compacted={len(compacted)} top={[(c[2], c[3], round(c[0], 6)) for c in compacted[:4]]}",
            flush=True,
        )

        picked = []
        seen_t = set()
        for item in compacted:
            if item[3] not in seen_t:
                seen_t.add(item[3])
                picked.append(item)
            if len(picked) >= 2:
                break

        ex = ProcessPoolExecutor(max_workers=args.procs)
        try:
            for pi, (dL, Sc, src_n, tgt_n, up, Qc) in enumerate(picked):
                rem_tot = deadline - time.time()
                if rem_tot < 150.0:
                    break
                puz_dl = time.time() + rem_tot / max(1, len(picked) - pi)
                L0 = cur[tgt_n][0]
                nbrs_q = []
                if (
                    tgt_n - 1 >= 1
                    and math.isqrt(tgt_n - 1) ** 2 != (tgt_n - 1)
                    and cur[tgt_n - 1][1] is not None
                ):
                    nbrs_q.append(cur[tgt_n - 1][1])
                ga_sec = min(460.0, max(130.0, 0.54 * (puz_dl - time.time())))
                Qw, Qc_ga, js = RE.run_santa_ga(
                    Qc,
                    nbr_packings=nbrs_q,
                    seed=bseed + 2000 * (pi + 1),
                    sec=ga_sec,
                    islands=6,
                    pop=14,
                    offspring=28,
                    steps=125,
                    threads=args.procs,
                    timeout_s=ga_sec + 90.0,
                )
                print(
                    f"  [W83 ArmC QuarGAv8] {src_n}->{tgt_n} gens={js.get('gens', 0)} ga_wins={js.get('wins', 0)} s_best={js.get('s_best', Sc):.6f} (L0={L0:.6f})",
                    flush=True,
                )
                starts_h = [(Sc, Qc)]
                for Q_ga, tg_ga in (
                    (Qw, f"rel_{src_n}_win"),
                    (Qc_ga, f"rel_{src_n}_champ"),
                ):
                    rp = polish_ga_safe(
                        tgt_n, Q_ga, tg_ga, js.get("wins", 0), bseed + 400 + pi
                    )
                    if rp is not None:
                        starts_h.append(rp)
                starts_h.sort(key=lambda z: z[0])
                rem_h = min(deadline - time.time() - 25.0, puz_dl - time.time() - 12.0)
                if rem_h >= 75.0:
                    res_h, trh, wh = w81.parallel_uninterrupted_hopper_burst(
                        ex,
                        tgt_n,
                        [x[1] for x in starts_h[:2]],
                        bseed + 50000 + pi * 9973,
                        rem_h,
                        deadline,
                    )
                    if res_h:
                        polish_n(
                            tgt_n,
                            res_h[0][4],
                            f"rel_{src_n}_uhop",
                            wh,
                            seed=bseed + 955 + pi,
                        )
        finally:
            w51d.terminate_pool(ex)

    save_ckpt()
    print(
        f"[W83 s={args.shard}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
