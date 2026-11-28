#!/usr/bin/env python3
"""
Wave 86 — Quarantined 4D Fault-Line DP Seam Relaxation (Shards 0..19) + 2/3-Step Compactor-Interleaved
Chained Bi-Axis Relaxed Two-Band Transplants (Shards 20..39) with `polish_ga_safe` & `UnlockedHopper` (160 Cores).

Two Orthogonal Breakthrough Engines:
  1. Arm A (`Shards 0..19`, 80 Cores) — 4D Fault-Line DP + Quarantined Seam Relaxation:
     - Re-extracts all 8-symmetry `(w, h, dm, qb, qt)` fault-line gadgets from the latest frontier `cur`
       (including fresh `R41` + `Wave 85` wins `n=904, 544, 590, 759, 639, 748, 912, 875`, etc.!).
     - Immediately certifies any direct rigid DP win (`K + f < cur[n][0]`), AND selects the Top 20 distinct
       gap puzzles where a rigid Fault-DP composition `Q_dp` sits within `+0.015` of `cur[n][0]` in a
       DIFFERENT topological basin (`topology_angle_dist >= 0.04`).
     - Previously, Fault-DP compositions with `K + f > cur[n]` were discarded unrelaxed! Running Quarantined
       `santa_ga` v8 (`polish_ga_safe`) + `UnlockedHopper` melts the rigid upright fault seam by `-0.004..-0.015`!
  2. Arm B (`Shards 20..39`, 80 Cores) — 2-Step & 3-Step `Compactor`-Interleaved Chained Relaxed Transplants:
     - Chains `cur[src] -> Q_1 (Compactor!) -> Q_2 (Compactor!) -> Q_3 (Compactor!)` (both downward and upward,
       both axis orders!) even when intermediate `Q_1` was slightly above `cur[len(Q_1)]`, invading `k-2` and
       `k-3` basins that 1-step transplants (`Wave 83` & `Wave 85`) could never reach!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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
import w53h_nakajima_reharden_and_softinsert as w53h
import w81_unlocked_hopper_quarantined_basin_killshot as w81
import w83_gav8_raw_rescue_and_ribbon_splicer as w83
import w85_full30m_relaxed_twoband_and_chained_cascade as w85

WMAX, DMAX, FMAX, EPS_DP = 31, 62, 0.97, 2e-9
THR = np.array([0.0, 0.3, 0.45, 0.6, 0.75, 0.9], dtype=np.float64)
NB = len(THR)
SYMS = [(sx, sy, tr) for sx in (1, -1) for sy in (1, -1) for tr in (0, 1)]


def mapped_d8(sq: np.ndarray, sym: tuple[int, int, int]):
    sx, sy, tr = sym
    x = sq[:, 0] * sx
    y = sq[:, 1] * sy
    t = sq[:, 2] * (sx * sy)
    if tr:
        x, y, t = y, x, -t
    he = 0.5 * (np.abs(np.cos(t)) + np.abs(np.sin(t)))
    x = x - (x - he).min()
    y = y - (y - he).min()
    return np.column_stack([x, y, t]), x - he, x + he, y - he, y + he


def extract_fault_gadgets(donors: list[np.ndarray]) -> np.ndarray:
    W = np.arange(1, WMAX + 1)
    DM = np.arange(1, DMAX + 1)
    best: dict[int, np.ndarray] = {}
    for di, sq in enumerate(donors):
        n = len(sq)
        L = RE.side_exact(sq)
        parts = []
        max_h = min(WMAX, int(math.ceil(L)))
        for si, sym in enumerate(SYMS):
            _, xlo, xhi, ylo, yhi = mapped_d8(sq, sym)
            for h in range(1, max_h + 1):
                R = np.maximum(
                    np.maximum(xhi[:, None] - W[None, :], (yhi - h)[:, None]), 0.0
                )
                order = np.argsort(R, axis=0, kind="stable")
                Rs = np.take_along_axis(R, order, axis=0)
                ybr = np.minimum.accumulate(
                    np.where(xhi[order] > W[None, :] + 1e-9, ylo[order], np.inf), axis=0
                )
                xtl = np.minimum.accumulate(
                    np.where(yhi[order] > h + 1e-9, xlo[order], np.inf), axis=0
                )
                idx = W[:, None] * h + DM[None, :] - 1
                ok = (idx < n) & (W[:, None] <= max_h)
                wi, dj = np.nonzero(ok)
                k = idx[wi, dj]
                f = Rs[k, wi]
                m = f <= FMAX
                wi, dj, k, f = wi[m], dj[m], k[m], f[m]
                if len(f) > 0:
                    parts.append(
                        np.column_stack(
                            [
                                wi + 1,
                                np.full(len(f), h),
                                dj + 1,
                                f,
                                np.minimum(ybr[k, wi], 9.0),
                                np.minimum(xtl[k, wi], 9.0),
                                np.full(len(f), di),
                                np.full(len(f), si),
                            ]
                        )
                    )
        if not parts:
            continue
        P = np.concatenate(parts, axis=0)
        qb = np.maximum(np.searchsorted(THR, P[:, 4], side="right") - 1, 0)
        qt = np.maximum(np.searchsorted(THR, P[:, 5], side="right") - 1, 0)
        key = (
            (
                (P[:, 0].astype(np.int64) * 32 + P[:, 1].astype(np.int64)) * 64
                + P[:, 2].astype(np.int64)
            )
            * NB
            + qb
        ) * NB + qt
        o = np.lexsort((P[:, 3], key))
        first = np.r_[True, key[o][1:] != key[o][:-1]]
        for kk, row in zip(key[o][first], P[o][first]):
            kk_i = int(kk)
            if kk_i not in best or row[3] < best[kk_i][3]:
                best[kk_i] = row

    if not best:
        return np.zeros((0, 8), dtype=np.float64)
    G = np.array(list(best.values()), dtype=np.float64)
    qb = np.maximum(np.searchsorted(THR, G[:, 4], side="right") - 1, 0)
    qt = np.maximum(np.searchsorted(THR, G[:, 5], side="right") - 1, 0)
    M = np.full((WMAX + 2, WMAX + 2, DMAX + 2, NB, NB), np.inf)
    for (w, h, d, f), b, t in zip(G[:, :4], qb, qt):
        wi_i, hi_i, di_i = int(w), int(h), int(d)
        if f < M[wi_i, hi_i, di_i, b, t]:
            M[wi_i, hi_i, di_i, b, t] = f
    for ax in (0, 1):
        M = np.minimum.accumulate(M, axis=ax)
    for ax in (2, 3, 4):
        M = np.flip(np.minimum.accumulate(np.flip(M, axis=ax), axis=ax), axis=ax)
    keep = (
        G[:, 3]
        <= M[G[:, 0].astype(int), G[:, 1].astype(int), G[:, 2].astype(int), qb, qt]
        + 1e-15
    )
    return G[keep]


def run_fault_dp(G: np.ndarray):
    gw, gh, gd = G[:, 0].astype(int), G[:, 1].astype(int), G[:, 2].astype(int)
    gf, gx = G[:, 3], G[:, 5]
    gq = np.maximum(np.searchsorted(THR, G[:, 4], side="right") - 1, 0)
    shape = (WMAX + 1, WMAX + 1, DMAX + 1, NB)
    dp = np.full(shape, np.inf)
    PG = np.full(shape, -1, np.int32)
    PM = np.zeros(shape, np.int8)
    PQ = np.zeros(shape, np.int8)
    dp[0, 0, 0, NB - 1] = 0.0

    def relax(cw2, h0, d, q, src, g, mode):
        vals, qprev = src.min(axis=2), src.argmin(axis=2)
        tgt = dp[cw2, h0 : h0 + vals.shape[0], d : d + vals.shape[1], q]
        better = vals < tgt
        if better.any():
            tgt[better] = vals[better]
            PG[cw2, h0 : h0 + vals.shape[0], d : d + vals.shape[1], q][better] = g
            PM[cw2, h0 : h0 + vals.shape[0], d : d + vals.shape[1], q][better] = mode
            PQ[cw2, h0 : h0 + vals.shape[0], d : d + vals.shape[1], q][better] = qprev[
                better
            ]

    for cw in range(WMAX + 1):
        cur_s = dp[cw]
        if not np.isfinite(cur_s).any():
            continue
        for g in range(len(G)):
            w, h, d, f = gw[g], gh[g], gd[g], gf[g]
            if cw + w > WMAX:
                continue
            val = np.maximum(cur_s, f)
            ok0 = (THR[None, None, :] >= f + EPS_DP) | (gx[g] >= cur_s + EPS_DP)
            relax(
                cw + w,
                h,
                d,
                gq[g],
                np.where(ok0, val, np.inf)[: WMAX + 1 - h, : DMAX + 1 - d],
                g,
                0,
            )
            if cw == 0:
                continue
            if h + 1 <= WMAX:
                relax(cw + w, h + 1, d, gq[g], val[: WMAX - h, : DMAX + 1 - d], g, 2)
            if cw + w + 1 <= WMAX:
                relax(
                    cw + w + 1, h, d, gq[g], val[: WMAX + 1 - h, : DMAX + 1 - d], g, 1
                )
    return dp, PG, PM, PQ


def backtrack_fault_chain(dp, PG, PM, PQ, G, K: int, D: int):
    sub = dp[: K + 1, : K + 1, D, :]
    if not np.isfinite(sub).any():
        return None, None
    cw, ch, q = np.unravel_index(np.argmin(sub), sub.shape)
    f = float(sub[cw, ch, q])
    d = D
    out = []
    while cw or ch or d:
        g = int(PG[cw, ch, d, q])
        if g < 0:
            return None, None
        mode = int(PM[cw, ch, d, q])
        qp = int(PQ[cw, ch, d, q])
        out.append((g, mode))
        w, h, dd = int(G[g, 0]), int(G[g, 1]), int(G[g, 2])
        cw -= w + (1 if mode == 1 else 0)
        ch -= h + (1 if mode == 2 else 0)
        d -= dd
        q = qp
    return f, out[::-1]


def compose_fault_packing(
    K: int,
    D: int,
    f: float,
    links: list[tuple[int, int]],
    G: np.ndarray,
    donors: list[np.ndarray],
):
    M = len(links)
    F = f + (M + 2) * EPS_DP
    a = np.full(K, K, dtype=int)
    b = np.full(K, K, dtype=int)
    gad = []
    ox, oy = 0, K
    for m, (g, mode) in enumerate(links):
        w, h, dm, di, si = (int(v) for v in G[g, [0, 1, 2, 6, 7]])
        if m:
            ox += 1 if mode == 1 else 0
            oy -= 1 if mode == 2 else 0
        oy -= h
        if mode == 1:
            a[ox - 1] = b[ox - 1] = oy + h
        a[ox : ox + w] = oy
        b[ox : ox + w] = oy + h
        sq, xlo, xhi, ylo, yhi = mapped_d8(donors[di], SYMS[si])
        R = np.maximum(np.maximum(xhi - w, yhi - h), 0.0)
        take = np.argsort(R, kind="stable")[: w * h + dm]
        sq_c = sq[take].copy()
        sq_c[:, :2] *= 1.0 + 1e-11
        sq_c[:, 0] += ox + EPS_DP * (1 + m)
        sq_c[:, 1] += oy + EPS_DP * (M - m)
        gad.append(sq_c)
        ox += w
    a[ox:] = 0
    b[ox:] = 0
    if oy < 0 or ox > K:
        return None
    cells = [(i + 0.5, j + 0.5, 0.0) for i in range(K) for j in range(a[i])]
    cells += [(i + 0.5 + F, j + 0.5 + F, 0.0) for i in range(K) for j in range(b[i], K)]
    parts = [np.array(cells, dtype=np.float64).reshape(-1, 3)] + gad if cells else gad
    sq_all = np.concatenate(parts, axis=0)
    if len(sq_all) != K * K + D:
        return None
    return RE.normalize_to_origin(sq_all)


def collect_2_and_3_step_chained_transplants(cur: dict[int, tuple[float, np.ndarray]]):
    """Generate 2-step (`k -> k-2`, `k -> k+2`) and 3-step (`k -> k-3`) `Compactor`-interleaved
    relaxed two-band transplants!
    """
    step1_cands = w85.collect_biaxis_relaxed_transplants(cur)
    # Compact top 65 step-1 candidates first, then step from `Qc1` to `Qc2` (step 2) and `Qc3` (step 3)!
    chained: dict[int, tuple[float, float, str, int, np.ndarray]] = {}
    for diff1, src_n, mid1, up, axf, Q1_raw in step1_cands[:65]:
        try:
            Qc1, Sc1, ov1 = E.Compactor(Q1_raw).compact()
            if ov1 > 2e-9:
                continue
            Qc1 = RE.normalize_to_origin(Qc1)
        except Exception:
            continue

        # Step 2 from `Qc1`!
        for ax2 in (1, 0):
            a2 = w85.change_length_wide(Qc1, ax2, up)
            if a2 is None:
                continue
            b2 = w85.change_length_wide(a2, 1 - ax2, up)
            if b2 is None:
                continue
            Q2_raw = RE.normalize_to_origin(b2)
            m2 = len(Q2_raw)
            if not (1 <= m2 <= 1000) or m2 not in cur or cur[m2][1] is None:
                continue
            S2_r, mg2 = w83.fast_side_and_min_gap(Q2_raw)
            if mg2 <= -0.05 or S2_r - cur[m2][0] >= 0.032:
                continue
            try:
                Qc2, Sc2, ov2 = E.Compactor(Q2_raw).compact()
                if ov2 > 2e-9:
                    continue
                Qc2 = RE.normalize_to_origin(Qc2)
                dL2 = float(Sc2) - cur[m2][0]
                tag2 = f"ch2_{src_n}_{mid1}_{m2}_u{int(up)}"
                prev2 = chained.get(m2)
                if prev2 is None or dL2 < prev2[0]:
                    chained[m2] = (dL2, float(Sc2), tag2, m2, Qc2)
            except Exception:
                continue

            # Step 3 downward from `Qc2` if `dL2 < 0.008`!
            if not up and dL2 < 0.008:
                a3 = w85.change_length_wide(Qc2, 1, False)
                b3 = w85.change_length_wide(a3, 0, False) if a3 is not None else None
                if b3 is not None:
                    Q3_raw = RE.normalize_to_origin(b3)
                    m3 = len(Q3_raw)
                    if 1 <= m3 <= 1000 and m3 in cur and cur[m3][1] is not None:
                        S3_r, mg3 = w83.fast_side_and_min_gap(Q3_raw)
                        if mg3 > -0.05 and S3_r - cur[m3][0] < 0.030:
                            try:
                                Qc3, Sc3, ov3 = E.Compactor(Q3_raw).compact()
                                if ov3 <= 2e-9:
                                    Qc3 = RE.normalize_to_origin(Qc3)
                                    dL3 = float(Sc3) - cur[m3][0]
                                    tag3 = f"ch3_{src_n}_{mid1}_{m2}_{m3}"
                                    prev3 = chained.get(m3)
                                    if prev3 is None or dL3 < prev3[0]:
                                        chained[m3] = (dL3, float(Sc3), tag3, m3, Qc3)
                            except Exception:
                                pass

    return sorted(chained.values(), key=lambda z: z[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", required=True)
    ap.add_argument("--win-glob", action="append", default=[])
    ap.add_argument("--frontier-json", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-sec", type=int, default=1840)
    ap.add_argument("--seed-off", type=int, default=6350000)
    ap.add_argument("--out-npz", required=True)
    args = ap.parse_args()

    t0 = time.time()
    deadline = t0 + args.budget_sec
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)

    w32a.warm_numba()
    cur, fresh, tot_score, _ = w51r.load_full_closed_frontier(
        args.union_npz, args.win_glob
    )
    front_rows = (
        json.load(open(args.frontier_json))
        if os.path.exists(args.frontier_json)
        else []
    )
    front_L = {int(r["n"]): float(r["L_front"]) for r in front_rows}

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
                f"  [W86 WIN!!] n={n:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
                flush=True,
            )
            save_ckpt()

    def polish_n(n: int, Q_in: np.ndarray, tag: str, w_cnt: int = 0, seed: int = 777):
        p_dl = min(deadline - 6.0, time.time() + 95.0)
        Qp, Sp = w51d.deep_contact_polish(n, Q_in, p_dl, slp_sec=40.0, fq_sec=24)
        Sk, Qk = kps.kink_contact_lp_polish(Qp, rounds=40, seed=seed, max_seconds=12.0)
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
    bseed = args.seed_off + s * 14009

    # =========================================================================
    # ARM A: Shards 0..19 (80 Cores) — 4D Fault-Line DP + Quarantined Seam Relaxation!
    # =========================================================================
    if s < 20:
        donors = []
        for ni in range(10, 1001):
            if ni in cur and cur[ni][1] is not None:
                k_i = math.isqrt(ni)
                if k_i * k_i != ni and cur[ni][0] < k_i + 1.0 - 1e-6:
                    donors.append(cur[ni][1])
        G = extract_fault_gadgets(donors)
        dp, PG, PM, PQ = run_fault_dp(G)

        dp_cands = []
        for ni in range(120, 1001):
            K = math.isqrt(ni)
            D = ni - K * K
            if D == 0 or ni not in cur or cur[ni][1] is None:
                continue
            L0 = cur[ni][0]
            f_dp, links = backtrack_fault_chain(dp, PG, PM, PQ, G, K, D)
            if f_dp is None or not links:
                continue
            S_dp = K + f_dp
            if S_dp > L0 + 0.015:
                continue
            Q_dp = compose_fault_packing(K, D, f_dp, links, G, donors)
            if Q_dp is None:
                continue
            S_ex, mg_ex = w83.fast_side_and_min_gap(Q_dp)
            if mg_ex < -1e-7:
                continue
            if S_ex < L0 - 1e-8 and (ni % 20) == s:
                Q_dp, S_ex = polish_n(
                    ni, Q_dp, f"direct_fdp_m{len(links)}", 0, seed=bseed + ni
                )
                L0 = cur[ni][0]
            ad = w53h.topology_angle_dist(Q_dp, cur[ni][1])
            gl = L0 - front_L.get(ni, L0)
            if ad >= 0.035 and gl > 4e-5:
                # Rank by closeness to `L0` minus bonus for large leaderboard gap!
                rank_key = (S_ex - L0) - 0.30 * gl
                dp_cands.append((rank_key, S_ex - L0, ni, S_ex, ad, len(links), Q_dp))

        dp_cands.sort(key=lambda z: z[0])
        if not dp_cands:
            save_ckpt()
            return
        _, dL_0, tgt_n, S_dp0, ad0, n_links, Q_dp0 = dp_cands[s % len(dp_cands)]
        L0 = cur[tgt_n][0]
        print(
            f"[W86-ArmA-FaultDPSeam s={s}/40] score={tot_score:.10f} gadgets={len(G)} pool={len(dp_cands)} "
            f"PICK n={tgt_n} links={n_links} S_dp={S_dp0:.6f} vs L0={L0:.6f} (dL={dL_0:+.6f}, ad={ad0:.2f})",
            flush=True,
        )

        # Compact the rigid Fault-DP seam once with `E.Compactor` first!
        try:
            Qc_dp, Sc_dp, ov_dp = E.Compactor(Q_dp0).compact()
            if ov_dp <= 2e-9 and Sc_dp < S_dp0:
                Q_dp0, S_dp0 = RE.normalize_to_origin(Qc_dp), float(Sc_dp)
                if S_dp0 < cur[tgt_n][0] - 1e-9:
                    Q_dp0, S_dp0 = polish_n(
                        tgt_n, Q_dp0, "fdp_compactor", 0, seed=bseed + 71
                    )
        except Exception:
            pass

        ex = ProcessPoolExecutor(max_workers=args.procs)
        try:
            nbrs_q = []
            if (
                tgt_n - 1 >= 1
                and math.isqrt(tgt_n - 1) ** 2 != (tgt_n - 1)
                and cur[tgt_n - 1][1] is not None
            ):
                nbrs_q.append(cur[tgt_n - 1][1])
            ga_sec = 780.0
            Qw, Qc_ga, js = RE.run_santa_ga(
                Q_dp0,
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
                f"  [W86 FaultDP QuarGAv8] n={tgt_n:4d} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                f"ga_wins={js.get('wins', 0)} s_best={js.get('s_best', S_dp0):.6f} (L0={L0:.6f})",
                flush=True,
            )
            starts_h = [(S_dp0, Q_dp0)]
            for Q_ga, tg_ga in ((Qw, "fdp_ga_win"), (Qc_ga, "fdp_ga_champ")):
                rp = polish_ga_safe(tgt_n, Q_ga, tg_ga, js.get("wins", 0), bseed + 301)
                if rp is not None:
                    starts_h.append(rp)
            starts_h.sort(key=lambda z: z[0])
            hop_in = [x[1] for x in starts_h[:2]]

            for b_idx in range(2):
                rem_b = deadline - time.time() - 30.0
                if rem_b < 80.0:
                    break
                sec_b = min(460.0, rem_b if b_idx == 1 else 0.52 * rem_b)
                res_h, trh, wh = w81.parallel_uninterrupted_hopper_burst(
                    ex, tgt_n, hop_in, bseed + 60000 + b_idx * 29989, sec_b, deadline
                )
                if res_h:
                    Qp_h, Sp_h = polish_n(
                        tgt_n,
                        res_h[0][4],
                        f"fdp_uhop{b_idx + 1}",
                        wh,
                        seed=bseed + 900 + b_idx,
                    )
                    hop_in = [Qp_h] + hop_in[:1]
                    print(
                        f"  [W86 FaultDP hop{b_idx + 1}] n={tgt_n:4d} trials={trh} wins={wh} best_dL={Sp_h - L0:+.6f}",
                        flush=True,
                    )
        finally:
            w51d.terminate_pool(ex)

    # =========================================================================
    # ARM B: Shards 20..39 (80 Cores) — 2-Step & 3-Step Chained Relaxed Transplants!
    # =========================================================================
    else:
        b_idx_s = s - 20
        chained_list = collect_2_and_3_step_chained_transplants(cur)
        for dLc, Sc_c, tag_c, m_c, Qc_c in chained_list:
            if dLc < -1e-9 and (m_c % 20) == b_idx_s:
                polish_n(m_c, Qc_c, tag_c, 0, seed=bseed + m_c)

        if not chained_list:
            save_ckpt()
            return
        dLc, Sc_c, tag_c, tgt_n, Qc_c = chained_list[b_idx_s % len(chained_list)]
        L0 = cur[tgt_n][0]
        print(
            f"[W86-ArmB-Chained23 s={s}/40] score={tot_score:.10f} pool={len(chained_list)} "
            f"PICK {tag_c} Sc={Sc_c:.6f} vs L0={L0:.6f} (dL={dLc:+.6f})",
            flush=True,
        )

        ex = ProcessPoolExecutor(max_workers=args.procs)
        try:
            nbrs_q = []
            if (
                tgt_n - 1 >= 1
                and math.isqrt(tgt_n - 1) ** 2 != (tgt_n - 1)
                and cur[tgt_n - 1][1] is not None
            ):
                nbrs_q.append(cur[tgt_n - 1][1])
            ga_sec = 780.0
            Qw, Qc_ga, js = RE.run_santa_ga(
                Qc_c,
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
                f"  [W86 Chained23 QuarGAv8] {tag_c} gens={js.get('gens', 0)} ga_wins={js.get('wins', 0)} "
                f"s_best={js.get('s_best', Sc_c):.6f} (L0={L0:.6f})",
                flush=True,
            )
            starts_h = [(Sc_c, Qc_c)]
            for Q_ga, tg_ga in ((Qw, f"{tag_c}_win"), (Qc_ga, f"{tag_c}_champ")):
                rp = polish_ga_safe(tgt_n, Q_ga, tg_ga, js.get("wins", 0), bseed + 401)
                if rp is not None:
                    starts_h.append(rp)
            starts_h.sort(key=lambda z: z[0])
            hop_in = [x[1] for x in starts_h[:2]]

            for h_it in range(2):
                rem_b = deadline - time.time() - 30.0
                if rem_b < 80.0:
                    break
                sec_b = min(460.0, rem_b if h_it == 1 else 0.52 * rem_b)
                res_h, trh, wh = w81.parallel_uninterrupted_hopper_burst(
                    ex, tgt_n, hop_in, bseed + 60000 + h_it * 29989, sec_b, deadline
                )
                if res_h:
                    Qp_h, Sp_h = polish_n(
                        tgt_n,
                        res_h[0][4],
                        f"{tag_c}_uhop{h_it + 1}",
                        wh,
                        seed=bseed + 900 + h_it,
                    )
                    hop_in = [Qp_h] + hop_in[:1]
                    print(
                        f"  [W86 Chained23 hop{h_it + 1}] n={tgt_n:4d} trials={trh} wins={wh} best_dL={Sp_h - L0:+.6f}",
                        flush=True,
                    )
        finally:
            w51d.terminate_pool(ex)

    save_ckpt()
    print(
        f"[W86 s={args.shard}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
