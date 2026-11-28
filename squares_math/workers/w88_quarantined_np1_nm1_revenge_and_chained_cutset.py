#!/usr/bin/env python3
"""
Wave 88 — Quarantined `n+1`/`n+2` Large-Trust LP & `n-1`/`n-2` Unscaled Hole-Squeeze Revenge (`polish_ga_safe`
+ `CutsetUnlockedHopper` + `LNS-FQHop`) + W86 Sub-0.00044 2-Step Chained Cascades & Fresh `816->759->704` Cascades!

Why Wave 88 Has Enormous Expected Gain:
  1. Arm A (`Shards 0..23` = `12` Top-Gap Puzzles x `2` Quarantined Modes: `DOWN_NP1_CAVITY` & `UP_NM1_QUARANTINE`):
     - In Wave 81 (`w81`), `DOWN_NP1_CAVITY` (`w79a` Large-Trust Fixed-Angle LP + Dual-Wall Teleport) discovered
       ultra-tight distinct-basin cavities (`n=234 lt1_227 +0.00035`, `n=401 lt1_4 +0.00255`, `n=495 lt1_161 +0.00300`,
       `n=981 lt1_618 +0.00386`, `n=692 lt1_642 +0.00410`, `n=914 +0.00652`, `n=491 +0.00727`, etc.), BUT `w81` ran
       BEFORE `polish_ga_safe` was invented (silently dropping `santa_ga` v8 wins whenever `14s` `fq_quench` timed out!)
       AND suffered from `UnlockedHopper`'s `loose >= 10` weld-lock skip bug!
     - Wave 88 Arm A re-runs those exact Quarantined `DOWN_NP1_CAVITY` and `UP_NM1_QUARANTINE` basins with ALL FOUR
       breakthroughs active: `CutsetUnlockedHopper` (`joint_opening` cutset + `force_unlock=True`) + 4-Core `LNS-FQHop`
       (`band_angles` / `reseed_band` / `cutset_twist`) + `Quarantined santa_ga v8` (`polish_ga_safe`)!
  2. Arm B (`Shards 24..39` = `16` Shards):
     - Attacks W86's sub-`0.00044` 2-step chained transplants where old `UnlockedHopper` weld-locked (`n=652` at
       `+0.000010` with `wins=0`!, `n=705 +0.000189`, `n=811 +0.000232`, `n=812 +0.000346`, `n=549 +0.000348`,
       `n=874 +0.000418`, `n=870 +0.000421`, `n=701 +0.000422`, `n=814 +0.000425`, `n=813 +0.000438`) PLUS the
       brand-new downward cascades unlocked by W86's `-0.001834` breakthrough on `n=816` (`816->759`, `816->759->704`,
       `759->704->651`, `544->497`, `544->497->452`, `904->843`)!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed, TimeoutError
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

import bidir_transfer_w70 as btr
import kink_polish_and_strip_lifts_w76 as kps
import rust_engines as RE
import sq_engine as E
import w5b_2d_faultdp_gadgetq as f2d
import w32a_fresh_basin_fast_hopper as w32a
import w51d_two_stage_del1_widehopper as w51d
import w51r_residual_contact_continuation as w51r
import w53h_nakajima_reharden_and_softinsert as w53h
import w73a_exhaustive_nearband_lp_compactor_hopper as w73a
import w78a_unscaled_hole_squeeze_basin_invasion_gav8 as w78a
import w79a_large_trust_fixed_lp_dualwall_unlock_gav8 as w79a
import w83_gav8_raw_rescue_and_ribbon_splicer as w83
import w85_full30m_relaxed_twoband_and_chained_cascade as w85
import w87_cutset_unlocked_lns_fqhop_and_deep_cascade as w87

# 12 Highest-Expected-Value Quarantined `n+1`/`n-1` Basin-Invasion Targets (Shards 0..23 = 12 x 2 modes!)
ARM_A_TARGETS_12 = [
    234,  # lt1_227 = +0.00035 (pot_dS = 11.98e-4!)
    367,  # pot_dS = 7.29e-4, cur[368] til=168 vs 90!
    491,  # lt1_487 = +0.00727, pot_dS = 6.84e-4, d_m1=+0.0398!
    738,  # pot_dS = 5.88e-4, cur[739] til=222 vs 120!
    456,  # pot_dS = 5.83e-4!
    401,  # lt1_4   = +0.00255 (dA = 75.09, 20^2+1)!
    495,  # lt1_161 = +0.00300 (dA = 8.00)!
    981,  # lt1_618 = +0.00386 (dA = 6.88)!
    692,  # lt1_642 = +0.00410 (dA = 10.22)!
    962,  # pot_dS = 4.39e-4!
    914,  # lt1_630 = +0.00652, pot_dS = 4.18e-4!
    730,  # pot_dS = 4.87e-4!
]

# 16 Chained 1-Step & 2-Step Relaxed Transplant Specs `(src_n, mid_n_or_None, tgt_n, label)` for Shards 24..39!
ARM_B_CHAIN_SPECS: list[tuple[int, int | None, int, str]] = [
    (760, 705, 652, "ch2_760_705_652_10um"),
    (816, None, 759, "fresh_816_759"),
    (816, 759, 704, "fresh_ch2_816_759_704"),
    (759, 704, 651, "fresh_ch2_759_704_651"),
    (544, None, 497, "fresh_544_497"),
    (544, 497, 452, "fresh_ch2_544_497_452"),
    (904, None, 843, "fresh_904_843"),
    (817, 760, 705, "ch2_817_760_705_189um"),
    (931, 870, 811, "ch2_931_870_811_232um"),
    (932, 871, 812, "ch2_932_871_812_346um"),
    (649, 598, 549, "ch2_649_598_549_348um"),
    (998, 935, 874, "ch2_998_935_874_418um"),
    (994, 931, 870, "ch2_994_931_870_421um"),
    (813, 756, 701, "ch2_813_756_701_422um"),
    (934, 873, 814, "ch2_934_873_814_425um"),
    (933, 872, 813, "ch2_933_872_813_438um"),
]


def build_exact_chain_candidate(
    cur: dict[int, tuple[float, np.ndarray]], src_n: int, mid_n: int | None, tgt_n: int
) -> tuple[float, np.ndarray] | None:
    """Build a 1-step (`src_n -> tgt_n`) or `Compactor`-interleaved 2-step (`src_n -> mid_n -> tgt_n`)
    relaxed two-band candidate across both axis orders `(1->0, 0->1)`.
    """
    if src_n not in cur or cur[src_n][1] is None:
        return None
    P_src = cur[src_n][1]
    best = None

    if mid_n is None:
        up = src_n < tgt_n
        for axf in (1, 0):
            a = w85.change_length_wide(P_src, axf, up)
            b = w85.change_length_wide(a, 1 - axf, up) if a is not None else None
            if b is None or len(b) != tgt_n:
                continue
            Qr = RE.normalize_to_origin(b)
            Sr, mg = w83.fast_side_and_min_gap(Qr)
            if mg <= -0.06 or Sr - cur[tgt_n][0] >= 0.040:
                continue
            try:
                Qc, Sc, ov = E.Compactor(Qr).compact()
                if ov <= 2e-9:
                    Qc = RE.normalize_to_origin(Qc)
                    if best is None or Sc < best[0]:
                        best = (float(Sc), Qc)
            except Exception:
                pass
        return best

    up1 = src_n < mid_n
    up2 = mid_n < tgt_n
    for ax1 in (1, 0):
        a1 = w85.change_length_wide(P_src, ax1, up1)
        b1 = w85.change_length_wide(a1, 1 - ax1, up1) if a1 is not None else None
        if b1 is None or len(b1) != mid_n:
            continue
        Q1r = RE.normalize_to_origin(b1)
        _, mg1 = w83.fast_side_and_min_gap(Q1r)
        if mg1 <= -0.06:
            continue
        try:
            Qc1, _, ov1 = E.Compactor(Q1r).compact()
            if ov1 > 2e-9:
                continue
            Qc1 = RE.normalize_to_origin(Qc1)
        except Exception:
            continue
        for ax2 in (1, 0):
            a2 = w85.change_length_wide(Qc1, ax2, up2)
            b2 = w85.change_length_wide(a2, 1 - ax2, up2) if a2 is not None else None
            if b2 is None or len(b2) != tgt_n:
                continue
            Q2r = RE.normalize_to_origin(b2)
            S2r, mg2 = w83.fast_side_and_min_gap(Q2r)
            if mg2 <= -0.06 or S2r - cur[tgt_n][0] >= 0.040:
                continue
            try:
                Qc2, Sc2, ov2 = E.Compactor(Q2r).compact()
                if ov2 <= 2e-9:
                    Qc2 = RE.normalize_to_origin(Qc2)
                    if best is None or Sc2 < best[0]:
                        best = (float(Sc2), Qc2)
            except Exception:
                pass
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", required=True)
    ap.add_argument("--win-glob", action="append", default=[])
    ap.add_argument("--frontier-json", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-sec", type=int, default=1840)
    ap.add_argument("--seed-off", type=int, default=6550000)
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
                f"  [W88 WIN!!] n={n:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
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
    bseed = args.seed_off + s * 16127

    # =========================================================================
    # Arm A (Shards 0..23): Quarantined `DOWN_NP1_CAVITY` (even) & `UP_NM1_QUARANTINE` (odd)!
    # =========================================================================
    if s < 24:
        n = ARM_A_TARGETS_12[(s // 2) % len(ARM_A_TARGETS_12)]
        arm_mode = "DOWN_NP1_CAVITY" if (s % 2 == 0) else "UP_NM1_QUARANTINE"
        L0, P0 = cur[n]
        print(
            f"[W88-ArmA s={s}/40 {arm_mode}] score={tot_score:.10f} n={n} L0={L0:.8f}",
            flush=True,
        )

        if arm_mode == "DOWN_NP1_CAVITY":
            P1 = RE.normalize_to_origin(cur[n + 1][1])
            h1 = 0.5 * (np.abs(np.cos(P1[:, 2])) + np.abs(np.sin(P1[:, 2])))
            sx1, sy1, _, _ = w79a.spans_xy(P1)
            edge_ids = np.flatnonzero(
                (P1[:, 0] - h1 < 0.02)
                | (sx1 - (P1[:, 0] + h1) < 0.02)
                | (P1[:, 1] - h1 < 0.02)
                | (sy1 - (P1[:, 1] + h1) < 0.02)
            ).tolist()
            d_nn = cKDTree(P1[:, :2]).query(P1[:, :2], k=min(5, len(P1)))[0]
            void_ids = np.argsort(-d_nn[:, 1:].mean(axis=1))[:16].tolist()
            nb_ids = w73a.select_nearband_indices(P1, max_cands=80)
            cand_1 = list(dict.fromkeys(void_ids + edge_ids[:40] + nb_ids))[:96]
            jobs_lt = [
                (P1, (idx,), f"lt1_{idx}", bseed + 10 + i)
                for i, idx in enumerate(cand_1)
            ]
            if (
                n + 2 <= 1000
                and cur[n + 2][1] is not None
                and cur[n + 2][0] - L0 < 0.045
            ):
                P2 = RE.normalize_to_origin(cur[n + 2][1])
                for i, (u, v) in enumerate(
                    w79a.gen_orthogonal_del2_pairs(P2, max_pairs=24, seed=bseed + 301)
                ):
                    jobs_lt.append((P2, (u, v), f"lt2_{u}_{v}", bseed + 500 + i))

            cavs = []
            ex_scr = ProcessPoolExecutor(max_workers=args.procs)
            try:
                futs = [
                    ex_scr.submit(w79a.eval_large_trust_cavity_job, jb)
                    for jb in jobs_lt
                ]
                try:
                    for f in as_completed(futs, timeout=58.0):
                        tg, Sc, Qc = f.result()
                        if Qc is not None and math.isfinite(Sc):
                            ad = w53h.topology_angle_dist(Qc, P0)
                            if Sc < cur[n][0] - 1e-9:
                                Qc, Sc = polish_n(
                                    n, Qc, f"scr_{tg}", 0, seed=bseed + 19
                                )
                            if ad >= 0.05 or Sc < L0 + 0.005:
                                cavs.append((Sc, ad, tg, Qc))
                except TimeoutError:
                    pass
            finally:
                w51d.terminate_pool(ex_scr)

            cavs.sort(key=lambda z: z[0])
            distinct_cavs = []
            for Sc, ad, tg, Qc in cavs:
                if all(
                    w53h.topology_angle_dist(Qc, prev[3]) >= 0.04
                    for prev in distinct_cavs
                ):
                    distinct_cavs.append((Sc, ad, tg, Qc))
                if len(distinct_cavs) >= 3:
                    break
            if not distinct_cavs:
                distinct_cavs = [(L0, 0.0, "own_fb", P0)]

            print(
                f"  [W88 DOWN screen] n={n:4d} top_cavs={[(tg, round(Sc - L0, 5), round(ad, 2)) for Sc, ad, tg, _ in distinct_cavs]}",
                flush=True,
            )

            ex = ProcessPoolExecutor(max_workers=args.procs)
            try:
                starts_h1 = [c[3] for c in distinct_cavs[:2]]
                res_h1, tr1, w1 = w87.parallel_cutset_hopper_burst(
                    ex, n, starts_h1, bseed + 10000, 420.0, deadline
                )
                q_pool = []
                for Sh, wh, _, uwh, Qh in res_h1[:2]:
                    if Sh < cur[n][0] + 0.0025:
                        Qh, Sh = polish_n(
                            n, Qh, f"down_cuthop1_w{int(uwh)}", wh, seed=bseed + 101
                        )
                    q_pool.append((Sh, Qh))
                for Sc, _, _, Qc in distinct_cavs:
                    q_pool.append((Sc, Qc))
                q_pool.sort(key=lambda z: z[0])
                print(
                    f"  [W88 DOWN CutHop1] n={n:4d} trials={tr1} wins={w1} best_dL={q_pool[0][0] - L0:+.6f}",
                    flush=True,
                )

                # Stage 2: 360s 4-Core LNS + Cutset `fq quench` on quarantined cavity!
                res_lns, pr_l, w_l = w87.parallel_lns_fqhop_burst(
                    ex,
                    [x[1] for x in q_pool[:2]],
                    cur[n + 1][1],
                    bseed + 30000,
                    360.0,
                    deadline,
                )
                if res_lns:
                    Qp_l, Sp_l = polish_n(
                        n, res_lns[0][3], "down_lnsfq", w_l, seed=bseed + 202
                    )
                    q_pool.append((Sp_l, Qp_l))
                    q_pool.sort(key=lambda z: z[0])
                    print(
                        f"  [W88 DOWN LNS-FQHop] n={n:4d} props={pr_l} wins={w_l} best_dL={Sp_l - L0:+.6f}",
                        flush=True,
                    )

                # Stage 3: 520s Quarantined `santa_ga` v8 WITH `polish_ga_safe`!
                ga_sec = min(520.0, max(140.0, 0.58 * (deadline - time.time())))
                Qw, Qc_ga, js = RE.run_santa_ga(
                    q_pool[0][1],
                    nbr_packings=[x[1] for x in q_pool[1:4]],
                    seed=bseed + 4444,
                    sec=ga_sec,
                    islands=6,
                    pop=14,
                    offspring=28,
                    steps=125,
                    threads=args.procs,
                    timeout_s=ga_sec + 90.0,
                )
                print(
                    f"  [W88 DOWN QuarGAv8] n={n:4d} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                    f"ga_wins={js.get('wins', 0)} s_best={js.get('s_best', L0):.6f} (L0={L0:.6f})",
                    flush=True,
                )
                post_starts = [q_pool[0]]
                for Q_ga, tg_ga in ((Qw, "down_gawin"), (Qc_ga, "down_gachamp")):
                    rp = polish_ga_safe(n, Q_ga, tg_ga, js.get("wins", 0), bseed + 303)
                    if rp is not None:
                        post_starts.append(rp)
                post_starts.sort(key=lambda z: z[0])

                rem_fin = deadline - time.time() - 32.0
                if rem_fin >= 70.0:
                    res_h2, tr2, w2 = w87.parallel_cutset_hopper_burst(
                        ex,
                        n,
                        [x[1] for x in post_starts[:2]],
                        bseed + 70000,
                        rem_fin,
                        deadline,
                    )
                    if res_h2:
                        Qp2, Sp2 = polish_n(
                            n, res_h2[0][4], "down_cuthop2", w2, seed=bseed + 404
                        )
                        print(
                            f"  [W88 DOWN CutHop2] n={n:4d} trials={tr2} wins={w2} best_dL={Sp2 - L0:+.6f}",
                            flush=True,
                        )
            finally:
                w51d.terminate_pool(ex)

        else:
            # `UP_NM1_QUARANTINE`: Quarantined Upward `cur[n-1] -> n` & `cur[n-2] -> n` with `polish_ga_safe`!
            Pm1 = cur[n - 1][1]
            ins_cands = btr.insert_holes_candidates(
                Pm1, P_n_own=P0, seed=bseed + 19, n_holes=4, n_target=2
            )
            ex = ProcessPoolExecutor(max_workers=args.procs)
            try:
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
                                    n, Qi, f"up_ins_{tg}", 0, seed=bseed + 51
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
                    for _, P_cp in w78a.center_preserving_frame_peels(
                        cur[n_big][1], n - 1
                    )[:2]:
                        nbr_up.append(P_cp)

                ga_sec = 720.0
                Qw, Qc_ga, js = RE.run_santa_ga(
                    P_up_in,
                    nbr_packings=nbr_up[:4],
                    seed=bseed + 5555,
                    sec=ga_sec,
                    islands=6,
                    pop=14,
                    offspring=28,
                    steps=125,
                    threads=args.procs,
                    timeout_s=ga_sec + 95.0,
                )
                print(
                    f"  [W88 UP QuarGAv8] n={n:4d} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                    f"ga_wins={js.get('wins', 0)} s_best={js.get('s_best', L0):.6f} (L0={L0:.6f})",
                    flush=True,
                )
                up_pool = [(RE.side_exact(x[1]), x[1]) for x in healed_up[:2]]
                for Q_ga, tg_ga in ((Qw, "up_gawin"), (Qc_ga, "up_gachamp")):
                    rp = polish_ga_safe(n, Q_ga, tg_ga, js.get("wins", 0), bseed + 601)
                    if rp is not None:
                        up_pool.append(rp)
                if not up_pool:
                    up_pool = [(L0, P0)]
                up_pool.sort(key=lambda z: z[0])

                # Stage 2: 420s `CutsetUnlockedHopper` on best quarantined upward packing!
                res_h1, tr1, w1 = w87.parallel_cutset_hopper_burst(
                    ex, n, [x[1] for x in up_pool[:2]], bseed + 40000, 420.0, deadline
                )
                if res_h1:
                    Qp1, Sp1 = polish_n(
                        n, res_h1[0][4], "up_cuthop1", w1, seed=bseed + 701
                    )
                    up_pool.insert(0, (Sp1, Qp1))
                    print(
                        f"  [W88 UP CutHop1] n={n:4d} trials={tr1} wins={w1} best_dL={Sp1 - L0:+.6f}",
                        flush=True,
                    )

                # Stage 3: Remaining ~380s 4-Core LNS + Cutset `fq quench` finisher!
                rem_lns = deadline - time.time() - 32.0
                if rem_lns >= 70.0:
                    res_lns, pr_l, w_l = w87.parallel_lns_fqhop_burst(
                        ex,
                        [x[1] for x in up_pool[:2]],
                        cur[n + 1][1],
                        bseed + 80000,
                        rem_lns,
                        deadline,
                    )
                    if res_lns:
                        Qp2, Sp2 = polish_n(
                            n, res_lns[0][3], "up_lnsfq", w_l, seed=bseed + 801
                        )
                        print(
                            f"  [W88 UP LNS-FQHop] n={n:4d} props={pr_l} wins={w_l} best_dL={Sp2 - L0:+.6f}",
                            flush=True,
                        )
            finally:
                w51d.terminate_pool(ex)

    # =========================================================================
    # Arm B (Shards 24..39): W86 Sub-0.00044 Chained 2-Step Transplants + Fresh `816->759->704` Cascades!
    # =========================================================================
    else:
        src_n, mid_n, tgt_n, label = ARM_B_CHAIN_SPECS[
            (s - 24) % len(ARM_B_CHAIN_SPECS)
        ]
        L0, P0 = cur[tgt_n]
        ch = build_exact_chain_candidate(cur, src_n, mid_n, tgt_n)
        if ch is None:
            tx_fb = w87.best_relaxed_transplant_for_target(cur, tgt_n)
            ch = (tx_fb[0], tx_fb[2]) if tx_fb is not None else (L0, P0)
        Sc, Qc = ch
        if Sc < L0 - 1e-9:
            Qc, Sc = polish_n(tgt_n, Qc, f"instant_{label}", 0, seed=bseed + 13)
        print(
            f"[W88-ArmB s={s}/40 {label}] score={tot_score:.10f} n={tgt_n} Sc={Sc:.6f} vs L0={L0:.6f} (dL={Sc - L0:+.6f})",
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
            ga_sec = 600.0
            Qw, Qc_ga, js = RE.run_santa_ga(
                Qc,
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
                f"  [W88 Chain QuarGAv8] {label} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                f"ga_wins={js.get('wins', 0)} s_best={js.get('s_best', Sc):.6f} (L0={L0:.6f})",
                flush=True,
            )
            pool_b = [(Sc, Qc)]
            for Q_ga, tg_ga in ((Qw, f"{label}_gawin"), (Qc_ga, f"{label}_gachamp")):
                rp = polish_ga_safe(tgt_n, Q_ga, tg_ga, js.get("wins", 0), bseed + 401)
                if rp is not None:
                    pool_b.append(rp)
            pool_b.sort(key=lambda z: z[0])

            # Stage 2 (520s): `CutsetUnlockedHopper` (unwelds exact bottleneck struts that locked `652` at `+10um`!)
            res_h1, tr1, w1 = w87.parallel_cutset_hopper_burst(
                ex, tgt_n, [x[1] for x in pool_b[:2]], bseed + 50000, 520.0, deadline
            )
            if res_h1:
                Qp1, Sp1 = polish_n(
                    tgt_n, res_h1[0][4], f"{label}_cuthop1", w1, seed=bseed + 501
                )
                pool_b.insert(0, (Sp1, Qp1))
                print(
                    f"  [W88 Chain CutHop1] {label} n={tgt_n} trials={tr1} wins={w1} best_dL={Sp1 - L0:+.6f}",
                    flush=True,
                )

            # Stage 3 (~400s): 4-Core LNS (`band_angles`/`reseed_band`/`cutset_twist`) + `fq quench`!
            rem_lns = deadline - time.time() - 32.0
            if rem_lns >= 70.0:
                P_np1 = (
                    cur[tgt_n + 1][1]
                    if (tgt_n + 1 <= 1000 and cur[tgt_n + 1][1] is not None)
                    else None
                )
                res_lns, pr_l, w_l = w87.parallel_lns_fqhop_burst(
                    ex,
                    [x[1] for x in pool_b[:2]],
                    P_np1,
                    bseed + 80000,
                    rem_lns,
                    deadline,
                )
                if res_lns:
                    Qp2, Sp2 = polish_n(
                        tgt_n, res_lns[0][3], f"{label}_lnsfq", w_l, seed=bseed + 601
                    )
                    print(
                        f"  [W88 Chain LNS-FQHop] {label} n={tgt_n} props={pr_l} wins={w_l} best_dL={Sp2 - L0:+.6f}",
                        flush=True,
                    )
        finally:
            w51d.terminate_pool(ex)

    save_ckpt()
    print(
        f"[W88 s={args.shard}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
