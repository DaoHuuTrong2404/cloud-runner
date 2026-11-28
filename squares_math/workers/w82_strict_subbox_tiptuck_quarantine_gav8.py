#!/usr/bin/env python3
"""Wave 82 (`w82_strict_subbox_tiptuck_quarantine_gav8.py`):
160-Core (`40` Shards x `2` Puzzles = `80` Proven `1..4`-Miss Same-`D` Sub-Box Tip-Tuck Targets!)
Zero-Melt Pure-SAT Tip-Tuck + Unscaled `P_strict` (`m = n - miss`) Hole-Squeeze + Quarantined `santa_ga` v8!

Targets the massive unmined goldmine discovered by `verify_w82_proven_subbox_targets.py`:
  - Across `R40`, **115 proven leaderboard-gap puzzles** possess a larger same-`D` packing `cur[src_n]`
    (`src_n = (K + dk)^2 + D`, `sub_L = L_src - dk < L_tgt`) where **`tgt_n - 1` or `tgt_n - 2` squares
    are ALREADY 100% strictly inside `[ox, ox + sub_L]^2` with ZERO overlap**, and the remaining `1..2`
    tip squares protrude by only `0.0676 .. 0.24` units:
      * `685 <- 738`: `684/685` strict inside `26.673041` (`-0.01075` below `cur[685]`!), `prot = 0.0676`!
      * `904 <- 965`: `903/904` strict inside `30.546252` (`-0.01664` below `cur[904]`!), `prot = 0.1637`!
      * `401 <- 530`: `400/401` strict inside `20.524612` (`-0.00837` below `cur[401]`!), `prot = 0.1622`!
      * `785 <- 842`: `784/785` strict inside `28.503133` (`-0.00609` below `cur[785]`!), `prot = 0.2075`!
      * `730 <- 785` (`miss=1, prot=0.1825`) & `730 <- 842` (`miss=2, prot=0.2385, pot=-0.00849`)!
      * `577 <- 626` (`miss=1, prot=0.2208, pot=-0.01019`), `786 <- 843` (`miss=1, prot=0.1561`)!
      * `849 <- 908` (`miss=1, pot=-0.02623`), `540 <- 636` (`miss=1/2, pot=-0.02418`), `736 <- 791` (`miss=1`)!
  - Previously `lpeel` ran `harden reharden (r0=0.14)` on all `n` squares (melting the intact crystal!)
    and mixed `cur[n]` into `santa_ga` (wiping out the new basin via replica exchange!).
  - Here:
    1) Clamps ONLY the `1..4` protruding tip squares inward (`0` soft-disk melt on the intact `n - miss`
       crystal!) and heals with pure `fq quench --pit 450` + Large-Trust Fixed-Angle LP;
    2) Passes BOTH the healed tip-tuck (`m == n`) AND the 100% overlap-free `P_strict` (`m = n - miss`)
       into **Quarantined `santa_ga` v8 (`ZERO cur[n]` contamination!)** + **`UnlockedHopper`**!
"""

import argparse
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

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

import kink_polish_and_strip_lifts_w76 as kps
import rust_engines as RE
import w5b_2d_faultdp_gadgetq as f2d
import w32a_fresh_basin_fast_hopper as w32a
import w51d_two_stage_del1_widehopper as w51d
import w51r_residual_contact_continuation as w51r
import w79a_large_trust_fixed_lp_dualwall_unlock_gav8 as w79a
import w81_unlocked_hopper_quarantined_basin_killshot as w81


def discover_subbox_tiptuck_targets(cur, front_L, max_targets=80):
    """Discover and rank all proven gap puzzles with `1..4`-miss same-`D` sub-box donors!"""
    by_tgt = {}
    all_crops_for_tgt = {}

    for src_n in range(25, 1001):
        K_src = math.isqrt(src_n)
        if K_src * K_src == src_n or cur[src_n][1] is None:
            continue
        L_src = cur[src_n][0]
        if L_src - K_src >= 0.999:
            continue
        P_src = RE.normalize_to_origin(cur[src_n][1])
        h_src = 0.5 * (np.abs(np.cos(P_src[:, 2])) + np.abs(np.sin(P_src[:, 2])))
        D_src = src_n - K_src * K_src
        xlo, xhi = P_src[:, 0] - h_src, P_src[:, 0] + h_src
        ylo, yhi = P_src[:, 1] - h_src, P_src[:, 1] + h_src

        for dk in (1, 2, 3):
            K_tgt = K_src - dk
            if K_tgt < 12 or D_src >= 2 * K_tgt + 1:
                continue
            tgt_n = K_tgt * K_tgt + D_src
            if cur[tgt_n][1] is None:
                continue
            L_tgt = cur[tgt_n][0]
            gl = L_tgt - front_L.get(tgt_n, L_tgt)
            sub_L = L_src - dk
            pot_gain = L_tgt - sub_L
            if gl < 2e-5 or pot_gain < 0.0005:
                continue

            best_crop_this_src = None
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
                            crop_key = (miss, mprot - 0.35 * pot_gain)
                            crop_rec = (
                                crop_key,
                                src_n,
                                float(ox),
                                float(oy),
                                float(sub_L),
                                int(miss),
                                float(mprot),
                                float(pot_gain),
                            )
                            if (
                                best_crop_this_src is None
                                or crop_key < best_crop_this_src[0]
                            ):
                                best_crop_this_src = crop_rec

            if best_crop_this_src is not None:
                _, s_n, ox_b, oy_b, sL_b, ms_b, mp_b, pg_b = best_crop_this_src
                all_crops_for_tgt.setdefault(tgt_n, []).append(
                    (ms_b, mp_b, -pg_b, s_n, ox_b, oy_b, sL_b)
                )
                mult = (
                    1.85
                    if (ms_b == 1 and mp_b < 0.19)
                    else (1.55 if ms_b == 1 else (1.25 if ms_b == 2 else 1.0))
                )
                sc = (gl / math.sqrt(tgt_n)) * mult
                if tgt_n not in by_tgt or (ms_b, -sc) < (
                    by_tgt[tgt_n][1],
                    -by_tgt[tgt_n][0],
                ):
                    by_tgt[tgt_n] = (sc, ms_b, tgt_n)

    for tn in all_crops_for_tgt:
        all_crops_for_tgt[tn].sort()

    ranked_tgts = [x[2] for x in sorted(by_tgt.values(), key=lambda z: -z[0])]
    return ranked_tgts[:max_targets], all_crops_for_tgt


def build_tiptuck_candidates_for_crop(P_src_raw, tgt_n, ox, oy, sub_L, L_tgt):
    """Extract BOTH:
    - `P_strict` (`m = tgt_n - miss` overlap-free strictly-inside sub-box crystal!),
    - `P_unclamped` (`m = tgt_n` verbatim legal subset of `P_src` at side `sub_L + mprot`),
    - `clamped_variants` (`m = tgt_n` with ONLY the `1..4` protruding tip squares clamped inward!).
    """
    P_src = RE.normalize_to_origin(P_src_raw)
    h = 0.5 * (np.abs(np.cos(P_src[:, 2])) + np.abs(np.sin(P_src[:, 2])))
    xlo, xhi = P_src[:, 0] - h, P_src[:, 0] + h
    ylo, yhi = P_src[:, 1] - h, P_src[:, 1] + h
    over = np.maximum.reduce(
        [
            ox - xlo,
            xhi - (ox + sub_L),
            oy - ylo,
            yhi - (oy + sub_L),
            np.zeros(len(P_src)),
        ]
    )
    order = np.argsort(over, kind="stable")
    strict_mask = over <= 1e-6
    strict_idx = np.flatnonzero(strict_mask)
    if len(strict_idx) >= tgt_n:
        strict_idx = order[: tgt_n - 1]
    elif tgt_n - len(strict_idx) > 4:
        strict_idx = order[: tgt_n - 4]

    P_strict = P_src[strict_idx].copy()
    P_strict[:, 0] -= ox
    P_strict[:, 1] -= oy
    P_strict = RE.normalize_to_origin(P_strict)

    keep_n = order[:tgt_n]
    P_unclamped = P_src[keep_n].copy()
    P_unclamped[:, 0] -= ox
    P_unclamped[:, 1] -= oy
    P_unclamped = RE.normalize_to_origin(P_unclamped)

    tip_local = np.flatnonzero(over[keep_n] > 1e-6)
    clamped = []
    for bi, L_box in enumerate(
        (
            sub_L + 0.0012,
            0.5 * (sub_L + L_tgt),
            max(sub_L + 0.0005, L_tgt - 2.5e-4),
        )
    ):
        for zero_tip_ang in (False, True):
            Q = P_src[keep_n].copy()
            Q[:, 0] -= ox
            Q[:, 1] -= oy
            for li in tip_local:
                if zero_tip_ang:
                    Q[li, 2] = 0.0
                hi = 0.5 * (abs(math.cos(Q[li, 2])) + abs(math.sin(Q[li, 2])))
                Q[li, 0] = min(max(Q[li, 0], hi + 1e-4), L_box - hi - 1e-4)
                Q[li, 1] = min(max(Q[li, 1], hi + 1e-4), L_box - hi - 1e-4)
            clamped.append((f"tuck_b{bi}_z{int(zero_tip_ang)}", L_box, Q))
    return P_strict, P_unclamped, clamped


def eval_tiptuck_heal_job(job):
    """Zero-melt pure `fq` L-BFGS quench + Large-Trust Fixed-Angle LP (plus gentle micro-soft fallback)
    so the intact `tgt_n - miss` crystal is NOT scrambled by soft-disk melting!
    """
    tag, L_box, L_tgt, Q_cand, seed = job
    best_S = math.inf
    best_Q = None
    try:
        # Path 1: Pure `fq quench` (ZERO soft-disk rounding -> preserves crystal contacts!)
        rq1 = RE.run_fq_quench_args(
            Q_cand,
            [
                "--seed",
                str(int(seed) + 5),
                "--loosen",
                "1.0008",
                "--outer",
                "48",
                "--pit",
                "450",
                "--flip-top",
                "20",
                "--finish",
                "--stag-w",
                "0",
                "--deadline",
                "10.5",
            ],
            s_ref=L_box,
            timeout_s=13.5,
        )
        if rq1 is not None:
            S_lp, Q_lp = w79a.iter_fixed_angle_lp_compact(
                rq1[1], rounds=6, trust=0.25, seed=int(seed) + 17
            )
            if S_lp < rq1[0]:
                best_S, best_Q = float(S_lp), Q_lp
            else:
                best_S, best_Q = float(rq1[0]), rq1[1]

        # Path 2: Gentle micro-rounding (`r0=0.055`, NOT `0.14`!) if Path 1 didn't beat L_tgt
        if best_S >= L_tgt - 1e-9:
            rq2 = RE.run_fq_quench_args(
                Q_cand,
                [
                    "--seed",
                    str(int(seed) + 29),
                    "--round-r0",
                    "0.055",
                    "--round-steps",
                    "8",
                    "--round-press",
                    "--round-press-outer",
                    "4",
                    "--loosen",
                    "1.0022",
                    "--outer",
                    "44",
                    "--pit",
                    "340",
                    "--flip-top",
                    "18",
                    "--finish",
                    "--stag-w",
                    "0",
                    "--deadline",
                    "10.5",
                ],
                s_ref=L_tgt,
                timeout_s=13.5,
            )
            if rq2 is not None and rq2[0] < best_S:
                S_lp2, Q_lp2 = w79a.iter_fixed_angle_lp_compact(
                    rq2[1], rounds=5, trust=0.24, seed=int(seed) + 41
                )
                if S_lp2 < rq2[0]:
                    best_S, best_Q = float(S_lp2), Q_lp2
                else:
                    best_S, best_Q = float(rq2[0]), rq2[1]
    except Exception:
        pass
    return tag, best_S, best_Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", required=True)
    ap.add_argument("--win-glob", action="append", default=[])
    ap.add_argument("--frontier-json", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-sec", type=int, default=1840)
    ap.add_argument("--seed-off", type=int, default=5950000)
    ap.add_argument("--out-npz", required=True)
    args = ap.parse_args()

    t0 = time.time()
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

    top80_tgts, crops_map = discover_subbox_tiptuck_targets(
        cur, front_L, max_targets=2 * args.num_shards
    )
    my_two = top80_tgts[args.shard :: args.num_shards]

    print(
        f"[W82-StrictSubboxTipTuck s={args.shard}/{args.num_shards}] score={tot_score:.10f} "
        f"TARGETS={my_two} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    deadline = t0 + args.budget_sec
    wins = {}
    tot_ds = 0.0

    def save_ckpt():
        pl = {}
        for kn, (Lf, xf, yf, tf) in sorted(wins.items()):
            pl[f"L_{kn}"] = np.array([Lf], dtype=np.float64)
            pl[f"x_{kn}"] = np.asarray(xf, dtype=np.float64)
            pl[f"y_{kn}"] = np.asarray(yf, dtype=np.float64)
            pl[f"t_{kn}"] = np.asarray(tf, dtype=np.float64)
        np.savez_compressed(args.out_npz, **pl)

    def record_win_n(n_w, Q_cand, S_cand, src_tag, w_cnt):
        nonlocal tot_ds
        L_ref = wins[n_w][0] if n_w in wins else cur[n_w][0]
        if S_cand >= L_ref - 1e-9:
            return
        ok, Lf, xf, yf, tf = f2d.stabilize_decimal(n_w, Q_cand)
        if ok and Lf < L_ref - 1e-9:
            ds = (Lf - L_ref) / math.sqrt(n_w)
            tot_ds += ds
            wins[n_w] = (float(Lf), xf, yf, tf)
            cur[n_w] = (float(Lf), np.column_stack([xf, yf, tf]))
            print(
                f"  [W82 SUBBOX-TIPTUCK WIN!!] n={n_w:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
                flush=True,
            )
            save_ckpt()

    ex = ProcessPoolExecutor(max_workers=args.procs)
    try:
        for pi, n in enumerate(my_two):
            rem_all = deadline - time.time()
            if rem_all < 140.0:
                break
            puz_b = (rem_all - 15.0) / max(1, len(my_two) - pi)
            puz_dl = time.time() + puz_b
            bseed = args.seed_off + args.shard * 11003 + pi * 1999

            L0 = cur[n][0]
            crops = crops_map.get(n, [])[:2]
            if not crops:
                continue

            def polish_n(Q_in, tag, w_cnt=0):
                p_dl = min(deadline - 8.0, time.time() + 90.0)
                Qp, Sp = w51d.deep_contact_polish(
                    n, Q_in, p_dl, slp_sec=40.0, fq_sec=24
                )
                Sk, Qk = kps.kink_contact_lp_polish(
                    Qp, rounds=40, seed=bseed + 173, max_seconds=12.0
                )
                if Sk < Sp:
                    Qp, Sp = Qk, Sk
                record_win_n(n, Qp, Sp, tag, w_cnt)
                return Qp, Sp

            strict_nbrs = []
            unclamped_legals = []
            heal_jobs = []
            for ci, (ms_b, mp_b, neg_pg, src_n, ox_b, oy_b, sL_b) in enumerate(crops):
                P_st, P_unc, cl_list = build_tiptuck_candidates_for_crop(
                    cur[src_n][1], n, ox_b, oy_b, sL_b, L0
                )
                strict_nbrs.append(P_st)
                unclamped_legals.append((RE.side_exact(P_unc), f"unc_{src_n}", P_unc))
                for kj, (ctg, L_bx, Qc) in enumerate(cl_list):
                    heal_jobs.append(
                        (
                            f"s{src_n}_m{ms_b}_{ctg}",
                            L_bx,
                            L0,
                            Qc,
                            bseed + ci * 100 + kj * 13,
                        )
                    )

            # Stage 1 (~45s): Zero-Melt Pure-SAT Tip-Tuck Healing!
            healed = []
            futs = [ex.submit(eval_tiptuck_heal_job, jb) for jb in heal_jobs]
            try:
                for f in as_completed(futs, timeout=58.0):
                    tg, Sh, Qh = f.result()
                    if Qh is not None and math.isfinite(Sh):
                        if Sh < cur[n][0] - 1e-9:
                            Qh, Sh = polish_n(Qh, tg, 0)
                        healed.append((Sh, tg, Qh))
            except TimeoutError:
                w51d.terminate_pool(ex)
                ex = ProcessPoolExecutor(max_workers=args.procs)

            healed.sort(key=lambda z: z[0])
            unclamped_legals.sort(key=lambda z: z[0])

            # Pick Quarantined `--in` (`ZERO cur[n]` contamination!):
            # Best healed sub-box if available, else verbatim legal `P_unclamped` subset of `cur[src_n]`!
            if healed:
                S_qin, tg_qin, P_qin = healed[0]
            else:
                S_qin, tg_qin, P_qin = unclamped_legals[0]

            # Pass `P_strict` (`m = n - miss < n`) FIRST in `nbrs` so `santa_ga` v8 executes its
            # 36-candidate Unscaled Hole-Squeeze + 44-step `bisection_squeeze_one` directly on `P_strict`!
            nbrs_q = list(strict_nbrs)
            for _, _, Qh in healed[1:3]:
                nbrs_q.append(Qh)

            print(
                f"  [W82 stage1] n={n:4d} crops={[(c[3], c[0], round(c[1], 4)) for c in crops]} "
                f"healed={len(healed)}/{len(heal_jobs)} qin={tg_qin}({S_qin - L0:+.5f})",
                flush=True,
            )

            # Stage 2 (~500s): QUARANTINED `santa_ga` v8 (`ZERO cur[n]`!)
            rem_puz = max(150.0, puz_dl - time.time())
            ga_sec = min(520.0 if pi == 0 else 440.0, max(130.0, 0.58 * rem_puz))
            Qw, Qc_ga, js = RE.run_santa_ga(
                P_qin,
                nbr_packings=nbrs_q,
                seed=bseed + 3333,
                sec=ga_sec,
                islands=6,
                pop=14,
                offspring=28,
                steps=125,
                threads=args.procs,
                timeout_s=ga_sec + 90.0,
            )
            print(
                f"  [W82 QuarGAv8] n={n:4d} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                f"ga_wins={js.get('wins', 0)} s_in={js.get('s_start', S_qin):.6f} -> s_best={js.get('s_best', S_qin):.6f} (L0={L0:.6f})",
                flush=True,
            )

            hop_starts = []
            for Q_ga, t_ga in ((Qw, "sub_qgav8_win"), (Qc_ga, "sub_qgav8_champ")):
                if Q_ga is not None:
                    rq = RE.run_fq_quench_args(
                        Q_ga,
                        [
                            "--loosen",
                            "1.0005",
                            "--outer",
                            "28",
                            "--pit",
                            "420",
                            "--finish",
                            "--stag-w",
                            "0",
                            "--rmin",
                            "1e-12",
                            "--deadline",
                            "11.0",
                        ],
                        timeout_s=14.0,
                    )
                    if rq is not None:
                        Qp_g, Sp_g = polish_n(rq[1], t_ga, js.get("wins", 0))
                        hop_starts.append((Sp_g, Qp_g))
            for Sh, _, Qh in healed[:2]:
                hop_starts.append((Sh, Qh))
            hop_starts.sort(key=lambda z: z[0])
            starts_h = [x[1] for x in hop_starts[:2]] if hop_starts else [P_qin]

            # Stage 3 (~320s): Uninterrupted `UnlockedHopper` Burst (`2x stock + 2x wide`)!
            rem_h = min(deadline - time.time() - 25.0, puz_dl - time.time() - 15.0)
            if rem_h >= 80.0:
                res_h, trh, wh = w81.parallel_uninterrupted_hopper_burst(
                    ex, n, starts_h, bseed + 70000, rem_h, deadline
                )
                if res_h:
                    Qp_h, Sp_h = polish_n(res_h[0][4], "sub_uhop_fin", wh)
                    print(
                        f"  [W82 done] n={n:4d} hop_trials={trh} hop_wins={wh} best_dL={Sp_h - L0:+.6f}",
                        flush=True,
                    )
    finally:
        w51d.terminate_pool(ex)

    save_ckpt()
    print(
        f"[W82 s={args.shard}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
