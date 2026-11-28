#!/usr/bin/env python3
"""
Wave 85 — Full-30-Minute 1-Puzzle-Per-Shard Bi-Axis Generalized Relaxed Two-Band Transplant Cascade
+ Deepening of W83 Breakthroughs (`904, 544, 759, 903`) with `polish_ga_safe` & `UnlockedHopper` (40 Shards, 160 Cores).

Why Wave 85 Has Huge Expected Value:
  - In Wave 83 Arm C (`12` shards, only ~14m/puzzle), Generalized Relaxed Two-Band Transplant + `Compactor`
    + Quarantined `santa_ga` v8 (`polish_ga_safe`) + `UnlockedHopper` broke 3 puzzles (`n=544 -0.003906`,
    `n=759 -0.001916`, `n=875 -0.000048`), while 25+ other transplants landed at `dL = +0.000028 .. +0.0023`
    (`815->758 +0.000028`, `760->705 +0.000246`, `934->873 +0.000280`, `461->418 +0.000333`, `602->553 +0.000441`,
    `997->934 +0.000611`, `871->812 +0.000758`, `649->598 +0.000792`, `932->871 +0.000932`, `931->870 +0.000952`,
    `419->378 +0.001649`, `550->503 +0.001906`, etc.) or got 0 seconds of GA/Hopper!
  - Furthermore, our newly improved `cur[544]` (`23.795127`), `cur[759]` (`27.968045`), and `cur[904]` (`30.552432`)
    unlock brand-new second-step chained transplants (`544 -> 497`, `759 -> 704`, `904 -> 843`)!
  - Wave 85 also tests BOTH axis orders (`axis 1 -> 0` AND `axis 0 -> 1`) and `max_size_ptp <= 2`, `tol_ptp = 0.08`,
    and gives EVERY top target a FULL 30.7-minute dedicated shard (`820s` GA + `920s` `UnlockedHopper`)!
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


def find_cut_biaxis_wide(
    P: np.ndarray, axis: int, tol_body: float = 4.5e-3, tol_ptp: float = 0.08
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

    for max_size_ptp in (0, 1, 2):
        best = None
        for y in np.unique(np.round(P[body == grid_body, axis] + 0.5, 4)):
            if y < 2.2 or y > S - 2.2:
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
                best = (
                    dist,
                    float(y),
                    th,
                    np.where(body == bar_pick)[0],
                    tol_body,
                    tol_ptp,
                )
        if best is not None:
            return best
    return None


def change_length_wide(P: np.ndarray, axis: int, add: bool, gap: float = 2e-4):
    P = E.to_origin(P)
    cut = find_cut_biaxis_wide(P, axis)
    if cut is None:
        return None
    _, y, th, bar, tol_body, tol_ptp = cut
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


def collect_biaxis_relaxed_transplants(cur: dict[int, tuple[float, np.ndarray]]):
    cands = []
    for n in range(95, 1001):
        if n not in cur or cur[n][1] is None:
            continue
        P0 = cur[n][1]
        if np.all(np.abs(w83.fold_rad(P0[:, 2])) < 1e-4):
            continue
        for up in (False, True):
            for ax_first in (1, 0):
                a = change_length_wide(P0, ax_first, up)
                if a is None:
                    continue
                b = change_length_wide(a, 1 - ax_first, up)
                if b is None:
                    continue
                Q = RE.normalize_to_origin(b)
                m = len(Q)
                if not (1 <= m <= 1000) or m not in cur or cur[m][1] is None:
                    continue
                S, mg = w83.fast_side_and_min_gap(Q)
                diff = S - cur[m][0]
                if mg > -0.05 and diff < 0.028:
                    cands.append((diff, n, m, up, ax_first, Q))
    cands.sort(key=lambda z: z[0])
    # Keep best donor per `(src_n, m, up)`
    seen = set()
    out = []
    for item in cands:
        key = (item[1], item[2], item[3])
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", required=True)
    ap.add_argument("--win-glob", action="append", default=[])
    ap.add_argument("--frontier-json", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-sec", type=int, default=1840)
    ap.add_argument("--seed-off", type=int, default=6250000)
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
                f"  [W85 WIN!!] n={n:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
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
    bseed = args.seed_off + s * 13007

    # =========================================================================
    # Shards 0..3: Deepen Fresh W83 Breakthroughs (`904`, `544`, `759`) & W83B `903` (`+0.000376`)!
    # =========================================================================
    if s < 4:
        deep_targets = [904, 544, 759, 903]
        n = deep_targets[s]
        L0, P0 = cur[n]
        print(
            f"[W85-Deepen s={s}/40] score={tot_score:.10f} n={n} L0={L0:.8f}",
            flush=True,
        )
        ex = ProcessPoolExecutor(max_workers=args.procs)
        try:
            if n == 903:
                raw_cands, strict_nbrs = w83.build_ribbon_candidates_for_target(
                    cur, 903, [(965, "down"), (843, "up"), (904, "del1")]
                )
                healed = []
                futs = [
                    ex.submit(w83.heal_raw_packing_job, (tg, Qc, bseed + j))
                    for j, (tg, Qc) in enumerate(raw_cands)
                ]
                try:
                    for f in as_completed(futs, timeout=55.0):
                        tg, Sh, Qh = f.result()
                        if Qh is not None and math.isfinite(Sh):
                            healed.append((Sh, Qh))
                except TimeoutError:
                    w51d.terminate_pool(ex)
                    ex = ProcessPoolExecutor(max_workers=args.procs)
                healed.sort(key=lambda z: z[0])
                P_in = healed[0][1] if healed else P0
                nbrs = list(strict_nbrs) + [cur[902][1]] + [x[1] for x in healed[1:3]]
            else:
                # Start directly from our fresh W83 record `cur[n]` + subbox/nm1 donors to push deeper!
                P_in = P0
                nbrs = (
                    [cur[n - 1][1]]
                    if (n - 1 in cur and cur[n - 1][1] is not None)
                    else []
                )
                for _, _, _, P_str, _, _ in w83.extract_subboxes_for_target(
                    cur, n, max_cands=2
                ):
                    nbrs.insert(0, P_str)

            # Burst 1: 620s `UnlockedHopper` directly on `P_in`!
            res_b1, tr1, w1 = w81.parallel_uninterrupted_hopper_burst(
                ex, n, [P_in], bseed + 10000, 620.0, deadline
            )
            starts_ga = [P_in]
            if res_b1:
                Qp1, Sp1 = polish_n(n, res_b1[0][4], "deep_uhop1", w1, seed=bseed + 111)
                starts_ga = [Qp1]
                print(
                    f"  [W85 Deep hop1] n={n} trials={tr1} wins={w1} dL={Sp1 - L0:+.6f}",
                    flush=True,
                )

            Qw, Qc_ga, js = RE.run_santa_ga(
                starts_ga[0],
                nbr_packings=nbrs,
                seed=bseed + 4444,
                sec=620.0,
                islands=6,
                pop=14,
                offspring=28,
                steps=125,
                threads=args.procs,
                timeout_s=710.0,
            )
            hop2_in = list(starts_ga)
            for Q_ga, tg_ga in ((Qw, "deep_ga_win"), (Qc_ga, "deep_ga_champ")):
                rp = polish_ga_safe(n, Q_ga, tg_ga, js.get("wins", 0), bseed + 301)
                if rp is not None:
                    hop2_in.insert(0, rp[1])

            rem_b2 = deadline - time.time() - 30.0
            if rem_b2 >= 80.0:
                res_b2, tr2, w2 = w81.parallel_uninterrupted_hopper_burst(
                    ex, n, hop2_in[:2], bseed + 50000, rem_b2, deadline
                )
                if res_b2:
                    Qp2, Sp2 = polish_n(
                        n, res_b2[0][4], "deep_uhop2", w2, seed=bseed + 222
                    )
                    print(
                        f"  [W85 Deep hop2] n={n} trials={tr2} wins={w2} dL={Sp2 - L0:+.6f}",
                        flush=True,
                    )
        finally:
            w51d.terminate_pool(ex)

    # =========================================================================
    # Shards 4..39 (36 Shards = 144 Cores): 1-Puzzle-Per-Shard Bi-Axis Relaxed Two-Band Cascade!
    # =========================================================================
    else:
        all_cands = collect_biaxis_relaxed_transplants(cur)
        # Every shard compacts its own 1/36 slice FIRST to catch any instant retilt wins across ALL candidates,
        # AND we ALSO compact top 90 candidates (~8s total!) so all 36 shards agree on the exact top 36 distinct `tgt_n`!
        my_fast_slice = all_cands[(s - 4) :: 36]
        for _, src_n, tgt_n, up, axf, Q_raw in my_fast_slice:
            try:
                Qc, Sc, ov = E.Compactor(Q_raw).compact()
                if ov <= 2e-9 and Sc < cur[tgt_n][0] - 1e-9:
                    polish_n(
                        tgt_n,
                        RE.normalize_to_origin(Qc),
                        f"fast_tx_{src_n}_a{axf}",
                        0,
                        seed=bseed + tgt_n,
                    )
            except Exception:
                pass

        ranked_by_tgt: dict[
            int, tuple[float, float, int, int, bool, int, np.ndarray]
        ] = {}
        for diff, src_n, tgt_n, up, axf, Q_raw in all_cands[:110]:
            try:
                Qc, Sc, ov = E.Compactor(Q_raw).compact()
                if ov <= 2e-9:
                    Qc = RE.normalize_to_origin(Qc)
                    dL = float(Sc) - cur[tgt_n][0]
                    if dL < -1e-9 and (tgt_n % 36) == (s - 4):
                        Qc, Sc = polish_n(
                            tgt_n, Qc, f"top_tx_{src_n}_a{axf}", 0, seed=bseed + tgt_n
                        )
                        dL = float(Sc) - cur[tgt_n][0]
                    prev = ranked_by_tgt.get(tgt_n)
                    if prev is None or dL < prev[0]:
                        ranked_by_tgt[tgt_n] = (
                            dL,
                            float(Sc),
                            src_n,
                            tgt_n,
                            up,
                            axf,
                            Qc,
                        )
            except Exception:
                pass

        ordered = sorted(ranked_by_tgt.values(), key=lambda z: z[0])
        if not ordered:
            save_ckpt()
            return
        pick = ordered[(s - 4) % len(ordered)]
        dL, Sc, src_n, tgt_n, up, axf, Qc = pick
        L0 = cur[tgt_n][0]
        print(
            f"[W85-BiAxisRelaxed1Puz s={s}/40] score={tot_score:.10f} PICK {src_n}->{tgt_n} "
            f"(up={int(up)}, ax={axf}) Sc={Sc:.6f} vs L0={L0:.6f} (dL={dL:+.6f}) pool={len(ordered)}",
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
            ga_sec = 800.0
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
                f"  [W85 QuarGAv8] {src_n}->{tgt_n} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                f"ga_wins={js.get('wins', 0)} s_best={js.get('s_best', Sc):.6f} (L0={L0:.6f})",
                flush=True,
            )

            starts_h = [(Sc, Qc)]
            for Q_ga, tg_ga in (
                (Qw, f"w85_{src_n}_win"),
                (Qc_ga, f"w85_{src_n}_champ"),
            ):
                rp = polish_ga_safe(tgt_n, Q_ga, tg_ga, js.get("wins", 0), bseed + 401)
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
                        f"w85_{src_n}_uhop{b_idx + 1}",
                        wh,
                        seed=bseed + 900 + b_idx,
                    )
                    hop_in = [Qp_h] + hop_in[:1]
                    print(
                        f"  [W85 hop{b_idx + 1}] {src_n}->{tgt_n} trials={trh} wins={wh} best_dL={Sp_h - L0:+.6f}",
                        flush=True,
                    )
        finally:
            w51d.terminate_pool(ex)

    save_ckpt()
    print(
        f"[W85 s={args.shard}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
