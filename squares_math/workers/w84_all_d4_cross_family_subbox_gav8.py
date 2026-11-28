#!/usr/bin/env python3
"""
Wave 84 — Full-30-Minute 1-Puzzle-Per-Shard D4 Cross-Family & Deep Sub-Box Tip-Tuck + `polish_ga_safe`
(40 Shards = 160 Cores).

Mathematical Discovery Exploited in Wave 84:
  - By `(K_s - dk + f)^2 = (K_s^2 + 2*K_s*f + f^2) - (K_s^2 - K_t^2) - 2*dk*f`, a sub-box of `cur[src_n]`
    with fractional excess `f ~ 0.6..0.98` naturally holds `D_tgt = D_src - round(2*dk*f) != D_src` squares
    across `dk = 1..12` and all 4 D4 reflections `(fx, fy) in {0, 1}^2`!
  - Wave 82 only searched `D_tgt == D_src`, `dk <= 3`, `fx = fy = 0`, AND split each shard across 2 puzzles
    (only ~14m/puzzle) without `polish_ga_safe`.
  - Wave 84 scans ALL `(src_n, tgt_n)` pairs across all 4 D4 corners and fractional offsets, ranks the top
    40 `1..2`-miss cross-D & high-upside sub-box gap targets (`365<-790`, `920<-982`, `805<-923`, `450<-586`,
    `199<-489`, `758<-933`, `759<-934`, `367<-584`, `456<-546`, `506<-651`, `591<-693`, `682<-907`, plus any
    remaining `1`-miss titans `730`, `785`, `401`, `530`, `491`, `577`), and gives EACH target a FULL 30-min
    dedicated 4-core shard (`800s` Quarantined `santa_ga` v8 + `polish_ga_safe` + `920s` `UnlockedHopper`)!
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
import w81_unlocked_hopper_quarantined_basin_killshot as w81
import w82_strict_subbox_tiptuck_quarantine_gav8 as w82


def apply_d4_flip(P_raw: np.ndarray, fx: bool, fy: bool) -> np.ndarray:
    P = RE.normalize_to_origin(P_raw)
    S = RE.side_exact(P)
    if fx:
        P[:, 0] = S - P[:, 0]
        P[:, 2] = -P[:, 2]
    if fy:
        P[:, 1] = S - P[:, 1]
        P[:, 2] = -P[:, 2]
    return RE.normalize_to_origin(P)


def discover_all_d4_cross_and_deep_subboxes(
    cur: dict[int, tuple[float, np.ndarray]],
    front_L: dict[int, float],
    max_targets: int = 40,
):
    """Fast O(N log N) D4-equivariant all-pairs sub-box scanner covering BOTH Cross-D (`D_src != D_tgt`
    or `dk >= 4`, weighted 1.45x since untouched in Wave 82!) and top remaining `1`-miss Same-D targets!
    """
    cur_L_arr = np.zeros(1001, dtype=np.float64)
    for i in range(1, 1001):
        cur_L_arr[i] = cur[i][0] if (i in cur and cur[i][1] is not None) else float(i)

    crops_by_tgt: dict[int, list[tuple]] = {}
    score_by_tgt: dict[int, tuple[float, int, int]] = {}
    offsets = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)

    for src_n in range(50, 1001):
        if src_n not in cur or cur[src_n][1] is None:
            continue
        K_src = math.isqrt(src_n)
        if K_src * K_src == src_n:
            continue
        D_src = src_n - K_src * K_src
        P_base = RE.normalize_to_origin(cur[src_n][1])
        L_src = RE.side_exact(P_base)
        h = 0.5 * (np.abs(np.cos(P_base[:, 2])) + np.abs(np.sin(P_base[:, 2])))
        xlo0, xhi0 = P_base[:, 0] - h, P_base[:, 0] + h
        ylo0, yhi0 = P_base[:, 1] - h, P_base[:, 1] + h

        best_per_tgt_this_src: dict[int, tuple] = {}
        for fx in (False, True):
            xl = (L_src - xhi0) if fx else xlo0
            xh = (L_src - xlo0) if fx else xhi0
            for fy in (False, True):
                yl = (L_src - yhi0) if fy else ylo0
                yh = (L_src - ylo0) if fy else yhi0
                for ox in offsets:
                    if ox >= L_src - 5.0:
                        continue
                    # Allow tiny <= 0.14 protrusion on the low side too via `xl >= ox - 0.14`?
                    # Strict low side `xl >= ox - 1e-6` guarantees 0 protrusion on 2 walls!
                    mx = xl >= ox - 1e-6
                    for oy in offsets:
                        if oy >= L_src - 5.0:
                            continue
                        m = mx & (yl >= oy - 1e-6)
                        cnt = int(m.sum())
                        if cnt < 30:
                            continue
                        s_req = np.sort(np.maximum(xh[m] - ox, yh[m] - oy))
                        for miss in (1, 2):
                            tns = np.arange(miss + 1, cnt + 1)
                            strict_L = s_req[: cnt - miss]
                            prot = s_req[miss:] - cur_L_arr[tns]
                            pot = cur_L_arr[tns] - strict_L
                            hit = np.where(
                                (pot > 0.0012) & (prot > -1e-6) & (prot < 0.195)
                            )[0]
                            for ii in hit:
                                tn = int(tns[ii])
                                gl = float(cur_L_arr[tn]) - front_L.get(
                                    tn, float(cur_L_arr[tn])
                                )
                                if gl < 4e-5:
                                    continue
                                pr = float(prot[ii])
                                pg = float(pot[ii])
                                sL = float(strict_L[ii]) + 1e-5
                                ck = (miss, pr - 0.35 * pg)
                                prev = best_per_tgt_this_src.get(tn)
                                if prev is None or ck < prev[0]:
                                    best_per_tgt_this_src[tn] = (
                                        ck,
                                        miss,
                                        pr,
                                        pg,
                                        src_n,
                                        fx,
                                        fy,
                                        float(ox),
                                        float(oy),
                                        sL,
                                        gl,
                                    )

        for tn, (
            _,
            ms_b,
            pr_b,
            pg_b,
            sn,
            fx_b,
            fy_b,
            ox_b,
            oy_b,
            sL_b,
            gl_b,
        ) in best_per_tgt_this_src.items():
            K_t = math.isqrt(tn)
            D_t = tn - K_t * K_t
            is_novel = (D_t != D_src) or ((K_src - K_t) >= 4) or fx_b or fy_b
            crops_by_tgt.setdefault(tn, []).append(
                (ms_b, pr_b, -pg_b, sn, fx_b, fy_b, ox_b, oy_b, sL_b, is_novel)
            )
            mult = (
                1.95 if (ms_b == 1 and pr_b < 0.14) else (1.55 if ms_b == 1 else 1.20)
            )
            if is_novel:
                mult *= 1.40
            sc = (gl_b / math.sqrt(tn)) * mult
            if tn not in score_by_tgt or sc > score_by_tgt[tn][0]:
                score_by_tgt[tn] = (sc, ms_b, tn)

    for tn in crops_by_tgt:
        crops_by_tgt[tn].sort()

    ranked = [x[2] for x in sorted(score_by_tgt.values(), key=lambda z: -z[0])]
    return ranked[:max_targets], crops_by_tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", required=True)
    ap.add_argument("--win-glob", action="append", default=[])
    ap.add_argument("--frontier-json", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-sec", type=int, default=1840)
    ap.add_argument("--seed-off", type=int, default=6150000)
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

    top40_tgts, crops_map = discover_all_d4_cross_and_deep_subboxes(
        cur, front_L, max_targets=args.num_shards
    )
    if not top40_tgts:
        return
    n = top40_tgts[args.shard % len(top40_tgts)]
    L0 = cur[n][0]
    bseed = args.seed_off + args.shard * 12007

    crops = crops_map.get(n, [])[:3]
    print(
        f"[W84-D4CrossSubbox1Puz s={args.shard}/{args.num_shards}] score={tot_score:.10f} "
        f"TARGET n={n} L0={L0:.8f} crops={[(c[3], c[0], round(c[1], 4), int(c[9])) for c in crops]} ({time.time() - t0:.1f}s)",
        flush=True,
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

    def record_win_n(Q_cand: np.ndarray, S_cand: float, src_tag: str, w_cnt: int):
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
                f"  [W84 D4-SUBBOX WIN!!] n={n:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
                flush=True,
            )
            save_ckpt()

    def polish_n(Q_in: np.ndarray, tag: str, w_cnt: int = 0, seed: int = 777):
        p_dl = min(deadline - 6.0, time.time() + 95.0)
        Qp, Sp = w51d.deep_contact_polish(n, Q_in, p_dl, slp_sec=40.0, fq_sec=24)
        Sk, Qk = kps.kink_contact_lp_polish(Qp, rounds=40, seed=seed, max_seconds=12.0)
        if Sk < Sp:
            Qp, Sp = Qk, Sk
        record_win_n(Qp, Sp, tag, w_cnt)
        return Qp, Sp

    def polish_ga_safe(Q_ga: np.ndarray | None, tag: str, w_cnt: int, seed: int):
        if Q_ga is None:
            return None
        Qp_raw, Sp_raw = polish_n(Q_ga, tag + "_raw", w_cnt, seed=seed)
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
            Qp_q, Sp_q = polish_n(rq[1], tag + "_fqq", w_cnt, seed=seed + 17)
            if Sp_q < Sp_raw:
                return Sp_q, Qp_q
        return Sp_raw, Qp_raw

    strict_nbrs = []
    unclamped_legals = []
    heal_jobs = []
    for ci, (ms_b, pr_b, neg_pg, src_n, fx_b, fy_b, ox_b, oy_b, sL_b, _) in enumerate(
        crops
    ):
        P_oriented = apply_d4_flip(cur[src_n][1], fx_b, fy_b)
        P_st, P_unc, cl_list = w82.build_tiptuck_candidates_for_crop(
            P_oriented, n, ox_b, oy_b, sL_b, L0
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
                    bseed + 31 + ci * 101 + kj * 17,
                )
            )

    ex = ProcessPoolExecutor(max_workers=args.procs)
    try:
        healed = []
        futs = [ex.submit(w82.eval_tiptuck_heal_job, jb) for jb in heal_jobs]
        try:
            for f in as_completed(futs, timeout=52.0):
                tg_h, Sh, Qh = f.result()
                if Qh is not None and math.isfinite(Sh):
                    if Sh < cur[n][0] - 1e-9:
                        Qh, Sh = polish_n(Qh, f"st1_{tg_h}", 0, seed=bseed + 173)
                    healed.append((Sh, tg_h, Qh))
        except TimeoutError:
            w51d.terminate_pool(ex)
            ex = ProcessPoolExecutor(max_workers=args.procs)

        healed.sort(key=lambda z: z[0])
        unclamped_legals.sort(key=lambda z: z[0])
        if healed:
            S_qin, tg_qin, P_qin = healed[0]
        elif unclamped_legals:
            S_qin, tg_qin, P_qin = unclamped_legals[0]
        else:
            S_qin, tg_qin, P_qin = L0, "own_fb", cur[n][1]

        nbrs_q = list(strict_nbrs)
        for _, _, Qh in healed[1:3]:
            nbrs_q.append(Qh)

        print(
            f"  [W84 stage1] n={n:4d} healed={len(healed)}/{len(heal_jobs)} qin={tg_qin}({S_qin - L0:+.5f})",
            flush=True,
        )

        # Full 800s Quarantined `santa_ga` v8 (`ZERO cur[n]` contamination!)
        ga_sec = 800.0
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
            f"  [W84 QuarGAv8] n={n:4d} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
            f"ga_wins={js.get('wins', 0)} s_in={js.get('s_start', S_qin):.6f} -> s_best={js.get('s_best', S_qin):.6f} (L0={L0:.6f})",
            flush=True,
        )

        hop_starts = []
        for Q_ga, t_ga in ((Qw, "d4sub_win"), (Qc_ga, "d4sub_champ")):
            rp = polish_ga_safe(Q_ga, t_ga, js.get("wins", 0), bseed + 501)
            if rp is not None:
                hop_starts.append(rp)
        for Sh, _, Qh in healed[:2]:
            hop_starts.append((Sh, Qh))
        hop_starts.sort(key=lambda z: z[0])
        starts_h = [x[1] for x in hop_starts[:2]] if hop_starts else [P_qin]

        # Two full uninterrupted ~440s `UnlockedHopper` bursts (~880s total)!
        for b_idx in range(2):
            rem_b = deadline - time.time() - 30.0
            if rem_b < 80.0:
                break
            sec_b = min(460.0, rem_b if b_idx == 1 else 0.52 * rem_b)
            res_h, trh, wh = w81.parallel_uninterrupted_hopper_burst(
                ex, n, starts_h, bseed + 60000 + b_idx * 29989, sec_b, deadline
            )
            if res_h:
                Qp_h, Sp_h = polish_n(
                    res_h[0][4], f"d4sub_uhop{b_idx + 1}", wh, seed=bseed + 900 + b_idx
                )
                starts_h = [Qp_h] + starts_h[:1]
                print(
                    f"  [W84 hop{b_idx + 1}] n={n:4d} trials={trh} wins={wh} best_dL={Sp_h - L0:+.6f}",
                    flush=True,
                )
    finally:
        w51d.terminate_pool(ex)

    save_ckpt()
    print(
        f"[W84 s={args.shard}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
