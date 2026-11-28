#!/usr/bin/env python3
"""Wave 81 (`w81_unlocked_hopper_quarantined_basin_killshot.py`):
160-Core (`40` Shards = `20` Targets x `2` Dedicated Shards!)
Weld-Unlocked Uninterrupted `560s` Hopper (`UnlockedHopper`) + Quarantined New-Basin `santa_ga` v8 Killshot!

Fixes the TWO exact root causes uncovered in `sq_engine.py` lines 1378-1409 & `W78A`/`W79A` logs:
  1. `UnlockedHopper(E.Hopper)` fixes Weld-Lock (`size[body] <= 2 == False` -> `H.applicable() == False`):
     On clean diamond/block/two-band cavities (`n=234 lt1_227 +0.00035`, `n=904 lt1_738 +0.00203`,
     `n=401 lt1_4 +0.00255`, `n=495 lt1_161 +0.00300`, `n=981 +0.00386`, `n=692 +0.00410`), every
     remaining square belonged to a welded crystal body of `size > 12`, so stock `Hopper` had `loose = []`
     and exited after 0 trials! `UnlockedHopper` unlocks tilted/upright seam squares + Voronoi hole-border
     squares as `singles` in `Compactor` and runs uninterrupted `560s` trajectories (`2x stock + 2x wide`)!
  2. Darwinian Quarantine in `santa_ga` v8 (`ZERO cur[n] contamination!`):
     Previously, passing `cur[n]` (`L0`) alongside a `+0.00035..+0.0040` new-basin cavity `Q_cav` caused
     `cur[n]` to wipe out `Q_cav`'s islands via replica exchange by generation 12. Here:
       - Even shards (`2*k`): Quarantine `cur[n+1]`/`cur[n+2]` Large-Trust LP cavities (`cav_0, cav_1, cav_2`)!
       - Odd shards (`2*k + 1`): Quarantine Upward `cur[n-1] -> n` & `cur[n-2] -> n` Unscaled Hole-Squeeze!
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

# Top-20 empirically verified ultra-tight distinct-basin targets from W79A scan + top gaps!
KILLSHOT_20 = [
    234,  # W79A lt1_227 = +0.00035 (dA=1.59) & cur[233] d_m1=+0.0447!
    904,  # W79A lt1_738 = +0.00203 (dA=4.22) & cur[903] d_m1=+0.0297!
    401,  # W79A lt1_4   = +0.00255 (dA=75.09, 20^2+1)!
    495,  # W79A lt1_161 = +0.00300 (dA=8.00)!
    981,  # W79A lt1_618 = +0.00386 (dA=6.88)!
    692,  # W79A lt1_642 = +0.00410 (dA=10.22)!
    759,  # W79A lt1_427 = +0.00559 (dA=13.67)!
    746,  # W79A lt1_223 = +0.00598 (dA=3.07)!
    849,  # W79A lt1_54  = +0.00629 (dA=8.48)!
    914,  # W79A lt1_630 = +0.00652 (dA=39.19)!
    602,  # W79A lt1_566 = +0.00659 (dA=15.92)!
    378,  # W79A lt1_279 = +0.00710 (dA=2.94)!
    491,  # W79A lt1_487 = +0.00727 (dA=21.79) & cur[490] d_m1=+0.0398!
    977,  # W79A lt1_977 = +0.00765 (dA=5.54)!
    698,  # W79A lt1_698 = +0.00790 (dA=9.54)!
    418,  # W79A lt1_234 = +0.00797 (dA=2.43)!
    540,  # W79A lt1_93  = +0.00836 (dA=25.82)!
    864,  # W79A lt1_284 = +0.00892 (dA=10.35)!
    367,  # cur[368] til=168 vs til=90 & cur[366]!
    738,  # cur[739] til=222 vs til=120 & cur[737] d_m1=+0.0342!
]


def select_unlocked_singles(P_in):
    """Select active seam, cavity-border, and small-body squares so `Hopper` NEVER weld-locks on
    clean diamond/block/two-band cavities!
    """
    P = E.to_origin(P_in)
    n = len(P)
    max_s = min(140, max(36, int(n * 0.34)))
    body, _, _, size = E.find_bodies(P, 1e-3)
    core = size[body] <= 3

    tilts = E.fold(P[:, 2])
    seam = np.zeros(n, dtype=bool)
    pairs = E.neighbour_pairs(np.ascontiguousarray(P), 1.68)
    for u, v in pairs:
        if abs(tilts[u] - tilts[v]) > 0.012:
            seam[u] = True
            seam[v] = True
    # 1-hop expansion around seam so first bar/grid row can re-pack
    seam1 = seam.copy()
    for u, v in E.neighbour_pairs(np.ascontiguousarray(P), 1.48):
        if seam[u] or core[u]:
            seam1[v] = True
        if seam[v] or core[v]:
            seam1[u] = True

    k_nn = min(5, n)
    d_nn = (
        cKDTree(P[:, :2]).query(P[:, :2], k=k_nn)[0][:, 1:].mean(axis=1)
        if k_nn > 1
        else np.ones(n)
    )
    void_cnt = max(14, n // 10)
    void_idx = np.argsort(-d_nn)[:void_cnt]
    void_mask = np.zeros(n, dtype=bool)
    void_mask[void_idx] = True
    for u, v in pairs:
        if void_mask[u]:
            seam1[v] = True
        if void_mask[v]:
            seam1[u] = True

    prio = (
        void_mask.astype(np.float64) * 4.0
        + core.astype(np.float64) * 3.0
        + seam.astype(np.float64) * 2.0
        + seam1.astype(np.float64) * 1.0
        + 0.1 * d_nn
    )
    cand = np.where(void_mask | core | seam | seam1)[0]
    if len(cand) < min(24, n):
        cand = np.argsort(-prio)[: min(max_s, n)]
    elif len(cand) > max_s:
        cand = cand[np.argsort(-prio[cand])[:max_s]]
    return np.sort(cand).astype(np.int64), d_nn


class UnlockedHopper(E.Hopper):
    """Weld-unlocked subclass of `sq_engine.Hopper` that preserves stock Ross Wade physics when
    `size <= 2` loose force exists, and automatically unlocks seam + cavity-border squares whenever
    stock `Hopper` would weld-lock (`loose < 10` or `w.sum() == 0`)!
    """

    def reset(self, P):
        super().reset(P)
        if self.applicable() and int(self.loose.sum()) >= 10:
            return
        t = time.perf_counter()
        P0 = E.to_origin(P)
        singles, d_nn = select_unlocked_singles(P0)
        self.C = E.Compactor(P0, self.tol, singles=singles)
        self.P = self.C.P
        self.S = E.extent(self.P)[1]
        self.loose = np.zeros(len(P0), dtype=bool)
        self.loose[singles] = True
        self.L = E.LocalLP(self.C)
        loads = np.maximum(
            np.nan_to_num(self.L.loads(), nan=0.0, posinf=0.0, neginf=0.0), 0.0
        )
        w_active = loads * self.loose
        # Small positive cavity-weighted floor guarantees `w.sum() > 0` even when dual load routes along walls!
        floor_w = (0.04 * (d_nn / max(1e-6, float(d_nn.max())))) * self.loose
        self.w = w_active + (
            floor_w if float(w_active.sum()) < 1e-9 else 0.02 * floor_w
        )
        tilts = E.fold(self.P[:, 2])
        tilts = tilts[np.abs(tilts) > 0.02]
        self.palette = np.concatenate([[0.0], np.unique(np.round(tilts, 3))[:8]])
        self.cen = E.body_centres(self.P, self.C.body, self.C.size)
        self.C.direction(self.P, self.S)
        self.C.repair(self.P)
        self.warm = dict(self.C.basis)
        self.clock["reset"] += time.perf_counter() - t


def run_unlocked_hopper_worker(job):
    P_in, seed, run_sec, use_wide, deadline = job
    rem = deadline - time.time() - 8.0
    sec = min(float(run_sec), rem)
    P0 = w32a.safe_open(P_in)
    if sec < 5.0:
        return seed, use_wide, P0, float(E.side(P0)), (0, 0, 0)
    try:
        H = UnlockedHopper(P0, seed=int(seed), wide=bool(use_wide))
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


def parallel_uninterrupted_hopper_burst(ex, n, P_starts, bseed, sec_each, deadline):
    """Launch 4 parallel UNINTERRUPTED `sec_each` (`~520-580s`!) `UnlockedHopper` trajectories
    (`2x wide=False` stock Ross Wade + `2x wide=True` wide-move) across `P_starts`!
    """
    jobs = []
    for k in range(4):
        Pk = P_starts[k % len(P_starts)]
        use_w = k >= 2
        jobs.append((Pk, bseed + k * 7919, sec_each, use_w, deadline))
    futs = [ex.submit(run_unlocked_hopper_worker, jb) for jb in jobs]
    results = []
    tot_tr, tot_w = 0, 0
    try:
        for f in as_completed(futs, timeout=sec_each + 50.0):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", required=True)
    ap.add_argument("--win-glob", action="append", default=[])
    ap.add_argument("--frontier-json", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-sec", type=int, default=1840)
    ap.add_argument("--seed-off", type=int, default=5650000)
    ap.add_argument("--out-npz", required=True)
    args = ap.parse_args()

    t0 = time.time()
    w32a.warm_numba()
    cur, fresh, tot_score, _ = w51r.load_full_closed_frontier(
        args.union_npz, args.win_glob
    )

    n = KILLSHOT_20[(args.shard // 2) % len(KILLSHOT_20)]
    arm_mode = "DOWN_NP1_CAVITY" if (args.shard % 2 == 0) else "UP_NM1_QUARANTINE"
    L0 = cur[n][0]
    P0 = cur[n][1]
    deadline = t0 + args.budget_sec
    bseed = args.seed_off + args.shard * 17389

    print(
        f"[W81-QuarantinedKillshot s={args.shard}/{args.num_shards}] mode={arm_mode} "
        f"TARGET n={n} L0={L0:.8f} score={tot_score:.10f} ({time.time() - t0:.1f}s)",
        flush=True,
    )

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

    def record_win_n(Q_cand, S_cand, src_tag, w_cnt):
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
                f"  [W81 QUARANTINE KILLSHOT WIN!!] n={n:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
                flush=True,
            )
            save_ckpt()

    def polish_and_check(Q_in, tag, w_cnt=0):
        p_dl = min(deadline - 8.0, time.time() + 95.0)
        Qp, Sp = w51d.deep_contact_polish(n, Q_in, p_dl, slp_sec=40.0, fq_sec=24)
        Sk, Qk = kps.kink_contact_lp_polish(
            Qp, rounds=40, seed=bseed + 313, max_seconds=12.0
        )
        if Sk < Sp:
            Qp, Sp = Qk, Sk
        record_win_n(Qp, Sp, tag, w_cnt)
        return Qp, Sp

    if arm_mode == "DOWN_NP1_CAVITY":
        # Phase 1 (~45s): Screen `cur[n+1]` & `cur[n+2]` via Large-Trust Fixed-Angle LP + Dual-Wall Teleport!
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
        jobs = [
            (P1, (idx,), f"lt1_{idx}", bseed + 10 + i) for i, idx in enumerate(cand_1)
        ]
        if n + 2 <= 1000 and cur[n + 2][1] is not None and cur[n + 2][0] - L0 < 0.045:
            P2 = RE.normalize_to_origin(cur[n + 2][1])
            for i, (u, v) in enumerate(
                w79a.gen_orthogonal_del2_pairs(P2, max_pairs=24, seed=bseed + 301)
            ):
                jobs.append((P2, (u, v), f"lt2_{u}_{v}", bseed + 500 + i))

        cavs = []
        ex_scr = ProcessPoolExecutor(max_workers=args.procs)
        try:
            futs = [ex_scr.submit(w79a.eval_large_trust_cavity_job, jb) for jb in jobs]
            try:
                for f in as_completed(futs, timeout=58.0):
                    tg, Sc, Qc = f.result()
                    if Qc is not None and math.isfinite(Sc):
                        ad = w53h.topology_angle_dist(Qc, P0)
                        if Sc < cur[n][0] - 1e-9:
                            Qc, Sc = polish_and_check(Qc, f"scr_{tg}", 0)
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
                w53h.topology_angle_dist(Qc, prev[3]) >= 0.04 for prev in distinct_cavs
            ):
                distinct_cavs.append((Sc, ad, tg, Qc))
            if len(distinct_cavs) >= 3:
                break
        if not distinct_cavs:
            distinct_cavs = [(L0, 0.0, "own_fb", P0)]

        print(
            f"  [W81 DOWN screen] n={n:4d} top_cavs={[(tg, round(Sc - L0, 5), round(ad, 2)) for Sc, ad, tg, _ in distinct_cavs]}",
            flush=True,
        )

        # Phase 2 (~560s): 4 Parallel UNINTERRUPTED `UnlockedHopper` Runs (`2x stock + 2x wide`) on `cav_0` & `cav_1`!
        starts = [c[3] for c in distinct_cavs[:2]]
        ex_hop = ProcessPoolExecutor(max_workers=args.procs)
        try:
            res_b1, tr1, w1 = parallel_uninterrupted_hopper_burst(
                ex_hop, n, starts, bseed + 10000, 560.0, deadline
            )
            print(
                f"  [W81 DOWN hop1] n={n:4d} trials={tr1} wins={w1} best={res_b1[0][0] - L0:+.6f}"
                if res_b1
                else f"  [W81 DOWN hop1] n={n:4d} empty",
                flush=True,
            )
            q_pool = []
            for Sh, wh, trh, uwh, Qh in res_b1[:2]:
                if Sh < cur[n][0] + 0.0020:
                    Qh, Sh = polish_and_check(Qh, f"uhop1_w{int(uwh)}", wh)
                q_pool.append((Sh, Qh))
            for Sc, _, _, Qc in distinct_cavs:
                q_pool.append((Sc, Qc))
            q_pool.sort(key=lambda z: z[0])

            # Phase 3 (~600s): QUARANTINED `santa_ga` v8 (`--in = q_pool[0]`, ZERO `cur[n]` contamination!)
            rem_ga = deadline - time.time()
            ga_sec = max(120.0, min(600.0, 0.56 * rem_ga))
            P_q_in = q_pool[0][1]
            nbr_q = [x[1] for x in q_pool[1:4]]
            Qw, Qc_ga, js = RE.run_santa_ga(
                P_q_in,
                nbr_packings=nbr_q,
                seed=bseed + 2222,
                sec=ga_sec,
                islands=6,
                pop=14,
                offspring=28,
                steps=125,
                threads=args.procs,
                timeout_s=ga_sec + 45.0,
            )
            print(
                f"  [W81 DOWN QuarGAv8] n={n:4d} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                f"ga_wins={js.get('wins', 0)} s_in={js.get('s_start', 0):.6f} -> s_best={js.get('s_best', 0):.6f} (L0={L0:.6f})",
                flush=True,
            )
            post_starts = []
            for Q_cand_ga, tg_ga in ((Qw, "qgav8_win"), (Qc_ga, "qgav8_champ")):
                if Q_cand_ga is not None:
                    rq = RE.run_fq_quench_args(
                        Q_cand_ga,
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
                        Qp_g, Sp_g = polish_and_check(rq[1], tg_ga, js.get("wins", 0))
                        post_starts.append(Qp_g)
            if not post_starts:
                post_starts = [q_pool[0][1]]

            # Phase 4 (Remaining ~450s): Second Uninterrupted `UnlockedHopper` Burst!
            rem_h2 = deadline - time.time() - 35.0
            if rem_h2 >= 90.0:
                res_b2, tr2, w2 = parallel_uninterrupted_hopper_burst(
                    ex_hop, n, post_starts, bseed + 80000, rem_h2, deadline
                )
                if res_b2:
                    polish_and_check(res_b2[0][4], "uhop2_fin", w2)
                    print(
                        f"  [W81 DOWN hop2] n={n:4d} trials={tr2} wins={w2} best_dL={res_b2[0][0] - L0:+.6f}",
                        flush=True,
                    )
        finally:
            w51d.terminate_pool(ex_hop)

    else:
        # `UP_NM1_QUARANTINE`: 100% Quarantined Upward `cur[n-1] -> n` & `cur[n-2] -> n` Basin Invasion!
        Pm1 = cur[n - 1][1]
        ins_cands = btr.insert_holes_candidates(
            Pm1, P_n_own=P0, seed=bseed + 19, n_holes=4, n_target=2
        )
        ex_hop = ProcessPoolExecutor(max_workers=args.procs)
        try:
            futs_i = [
                ex_hop.submit(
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
                            Qi, Si = polish_and_check(Qi, f"up_ins_{tg}", 0)
                        healed_up.append((Si, Qi))
            except TimeoutError:
                w51d.terminate_pool(ex_hop)
                ex_hop = ProcessPoolExecutor(max_workers=args.procs)

            healed_up.sort(key=lambda z: z[0])
            # Primary `--in` MUST be in `cur[n-1]`'s basin (NOT `cur[n]`!), slightly looser so `santa_ga` v8's
            # native 36-candidate Unscaled Hole-Squeeze on `cur[n-1]` immediately takes over `seeds[0]`!
            if healed_up:
                P_up_in = healed_up[0][1]
            else:
                # Fallback: append 1 corner square outside `Pm1` so `santa_ga` v8 legalizes into `Pm1` basin!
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
                for _, P_cp in w78a.center_preserving_frame_peels(cur[n_big][1], n - 1)[
                    :2
                ]:
                    nbr_up.append(P_cp)
            for _, Qi in healed_up[1:3]:
                nbr_up.append(Qi)

            # Phase 2 (~680s): QUARANTINED `santa_ga` v8 (`ZERO cur[n]`!)
            ga_sec = 680.0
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
                f"  [W81 UP QuarGAv8] n={n:4d} d_m1=+{L0 - cur[n - 1][0]:.5f} gens={js.get('gens', 0)} "
                f"swaps={js.get('swaps', 0)} ga_wins={js.get('wins', 0)} s_best={js.get('s_best', 0):.6f} (L0={L0:.6f})",
                flush=True,
            )

            up_starts = []
            for Q_cand_ga, tg_ga in ((Qw, "up_qgav8_win"), (Qc_ga, "up_qgav8_champ")):
                if Q_cand_ga is not None:
                    rq = RE.run_fq_quench_args(
                        Q_cand_ga,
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
                        Qp_g, Sp_g = polish_and_check(rq[1], tg_ga, js.get("wins", 0))
                        up_starts.append((Sp_g, Qp_g))
            for Si, Qi in healed_up[:2]:
                up_starts.append((Si, Qi))
            up_starts.sort(key=lambda z: z[0])
            hop_in = [x[1] for x in up_starts[:2]] if up_starts else [P0]

            # Phase 3 (Remaining ~950s = two 450s bursts!): Uninterrupted `UnlockedHopper` on Quarantined `cur[n-1]->n`!
            for b_idx in range(2):
                rem_b = deadline - time.time() - 35.0
                if rem_b < 90.0:
                    break
                sec_b = min(480.0, rem_b if b_idx == 1 else 0.52 * rem_b)
                res_ub, tru, wu = parallel_uninterrupted_hopper_burst(
                    ex_hop, n, hop_in, bseed + 50000 + b_idx * 30011, sec_b, deadline
                )
                if res_ub:
                    Qp_u, Sp_u = polish_and_check(
                        res_ub[0][4], f"up_uhop{b_idx + 1}", wu
                    )
                    hop_in = [Qp_u] + hop_in[:1]
                    print(
                        f"  [W81 UP hop{b_idx + 1}] n={n:4d} trials={tru} wins={wu} best_dL={Sp_u - L0:+.6f}",
                        flush=True,
                    )
        finally:
            w51d.terminate_pool(ex_hop)

    save_ckpt()
    print(
        f"[W81 s={args.shard} {arm_mode}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
