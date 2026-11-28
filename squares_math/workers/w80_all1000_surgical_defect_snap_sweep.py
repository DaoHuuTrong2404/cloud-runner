#!/usr/bin/env python3
"""Wave 80 (`w80_all1000_surgical_defect_snap_sweep.py`):
160-Core (`40` Shards) ALL-1000 Exhaustive Surgical Local-Outlier, Small-Subset & Fine-Cutoff
Defect-Snap + Band-Dislocation Sweep (including ALL `gl == 0` World-Record Candidates & `low_def = 1..2`!)

Directly scales the `24.1s` Wave 78B breakthrough (`n = 590: 24.7811365 -> 24.7801328`, `dL = -0.001004`
via `seed_snap_9.5d_c4`!) across EVERY non-grid puzzle in `N = 1..1000`:
  1. Removes the `gl > 2.5e-5` filter that previously skipped 300+ puzzles where we already matched
     or led the static Nov-24 `frontier_targets_public.json` snapshot (unlocking brand-new world records!).
  2. Includes `low_def == 1` and `low_def == 2` puzzles + `[160:259]` `low_def >= 3` puzzles + `n=590`
     cascade relatives (`589, 591, 543, 639, 690`).
  3. Deduplicated Surgical Candidate Generator (`build_surgical_snap_candidates`):
     - Spatial Local-Outlier Grid Snaps (`k=6` nearest neighbors: tilted square surrounded by `>= 4`
       upright `0 deg` squares -> snap ONLY the rogue grid defects without destroying shallow bands!).
     - Smallest-`k` (`k = 1, 2, 3, 4, 6`) nonzero-tilt subset snaps.
     - Fine angle cutoffs (`0.8, 2.2, 4.0, 5.8, 7.8, 9.5, 11.5, 13.5, 16.0 deg`), both with `20%`
       grid-center pull and `0%` pull (pure angle snap -> instant `-0.14` half-width shrink!).
     - Local Neighbor Band-Dislocation Coalescence (`t_i -> median(tilted neighbors)`).
  4. Dual Fast Healers (`defsnap` soft-disk `harden + fq` AND `defsnap_lp` `fq --loosen 1.0018` +
     Large-Trust Fixed-Angle HiGHS LP), escalating any near-hit (`< L0 + 0.0022`) into
     `deep_contact_polish` + `kink_contact_lp_polish` + `WideHopper` + `santa_ga` v8!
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
import w5b_2d_faultdp_gadgetq as f2d
import w32a_fresh_basin_fast_hopper as w32a
import w51d_two_stage_del1_widehopper as w51d
import w51r_residual_contact_continuation as w51r
import w53h_nakajima_reharden_and_softinsert as w53h
import w63k_1puzzle_per_shard_killshot as w63k
import w79a_large_trust_fixed_lp_dualwall_unlock_gav8 as w79a


def build_surgical_snap_candidates(P_in, max_cands=12):
    """Generate up to `max_cands` strictly deduplicated surgical defect-snap & dislocation-heal candidates."""
    P = RE.normalize_to_origin(P_in)
    n = len(P)
    if n < 5:
        return []
    L = RE.side_exact(P)
    t_mod = np.mod(P[:, 2], 0.5 * math.pi)
    fold = np.minimum(t_mod, 0.5 * math.pi - t_mod)
    fold_deg = np.degrees(fold)

    if int((fold_deg > 0.03).sum()) == 0:
        return []

    out = []
    seen_sigs = set()

    def add_snap_mask(tag, idx_arr, pull_grid=0.20):
        idx_tup = tuple(sorted(int(i) for i in idx_arr))
        if not idx_tup:
            return
        sig = ("zero", idx_tup, round(pull_grid, 2))
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        Q = P.copy()
        idx_l = list(idx_tup)
        Q[idx_l, 2] = 0.0
        if pull_grid > 0.0:
            gx = np.clip(np.round(Q[idx_l, 0] - 0.5) + 0.5, 0.5, max(0.55, L - 0.5))
            gy = np.clip(np.round(Q[idx_l, 1] - 0.5) + 0.5, 0.5, max(0.55, L - 0.5))
            Q[idx_l, 0] = (1.0 - pull_grid) * Q[idx_l, 0] + pull_grid * gx
            Q[idx_l, 1] = (1.0 - pull_grid) * Q[idx_l, 1] + pull_grid * gy
        out.append((tag, Q))

    # 1) Spatial Local-Outlier Grid Defects: tilted square surrounded by >= 4 upright (`< 0.08 deg`) neighbors!
    k_nn = min(7, n)
    nbr_idx = cKDTree(P[:, :2]).query(P[:, :2], k=k_nn)[1][:, 1:]
    upright_nbr_cnt = (fold_deg[nbr_idx] < 0.08).sum(axis=1)
    rogue_grid = np.flatnonzero(
        (fold_deg > 0.03) & (fold_deg < 24.0) & (upright_nbr_cnt >= 4)
    )
    if len(rogue_grid) > 0:
        add_snap_mask(f"rogue_all_c{len(rogue_grid)}", rogue_grid, pull_grid=0.18)
        add_snap_mask(f"rogue_pure_c{len(rogue_grid)}", rogue_grid, pull_grid=0.0)
        if 2 <= len(rogue_grid) <= 6:
            # Also try snapping the single most isolated rogue square!
            order_r = rogue_grid[
                np.argsort(-upright_nbr_cnt[rogue_grid] * 100.0 + fold_deg[rogue_grid])
            ]
            add_snap_mask("rogue_top1", order_r[:1], pull_grid=0.0)

    # 2) Fine Angle-Cutoff Snaps (`0.03 < fold_deg < deg_cut`), deduplicated by exact index tuple!
    for deg_cut in (1.2, 3.2, 5.8, 7.8, 9.5, 11.8, 14.5):
        m_idx = np.flatnonzero((fold_deg > 0.03) & (fold_deg < deg_cut))
        if 0 < len(m_idx) <= max(28, n // 5):
            add_snap_mask(f"snap_{deg_cut:.1f}d_c{len(m_idx)}", m_idx, pull_grid=0.20)
            if len(m_idx) <= 8:
                add_snap_mask(
                    f"psnap_{deg_cut:.1f}d_c{len(m_idx)}", m_idx, pull_grid=0.0
                )

    # 3) Smallest-`k` Nonzero-Tilt Subset Snaps (catches `1..4` defects without collapsing a shallow band!)
    nz = np.flatnonzero(fold_deg > 0.03)
    if len(nz) > 0:
        nz_sorted = nz[np.argsort(fold_deg[nz])]
        for k_sub in (1, 2, 3, 5):
            if k_sub <= len(nz_sorted) and fold_deg[nz_sorted[k_sub - 1]] < 16.5:
                add_snap_mask(f"subk{k_sub}", nz_sorted[:k_sub], pull_grid=0.10)

    # 4) Local Neighbor Band-Dislocation Coalescence (`t_i -> median(tilted neighbors)`)
    disloc_Q = P.copy()
    disloc_cnt = 0
    for i in np.flatnonzero(fold_deg >= 3.0):
        nbs = nbr_idx[i]
        til_nbs = nbs[fold_deg[nbs] >= 3.0]
        if len(til_nbs) >= 3:
            nb_angs = t_mod[til_nbs]
            med_a = float(np.median(nb_angs))
            spread = float(
                np.max(
                    np.minimum(
                        np.abs(nb_angs - med_a), 0.5 * math.pi - np.abs(nb_angs - med_a)
                    )
                )
            )
            dev_i = min(abs(t_mod[i] - med_a), 0.5 * math.pi - abs(t_mod[i] - med_a))
            if spread < math.radians(1.5) and math.radians(0.25) < dev_i < math.radians(
                9.0
            ):
                disloc_Q[i, 2] = med_a
                disloc_cnt += 1
    if disloc_cnt > 0:
        out.append((f"band_disloc_c{disloc_cnt}", disloc_Q))

    # 5) Global median band coalescence (`coal_*`)
    for tag_b, Q_b in btr.defect_snap_candidates(P):
        if tag_b.startswith("coal_"):
            out.append((tag_b, Q_b))

    return out[:max_cands]


def eval_surgical_snap_job(job):
    """Run BOTH fast in-place LP+FQ quench AND soft-disk `harden + fq` quench, keeping the tighter result!"""
    tag, n, L0, P_cand, seed = job
    best_S = math.inf
    best_Q = None
    try:
        # Path A (~3.5s): Direct `fq` gentle loosen + Large-Trust Fixed-Angle LP (exploits instant half-width drop!)
        rq_direct = RE.run_fq_quench_args(
            P_cand,
            [
                "--seed",
                str(int(seed) + 3),
                "--loosen",
                "1.0018",
                "--outer",
                "32",
                "--pit",
                "240",
                "--flip-top",
                "14",
                "--finish",
                "--stag-w",
                "0",
                "--deadline",
                "3.8",
            ],
            s_ref=L0,
            timeout_s=5.5,
        )
        if rq_direct is not None:
            S_lp, Q_lp = w79a.iter_fixed_angle_lp_compact(
                rq_direct[1], rounds=5, trust=0.24, seed=int(seed) + 11
            )
            if S_lp < rq_direct[0]:
                best_S, best_Q = float(S_lp), Q_lp
            else:
                best_S, best_Q = float(rq_direct[0]), rq_direct[1]

        # Path B (~14s): `btr.eval_bidir_seed_job("defsnap")` (exact solver that cracked `n=590 -0.001004`!)
        _, _, _, S_ds, Q_ds = btr.eval_bidir_seed_job(
            ("defsnap", tag, n, L0, P_cand, int(seed) + 29)
        )
        if Q_ds is not None and S_ds < best_S:
            best_S, best_Q = float(S_ds), Q_ds
    except Exception:
        pass
    return tag, n, best_S, best_Q


def select_all_tilted_puzzles_ordered(cur, front_L):
    """Order ALL non-square puzzles in `N = 5..1000` that contain >= 1 tilted square (`fold > 0.03 deg`),
    putting `n=590` cascade relatives, untouched `low_def = 1..2` puzzles, `[160:]` `low_def >= 3` puzzles,
    and `gl <= 2.5e-5` world-record candidates FIRST!
    """
    cascade_590 = [589, 591, 543, 639, 690, 743, 588, 592]
    tier_untouched = []
    tier_rest = []

    ranked_all = []
    for n in range(95, 999):
        K = math.isqrt(n)
        if K * K == n or cur[n][1] is None:
            continue
        gl = max(0.0, cur[n][0] - front_L.get(n, cur[n][0]))
        if gl > 2.5e-5:
            ranked_all.append((gl / math.sqrt(n), n))
    ranked_all.sort(reverse=True)
    top48_set = {ni for _, ni in ranked_all[:48]}

    for n in range(5, 1001):
        K = math.isqrt(n)
        if K * K == n or cur[n][1] is None:
            continue
        L, P = cur[n]
        deg = np.degrees(P[:, 2]) % 90.0
        fd = np.minimum(deg, 90.0 - deg)
        n_til = int((fd > 0.03).sum())
        if n_til == 0:
            continue
        low_def = int(((fd > 0.03) & (fd < 13.5)).sum())
        gl = max(0.0, L - front_L.get(n, L))
        # Prioritize puzzles with low-tilt defects (`low_def >= 1`) that were previously skipped (`gl <= 2.5e-5` or `low_def in (1, 2)`)!
        was_skipped = (gl <= 2.5e-5) or (1 <= low_def <= 2) or (n not in top48_set)
        key = (
            1 if low_def >= 1 else 0,
            1 if (gl <= 2.5e-5 or 1 <= low_def <= 2) else 0,
            low_def,
            gl / math.sqrt(n),
        )
        if was_skipped and low_def >= 1:
            tier_untouched.append((key, n))
        else:
            tier_rest.append((key, n))

    tier_untouched.sort(reverse=True)
    tier_rest.sort(reverse=True)

    ordered = []
    seen = set()
    for n in cascade_590:
        if (
            5 <= n <= 1000
            and math.isqrt(n) ** 2 != n
            and cur[n][1] is not None
            and n not in seen
        ):
            ordered.append(n)
            seen.add(n)
    for _, n in tier_untouched + tier_rest:
        if n not in seen:
            ordered.append(n)
            seen.add(n)
    return ordered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", required=True)
    ap.add_argument("--win-glob", action="append", default=[])
    ap.add_argument("--frontier-json", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-sec", type=int, default=1840)
    ap.add_argument("--seed-off", type=int, default=5350000)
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

    all_targets = select_all_tilted_puzzles_ordered(cur, front_L)
    my_targets = all_targets[args.shard :: args.num_shards]

    print(
        f"[W80-All1000SurgicalSnap s={args.shard}/{args.num_shards}] score={tot_score:.10f} "
        f"my_count={len(my_targets)}/{len(all_targets)} first8={my_targets[:8]} ({time.time() - t0:.1f}s)",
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
                f"  [W80 SURGICAL-SNAP WIN!!] n={n_w:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
                flush=True,
            )
            save_ckpt()

    near_escalations = []
    ex = ProcessPoolExecutor(max_workers=args.procs)
    try:
        # Pass 1: Fast Surgical Snap Sweep across ALL `my_targets` (~13-14 puzzles/shard, ~45s/puzzle max -> ~600s total!)
        for idx_p, n in enumerate(my_targets):
            if deadline - time.time() < 90.0:
                break
            bseed = args.seed_off + args.shard * 9973 + idx_p * 313
            L0 = cur[n][0]
            P0 = cur[n][1]
            cands = build_surgical_snap_candidates(P0, max_cands=10)
            if not cands:
                continue

            jobs = [(tg, n, L0, Pc, bseed + j) for j, (tg, Pc) in enumerate(cands)]
            futs = [ex.submit(eval_surgical_snap_job, jb) for jb in jobs]
            best_near = None
            try:
                for f in as_completed(futs, timeout=52.0):
                    tg, _, Ss, Qs = f.result()
                    if Qs is None or not math.isfinite(Ss):
                        continue
                    if Ss < cur[n][0] - 1e-9:
                        p_dl = min(deadline - 10.0, time.time() + 120.0)
                        Qp, Sp = w51d.deep_contact_polish(
                            n, Qs, p_dl, slp_sec=36.0, fq_sec=20
                        )
                        Sk, Qk = kps.kink_contact_lp_polish(
                            Qp, rounds=38, seed=bseed + 71, max_seconds=11.0
                        )
                        if Sk < Sp:
                            Qp, Sp = Qk, Sk
                        record_win_n(n, Qp, Sp, f"snap_{tg}", 0)
                        Qs, Ss = Qp, Sp
                    ad = w53h.topology_angle_dist(Qs, P0)
                    if ad >= 0.025 and Ss < cur[n][0] + 0.0028:
                        if best_near is None or Ss < best_near[0]:
                            best_near = (Ss - cur[n][0], n, tg, Qs, bseed)
            except TimeoutError:
                w51d.terminate_pool(ex)
                ex = ProcessPoolExecutor(max_workers=args.procs)

            # Also run quick Kink-Aware LP + Strip/L-Lift check if n in cascade_590 or won!
            if n in (589, 591, 543, 639, 690, 743) or n in wins:
                for s_lf, tg_lf, q_lf in kps.sweep_strip_and_l_lifts_for_n(n, cur)[:2]:
                    if s_lf < cur[n][0] - 1e-9:
                        record_win_n(n, q_lf, s_lf, tg_lf, 0)
                    elif s_lf < cur[n][0] + 0.0025:
                        if best_near is None or (s_lf - cur[n][0]) < best_near[0]:
                            best_near = (s_lf - cur[n][0], n, tg_lf, q_lf, bseed)

            if best_near is not None:
                near_escalations.append(best_near)

        print(
            f"[W80 s={args.shard} pass1-done] swept={len(my_targets)} wins={len(wins)} "
            f"escalations={len(near_escalations)} ({time.time() - t0:.1f}s)",
            flush=True,
        )

        # Pass 2 (~1,100s remaining!): Deep WideHopper + `santa_ga` v8 escalation on any wins & closest near-hits!
        near_escalations.sort(key=lambda z: z[0])
        # Also include `n=589, 591, 543` if assigned to this shard!
        esc_seen = set()
        esc_list = []
        for gap_e, n_e, tg_e, Q_e, bs_e in near_escalations:
            if n_e not in esc_seen:
                esc_seen.add(n_e)
                esc_list.append((gap_e, n_e, tg_e, Q_e, bs_e))
        for n_fb in my_targets[:3]:
            if n_fb not in esc_seen and len(esc_list) < 3:
                esc_seen.add(n_fb)
                esc_list.append(
                    (0.0, n_fb, "cur_fb", cur[n_fb][1], args.seed_off + n_fb)
                )

        for ei, (gap_e, n_e, tg_e, Q_e, bs_e) in enumerate(esc_list[:4]):
            rem = deadline - time.time()
            if rem < 120.0:
                break
            slot_b = (rem - 15.0) / max(1, min(4, len(esc_list)) - ei)
            slot_dl = time.time() + slot_b
            hop_b = max(80.0, min(260.0, 0.52 * slot_b))
            L0_e = cur[n_e][0]
            Qb, Sb, (_, _, wt, nr) = w63k.continuous_momentum_widehopper(
                ex,
                n_e,
                Q_e,
                L0_e,
                bs_e + 50000,
                hop_b,
                deadline,
                lambda Qx, Sx, stg, wc, _n=n_e, _tg=tg_e: record_win_n(
                    _n, Qx, Sx, f"{_tg}->{stg}", wc
                ),
            )
            Sk, Qk = kps.kink_contact_lp_polish(
                Qb, rounds=36, seed=bs_e + 199, max_seconds=11.0
            )
            if Sk < Sb:
                Qb, Sb = Qk, Sk
            record_win_n(n_e, Qb, Sb, f"{tg_e}->wh->kink", wt)

            rem_ga = slot_dl - time.time()
            if rem_ga >= 115.0:
                nbrs_e = [Q_e]
                if Sb < cur[n_e][0] + 0.012:
                    nbrs_e.append(Qb)
                if (
                    n_e > 4
                    and math.isqrt(n_e - 1) ** 2 != (n_e - 1)
                    and cur[n_e - 1][1] is not None
                ):
                    nbrs_e.append(cur[n_e - 1][1])
                if n_e + 1 <= 1000 and cur[n_e + 1][1] is not None:
                    nbrs_e.append(cur[n_e + 1][1])
                ga_s = max(95.0, min(280.0, rem_ga - 20.0))
                Qw, _, js = RE.run_santa_ga(
                    cur[n_e][1],
                    nbr_packings=nbrs_e,
                    seed=bs_e + 888,
                    sec=ga_s,
                    islands=6,
                    pop=14,
                    offspring=28,
                    steps=125,
                    threads=args.procs,
                    timeout_s=ga_s + 50.0,
                )
                if Qw is not None:
                    rq_w = RE.run_fq_quench_args(
                        Qw,
                        [
                            "--loosen",
                            "1.0003",
                            "--outer",
                            "25",
                            "--pit",
                            "450",
                            "--finish",
                            "--stag-w",
                            "0",
                            "--rmin",
                            "1e-12",
                            "--deadline",
                            "10.0",
                        ],
                        timeout_s=13.0,
                    )
                    if rq_w is not None:
                        Qp_w, Sp_w = w51d.deep_contact_polish(
                            n_e, rq_w[1], slot_dl, slp_sec=36.0, fq_sec=20
                        )
                        Sk_w, Qk_w = kps.kink_contact_lp_polish(
                            Qp_w, rounds=38, seed=bs_e + 911, max_seconds=11.0
                        )
                        if Sk_w < Sp_w:
                            Qp_w, Sp_w = Qk_w, Sk_w
                        record_win_n(
                            n_e, Qp_w, Sp_w, f"{tg_e}->gav8", js.get("wins", 1)
                        )
    finally:
        w51d.terminate_pool(ex)

    save_ckpt()
    print(
        f"[W80 s={args.shard}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
