#!/usr/bin/env python3
"""
Wave 90 — Full-22-Minute Deep Multi-Temperature 4-Core `LNS-FQHop` (`--outer 26 --pit 420 --flip-top 24`,
$T: 2.5e-5 -> 2.5e-6$) + `Quarantined santa_ga v8` (`polish_ga_safe`) Killshot (40 Shards, 160 Cores).

Directly exploits the #1 empirical breakthrough signal from Wave 88 (`task-9687.log`):
  - On `n = 234` (`DOWN_NP1_CAVITY`, `pot_dS = -0.00120`!), 6 minutes of shallow `LNS-FQHop` won `16` times in a row
    and reached `15.822894` (`+0.000018` = 18 micrometers from shattering `cur[234] = 15.822876`!) when its 6m timer ended!
  - On `n = 652` (`ch2_760_705_652`), `LNS-FQHop` won `4` times and reached `+0.000010` (10 micrometers!).
  - On `n = 651` (`ch2_759_704_651`), `LNS-FQHop` won `4` times and reached `+0.000151`.
  - On `n = 401` (`UP_NM1_QUARANTINE`), `LNS-FQHop` won `4` times and reached `+0.000178`.

Wave 90 dedicates 2x 4-core shards EACH to `(234, 652, 651, 401)` (`Shards 0..7`), 16 shards to active winners &
sub-mm cascades (`Shards 8..23`), and 16 shards to top remaining goldmines (`Shards 24..39`) with a 22-minute deep
annealed `LNS-FQHop` engine (`--outer 26 --pit 420 --flip-top 24`) + `Quarantined santa_ga v8` (`polish_ga_safe`)!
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
import w79a_large_trust_fixed_lp_dualwall_unlock_gav8 as w79a
import w83_gav8_raw_rescue_and_ribbon_splicer as w83
import w87_cutset_unlocked_lns_fqhop_and_deep_cascade as w87
import w88_quarantined_np1_nm1_revenge_and_chained_cutset as w88


def run_deep_multitemp_lns_fqhop_worker(job):
    """Deep 22-minute multi-temperature `LNS-FQHop` chain (`--outer 26 --pit 420 --flip-top 24`,
    cosine-log cooling `T: 2.5e-5 -> 2.5e-6`, `patience = 24`).
    """
    P_init, n_exp, seed, run_sec, deadline = job
    rng = np.random.default_rng(int(seed))
    t_start = time.time()
    t_end = min(deadline - 10.0, t_start + float(run_sec))

    cur_P = RE.normalize_to_origin(P_init)
    assert len(cur_P) == n_exp
    cur_S = RE.side_exact(cur_P)
    best_S, best_P = cur_S, cur_P.copy()
    cut_sq, _ = w87.compute_bottleneck_cutset(best_P)

    t_hi, t_lo = 2.5e-5, 2.5e-6
    patience = 24
    since = 0
    props = 0
    wins = 0

    while time.time() < t_end - 7.5:
        props += 1
        frac = min(1.0, max(0.0, (time.time() - t_start) / max(1.0, float(run_sec))))
        temp_T = t_hi * ((t_lo / t_hi) ** frac)

        Q_prop, kind, loosen = w87._propose_lns_cutset_move(cur_P, cut_sq, rng)
        # Late-stage fine surgical mode (25% of proposals in second half): ultra-tight loosen 1.0018..1.004!
        if frac > 0.35 and float(rng.random()) < 0.30:
            loosen = float(rng.choice([1.0018, 1.0032]))

        if kind == 2:
            rh = RE.run_harden_reharden(
                Q_prop,
                s_ref=cur_S * 1.0035,
                seed=int(rng.integers(1, 1 << 28)),
                r0=0.14,
                pre=1200,
                hold=4200,
                release=2200,
                settle=1800,
                timeout_s=4.5,
            )
            if rh is not None and len(rh[1]) == n_exp:
                Q_prop = rh[1]

        dl_q = min(6.8, max(2.2, t_end - time.time() - 2.0))
        rq = RE.run_fq_quench_args(
            Q_prop,
            [
                "--loosen",
                f"{loosen:.5f}",
                "--outer",
                "26",
                "--pit",
                "420",
                "--flip-top",
                "24",
                "--finish",
                "--stag-w",
                "0",
                "--rmin",
                "1e-12",
                "--deadline",
                f"{dl_q:.1f}",
            ],
            s_ref=cur_S,
            timeout_s=dl_q + 4.5,
        )
        if rq is None or len(rq[1]) != n_exp:
            continue
        S_new, Q_new, _ = rq
        if S_new < cur_S or float(rng.random()) < math.exp(
            -max(0.0, S_new - cur_S) / temp_T
        ):
            cur_S, cur_P = S_new, Q_new
        if S_new < best_S - 1e-11:
            best_S, best_P = S_new, Q_new.copy()
            wins += 1
            since = 0
            cut_sq, _ = w87.compute_bottleneck_cutset(best_P)
        else:
            since += 1
            if since >= patience:
                cur_S, cur_P = best_S, best_P.copy()
                since = 0

    return best_S, best_P, props, wins


def screen_down_np1_best(
    cur: dict[int, tuple[float, np.ndarray]], n: int, bseed: int, procs: int
):
    L0, P0 = cur[n]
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
        (P1, (idx,), f"lt1_{idx}", bseed + 10 + i) for i, idx in enumerate(cand_1)
    ]
    cavs = []
    ex_s = ProcessPoolExecutor(max_workers=procs)
    try:
        futs = [ex_s.submit(w79a.eval_large_trust_cavity_job, jb) for jb in jobs_lt]
        try:
            for f in as_completed(futs, timeout=54.0):
                tg, Sc, Qc = f.result()
                if Qc is not None and len(Qc) == n and math.isfinite(Sc):
                    ad = w53h.topology_angle_dist(Qc, P0)
                    if ad >= 0.05 or Sc < L0 + 0.005:
                        cavs.append((Sc, Qc))
        except TimeoutError:
            pass
    finally:
        w51d.terminate_pool(ex_s)
    cavs.sort(key=lambda z: z[0])
    return cavs[:2]


# Shards 8..23 (16 Shards): Active Winners + Top Chained/Relaxed Targets `(tgt_n, src1, mid1, tag)`
MID_16_SPECS: list[tuple[int, int | None, int | None, str]] = [
    (904, None, None, "mt_deep_904"),
    (875, None, None, "mt_deep_875"),
    (759, None, None, "mt_deep_759"),
    (816, None, None, "mt_deep_816"),
    (544, None, None, "mt_deep_544"),
    (549, 649, 598, "mt_ch2_649_598_549"),
    (705, 817, 760, "mt_ch2_817_760_705"),
    (704, 816, 759, "mt_ch2_816_759_704"),
    (701, 813, 756, "mt_ch2_813_756_701"),
    (873, 934, None, "mt_tx_934_873"),
    (340, 379, None, "mt_tx_379_340"),
    (758, 815, None, "mt_tx_815_758"),
    (932, 995, None, "mt_tx_995_932"),
    (756, 813, None, "mt_tx_813_756"),
    (812, 871, None, "mt_tx_871_812"),
    (553, 602, None, "mt_tx_602_553"),
]

# Shards 24..39 (16 Shards): Top Remaining Goldmines (`DOWN_NP1` + `cur[n]` dual-basin LNS-FQHop!)
GOLD_16 = [
    367,
    491,
    738,
    456,
    730,
    261,
    962,
    414,
    332,
    804,
    914,
    748,
    785,
    495,
    981,
    692,
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", required=True)
    ap.add_argument("--win-glob", action="append", default=[])
    ap.add_argument("--frontier-json", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-sec", type=int, default=1840)
    ap.add_argument("--seed-off", type=int, default=6750000)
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
        if Q_cand is None or len(Q_cand) != n:
            return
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
                f"  [W90 WIN!!] n={n:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
                flush=True,
            )
            save_ckpt()

    def polish_n(n: int, Q_in: np.ndarray, tag: str, w_cnt: int = 0, seed: int = 777):
        assert len(Q_in) == n
        p_dl = min(deadline - 6.0, time.time() + 90.0)
        Qp, Sp = w51d.deep_contact_polish(n, Q_in, p_dl, slp_sec=38.0, fq_sec=22)
        Sk, Qk = kps.kink_contact_lp_polish(Qp, rounds=38, seed=seed, max_seconds=12.0)
        if Sk < Sp and len(Qk) == n:
            Qp, Sp = Qk, Sk
        record_win_n(n, Qp, Sp, tag, w_cnt)
        return Qp, Sp

    def polish_ga_safe(
        n: int, Q_ga: np.ndarray | None, tag: str, w_cnt: int, seed: int
    ):
        if Q_ga is None or len(Q_ga) != n:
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
        if rq is not None and len(rq[1]) == n and rq[0] < Sp_raw + 0.0005:
            Qp_q, Sp_q = polish_n(n, rq[1], tag + "_fqq", w_cnt, seed=seed + 17)
            if Sp_q < Sp_raw:
                return Sp_q, Qp_q
        return Sp_raw, Qp_raw

    s = args.shard
    bseed = args.seed_off + s * 19391

    # Select target and strictly `len == tgt_n` starting states!
    if s in (0, 1):
        tgt_n = 234
        mode_tag = f"killshot_234_s{s}"
        cavs = screen_down_np1_best(cur, 234, bseed, args.procs)
        starts_lns = [x[1] for x in cavs] if cavs else [cur[234][1]]
    elif s in (2, 3):
        tgt_n = 652
        mode_tag = f"killshot_652_s{s}"
        ch = w88.build_exact_chain_candidate(cur, 760, 705, 652)
        starts_lns = [ch[1]] if ch is not None else [cur[652][1]]
    elif s in (4, 5):
        tgt_n = 651
        mode_tag = f"killshot_651_s{s}"
        ch = w88.build_exact_chain_candidate(cur, 759, 704, 651)
        starts_lns = [ch[1]] if ch is not None else [cur[651][1]]
    elif s in (6, 7):
        tgt_n = 401
        mode_tag = f"killshot_401_s{s}"
        Pm1 = cur[400][1]
        ins_cands = btr.insert_holes_candidates(
            Pm1, P_n_own=cur[401][1], seed=bseed + 19, n_holes=4, n_target=2
        )
        ex_u = ProcessPoolExecutor(max_workers=args.procs)
        healed = []
        try:
            futs_i = [
                ex_u.submit(
                    btr.eval_bidir_seed_job,
                    ("ins", itg, 401, cur[401][0] + 0.015, Pi, bseed + 70 + j),
                )
                for j, (itg, Pi) in enumerate(ins_cands)
            ]
            try:
                for f in as_completed(futs_i, timeout=36.0):
                    _, _, _, Si, Qi = f.result()
                    if Qi is not None and len(Qi) == 401 and math.isfinite(Si):
                        healed.append((Si, Qi))
            except TimeoutError:
                pass
        finally:
            w51d.terminate_pool(ex_u)
        healed.sort(key=lambda z: z[0])
        cavs401 = screen_down_np1_best(cur, 401, bseed + 900, args.procs)
        starts_lns = [x[1] for x in (healed[:1] + cavs401[:1])] or [cur[401][1]]
    elif s < 24:
        tgt_n, src1, mid1, mode_tag = MID_16_SPECS[s - 8]
        if src1 is not None:
            ch = w88.build_exact_chain_candidate(cur, src1, mid1, tgt_n)
            starts_lns = [ch[1]] if ch is not None else [cur[tgt_n][1]]
        else:
            starts_lns = [cur[tgt_n][1]]
    else:
        tgt_n = GOLD_16[(s - 24) % len(GOLD_16)]
        mode_tag = f"mt_gold_{tgt_n}"
        cavs = screen_down_np1_best(cur, tgt_n, bseed, args.procs)
        starts_lns = [cavs[0][1], cur[tgt_n][1]] if cavs else [cur[tgt_n][1]]

    L0 = cur[tgt_n][0]
    for st_p in starts_lns:
        assert len(st_p) == tgt_n
    print(
        f"[W90 s={s}/40 {mode_tag}] score={tot_score:.10f} n={tgt_n} L0={L0:.7f} "
        f"dL0={RE.side_exact(starts_lns[0]) - L0:+.6f}",
        flush=True,
    )

    ga_nbrs: list[np.ndarray] = []
    for _, _, _, P_sb, _, _ in w83.extract_subboxes_for_target(cur, tgt_n, max_cands=2):
        if RE.side_exact(P_sb) < L0 + 0.065:
            ga_nbrs.append(P_sb)
    if (
        tgt_n - 1 >= 1
        and math.isqrt(tgt_n - 1) ** 2 != (tgt_n - 1)
        and cur[tgt_n - 1][1] is not None
    ):
        ga_nbrs.append(cur[tgt_n - 1][1])

    ex = ProcessPoolExecutor(max_workers=args.procs)
    try:
        # Phase 1 (1260s = 21 FULL MINUTES): 4-Core Deep Multi-Temperature `LNS-FQHop`!
        lns_sec = min(1260.0, max(300.0, (deadline - time.time()) * 0.70))
        jobs = [
            (
                starts_lns[k % len(starts_lns)],
                tgt_n,
                bseed + 20000 + k * 99991,
                lns_sec,
                deadline,
            )
            for k in range(4)
        ]
        futs = [ex.submit(run_deep_multitemp_lns_fqhop_worker, jb) for jb in jobs]
        lns_res = []
        tot_p, tot_w = 0, 0
        try:
            for f in as_completed(futs, timeout=lns_sec + 35.0):
                bs, bp, pr, wn = f.result()
                tot_p += pr
                tot_w += wn
                if bp is not None and len(bp) == tgt_n and math.isfinite(bs):
                    lns_res.append((bs, wn, bp))
        except TimeoutError:
            for f in futs:
                f.cancel()
        lns_res.sort(key=lambda z: z[0])

        best_P = starts_lns[0]
        if lns_res:
            Qp_l, Sp_l = polish_n(
                tgt_n, lns_res[0][2], f"{mode_tag}_deep_lnsfq", tot_w, seed=bseed + 111
            )
            best_P = Qp_l
            if len(lns_res) > 1 and lns_res[1][0] < L0 + 0.0015:
                polish_n(
                    tgt_n,
                    lns_res[1][2],
                    f"{mode_tag}_deep_lnsfq2",
                    tot_w,
                    seed=bseed + 112,
                )
            print(
                f"  [W90 DeepLNS-FQHop] n={tgt_n} props={tot_p} wins={tot_w} best_dL={Sp_l - L0:+.6f}",
                flush=True,
            )

        # Phase 2 (Remaining ~420s): Quarantined `santa_ga` v8 (`polish_ga_safe`)!
        rem_ga = deadline - time.time() - 95.0
        if rem_ga >= 120.0:
            Qw, Qc_ga, js = RE.run_santa_ga(
                best_P,
                nbr_packings=ga_nbrs[:3],
                seed=bseed + 7777,
                sec=rem_ga,
                islands=6,
                pop=14,
                offspring=28,
                steps=125,
                threads=args.procs,
                timeout_s=rem_ga + 85.0,
            )
            print(
                f"  [W90 QuarGAv8] n={tgt_n} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                f"ga_wins={js.get('wins', 0)} s_best={js.get('s_best', L0):.6f} (L0={L0:.6f})",
                flush=True,
            )
            for Q_ga, tg_ga in (
                (Qw, f"{mode_tag}_gawin"),
                (Qc_ga, f"{mode_tag}_gachamp"),
            ):
                polish_ga_safe(tgt_n, Q_ga, tg_ga, js.get("wins", 0), bseed + 333)
    finally:
        w51d.terminate_pool(ex)

    save_ckpt()
    print(
        f"[W90 s={args.shard}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
