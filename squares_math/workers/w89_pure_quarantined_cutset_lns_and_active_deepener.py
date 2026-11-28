#!/usr/bin/env python3
"""
Wave 89 — Pure `len == n` Active-Winner Deepener + 100% Quarantined Sub-Millimeter Transplant Cutset/LNS Revenge
+ Clean `len == n` Goldmine CutsetUnlockedHopper & LNS-FQHop Sweep (40 Shards, 160 Cores).

Fixes the TWO exact root causes diagnosed in `w87` logs (`dump_w87_s0_s4_s17.py` & `dump_w87_groupa.py`):
  1. Strict `len(Q) == tgt_n` Invariant Gate:
     - In `w87`, `sub_cands` (`len = n - miss < n`, `S_sb < L0`) entered `starts_pool` and `fin_cands`, hijacking
       `CutHop1`, `LNS-FQHop`, and `CutHop2` on `n = 904, 704, 367, 491, 738, 730, 261, 914, 530, 785, 401, 632`.
     - Here, `sub_cands` ONLY enters `santa_ga`'s `nbr_packings` (where `santa_ga` v8 natively inserts `miss` squares);
       every state in `CutHop`, `LNS-FQHop`, and `fin_cands` asserts `len(Q) == tgt_n`!
  2. Strict 100% Basin Quarantine on Shards `6..21` (ZERO `cur[n]` in `hop_starts` / `lns_starts` / `fin_cands`!):
     - In `w87` Shards `5..15`, passing `[Qc_tx (+0.0003..+0.0011), cur[n] (+0.0000)]` to `CutHop1` caused `res_h1.sort()`
       to pick `cur[n]` (`+0.0000`) over `Qc_tx` (even after `36` Hopper wins on `553` and `30` wins on `812`!), wiping
       out the transplant basin before `LNS-FQHop`, `QuarGAv8`, and `CutHop2` ever ran!
     - Here, Shards `6..21` keep `Qc_tx` 100% quarantined from `cur[n]` across ALL FOUR stages (`CutHop1 -> LNS-FQHop ->
       QuarGAv8 -> CutHop2`), while `record_win_n` still compares strictly against `cur[n][0]`!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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
import sq_engine as E
import w5b_2d_faultdp_gadgetq as f2d
import w32a_fresh_basin_fast_hopper as w32a
import w51d_two_stage_del1_widehopper as w51d
import w51r_residual_contact_continuation as w51r
import w83_gav8_raw_rescue_and_ribbon_splicer as w83
import w87_cutset_unlocked_lns_fqhop_and_deep_cascade as w87

# Shards 0..5 (6 Shards): Active Still-Falling Winners (`875` & `759` & `748` won at 30.5m of W87; `904` had `sub_1` bug!)
DEEPEN_6 = [904, 875, 759, 816, 544, 748]

# Shards 6..21 (16 Shards): 100% Quarantined Single-Step Bi-Axis Relaxed Transplants `(tgt_n, src_hint, tag)`!
QUAR_TX_16: list[tuple[int, int, str]] = [
    (340, 379, "qtx_379_340"),
    (873, 934, "qtx_934_873"),
    (758, 815, "qtx_815_758"),
    (932, 995, "qtx_995_932"),
    (756, 813, "qtx_813_756"),
    (812, 871, "qtx_871_812"),
    (553, 602, "qtx_602_553"),
    (934, 997, "qtx_997_934"),
    (760, 817, "qtx_817_760"),
    (705, 760, "qtx_760_705"),
    (378, 419, "qtx_419_378"),
    (816, 875, "qtx_875_816"),
    (704, 759, "qtx_759_704"),
    (418, 461, "qtx_461_418"),
    (598, 649, "qtx_649_598"),
    (503, 550, "qtx_550_503"),
]

# Shards 22..39 (18 Shards): Clean `len == n` Goldmine Targets (fixing W87's `sub_cands` hijack)!
CLEAN_GOLDMINES_18 = [
    261,
    804,
    371,
    530,
    273,
    377,
    976,
    500,
    209,
    303,
    632,
    785,
    295,
    240,
    499,
    901,
    540,
    911,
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
    ap.add_argument("--seed-off", type=int, default=6650000)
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
                f"  [W89 WIN!!] n={n:4d} [{src_tag}] -> {Lf:.7f} (dS={ds:+.8f}, w={w_cnt})!",
                flush=True,
            )
            save_ckpt()

    def polish_n(n: int, Q_in: np.ndarray, tag: str, w_cnt: int = 0, seed: int = 777):
        assert len(Q_in) == n, f"Expected len={n}, got {len(Q_in)}"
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
    bseed = args.seed_off + s * 17903

    if s < 6:
        tgt_n = DEEPEN_6[s]
        mode_tag = f"deep_{tgt_n}"
        quarantine_tx = False
        src_hint = None
    elif s < 22:
        tgt_n, src_hint, mode_tag = QUAR_TX_16[s - 6]
        quarantine_tx = True
    else:
        tgt_n = CLEAN_GOLDMINES_18[(s - 22) % len(CLEAN_GOLDMINES_18)]
        mode_tag = f"clean_gm_{tgt_n}"
        quarantine_tx = False
        src_hint = None

    L0, P0 = cur[tgt_n]
    assert len(P0) == tgt_n

    # Sub-boxes (`len = n - miss`) go EXCLUSIVELY to `ga_nbrs` — NEVER into `CutHop` or `LNS-FQHop`!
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

    if quarantine_tx:
        tx_res = w87.best_relaxed_transplant_for_target(cur, tgt_n, src_hint=src_hint)
        if tx_res is not None and len(tx_res[2]) == tgt_n:
            Sc_tx, sn_tx, Qc_tx = tx_res
            if Sc_tx < L0 - 1e-9:
                Qc_tx, Sc_tx = polish_n(
                    tgt_n, Qc_tx, f"instant_{mode_tag}", 0, seed=bseed + 7
                )
            active_P = Qc_tx
            active_S = Sc_tx
        else:
            active_P = P0
            active_S = L0
            quarantine_tx = False
    else:
        active_P = P0
        active_S = L0

    cut0, _ = w87.compute_bottleneck_cutset(active_P)
    print(
        f"[W89 s={s}/40 {mode_tag}] score={tot_score:.10f} n={tgt_n} quarantine={int(quarantine_tx)} "
        f"S_start={active_S:.7f} vs L0={L0:.7f} (dL={active_S - L0:+.6f}) cutset_len={len(cut0)}",
        flush=True,
    )

    ex = ProcessPoolExecutor(max_workers=args.procs)
    try:
        # Stage 1 (460s): 4-Core `CutsetUnlockedHopper` strictly on `len == tgt_n` `active_P`!
        res_h1, tr1, w1 = w87.parallel_cutset_hopper_burst(
            ex, tgt_n, [active_P], bseed + 10000, 460.0, deadline
        )
        best_P = active_P
        best_S = active_S
        if res_h1 and len(res_h1[0][4]) == tgt_n:
            Qp1, Sp1 = polish_n(
                tgt_n, res_h1[0][4], f"{mode_tag}_cuthop1", w1, seed=bseed + 101
            )
            if Sp1 < best_S:
                best_P, best_S = Qp1, Sp1
            print(
                f"  [W89 CutHop1] n={tgt_n} trials={tr1} wins={w1} best_dL={best_S - L0:+.6f}",
                flush=True,
            )

        # Stage 2 (420s): 4-Core `LNS-FQHop` (`band_angles`/`reseed_band`/`cutset_twist`) strictly quarantined!
        P_np1 = (
            cur[tgt_n + 1][1]
            if (
                not quarantine_tx
                and tgt_n + 1 <= 1000
                and cur[tgt_n + 1][1] is not None
            )
            else None
        )
        res_lns, pr_l, w_l = w87.parallel_lns_fqhop_burst(
            ex, [best_P], P_np1, bseed + 30000, 420.0, deadline
        )
        if res_lns and len(res_lns[0][3]) == tgt_n:
            Qp_l, Sp_l = polish_n(
                tgt_n, res_lns[0][3], f"{mode_tag}_lnsfq", w_l, seed=bseed + 202
            )
            if Sp_l < best_S:
                best_P, best_S = Qp_l, Sp_l
            print(
                f"  [W89 LNS-FQHop] n={tgt_n} props={pr_l} chain_wins={w_l} best_dL={best_S - L0:+.6f}",
                flush=True,
            )

        # Stage 3 (500s): `santa_ga` v8 + `polish_ga_safe` (strictly quarantined from `cur[n]` when `quarantine_tx`!)
        rem_ga = min(500.0, max(120.0, (deadline - time.time()) * 0.56))
        fin_pool = [(best_S, best_P)]
        if not quarantine_tx:
            fin_pool.append((cur[tgt_n][0], cur[tgt_n][1]))
        if deadline - time.time() > 200.0:
            Qw, Qc_ga, js = RE.run_santa_ga(
                best_P,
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
                f"  [W89 QuarGAv8] n={tgt_n} gens={js.get('gens', 0)} swaps={js.get('swaps', 0)} "
                f"ga_wins={js.get('wins', 0)} s_best={js.get('s_best', best_S):.6f} (L0={L0:.6f})",
                flush=True,
            )
            for Q_ga, tg_ga in (
                (Qw, f"{mode_tag}_gawin"),
                (Qc_ga, f"{mode_tag}_gachamp"),
            ):
                rp = polish_ga_safe(tgt_n, Q_ga, tg_ga, js.get("wins", 0), bseed + 303)
                if rp is not None and len(rp[1]) == tgt_n:
                    fin_pool.append(rp)
        fin_pool.sort(key=lambda z: z[0])
        fin_starts = [x[1] for x in fin_pool[:2] if len(x[1]) == tgt_n]

        # Stage 4 (Remaining ~280s): Final `CutsetUnlockedHopper` finisher strictly on `len == tgt_n`!
        rem_fin = deadline - time.time() - 32.0
        if rem_fin >= 70.0 and fin_starts:
            res_h2, tr2, w2 = w87.parallel_cutset_hopper_burst(
                ex, tgt_n, fin_starts, bseed + 70000, rem_fin, deadline
            )
            if res_h2 and len(res_h2[0][4]) == tgt_n:
                Qp2, Sp2 = polish_n(
                    tgt_n, res_h2[0][4], f"{mode_tag}_cuthop2", w2, seed=bseed + 404
                )
                print(
                    f"  [W89 CutHop2] n={tgt_n} trials={tr2} wins={w2} best_dL={Sp2 - L0:+.6f}",
                    flush=True,
                )
    finally:
        w51d.terminate_pool(ex)

    save_ckpt()
    print(
        f"[W89 s={args.shard}] DONE in {time.time() - t0:.1f}s | wins={len(wins)} | dS={tot_ds:+.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
