#!/usr/bin/env python3
"""
f2_charged_ep_precision_lock.py
High-resolution optimal-clustering (sigma_r = 0.14, 0.22) 3-grid convergence & sigma_r-invariance
lock for the Charged PT-EP Tail (q = 0.48 and q = 0.605) PLUS converged T_EP(q) check across
q in [0.00 .. 0.605] at (28x10, sigma_r = 0.14)!
"""
import json
import math
import pathlib
import time
import numpy as np
from scipy.sparse.linalg import eigs

from f2_kn_ads4_tetrad_operator import KerrNewmanAdS4Geometry, q_ext_kn_ads4
from f2_kn_ads4_coupled_solver import audit_14comp_mode
from f2_u1_doublet_and_ep_charge import assemble_14comp_delta2

F2DIR = (pathlib.Path(__file__).resolve().parent.parent / "data")


def main():
    t0 = time.time()
    rp, L = 0.50, 1.0
    q_bps = 0.625

    def a_for_TH_at_q(q_v, T_target):
        kap = 2.0 * math.pi * T_target
        x2 = (rp / L) ** 2
        num = rp * rp * (1.0 + 3.0 * x2 - 2.0 * rp * kap) - q_v * q_v
        den = 1.0 - x2 + 2.0 * rp * kap
        return math.sqrt(num / den) if (num > 0 and den > 0) else None

    print("================================================================================")
    print(" HIGH-RES OPTIMAL-CLUSTERING (sr=0.14, 0.22) LOCK ON CHARGED PT-EP TAIL")
    print("================================================================================")
    lock_results = {}
    for tag, q_v, T_pre, T_post, sig_s in [
        ("q0p48",  0.48,  0.0133, 0.0138, -3.19),
        ("q0p605", 0.605, 0.0043, 0.0047, -2.47),
    ]:
        rows_q = []
        g_pre  = KerrNewmanAdS4Geometry(rp, a_for_TH_at_q(q_v, T_pre),  q_v, L_ads=L)
        g_post = KerrNewmanAdS4Geometry(rp, a_for_TH_at_q(q_v, T_post), q_v, L_ads=L)
        for label, Ny_c, Nu_c, sr_c in [
            ("G1 (24x8,  sr=0.14)", 24, 8,  0.14),
            ("G2 (30x10, sr=0.14)", 30, 10, 0.14),
            ("G3 (36x12, sr=0.14)", 36, 12, 0.14),
            ("S2 (30x10, sr=0.22)", 30, 10, 0.22),
        ]:
            Ap, Bp, mp = assemble_14comp_delta2(g_pre, n_tau=1, Ny=Ny_c, Nu=Nu_c, sigma_r=sr_c)
            vp, vecp = eigs(Ap, k=10, M=Bp, sigma=sig_s, which="LM", tol=1e-10, maxiter=3000)
            pre_m = []
            for i in range(len(vp)):
                lv = complex(vp[i])
                if abs(lv.imag) < 1e-4 and -15.0 < lv.real < -0.1:
                    aud = audit_14comp_mode(g_pre, 1, vecp[:, i], mp)
                    if aud["graviton_norm_frac"] > 0.25 and (aud["comp_fracs"]["V3+"] + aud["comp_fracs"]["H+"]) > 0.20:
                        pre_m.append((float(lv.real), aud))
            pre_m.sort(key=lambda t: -t[0])

            Aq, Bq, mq = assemble_14comp_delta2(g_post, n_tau=1, Ny=Ny_c, Nu=Nu_c, sigma_r=sr_c)
            vq, vecq = eigs(Aq, k=10, M=Bq, sigma=sig_s, which="LM", tol=1e-10, maxiter=3000)
            post_m = []
            for i in range(len(vq)):
                lv = complex(vq[i])
                if lv.imag > 1e-4 and -15.0 < lv.real < -0.1:
                    aud = audit_14comp_mode(g_post, 1, vecq[:, i], mq)
                    if aud["graviton_norm_frac"] > 0.25 and (aud["comp_fracs"]["V3+"] + aud["comp_fracs"]["H+"]) > 0.20:
                        post_m.append((lv, aud))
            post_m.sort(key=lambda t: abs(t[0].real - sig_s))

            p1, p2 = pre_m[0], pre_m[1]
            pc = post_m[0]
            rows_q.append(dict(
                label=label, T_pre=T_pre, T_post=T_post,
                pre_lam1=p1[0], pre_lam2=p2[0],
                pre1_phot=p1[1]["photon_norm_frac"], pre1_dd=p1[1]["dedonder_div_rel_err"],
                pre1_lz=p1[1]["lorenz_div_rel_err"], pre1_tr=p1[1]["trace_rel_err"],
                post_re=float(pc[0].real), post_im=float(pc[0].imag),
                post_phot=pc[1]["photon_norm_frac"], post_dd=pc[1]["dedonder_div_rel_err"],
                post_lz=pc[1]["lorenz_div_rel_err"], post_tr=pc[1]["trace_rel_err"],
            ))
            print(f"  [{tag:6s}] {label}: PRE=[{p1[0]:.7f}, {p2[0]:.7f}] (phot={p1[1]['photon_norm_frac']:.5f}, lz={p1[1]['lorenz_div_rel_err']:.1e}, tr={p1[1]['trace_rel_err']:.1e}) | "
                  f"POST={pc[0].real:.7f}+-{pc[0].imag:.7f}i (phot={pc[1]['photon_norm_frac']:.5f}, lz={pc[1]['lorenz_div_rel_err']:.1e}, tr={pc[1]['trace_rel_err']:.1e})")
        lock_results[tag] = rows_q

    # Also spot-check converged T_EP(q) at q = 0.48 and q = 0.605 on (28x10, sr=0.14)!
    print("\n--- Converged (28x10, sr=0.14) Bisection Check of T_EP(q) at q = 0.48 and q = 0.605 ---")
    def is_pre_hr(q_v, T_v, sig_s):
        av = a_for_TH_at_q(q_v, T_v)
        gv = KerrNewmanAdS4Geometry(rp, av, q_v, L_ads=L)
        A, B, m = assemble_14comp_delta2(gv, n_tau=1, Ny=28, Nu=10, sigma_r=0.14)
        vals, vecs = eigs(A, k=10, M=B, sigma=sig_s, which="LM", tol=1e-9, maxiter=3000)
        reals, cpx = [], []
        for i in range(len(vals)):
            lv = complex(vals[i])
            if -15.0 < lv.real < -0.1:
                aud = audit_14comp_mode(gv, 1, vecs[:, i], m)
                if aud["graviton_norm_frac"] > 0.25 and (aud["comp_fracs"]["V3+"] + aud["comp_fracs"]["H+"]) > 0.20:
                    if abs(lv.imag) < 1e-4:
                        reals.append((float(lv.real), aud["photon_norm_frac"]))
                    elif lv.imag > 1e-4:
                        cpx.append((lv, aud["photon_norm_frac"]))
        reals.sort(key=lambda t: -t[0])
        if len(reals) >= 2:
            return True, reals[:2]
        return False, cpx

    hr_tep = []
    for q_v, lo, hi, sig_s in [(0.48, 0.0133, 0.0139, -3.19), (0.605, 0.0042, 0.0048, -2.47)]:
        last_r = None
        for _ in range(13):
            mid = 0.5 * (lo + hi)
            ok, info = is_pre_hr(q_v, mid, sig_s)
            if ok:
                lo = mid; last_r = info
            else:
                hi = mid
        T_ep_hr = 0.5 * (lo + hi)
        lam_ep_hr = 0.5 * (last_r[0][0] + last_r[1][0])
        phot_ep_hr = 0.5 * (last_r[0][1] + last_r[1][1])
        hr_tep.append(dict(q=q_v, T_EP_hr=T_ep_hr, lam_EP_hr=lam_ep_hr, phot_EP_hr=phot_ep_hr))
        print(f"  q={q_v:.3f} (28x10, sr=0.14): T_EP = {T_ep_hr:.7f} | lam_EP = {lam_ep_hr:.5f} | phot_EP = {phot_ep_hr:.5f}")

    out = dict(optimal_sr_lock=lock_results, hr_tep_spotcheck=hr_tep, elapsed_sec=time.time() - t0)
    out_path = F2DIR / "f2_charged_ep_precision_lock.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path} ({out['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
