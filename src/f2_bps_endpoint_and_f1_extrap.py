#!/usr/bin/env python3
"""
Experiment F2-Part C (Precision Closing Audit):
1. Map the exact termination of the charged PT-EP phase boundary T_EP(q) -> 0
   as q -> q_BPS = 0.625 (at q = 0.57, 0.59, 0.605, 0.615, plus sub-BPS q = 0.640 null test!).
2. Verify the exact simple-pole divergence |slope_2(a)| ~ C / |a - a_BPS| on BOTH sides of
   the 1/4-BPS supersymmetric locus a_BPS = 0.250 (at a = 0.22, 0.235, 0.265, 0.28, T_H = 0.0005).
3. Compute the exact flat-space 4D Kerr (r_+/L -> 0) extrapolation of Experiment F1!
"""
import json
import math
import pathlib
import time
import numpy as np
from scipy.sparse.linalg import eigs

from f2_kn_ads4_tetrad_operator import KerrNewmanAdS4Geometry, q_ext_kn_ads4, q_for_target_TH
from f2_kn_ads4_coupled_solver import audit_14comp_mode
from f2_u1_doublet_and_ep_charge import assemble_14comp_delta2, kn_ads4_thermo_susceptibility


def main():
    t0 = time.time()
    out_dir = (pathlib.Path(__file__).resolve().parent.parent / "data")
    rp, L = 0.50, 1.0
    q_bps = rp * (1.0 + rp * rp / (L * L))  # 0.625 exactly!
    q_max = q_ext_kn_ads4(rp, 0.0, L)
    out = dict(rp=rp, L=L, q_bps=q_bps, q_max=q_max)

    # ---- 1. Flat-space Kerr (r_+/L -> 0) extrapolation of Exp F1 ----
    print("=== 1. Exp F1 Flat-Space 4D Kerr (r_+/L -> 0) Extrapolation ===")
    f1 = json.loads((out_dir / "f1_pt_exceptional_point_phase_diagram.json").read_text())
    p2 = f1["phase_boundary_rp_sweep"]
    xs, omr, omm, lrp, grp, aae = [], [], [], [], [], []
    f1_table = []
    for row in p2:
        x = row["rp_over_L"]
        n1 = row["n1"]
        T1 = n1["T_EP"]
        ar = n1["a_EP_over_a_ext"]
        a_ep = n1["a_EP"]
        le = n1["lambda_EP_rp2"]
        ge = row["static_GPY_rp2"]
        om_r = 2.0 * math.pi * T1 * x
        # Exact finite-T_EP Boyer-Lindquist mass m_EP (converges to flat Kerr ADM mass M_EP as r_+/L -> 0!)
        m_ep = (x * x + a_ep * a_ep) * (1.0 + x * x) / (2.0 * x)
        om_M = 2.0 * math.pi * T1 * m_ep
        xs.append(x * x); omr.append(om_r); omm.append(om_M); lrp.append(le); grp.append(ge); aae.append(a_ep / m_ep)
        f1_table.append(dict(x=x, T1=T1, om_rp=om_r, om_M_EP=om_M, chi_EP_a_over_m=a_ep / m_ep,
                             a_over_ae=ar, lam_rp2=le, lam_M_EP2=n1["lambda_EP"] * m_ep * m_ep, gpy_rp2=ge,
                             ratio_2T2_T1=row["ratio_n2T2_over_n1T1"]))
        print(f"  x={x:4.2f} | T_EP={T1:.6f} | om*rp={om_r:.5f} | om*M_EP={om_M:.5f} | a_EP/M_EP={a_ep/m_ep:.5f} | lam*rp2={le:.5f} | GPY*rp2={ge:.4f}")
    extrap = {}
    for name, arr in [("omega_EP_rp", omr), ("omega_EP_M_EP", omm), ("chi_EP_a_over_M_EP", aae),
                      ("lam_EP_rp2", lrp), ("GPY_rp2", grp)]:
        c = np.polyfit(xs[-4:], arr[-4:], 2)
        extrap[name] = float(c[2])
        print(f"  Flat-Kerr (r_+/L -> 0) extrapolation {name:20s} = {c[2]:.5f}")
    out["f1_flat_kerr_extrap"] = extrap

    # ---- 2. Exact 1/4-BPS Simple-Pole Audit of Mode 2 Slope around a_BPS = 0.250 ----
    print("\n=== 2. Exact 1/4-BPS Simple-Pole Scaling |slope_2(a)| ~ C/|a - a_BPS| (T_H = 0.0005) ===")
    pole_rows = []
    for av in [0.220, 0.235, 0.265, 0.280]:
        T_H = 0.0005
        qv = q_for_target_TH(rp, av, L, T_H)
        g = KerrNewmanAdS4Geometry(rp, av, qv, L_ads=L)
        A, B, meta = assemble_14comp_delta2(g, n_tau=1, Ny=30, Nu=10, sigma_r=0.030)
        vals, vecs = eigs(A, k=10, M=B, sigma=0.0, which="LM", tol=1e-10, maxiter=4000)
        phys = []
        for i in range(len(vals)):
            if abs(vals[i].imag) < 1e-5:
                lv = float(vals[i].real)
                aud = audit_14comp_mode(g, 1, vecs[:, i], meta)
                if abs(lv) < 0.8 and aud["dedonder_div_rel_err"] < 0.05 and aud["lorenz_div_rel_err"] < 0.05:
                    phys.append(dict(lam=lv, slope=lv / g.T_H, phot=aud["photon_norm_frac"],
                                     ap=aud["comp_fracs"]["A+"], v3=aud["comp_fracs"]["V3+"],
                                     dd=aud["dedonder_div_rel_err"], lz=aud["lorenz_div_rel_err"]))
        phys.sort(key=lambda m: abs(m["lam"]))
        th = kn_ads4_thermo_susceptibility(rp, av, qv, L=L)
        M_K = np.array([[th["K_QQ"], th["K_QJ"]], [th["K_JQ"], th["K_JJ"]]])
        ev_K = sorted([float(x) for x in np.linalg.eigvals(M_K).real], key=lambda x: abs(x))
        m_r = phys[0]  # finite U(1)_R mode
        # pick pole mode (largest |lam| among physical zero modes with right sign: >0 for a<0.25, <0 for a>0.25)
        cands2 = [m for m in phys[1:] if (m["lam"] > 0 if av < 0.25 else m["lam"] < 0)]
        m_p = cands2[0] if cands2 else None
        da = av - 0.25
        res_prod = (m_p["slope"] * (-da)) if m_p else None
        pole_rows.append(dict(a=av, da=da, q=qv, K1=ev_K[0], K2=ev_K[1], mode_R=m_r, mode_pole=m_p,
                              slope2_times_neg_da=res_prod))
        p2_str = f"sl2={m_p['slope']:+7.1f} (sl2*(a_BPS-a)={res_prod:+.2f}, phot={m_p['phot']:.3f})" if m_p else "sl2=NONE"
        print(f"  a={av:.3f} (da={da:+.3f}): K2={ev_K[1]:+8.2f} | sl1_R={m_r['slope']:+6.2f} (phot={m_r['phot']:.3f}) | {p2_str}")
    out["bps_pole_audit"] = pole_rows

    # ---- 3. Exact Termination of Charged PT-EP Curve T_EP(q) -> 0 at q_BPS = 0.625 ----
    print("\n=== 3. Termination of Charged PT-EP Phase Boundary T_EP(q) -> 0 as q -> q_BPS = 0.625 ===")
    def a_for_TH_at_q(q_v, T_target):
        kap = 2.0 * math.pi * T_target
        x2 = (rp / L) ** 2
        num = rp * rp * (1.0 + 3.0 * x2 - 2.0 * rp * kap) - q_v * q_v
        den = 1.0 - x2 + 2.0 * rp * kap
        if num <= 0.0 or den <= 0.0:
            return None
        return math.sqrt(num / den)

    def inspect_rot_pair(q_v, T_v, sigma_s=-2.8, Ny_e=22, Nu_e=8):
        av = a_for_TH_at_q(q_v, T_v)
        if av is None:
            return False, None, None
        gv = KerrNewmanAdS4Geometry(rp, av, q_v, L_ads=L)
        A, B, meta = assemble_14comp_delta2(gv, n_tau=1, Ny=Ny_e, Nu=Nu_e, sigma_r=0.030)
        vals, vecs = eigs(A, k=10, M=B, sigma=sigma_s, which="LM", tol=1e-9, maxiter=3000)
        real_g, cpx_g = [], []
        for i in range(len(vals)):
            lv = complex(vals[i])
            if not (-25.0 < lv.real < -0.02):
                continue
            aud = audit_14comp_mode(gv, 1, vecs[:, i], meta)
            v3h = aud["comp_fracs"]["V3+"] + aud["comp_fracs"]["H+"]
            if aud["graviton_norm_frac"] < 0.20 or v3h < 0.20:
                continue
            e = dict(re=float(lv.real), im=float(lv.imag), phot=aud["photon_norm_frac"],
                     v3=aud["comp_fracs"]["V3+"], hp=aud["comp_fracs"]["H+"], dd=aud["dedonder_div_rel_err"])
            if abs(lv.imag) < 1e-4:
                real_g.append(e)
            elif lv.imag > 1e-4:
                cpx_g.append(e)
        real_g.sort(key=lambda e: -e["re"])
        if len(real_g) >= 2:
            return True, dict(regime="pre", m1=real_g[0], m2=real_g[1]), av
        elif len(cpx_g) >= 1:
            return False, dict(regime="post", mc=min(cpx_g, key=lambda e: abs(e["re"] - sigma_s))), av
        return False, dict(regime="other", n_real=len(real_g), n_cpx=len(cpx_g)), av

    ep_tail = []
    prev_lam = -3.00
    for q_val, T_hi_init in [(0.57, 0.011), (0.59, 0.009), (0.605, 0.007), (0.615, 0.005)]:
        a_ext_q = a_for_TH_at_q(q_val, 0.0)
        T_grid = np.linspace(0.0004, T_hi_init, 14)
        lo_T, hi_T, last_info = None, None, None
        for Tv in T_grid:
            is_pre, info, _ = inspect_rot_pair(q_val, float(Tv), sigma_s=prev_lam)
            if is_pre:
                lo_T = float(Tv); last_info = info
            elif lo_T is not None and info is not None and info.get("regime") == "post":
                hi_T = float(Tv); break
        if lo_T is not None and hi_T is not None:
            for _ in range(13):
                mid = 0.5 * (lo_T + hi_T)
                is_pre, info, _ = inspect_rot_pair(q_val, mid, sigma_s=prev_lam)
                if is_pre:
                    lo_T = mid; last_info = info
                else:
                    hi_T = mid
            T_ep = 0.5 * (lo_T + hi_T)
            a_ep = a_for_TH_at_q(q_val, T_ep)
            lam_ep = 0.5 * (last_info["m1"]["re"] + last_info["m2"]["re"])
            phot_ep = 0.5 * (last_info["m1"]["phot"] + last_info["m2"]["phot"])
            prev_lam = lam_ep
            ep_tail.append(dict(q=q_val, dq_bps=q_bps - q_val, a_ext_q=a_ext_q, T_EP=T_ep,
                                a_EP=a_ep, a_EP_over_a_ext=a_ep / a_ext_q, lam_EP=lam_ep, phot_EP=phot_ep))
            print(f"  q={q_val:.3f} (q_BPS-q={q_bps-q_val:.3f}): T_EP={T_ep:.6f} | a_EP/a_ext={a_ep/a_ext_q:.5f} | "
                  f"lam_EP={lam_ep:.4f} | phot_EP={phot_ep:.4f}")
        else:
            print(f"  q={q_val:.3f} (q_BPS-q={q_bps-q_val:.3f}): bracket failed (lo={lo_T}, hi={hi_T})")
            ep_tail.append(dict(q=q_val, dq_bps=q_bps - q_val, T_EP=None))

    # Sub-BPS null test at q = 0.640 > q_BPS = 0.625 (confirm NO PT-EP at any T_H in [0.0005 .. 0.006]!)
    sub_bps_checks = []
    for Tv in [0.0005, 0.002, 0.004]:
        is_pre, info, av = inspect_rot_pair(0.640, Tv, sigma_s=-2.5)
        sub_bps_checks.append(dict(q=0.640, T_H=Tv, a=av, is_pre=is_pre, regime=info.get("regime") if info else None))
    print(f"  Sub-BPS null test (q=0.640 > q_BPS=0.625): {sub_bps_checks}")
    out["ep_tail_to_bps"] = ep_tail
    out["sub_bps_null_test"] = sub_bps_checks
    out["elapsed_sec"] = time.time() - t0

    out_path = out_dir / "f2_bps_endpoint_and_f1_extrap.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved closing audit to {out_path} in {out['elapsed_sec']:.1f}s!")


if __name__ == "__main__":
    main()
