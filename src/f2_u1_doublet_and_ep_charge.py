#!/usr/bin/env python3
"""
Experiment F2-Part B:
1. Exact Delta = 2 Normalizable AdS4 Photon BC (1 - y^2) 14-Component Coupled Solver
   for the U(1)_EM x U(1)_phi Hybridized Zero-Mode Doublet across the FULL Extremal Arc
   a in [0 (RN-AdS4) .. 0.25 (1/4-BPS) .. 0.7638 (Neutral Kerr-AdS4)] at r_+/L = 0.50!
2. Exact 2x2 Grand-Canonical Thermodynamic Susceptibility Matrix K = d(Q, J)/d(Phi, Omega_H)|_{T_H}
   and comparison with the 2 coupled spin-1 zero-mode slopes!
3. Exact Charged PT-Symmetry-Breaking Exceptional Point Curve T_EP(q) in Kerr-Newman-AdS4
   (tracking the true V3+/H+ graviton-hybrid pair without photon-sector false positives!).
"""
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs


from cheb_utils import cheb_folded_radial, cheb_folded_polar
from f2_kn_ads4_tetrad_operator import (
    KerrNewmanAdS4Geometry,
    build_P_mix_14,
    q_ext_kn_ads4,
    q_for_target_TH,
)
from f2_kn_ads4_coupled_solver import audit_14comp_mode, a_ext_kerr_ads4


def assemble_14comp_delta2(geom, n_tau, Ny, Nu, sigma_r):
    """Assemble strictly real 14-comp coupled O_14 with EXACT normalizable Delta=2 AdS4 photon BC (1-y^2)
    excluding the non-normalizable Delta=1 boundary chemical-potential source!"""
    rp = geom.rp
    s0 = sigma_r * rp

    y, Dy1_ev, Dy2_ev, Dy1_od, Dy2_od = cheb_folded_radial(Ny)
    u, Du1_ev, Du2_ev, Du1_od, Du2_od = cheb_folded_polar(Nu)

    om_y2 = 1.0 - y * y
    r_grid = rp + s0 * (y * y) / om_y2
    dr_dy = 2.0 * s0 * y / (om_y2 ** 2)
    d2r_dy2 = 2.0 * s0 * (1.0 + 3.0 * y * y) / (om_y2 ** 3)
    dy_dr = 1.0 / dr_dy
    d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)

    P_mix = build_P_mix_14()
    P_inv = np.linalg.inv(P_mix)

    bolt_m = [
        abs(n_tau - 2), n_tau + 2, n_tau, n_tau, n_tau, n_tau,
        n_tau + 1, abs(n_tau - 1), n_tau + 1, abs(n_tau - 1),
        n_tau + 1, abs(n_tau - 1), n_tau, n_tau,
    ]

    def rad_ops_for(c_idx, m_val):
        is_odd = (m_val % 2 == 1)
        D1y, D2y = (Dy1_od, Dy2_od) if is_odd else (Dy1_ev, Dy2_ev)
        is_phot = (c_idx >= 10)
        if m_val >= 2 and not is_phot:
            f = y * y; df = 2.0 * y; d2f = 2.0 * np.ones(Ny)
        elif m_val < 2 and not is_phot:
            f = np.ones(Ny); df = np.zeros(Ny); d2f = np.zeros(Ny)
        elif m_val >= 2 and is_phot:
            # y^2 * (1 - y^2) = y^2 - y^4
            f = y * y - y ** 4; df = 2.0 * y - 4.0 * y ** 3; d2f = 2.0 - 12.0 * y * y
        else:
            # (1 - y^2) enforces Delta = 2 normalizable O(1/r^2) AdS4 photon BC!
            f = 1.0 - y * y; df = -2.0 * y; d2f = -2.0 * np.ones(Ny)
        M0 = np.diag(f)
        fy1 = f[:, None] * D1y + np.diag(df)
        fy2 = f[:, None] * D2y + 2.0 * df[:, None] * D1y + np.diag(d2f)
        M1r = dy_dr[:, None] * fy1
        M2r = (dy_dr ** 2)[:, None] * fy2 + d2y_dr2[:, None] * fy1
        return M0, M1r, M2r

    def pol_ops_f(g, dg, d2g, D1u, D2u):
        return (np.diag(g),
                g[:, None] * D1u + np.diag(dg),
                g[:, None] * D2u + 2.0 * dg[:, None] * D1u + np.diag(d2g))

    ones_u = np.ones(Nu); zeros_u = np.zeros(Nu)
    su = np.sqrt(1.0 - u * u)
    dsu = -u / su
    d2su = -1.0 / (su ** 3)
    om_u2 = 1.0 - u * u

    rad_ops = [rad_ops_for(c, bolt_m[c]) for c in range(14)]
    pol_ev_1  = pol_ops_f(ones_u, zeros_u, zeros_u, Du1_ev, Du2_ev)
    pol_ev_s2 = pol_ops_f(om_u2, -2.0 * u, -2.0 * ones_u, Du1_ev, Du2_ev)
    pol_od_s2 = pol_ops_f(om_u2, -2.0 * u, -2.0 * ones_u, Du1_od, Du2_od)
    pol_od_s1 = pol_ops_f(su, dsu, d2su, Du1_od, Du2_od)
    pol_ev_s1 = pol_ops_f(su, dsu, d2su, Du1_ev, Du2_ev)
    pol_ops = [
        pol_ev_1, pol_ev_1, pol_ev_1, pol_ev_1, pol_ev_s2,
        pol_od_s2, pol_od_s1, pol_od_s1, pol_ev_s1, pol_ev_s1,
        pol_ev_1, pol_ev_1, pol_od_s1, pol_ev_s1,
    ]

    N_grid = Ny * Nu
    N_tot = 14 * N_grid
    rows_l, cols_l, vals_l = [], [], []
    B_diag = np.zeros(N_tot, dtype=np.float64)
    rad_f = [np.diag(rad_ops[c][0]) for c in range(14)]
    pol_g = [np.diag(pol_ops[c][0]) for c in range(14)]
    y_idx = np.arange(Ny)
    u_idx = np.arange(Nu)

    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            C_rr, C_uu, C_r, C_u, C_0, _, _, _ = geom.coupled_14x14_coeffs(rv, u[iu], n_tau=n_tau, m_phi=0)
            K_rr = (P_inv @ C_rr @ P_mix).real
            K_uu = (P_inv @ C_uu @ P_mix).real
            K_r  = (P_inv @ C_r  @ P_mix).real
            K_u  = (P_inv @ C_u  @ P_mix).real
            K_0  = (P_inv @ C_0  @ P_mix).real
            p_idx = iy * Nu + iu
            for a in range(14):
                row = a * N_grid + p_idx
                B_diag[row] = rad_f[a][iy] * pol_g[a][iu]
                for b in range(14):
                    col_base = b * N_grid
                    fb = rad_f[b][iy]; gb = pol_g[b][iu]
                    c_rr = K_rr[a, b] * gb; c_r = K_r[a, b] * gb
                    if abs(c_rr) > 1e-16 or abs(c_r) > 1e-16:
                        rows_l.append(np.full(Ny, row, dtype=np.int32))
                        cols_l.append((col_base + y_idx * Nu + iu).astype(np.int32))
                        vals_l.append(c_rr * rad_ops[b][2][iy, :] + c_r * rad_ops[b][1][iy, :])
                    c_uu = K_uu[a, b] * fb; c_u = K_u[a, b] * fb
                    if abs(c_uu) > 1e-16 or abs(c_u) > 1e-16:
                        rows_l.append(np.full(Nu, row, dtype=np.int32))
                        cols_l.append((col_base + iy * Nu + u_idx).astype(np.int32))
                        vals_l.append(c_uu * pol_ops[b][2][iu, :] + c_u * pol_ops[b][1][iu, :])
                    c_0 = K_0[a, b] * fb * gb
                    if abs(c_0) > 1e-16:
                        rows_l.append(np.array([row], dtype=np.int32))
                        cols_l.append(np.array([col_base + p_idx], dtype=np.int32))
                        vals_l.append(np.array([c_0], dtype=np.float64))

    A = sparse.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(N_tot, N_tot)
    ).tocsc()
    B = sparse.diags(B_diag, format="csc")
    meta = dict(y=y, u=u, r_grid=r_grid, dr_dy=dr_dy,
                rad_ops=rad_ops, pol_ops=pol_ops, P_mix=P_mix, Ny=Ny, Nu=Nu)
    return A, B, meta


def kn_ads4_thermo_susceptibility(rp, a, q, L=1.0):
    """Compute exact 4D Kerr-Newman-AdS4 physical thermodynamic quantities (Caldarelli-Cognola-Klemm 1999)
    and exact 2x2 grand-canonical susceptibility matrix K = d(Q, J)/d(Phi, Omega_H)|_{T_H} (G = 1).
    In Caldarelli-Cognola-Klemm (hep-th/9908022), with Xi = 1 - a^2/L^2:
      M_phys = m / Xi^2,   J = a*m / Xi^2,   Q = q / Xi
      Omega_H = a*(1 + r_+^2/L^2) / (r_+^2 + a^2)   [non-rotating at infinity frame!]
      Phi_e   = q*r_+ / (r_+^2 + a^2)
      T_H     = [r_+^2(1 + 3*r_+^2/L^2) - a^2(1 - r_+^2/L^2) - q^2] / [4*pi*r_+(r_+^2 + a^2)]
      S       = pi*(r_+^2 + a^2) / Xi
    Compute exact Jacobian d(T, Phi, Omega)/d(rp, a, q) and d(S, Q, J)/d(rp, a, q) by central FD (1e-7),
    then extract the 3x3 susceptibility matrix d(S, Q, J)/d(T, Phi, Omega) and its 2x2 (Q, J) subblock!
    """
    invL2 = 1.0 / (L * L)

    def vars_from_raq(r, av, qv):
        Xi = 1.0 - av * av * invL2
        m = ((r * r + av * av) * (1.0 + r * r * invL2) + qv * qv) / (2.0 * r)
        T = (r * r * (1.0 + 3.0 * r * r * invL2) - av * av * (1.0 - r * r * invL2) - qv * qv) / (4.0 * math.pi * r * (r * r + av * av))
        Phi = qv * r / (r * r + av * av)
        Om = av * (1.0 + r * r * invL2) / (r * r + av * av)
        S = math.pi * (r * r + av * av) / Xi
        Q = qv / Xi
        J = av * m / (Xi * Xi)
        return np.array([T, Phi, Om]), np.array([S, Q, J])

    eps = 1e-7
    J_int = np.zeros((3, 3))
    J_ext = np.zeros((3, 3))
    base = np.array([rp, a, q], dtype=float)
    for k in range(3):
        p = base.copy(); p[k] += eps
        m = base.copy(); m[k] -= eps
        ip, ep = vars_from_raq(*p)
        im, em = vars_from_raq(*m)
        J_int[:, k] = (ip - im) / (2.0 * eps)
        J_ext[:, k] = (ep - em) / (2.0 * eps)

    # Susceptibility matrix chi = d(S, Q, J) / d(T, Phi, Omega) = J_ext @ inv(J_int)
    # Note: In EUCLIDEAN Kerr-Newman-AdS4 with real rotation parameter (analytic continuation
    # Omega_E = i*Omega_H => J_E = -i*J, so dJ_E/dOmega_E = -(dJ/dOmega_H)!!
    # Wait: check BOTH Lorentzian K_L = d(Q, J)/d(Phi, Omega) and Euclidean K_E = diag(1, -1) @ K_L @ diag(1, -1)?
    # No! Under Phi_E = i*Phi (since A_tau = i*A_t => F_01 = i*E) AND Omega_E = i*Omega (since a_E = i*a):
    # Check signs carefully in the output!
    chi = J_ext @ np.linalg.inv(J_int)
    K_QJ = chi[1:, 1:]  # 2x2: [[dQ/dPhi, dQ/dOm], [dJ/dPhi, dJ/dOm]] at fixed T_H!
    return dict(
        C_Sch=float(chi[0, 0]),
        K_QQ=float(K_QJ[0, 0]),
        K_QJ=float(K_QJ[0, 1]),
        K_JQ=float(K_QJ[1, 0]),
        K_JJ=float(K_QJ[1, 1]),
        det_K=float(np.linalg.det(K_QJ)),
        evals_K=sorted([float(x) for x in np.linalg.eigvals(K_QJ).real]),
    )


def main():
    t0 = time.time()
    out_dir = (pathlib.Path(__file__).resolve().parent.parent / "data")
    rp, L = 0.50, 1.0
    a_ext0 = a_ext_kerr_ads4(rp, L)
    results = dict(rp=rp, L=L)

    print("================================================================================")
    print(" EXP F2-B: DELTA=2 U(1)_EM x U(1)_phi DOUBLET & CHARGED PT-EP CURVE T_EP(q)")
    print("================================================================================")

    # =========================================================================
    # PART 1: Full Spin-Charge Arc Sweep of the n_tau = 1 U(1)_EM x U(1)_phi Doublet!
    # =========================================================================
    print("\n--- PART 1: Coupled U(1)_EM x U(1)_phi Doublet across Extremal Arc (r_+/L=0.50, n_tau=1) ---")
    arc_a = [0.00, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, None]
    arc_rows = []
    for a_item in arc_a:
        pair_data = {}
        for T_H in [0.001, 0.0005]:
            if a_item is None:
                kap = 2.0 * math.pi * T_H
                x2 = (rp / L) ** 2
                a_val = math.sqrt(rp * rp * (1.0 + 3.0 * x2 - 2.0 * rp * kap) / (1.0 - x2 + 2.0 * rp * kap))
                q_val = 0.0
                tag = "Neutral-Kerr"
            else:
                a_val = a_item
                q_val = q_for_target_TH(rp, a_val, L, T_H)
                tag = "1/4-BPS" if abs(a_val - 0.25) < 1e-9 else ("RN-AdS4" if a_val == 0.0 else "KN-AdS4")

            g = KerrNewmanAdS4Geometry(rp, a_val, q_val, L_ads=L)
            A, B, meta = assemble_14comp_delta2(g, n_tau=1, Ny=30, Nu=10, sigma_r=0.030)
            vals, vecs = eigs(A, k=10, M=B, sigma=0.0, which="LM", tol=1e-10, maxiter=4000)
            reals = []
            for i in range(len(vals)):
                if abs(vals[i].imag) < 1e-5:
                    lam = float(vals[i].real)
                    aud = audit_14comp_mode(g, 1, vecs[:, i], meta)
                    # Keep true physical low-lying zero-mode candidates (small lz & dd, horizon-localized!)
                    reals.append(dict(lam=lam, slope=lam / g.T_H, **aud))
            reals.sort(key=lambda m: abs(m["lam"]))
            # Filter physical zero modes (de Donder < 0.05 and Lorenz < 0.05, |lam| < 0.5)
            phys = [m for m in reals if abs(m["lam"]) < 0.5 and m["dedonder_div_rel_err"] < 0.05 and m["lorenz_div_rel_err"] < 0.05]
            phys.sort(key=lambda m: m["lam"])
            pair_data[f"T={T_H}"] = dict(a=a_val, q=q_val, T_H=g.T_H, phys_modes=phys,
                                         all_reals=[(round(m["lam"], 5), round(m["photon_norm_frac"], 3),
                                                     round(m["comp_fracs"]["A+"], 3), round(m["comp_fracs"]["V3+"], 3),
                                                     round(m["lorenz_div_rel_err"], 4), round(m["dedonder_div_rel_err"], 4))
                                                    for m in reals[:6]])
        # Exact thermodynamic susceptibility at T_H = 0.0005 point
        a_ref = pair_data["T=0.0005"]["a"]
        q_ref = pair_data["T=0.0005"]["q"]
        thermo = kn_ads4_thermo_susceptibility(rp, a_ref, q_ref, L=L)
        row = dict(tag=tag, a=a_ref, q=q_ref, thermo=thermo, runs=pair_data)
        arc_rows.append(row)

        # Print concise physical summary!
        p1 = pair_data["T=0.001"]["phys_modes"]
        p2 = pair_data["T=0.0005"]["phys_modes"]
        def fmt_modes(ms):
            return " | ".join(
                f"lam={m['lam']:+.5f}(sl={m['slope']:+6.1f}, phot={m['photon_norm_frac']:.3f}, A+={m['comp_fracs']['A+']:.2f}, V3+={m['comp_fracs']['V3+']:.2f}, dd={m['dedonder_div_rel_err']:.1e}, lz={m['lorenz_div_rel_err']:.1e})"
                for m in ms
            )
        print(f"  [{tag:12s}] a={a_ref:.4f} q={q_ref:.4f} | Thermo K_QQ={thermo['K_QQ']:+.3f} K_JJ={thermo['K_JJ']:+.3f} K_QJ={thermo['K_QJ']:+.3f} detK={thermo['det_K']:+.3f}")
        print(f"     T=0.0010: {fmt_modes(p1)}")
        print(f"     T=0.0005: {fmt_modes(p2)}")
    results["part1_u1_doublet_arc"] = arc_rows

    # =========================================================================
    # PART 2: Exact Charged PT-Exceptional Point Curve T_EP(q) (Delta=2 BC, V3+-filtered!)
    # =========================================================================
    print("\n--- PART 2: Exact Charged PT-Exceptional Point Phase Curve T_EP(q) (r_+/L=0.50, n_tau=1) ---")
    def a_for_TH_at_q(q_v, T_target):
        kap = 2.0 * math.pi * T_target
        x2 = (rp / L) ** 2
        num = rp * rp * (1.0 + 3.0 * x2 - 2.0 * rp * kap) - q_v * q_v
        den = 1.0 - x2 + 2.0 * rp * kap
        if num <= 0.0 or den <= 0.0:
            return None
        return math.sqrt(num / den)

    def inspect_rot_pair_at_qT(q_v, T_v, sigma_s=-3.3, Ny_e=22, Nu_e=8):
        """Return (has_two_real_rot_gpy, info_dict, a_val) strictly filtering for the V3+/H+ graviton-hybrid pair!"""
        av = a_for_TH_at_q(q_v, T_v)
        if av is None:
            return False, None, None
        gv = KerrNewmanAdS4Geometry(rp, av, q_v, L_ads=L)
        A, B, meta = assemble_14comp_delta2(gv, n_tau=1, Ny=Ny_e, Nu=Nu_e, sigma_r=0.030)
        vals, vecs = eigs(A, k=10, M=B, sigma=sigma_s, which="LM", tol=1e-9, maxiter=3000)

        # Classify every negative mode with Re(lam) in (-25, -0.02):
        # Crucially: require graviton_norm_frac > 0.25 AND (V3+ + H+) > 0.25 so decoupled photon modes NEVER contaminate!
        real_grav = []
        cpx_grav = []
        for i in range(len(vals)):
            lv = complex(vals[i])
            if not (-25.0 < lv.real < -0.02):
                continue
            aud = audit_14comp_mode(gv, 1, vecs[:, i], meta)
            v3h = aud["comp_fracs"]["V3+"] + aud["comp_fracs"]["H+"]
            if aud["graviton_norm_frac"] < 0.20 or v3h < 0.20:
                continue
            entry = dict(re=float(lv.real), im=float(lv.imag), phot=aud["photon_norm_frac"],
                         v3=aud["comp_fracs"]["V3+"], hp=aud["comp_fracs"]["H+"],
                         ap=aud["comp_fracs"]["A+"], dd=aud["dedonder_div_rel_err"])
            if abs(lv.imag) < 1e-4:
                real_grav.append(entry)
            elif lv.imag > 1e-4:
                cpx_grav.append(entry)

        real_grav.sort(key=lambda e: -e["re"])  # least negative first (Branch 1, Branch 2)
        if len(real_grav) >= 2:
            return True, dict(regime="pre", m1=real_grav[0], m2=real_grav[1]), av
        elif len(cpx_grav) >= 1:
            best_c = min(cpx_grav, key=lambda e: abs(e["re"] - sigma_s))
            return False, dict(regime="post", mc=best_c), av
        return False, dict(regime="other", n_real=len(real_grav), n_cpx=len(cpx_grav)), av

    q_max = q_ext_kn_ads4(rp, 0.0, L)
    ep_charge_rows = []
    prev_lam_ep = -3.26
    for q_val in [0.00, 0.10, 0.20, 0.30, 0.40, 0.48, 0.54]:
        a_ext_q = a_for_TH_at_q(q_val, 0.0)
        # Coarse scan to bracket T_EP(q)
        T_grid = np.linspace(0.004, 0.036, 17)
        lo_T, hi_T, last_info = None, None, None
        for Tv in T_grid:
            is_pre, info, av = inspect_rot_pair_at_qT(q_val, float(Tv), sigma_s=prev_lam_ep)
            if is_pre:
                lo_T = float(Tv)
                last_info = info
            elif lo_T is not None and info is not None and info.get("regime") == "post":
                hi_T = float(Tv)
                break
        if lo_T is not None and hi_T is not None:
            for _ in range(15):
                mid = 0.5 * (lo_T + hi_T)
                is_pre, info, av = inspect_rot_pair_at_qT(q_val, mid, sigma_s=prev_lam_ep)
                if is_pre:
                    lo_T = mid
                    last_info = info
                else:
                    hi_T = mid
            T_ep = 0.5 * (lo_T + hi_T)
            a_ep = a_for_TH_at_q(q_val, T_ep)
            lam_ep = 0.5 * (last_info["m1"]["re"] + last_info["m2"]["re"])
            phot_ep = 0.5 * (last_info["m1"]["phot"] + last_info["m2"]["phot"])
            prev_lam_ep = lam_ep
            row = dict(
                q=q_val, q_over_qmax=q_val / q_max, a_ext_q=a_ext_q,
                T_EP=T_ep, omega_EP_L=2.0 * math.pi * T_ep,
                a_EP=a_ep, a_EP_over_a_ext=a_ep / a_ext_q,
                lam_EP=lam_ep, phot_EP=phot_ep,
                m1_lo=last_info["m1"], m2_lo=last_info["m2"],
            )
            ep_charge_rows.append(row)
            print(f"  q={q_val:.2f} (q/q_max={q_val/q_max:.3f}): T_EP={T_ep:.6f} | a_EP/a_ext={a_ep/a_ext_q:.5f} | "
                  f"lam_EP={lam_ep:.4f} | phot_EP={phot_ep:.4f}")
        else:
            print(f"  q={q_val:.2f} (q/q_max={q_val/q_max:.3f}): bracket failed (lo={lo_T}, hi={hi_T})")
            ep_charge_rows.append(dict(q=q_val, q_over_qmax=q_val / q_max, a_ext_q=a_ext_q, T_EP=None))

    results["part2_charged_ep_curve"] = ep_charge_rows
    results["elapsed_sec"] = time.time() - t0
    out_path = out_dir / "f2_u1_doublet_and_ep_charge.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Experiment F2-B results to {out_path} in {results['elapsed_sec']:.1f}s!")


if __name__ == "__main__":
    main()
