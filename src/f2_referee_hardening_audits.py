#!/usr/bin/env python3
"""
f2_referee_hardening_audits.py
Complete Referee-Hardening Audit Suite for Frontier Phase 2 (14-Component KN-AdS4):
  1. 5-Component Coupled Faddeev-Popov Ghost Exclusion Test on Rotating Charged KN-AdS4:
     - 4-component de Donder vector ghost: (O_gh^vec xi)_a = (-nabla^2 delta_a^b - R_a^b) xi_b
       (where R_{ab} = Lambda * delta_{ab} + T_{ab} includes exact Maxwell stress-energy!)
     - 1-component Lorenz U(1) scalar ghost: O_gh^U1 chi = -nabla^2 chi
     - Pointwise non-circular self-audit (< 1e-12) + full 2D spectral solve in BOTH polar
       parities (even_u, odd_u) at 1/4-BPS (n_tau = 1, 2) and Charged PT-EP (q = 0.48, 0.605).
  2. 3-Grid & sigma_r-Invariance Audit of the 1/4-BPS U(1)_R Graviphoton Zero Mode (n_tau = 1)
     and Spin-2 Schwarzian Mode (n_tau = 2).
  3. High-Res 3-Grid ((22x8) -> (28x10) -> (34x12)) & sigma_r-Invariance Audit of the
     Charged PT-EP Tail (q = 0.48 and q = 0.605) on BOTH sides of T_EP(q)!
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
from f2_kn_ads4_tetrad_operator import KerrNewmanAdS4Geometry, q_for_target_TH
from f2_kn_ads4_coupled_solver import audit_14comp_mode
from f2_u1_doublet_and_ep_charge import assemble_14comp_delta2

F2DIR = (pathlib.Path(__file__).resolve().parent.parent / "data")


def kn_vector_ghost_4x4_coeffs(geom, r, u, n_tau=0, m_phi=0):
    """Exact 4x4 PDE coefficients of (O_gh^vec xi)_b = (-nabla^2 xi)_b - R_{bc} xi^c
    on 4D Kerr-Newman-AdS4 (note R_{bc} = Lambda delta_{bc} + T_{bc}!)."""
    (_, einv, _, om, deinv_dr, deinv_du, dom_dr, dom_du, R, _, _, T_em) = geom.full_geom_at_point(r, u)
    ik_tau = 1j * n_tau * geom.kappa
    ik_phi = 1j * m_phi
    s = np.zeros(4, dtype=np.complex128)
    s[0] = einv[0, 0] * ik_tau + einv[3, 0] * ik_phi
    s[3] = einv[0, 3] * ik_tau + einv[3, 3] * ik_phi
    e1r = einv[1, 1]; e2u = einv[2, 2]
    de1r_dr = deinv_dr[1, 1]; de2u_du = deinv_du[2, 2]
    div_vec = np.einsum("cce->e", om)
    Ric = np.einsum("abad->bd", R)

    I4 = np.eye(4, dtype=np.complex128)
    W1 = [om[c].copy() for c in range(4)]
    C_rr = -(e1r * e1r) * I4
    C_uu = -(e2u * e2u) * I4
    C_r  = -((e1r * de1r_dr + div_vec[1] * e1r) * I4 + 2.0 * e1r * W1[1])
    C_u  = -((e2u * de2u_du + div_vec[2] * e2u) * I4 + 2.0 * e2u * W1[2])
    D0 = s[0] * I4 + W1[0]
    D3 = s[3] * I4 + W1[3]
    C_0 = -(D0 @ D0 + D3 @ D3 + e1r * dom_dr[1] + W1[1] @ W1[1] + e2u * dom_du[2] + W1[2] @ W1[2])
    for c_i in range(4):
        C_0 -= div_vec[c_i] * (s[c_i] * I4 + W1[c_i])
    # Subtract R_{bc} xi^c (exact de Donder vector ghost mass term: -R_{bc} = +3/L^2 delta_{bc} - T_{bc}!)
    C_0 -= Ric
    return C_rr, C_uu, C_r, C_u, C_0, Ric, T_em


def kn_scalar_ghost_coeffs(geom, r, u, n_tau=0, m_phi=0):
    """Exact scalar U(1) Lorenz ghost operator O_gh^U1 chi = -nabla^2 chi."""
    (_, einv, _, om, deinv_dr, deinv_du, _, _, _, _, _, _) = geom.full_geom_at_point(r, u)
    ik_tau = 1j * n_tau * geom.kappa
    ik_phi = 1j * m_phi
    s0 = einv[0, 0] * ik_tau + einv[3, 0] * ik_phi
    s3 = einv[0, 3] * ik_tau + einv[3, 3] * ik_phi
    e1r = einv[1, 1]; e2u = einv[2, 2]
    div_vec = np.einsum("cce->e", om)
    c_rr = -(e1r * e1r)
    c_uu = -(e2u * e2u)
    c_r  = -(e1r * deinv_dr[1, 1] + div_vec[1] * e1r)
    c_u  = -(e2u * deinv_du[2, 2] + div_vec[2] * e2u)
    c_0  = -(s0 * s0 + s3 * s3 + div_vec[0] * s0 + div_vec[3] * s3)
    return c_rr, c_uu, c_r, c_u, c_0


def self_audit_ghost_operators():
    """Non-circular pointwise self-audit of KN-AdS4 vector ghost and scalar U(1) ghost operators."""
    g = KerrNewmanAdS4Geometry(0.5, 0.25, 0.62, L_ads=1.0)
    r0, u0 = 0.74, 0.37
    # 1. Vector ghost difference vs photon O_aa block MUST equal EXACTLY -2 * R_{ab} = -2*(Lambda delta + T_em)!
    _, _, _, _, C0_14, R14, _, T14 = g.coupled_14x14_coeffs(r0, u0, n_tau=2, m_phi=1)
    Crr_v, Cuu_v, Cr_v, Cu_v, C0_v, Ric_v, T_v = kn_vector_ghost_4x4_coeffs(g, r0, u0, n_tau=2, m_phi=1)
    diff_phot_vec = float(np.max(np.abs((C0_14[10:, 10:] - C0_v) - 2.0 * Ric_v)))
    # 2. Independent direct FD check of -nabla^2 chi on scalar chi(r, u) = exp(0.4*r - 0.5*u)
    c_rr, c_uu, c_r, c_u, c_0 = kn_scalar_ghost_coeffs(g, r0, u0, n_tau=2, m_phi=0)
    kr, ku = 0.41, -0.53
    op_sc = c_rr * kr * kr + c_uu * ku * ku + c_r * kr + c_u * ku + c_0
    # Independent coordinate-form check: -1/sqrt(g) d_mu (sqrt(g) g^{mu nu} d_nu chi)
    def chi_f(rv, uv):
        return np.exp(kr * (rv - r0) + ku * (uv - u0))
    def grad_chi(rv, uv):
        _, ei, _, _, _, _, _, _, _, _, _, _ = g.full_geom_at_point(rv, uv)
        s0p = ei[0, 0] * (1j * 2 * g.kappa); s3p = ei[0, 3] * (1j * 2 * g.kappa)
        v = chi_f(rv, uv)
        return np.array([s0p * v, ei[1, 1] * kr * v, ei[2, 2] * ku * v, s3p * v], dtype=np.complex128)
    h = 1e-4
    g0 = grad_chi(r0, u0)
    gr = (-grad_chi(r0+2*h, u0) + 8*grad_chi(r0+h, u0) - 8*grad_chi(r0-h, u0) + grad_chi(r0-2*h, u0)) / (12*h)
    gu = (-grad_chi(r0, u0+2*h) + 8*grad_chi(r0, u0+h) - 8*grad_chi(r0, u0-h) + grad_chi(r0, u0-2*h)) / (12*h)
    _, ei0, _, om0, _, _, _, _, _, _, _, _ = g.full_geom_at_point(r0, u0)
    s0p = ei0[0, 0] * (1j * 2 * g.kappa); s3p = ei0[0, 3] * (1j * 2 * g.kappa)
    div_g = s0p * g0[0] + ei0[1, 1] * gr[1] + ei0[2, 2] * gu[2] + s3p * g0[3] + np.einsum("cce,e->", om0, g0)
    sc_err = float(abs(op_sc - (-div_g)) / max(1.0, abs(op_sc)))
    assert diff_phot_vec < 1e-13 and sc_err < 1e-10
    print(f"  [PASS] KN-AdS4 Ghost Self-Audit: |O_aa - O_gh^vec - 2*Ric| = {diff_phot_vec:.2e}, Scalar -nabla^2 err = {sc_err:.2e}")
    return dict(vec_ghost_id_err=diff_phot_vec, scalar_ghost_err=sc_err)


def solve_kn_ghosts(geom, n_tau, parity="even_u", Ny=24, Nu=8, sigma_r=0.04):
    """Solve BOTH 4-comp vector ghost AND 1-comp scalar U(1) ghost on KN-AdS4 with normalizable AdS4 BCs."""
    rp = geom.rp; s0 = sigma_r * rp
    y, Dy1_ev, Dy2_ev, Dy1_od, Dy2_od = cheb_folded_radial(Ny)
    u, Du1_ev, Du2_ev, Du1_od, Du2_od = cheb_folded_polar(Nu)
    om_y2 = 1.0 - y * y
    r_grid = rp + s0 * (y * y) / om_y2
    dr_dy = 2.0 * s0 * y / (om_y2 ** 2)
    d2r_dy2 = 2.0 * s0 * (1.0 + 3.0 * y * y) / (om_y2 ** 3)
    dy_dr = 1.0 / dr_dy; d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)

    # 4x4 real spin-weighted basis for xi_c: (xi_1 - i xi_0, xi_1 + i xi_0, xi_2, xi_3)
    P4 = np.zeros((4, 4), dtype=np.complex128)
    P4[1, 0] = 1; P4[0, 0] = -1j  # m = n_tau + 1
    P4[1, 1] = 1; P4[0, 1] = +1j  # m = |n_tau - 1|
    P4[2, 2] = 1                  # m = n_tau
    P4[3, 3] = 1                  # m = n_tau
    P4_inv = np.linalg.inv(P4)
    bolt_v = [n_tau + 1, abs(n_tau - 1), n_tau, n_tau]

    def rad_op(m_val, add_ads_decay=True):
        is_odd = (m_val % 2 == 1)
        D1y, D2y = (Dy1_od, Dy2_od) if is_odd else (Dy1_ev, Dy2_ev)
        if m_val >= 2 and add_ads_decay:
            f = y * y - y ** 4; df = 2 * y - 4 * y ** 3; d2f = 2 - 12 * y * y
        elif m_val < 2 and add_ads_decay:
            f = 1 - y * y; df = -2 * y; d2f = -2 * np.ones(Ny)
        elif m_val >= 2:
            f = y * y; df = 2 * y; d2f = 2 * np.ones(Ny)
        else:
            f = np.ones(Ny); df = np.zeros(Ny); d2f = np.zeros(Ny)
        fy1 = f[:, None] * D1y + np.diag(df)
        fy2 = f[:, None] * D2y + 2 * df[:, None] * D1y + np.diag(d2f)
        return np.diag(f), dy_dr[:, None] * fy1, (dy_dr ** 2)[:, None] * fy2 + d2y_dr2[:, None] * fy1

    def pol_op(g, dg, d2g, D1u, D2u):
        return np.diag(g), g[:, None] * D1u + np.diag(dg), g[:, None] * D2u + 2 * dg[:, None] * D1u + np.diag(d2g)

    ones_u = np.ones(Nu); zeros_u = np.zeros(Nu); su = np.sqrt(1 - u * u)
    p_ev_1  = pol_op(ones_u, zeros_u, zeros_u, Du1_ev, Du2_ev)
    p_od_1  = pol_op(ones_u, zeros_u, zeros_u, Du1_od, Du2_od)
    p_ev_s1 = pol_op(su, -u / su, -1 / su ** 3, Du1_ev, Du2_ev)
    p_od_s1 = pol_op(su, -u / su, -1 / su ** 3, Du1_od, Du2_od)

    if parity == "even_u":
        pol_v = [p_ev_1, p_ev_1, p_od_s1, p_ev_s1]
        pol_s = p_ev_1
    else:
        pol_v = [p_od_1, p_od_1, p_ev_s1, p_od_s1]
        pol_s = p_od_1

    rad_v = [rad_op(m, add_ads_decay=True) for m in bolt_v]
    N_grid = Ny * Nu
    y_idx = np.arange(Ny); u_idx = np.arange(Nu)

    # Assemble 4-component vector ghost
    rows_l, cols_l, vals_l = [], [], []
    B_diag = np.zeros(4 * N_grid)
    rad_f = [np.diag(rad_v[c][0]) for c in range(4)]
    pol_g = [np.diag(pol_v[c][0]) for c in range(4)]
    max_im_v = 0.0
    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            Crr, Cuu, Cr, Cu, C0, _, _ = kn_vector_ghost_4x4_coeffs(geom, rv, u[iu], n_tau=n_tau, m_phi=0)
            Krr = P4_inv @ Crr @ P4; Kuu = P4_inv @ Cuu @ P4
            Kr  = P4_inv @ Cr  @ P4; Ku  = P4_inv @ Cu  @ P4; K0 = P4_inv @ C0 @ P4
            max_im_v = max(max_im_v, max(float(np.max(np.abs(M.imag))) for M in (Krr, Kuu, Kr, Ku, K0)))
            Krr = Krr.real; Kuu = Kuu.real; Kr = Kr.real; Ku = Ku.real; K0 = K0.real
            p_idx = iy * Nu + iu
            for a in range(4):
                row = a * N_grid + p_idx
                B_diag[row] = rad_f[a][iy] * pol_g[a][iu]
                for b in range(4):
                    cb = b * N_grid; fb = rad_f[b][iy]; gb = pol_g[b][iu]
                    c_rr = Krr[a, b] * gb; c_r = Kr[a, b] * gb
                    if abs(c_rr) > 1e-16 or abs(c_r) > 1e-16:
                        rows_l.append(np.full(Ny, row, dtype=np.int32)); cols_l.append((cb + y_idx * Nu + iu).astype(np.int32))
                        vals_l.append(c_rr * rad_v[b][2][iy, :] + c_r * rad_v[b][1][iy, :])
                    c_uu = Kuu[a, b] * fb; c_u = Ku[a, b] * fb
                    if abs(c_uu) > 1e-16 or abs(c_u) > 1e-16:
                        rows_l.append(np.full(Nu, row, dtype=np.int32)); cols_l.append((cb + iy * Nu + u_idx).astype(np.int32))
                        vals_l.append(c_uu * pol_v[b][2][iu, :] + c_u * pol_v[b][1][iu, :])
                    c_0 = K0[a, b] * fb * gb
                    if abs(c_0) > 1e-16:
                        rows_l.append(np.array([row], dtype=np.int32)); cols_l.append(np.array([cb + p_idx], dtype=np.int32))
                        vals_l.append(np.array([c_0]))
    assert max_im_v < 1e-13
    Av = sparse.coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                           shape=(4 * N_grid, 4 * N_grid)).tocsc()
    Bv = sparse.diags(B_diag, format="csc")
    # Search near sigma = 0 AND near sigma = -3.0 to prove ZERO negative or low-lying vector ghosts!
    vv0, _ = eigs(Av, k=6, M=Bv, sigma=0.0, which="LM", tol=1e-9, maxiter=3000)
    vvn, _ = eigs(Av, k=4, M=Bv, sigma=-3.0, which="LM", tol=1e-9, maxiter=3000)
    min_vec_re = min(float(v.real) for v in np.concatenate([vv0, vvn]))

    # Assemble 1-component scalar U(1) ghost -nabla^2 chi (normalizable AdS4 scalar O(r^-3) -> f(y)=1 with v(1)=0!)
    rad_s = rad_op(n_tau, add_ads_decay=False)
    fs = np.diag(rad_s[0]); gs = np.diag(pol_s[0])
    rs_l, cs_l, vs_l = [], [], []
    Bs_diag = np.zeros(N_grid)
    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            crr, cuu, cr, cu, c0 = kn_scalar_ghost_coeffs(geom, rv, u[iu], n_tau=n_tau, m_phi=0)
            assert abs(c0.imag) < 1e-13
            p_idx = iy * Nu + iu
            Bs_diag[p_idx] = fs[iy] * gs[iu]
            rs_l.append(np.full(Ny, p_idx, dtype=np.int32)); cs_l.append((y_idx * Nu + iu).astype(np.int32))
            vs_l.append((crr.real * rad_s[2][iy, :] + cr.real * rad_s[1][iy, :]) * gs[iu])
            rs_l.append(np.full(Nu, p_idx, dtype=np.int32)); cs_l.append((iy * Nu + u_idx).astype(np.int32))
            vs_l.append((cuu.real * pol_s[2][iu, :] + cu.real * pol_s[1][iu, :]) * fs[iy])
            rs_l.append(np.array([p_idx], dtype=np.int32)); cs_l.append(np.array([p_idx], dtype=np.int32))
            vs_l.append(np.array([c0.real * fs[iy] * gs[iu]]))
    As = sparse.coo_matrix((np.concatenate(vs_l), (np.concatenate(rs_l), np.concatenate(cs_l))),
                           shape=(N_grid, N_grid)).tocsc()
    Bs = sparse.diags(Bs_diag, format="csc")
    vs0, _ = eigs(As, k=6, M=Bs, sigma=0.0, which="LM", tol=1e-9, maxiter=3000)
    min_sc_re = min(float(v.real) for v in vs0)
    return dict(min_vec_ghost_re=min_vec_re, min_scalar_ghost_re=min_sc_re, max_im_vec=max_im_v)


def main():
    t0 = time.time()
    rp, L = 0.50, 1.0
    out = {}

    print("================================================================================")
    print(" REFEREE-HARDENING SUITE: COUPLED GHOSTS, 1/4-BPS & CHARGED PT-EP CONVERGENCE")
    print("================================================================================")

    # --- 1. Coupled 5-Component FP Ghost Exclusion Test ---
    print("\n--- 1. Coupled 5-Component Faddeev-Popov Ghost Exclusion Test (4-Vector + 1-Scalar U(1)) ---")
    out["ghost_self_audit"] = self_audit_ghost_operators()

    def a_for_TH_at_q(q_v, T_target):
        kap = 2.0 * math.pi * T_target
        x2 = (rp / L) ** 2
        return math.sqrt((rp * rp * (1.0 + 3.0 * x2 - 2.0 * rp * kap) - q_v * q_v) / (1.0 - x2 + 2.0 * rp * kap))

    ghost_cases = [
        ("1/4-BPS (a=0.25, T=0.001, n=1)",       0.25, q_for_target_TH(rp, 0.25, L, 0.001), 1),
        ("1/4-BPS (a=0.25, T=0.001, n=2)",       0.25, q_for_target_TH(rp, 0.25, L, 0.001), 2),
        ("Charged EP (q=0.48, T=0.0135, n=1)",   a_for_TH_at_q(0.48, 0.0135), 0.48, 1),
        ("Charged EP (q=0.605, T=0.0044, n=1)",  a_for_TH_at_q(0.605, 0.0044), 0.605, 1),
    ]
    ghost_rows = []
    for label, av, qv, nt in ghost_cases:
        g = KerrNewmanAdS4Geometry(rp, av, qv, L_ads=L)
        ev = solve_kn_ghosts(g, nt, parity="even_u")
        od = solve_kn_ghosts(g, nt, parity="odd_u")
        min_v = min(ev["min_vec_ghost_re"], od["min_vec_ghost_re"])
        min_s = min(ev["min_scalar_ghost_re"], od["min_scalar_ghost_re"])
        assert min_v > 2.0 and min_s > 2.0, f"Ghost exclusion failed for {label}: vec={min_v}, sc={min_s}"
        ghost_rows.append(dict(label=label, a=av, q=qv, n_tau=nt, even_u=ev, odd_u=od,
                               min_vec_ghost=min_v, min_scalar_ghost=min_s))
        print(f"  [{label:36s}] min_vec_ghost = +{min_v:.4f}/L^2 | min_U1_scalar_ghost = +{min_s:.4f}/L^2  (PASS)")
    out["ghost_exclusion"] = ghost_rows

    # --- 2. 3-Grid & sigma_r-Invariance Audit of 1/4-BPS U(1)_R (n=1) and Schwarzian (n=2) ---
    print("\n--- 2. 1/4-BPS U(1)_R (n=1) & Spin-2 Schwarzian (n=2) 3-Grid + sigma_r-Invariance Audit ---")
    g_bps = KerrNewmanAdS4Geometry(rp, 0.25, q_for_target_TH(rp, 0.25, L, 0.001), L_ads=L)
    bps_u1r_audit = []
    for label, Ny_c, Nu_c, sr_c in [
        ("G1 (24x8,  sr=0.030)", 24, 8,  0.030),
        ("G2 (30x10, sr=0.030)", 30, 10, 0.030),
        ("G3 (36x12, sr=0.030)", 36, 12, 0.030),
        ("S1 (32x10, sr=0.050)", 32, 10, 0.050),
        ("S2 (32x10, sr=0.075)", 32, 10, 0.075),
    ]:
        A, B, meta = assemble_14comp_delta2(g_bps, n_tau=1, Ny=Ny_c, Nu=Nu_c, sigma_r=sr_c)
        vals, vecs = eigs(A, k=8, M=B, sigma=0.02, which="LM", tol=1e-10, maxiter=4000)
        # Pick the physical U(1)_R mode near +0.0216
        reals = [(float(vals[i].real), i) for i in range(len(vals)) if abs(vals[i].imag) < 1e-6 and 0.005 < vals[i].real < 0.05]
        reals.sort(key=lambda t: t[0])
        lv, idx = reals[0]
        aud = audit_14comp_mode(g_bps, 1, vecs[:, idx], meta)
        bps_u1r_audit.append(dict(label=label, Ny=Ny_c, Nu=Nu_c, sigma_r=sr_c, lam=lv,
                                  phot=aud["photon_norm_frac"], Aplus=aud["comp_fracs"]["A+"],
                                  V3plus=aud["comp_fracs"]["V3+"], dd=aud["dedonder_div_rel_err"],
                                  lz=aud["lorenz_div_rel_err"], tr=aud["trace_rel_err"]))
        print(f"  1/4-BPS U(1)_R {label}: lam={lv:.8f} | phot={aud['photon_norm_frac']:.5f} | "
              f"lz={aud['lorenz_div_rel_err']:.2e} | dd={aud['dedonder_div_rel_err']:.2e}")

    bps_sch_sr_audit = []
    for sr_c in [0.012, 0.024]:
        A, B, meta = assemble_14comp_delta2(g_bps, n_tau=2, Ny=30, Nu=10, sigma_r=sr_c)
        vals, vecs = eigs(A, k=6, M=B, sigma=0.046, which="LM", tol=1e-10, maxiter=4000)
        reals = [(float(vals[i].real), i) for i in range(len(vals)) if abs(vals[i].imag) < 1e-6 and 0.02 < vals[i].real < 0.08]
        reals.sort(key=lambda t: abs(t[0] - 0.0463))
        lv, idx = reals[0]
        aud = audit_14comp_mode(g_bps, 2, vecs[:, idx], meta)
        bps_sch_sr_audit.append(dict(sigma_r=sr_c, lam=lv, phot=aud["photon_norm_frac"], dd=aud["dedonder_div_rel_err"]))
        print(f"  1/4-BPS Sch2 (30x10, sr={sr_c:.3f}): lam={lv:.9f} | phot={aud['photon_norm_frac']:.2e} | dd={aud['dedonder_div_rel_err']:.2e}")
    out["bps_u1r_convergence"] = bps_u1r_audit
    out["bps_sch2_sr_invariance"] = bps_sch_sr_audit

    # --- 3. High-Res 3-Grid & sigma_r-Invariance Audit of the Charged PT-EP Tail (q = 0.48 and q = 0.605) ---
    print("\n--- 3. High-Res 3-Grid & sigma_r-Invariance Audit of Charged PT-EP Tail (q = 0.48 & q = 0.605) ---")
    ep_conv_results = {}
    for tag, q_v, T_pre, T_post, sig_s in [
        ("q0p48",  0.48,  0.0133, 0.0138, -3.19),
        ("q0p605", 0.605, 0.0043, 0.0047, -2.47),
    ]:
        rows_q = []
        g_pre  = KerrNewmanAdS4Geometry(rp, a_for_TH_at_q(q_v, T_pre),  q_v, L_ads=L)
        g_post = KerrNewmanAdS4Geometry(rp, a_for_TH_at_q(q_v, T_post), q_v, L_ads=L)
        for label, Ny_c, Nu_c, sr_c in [
            ("G1 (22x8,  sr=0.030)", 22, 8,  0.030),
            ("G2 (28x10, sr=0.030)", 28, 10, 0.030),
            ("G3 (34x12, sr=0.030)", 34, 12, 0.030),
            ("S2 (28x10, sr=0.050)", 28, 10, 0.050),
        ]:
            # PRE-EP
            Ap, Bp, mp = assemble_14comp_delta2(g_pre, n_tau=1, Ny=Ny_c, Nu=Nu_c, sigma_r=sr_c)
            vp, vecp = eigs(Ap, k=10, M=Bp, sigma=sig_s, which="LM", tol=1e-9, maxiter=3000)
            pre_m = []
            for i in range(len(vp)):
                lv = complex(vp[i])
                if abs(lv.imag) < 1e-4 and -15.0 < lv.real < -0.1:
                    aud = audit_14comp_mode(g_pre, 1, vecp[:, i], mp)
                    if aud["graviton_norm_frac"] > 0.25 and (aud["comp_fracs"]["V3+"] + aud["comp_fracs"]["H+"]) > 0.20:
                        pre_m.append((float(lv.real), aud))
            pre_m.sort(key=lambda t: -t[0])

            # POST-EP
            Aq, Bq, mq = assemble_14comp_delta2(g_post, n_tau=1, Ny=Ny_c, Nu=Nu_c, sigma_r=sr_c)
            vq, vecq = eigs(Aq, k=10, M=Bq, sigma=sig_s, which="LM", tol=1e-9, maxiter=3000)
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
                pre1_phot=p1[1]["photon_norm_frac"], pre1_dd=p1[1]["dedonder_div_rel_err"], pre1_lz=p1[1]["lorenz_div_rel_err"], pre1_tr=p1[1]["trace_rel_err"],
                post_re=float(pc[0].real), post_im=float(pc[0].imag),
                post_phot=pc[1]["photon_norm_frac"], post_dd=pc[1]["dedonder_div_rel_err"], post_lz=pc[1]["lorenz_div_rel_err"], post_tr=pc[1]["trace_rel_err"],
            ))
            print(f"  [{tag:6s}] {label}: PRE=[{p1[0]:.6f}, {p2[0]:.6f}] (phot={p1[1]['photon_norm_frac']:.4f}, dd={p1[1]['dedonder_div_rel_err']:.1e}) | "
                  f"POST={pc[0].real:.6f}+-{pc[0].imag:.6f}i (phot={pc[1]['photon_norm_frac']:.4f}, dd={pc[1]['dedonder_div_rel_err']:.1e}, lz={pc[1]['lorenz_div_rel_err']:.1e})")
        ep_conv_results[tag] = rows_q
    out["charged_ep_tail_convergence"] = ep_conv_results
    out["elapsed_sec"] = time.time() - t0

    out_path = F2DIR / "f2_referee_hardening_audits.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved all referee-hardening audits to {out_path} in {out['elapsed_sec']:.1f}s!")


if __name__ == "__main__":
    main()
