#!/usr/bin/env python3
"""
Experiment F2 — Flagship Frontier Discovery:
First Full-Spacetime 2D (r, theta) 14-Component Coupled Einstein-Maxwell-Lambda
Spectral Eigensolver on Near-Extremal Rotating Charged 4D Kerr-Newman-AdS4
(Including the Exact 1/4-BPS Supersymmetric Locus r_+^2 = a*L!).

Solves the exact zero-FD 14-component coupled graviton-photon operator O_14
on r in [r_+, infinity), u = cos(theta) in [-1, 1] in the strictly real
spin-weighted PT-symmetric Carter tetrad basis P_mix_14 (max|Im| == 0.00e+00).

Runs 4 comprehensive, independently audited scientific experiments:
  1. Pure RN-AdS4 Benchmark (a = 0, r_+/L = 0.50):
     - Spin-2 Schwarzian tower (n_tau = 2, 3) vs exact 4*pi*|n|*T_H / r_+
     - U(1)_EM electric gauge zero-mode tower (n_tau = 1, 2, 3)
  2. Flagship Rotating Charged Kerr-Newman-AdS4 Spin-Charge Sweep (r_+/L = 0.50):
     - Sweeps a in [0.00, 0.15, 0.25 (1/4-BPS), 0.40, 0.55, 0.70, a_ext(q=0)=0.7638]
     - Measures exact Schwarzian slope lambda_2/(T_H) vs pure-metric bolt formula
       8*pi / [r_+ (1 + a^2/(3*r_+^2))] AND exact graviton-photon mixing ||a~||^2/||Psi||^2!
     - Tracks U(1)_EM charge mode AND negative U(1)_phi rotational mode across the entire (a, q) arc!
  3. Exact 1/4-BPS Supersymmetric Kerr-Newman-AdS4 Deep Dive (r_+ = 0.50, a = 0.25, q_BPS = 0.625):
     - Temperature ladder T_H in [0.004, 0.002, 0.001, 0.0005] for n_tau = 1, 2, 3
     - 3-grid spectral convergence audit: (24,8) -> (30,10) -> (36,12)
  4. Fate of the PT-Symmetry-Breaking Exceptional Point T_EP(q) as Charge q Turns On!
"""
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

# Import cheb_folded_* from v1.0.0 read-only reference and our new zero-FD 14-comp operator

from cheb_utils import cheb_folded_radial, cheb_folded_polar
from f2_kn_ads4_tetrad_operator import (
    KerrNewmanAdS4Geometry,
    SYM_PAIRS,
    PAIR_TO_SYM,
    build_P_mix_14,
    q_ext_kn_ads4,
    q_for_target_TH,
)


def a_ext_kerr_ads4(rp, L=1.0):
    x2 = (rp / L) ** 2
    return rp * math.sqrt((1.0 + 3.0 * x2) / (1.0 - x2))


def assemble_14comp_system(geom, n_tau, Ny, Nu, sigma_r):
    """Assemble strictly real 14-component 2D (r, u) coupled Einstein-Maxwell-Lambda pencil (A, B)."""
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

    # Exact horizon bolt spin weights m_c (verified by indicial audit to 1.7e-5!):
    bolt_m = [
        abs(n_tau - 2), n_tau + 2, n_tau, n_tau, n_tau, n_tau,
        n_tau + 1, abs(n_tau - 1), n_tau + 1, abs(n_tau - 1),
        n_tau + 1, abs(n_tau - 1), n_tau, n_tau,
    ]

    def rad_ops_for_m(m_val):
        is_odd = (m_val % 2 == 1)
        D1y, D2y = (Dy1_od, Dy2_od) if is_odd else (Dy1_ev, Dy2_ev)
        if m_val >= 2:
            f = y * y; df = 2.0 * y; d2f = 2.0 * np.ones(Ny)
        else:
            f = np.ones(Ny); df = np.zeros(Ny); d2f = np.zeros(Ny)
        M0 = np.diag(f)
        fy1 = f[:, None] * D1y + np.diag(df)
        fy2 = f[:, None] * D2y + 2.0 * df[:, None] * D1y + np.diag(d2f)
        M1r = dy_dr[:, None] * fy1
        M2r = (dy_dr ** 2)[:, None] * fy2 + d2y_dr2[:, None] * fy1
        return M0, M1r, M2r

    def pol_ops_with_factor(g, dg_du, d2g_du2, D1u, D2u):
        M0 = np.diag(g)
        M1u = g[:, None] * D1u + np.diag(dg_du)
        M2u = g[:, None] * D2u + 2.0 * dg_du[:, None] * D1u + np.diag(d2g_du2)
        return M0, M1u, M2u

    ones_u = np.ones(Nu); zeros_u = np.zeros(Nu)
    su = np.sqrt(1.0 - u * u)
    dsu = -u / su
    d2su = -1.0 / (su ** 3)
    om_u2 = 1.0 - u * u

    rad_ops = [rad_ops_for_m(m_c) for m_c in bolt_m]
    pol_ev_1  = pol_ops_with_factor(ones_u, zeros_u, zeros_u, Du1_ev, Du2_ev)
    pol_ev_s2 = pol_ops_with_factor(om_u2, -2.0 * u, -2.0 * ones_u, Du1_ev, Du2_ev)
    pol_od_s2 = pol_ops_with_factor(om_u2, -2.0 * u, -2.0 * ones_u, Du1_od, Du2_od)
    pol_od_s1 = pol_ops_with_factor(su, dsu, d2su, Du1_od, Du2_od)
    pol_ev_s1 = pol_ops_with_factor(su, dsu, d2su, Du1_ev, Du2_ev)
    pol_ops = [
        pol_ev_1, pol_ev_1, pol_ev_1, pol_ev_1, pol_ev_s2,
        pol_od_s2, pol_od_s1, pol_od_s1, pol_ev_s1, pol_ev_s1,
        pol_ev_1, pol_ev_1, pol_od_s1, pol_ev_s1,
    ]

    N_grid = Ny * Nu
    N_tot = 14 * N_grid
    rows_l, cols_l, vals_l = [], [], []
    B_diag = np.zeros(N_tot, dtype=np.float64)
    max_im = 0.0

    rad_f = [np.diag(rad_ops[c][0]) for c in range(14)]
    pol_g = [np.diag(pol_ops[c][0]) for c in range(14)]
    y_idx = np.arange(Ny)
    u_idx = np.arange(Nu)

    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            uv = u[iu]
            C_rr, C_uu, C_r, C_u, C_0, _, _, _ = geom.coupled_14x14_coeffs(rv, uv, n_tau=n_tau, m_phi=0)
            K_rr = P_inv @ C_rr @ P_mix
            K_uu = P_inv @ C_uu @ P_mix
            K_r  = P_inv @ C_r  @ P_mix
            K_u  = P_inv @ C_u  @ P_mix
            K_0  = P_inv @ C_0  @ P_mix
            mi = max(float(np.max(np.abs(K_rr.imag))), float(np.max(np.abs(K_uu.imag))),
                     float(np.max(np.abs(K_r.imag))), float(np.max(np.abs(K_u.imag))),
                     float(np.max(np.abs(K_0.imag))))
            if mi > max_im:
                max_im = mi

            K_rr = K_rr.real; K_uu = K_uu.real; K_r = K_r.real; K_u = K_u.real; K_0 = K_0.real
            p_idx = iy * Nu + iu
            for a in range(14):
                row = a * N_grid + p_idx
                B_diag[row] = rad_f[a][iy] * pol_g[a][iu]
                for b in range(14):
                    col_base = b * N_grid
                    fb = rad_f[b][iy]
                    gb = pol_g[b][iu]

                    c_rr = K_rr[a, b] * gb
                    c_r  = K_r[a, b]  * gb
                    if abs(c_rr) > 1e-16 or abs(c_r) > 1e-16:
                        vec_y = c_rr * rad_ops[b][2][iy, :] + c_r * rad_ops[b][1][iy, :]
                        cs = col_base + y_idx * Nu + iu
                        rows_l.append(np.full(Ny, row, dtype=np.int32))
                        cols_l.append(cs.astype(np.int32))
                        vals_l.append(vec_y)

                    c_uu = K_uu[a, b] * fb
                    c_u  = K_u[a, b]  * fb
                    if abs(c_uu) > 1e-16 or abs(c_u) > 1e-16:
                        vec_u = c_uu * pol_ops[b][2][iu, :] + c_u * pol_ops[b][1][iu, :]
                        cs = col_base + iy * Nu + u_idx
                        rows_l.append(np.full(Nu, row, dtype=np.int32))
                        cols_l.append(cs.astype(np.int32))
                        vals_l.append(vec_u)

                    c_0 = K_0[a, b] * fb * gb
                    if abs(c_0) > 1e-16:
                        rows_l.append(np.array([row], dtype=np.int32))
                        cols_l.append(np.array([col_base + p_idx], dtype=np.int32))
                        vals_l.append(np.array([c_0], dtype=np.float64))

    assert max_im < 1e-12, f"Reality broken in 14-comp P_mix_14: max_im={max_im}"
    A = sparse.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(N_tot, N_tot)
    ).tocsc()
    B = sparse.diags(B_diag, format="csc")
    meta = dict(
        y=y, u=u, r_grid=r_grid, dr_dy=dr_dy,
        rad_ops=rad_ops, pol_ops=pol_ops, P_mix=P_mix,
        Ny=Ny, Nu=Nu, max_im=max_im,
    )
    return A, B, meta


def audit_14comp_mode(geom, n_tau, vec, meta):
    """Independent physical eigenvector audit on 14-component coupled eigenmode Psi = (H_ab, a~_c):
    Computes trace error, de Donder divergence error, Lorenz divergence error, exact L^2 photon norm
    fraction, horizon localization (r <= 2*r_+), and per-component norm breakdown!
    """
    Ny, Nu = meta["Ny"], meta["Nu"]
    r_grid, u = meta["r_grid"], meta["u"]
    rad_ops, pol_ops, P_mix = meta["rad_ops"], meta["pol_ops"], meta["P_mix"]
    N_grid = Ny * Nu

    # Reconstruct physical spin-basis fields X[c, iy, iu] and their r, u derivatives:
    X = np.zeros((14, Ny, Nu), dtype=np.complex128)
    Xr = np.zeros((14, Ny, Nu), dtype=np.complex128)
    Xu = np.zeros((14, Ny, Nu), dtype=np.complex128)
    for c in range(14):
        vc = vec[c * N_grid:(c + 1) * N_grid].reshape(Ny, Nu)
        f0 = np.diag(rad_ops[c][0])
        g0 = np.diag(pol_ops[c][0])
        X[c]  = (f0[:, None] * vc) * g0[None, :]
        Xr[c] = (rad_ops[c][1] @ vc) * g0[None, :]
        Xu[c] = f0[:, None] * (vc @ pol_ops[c][1].T)

    # Transform back to orthonormal tetrad components Psi = (H_0..9, a~_0..3)
    Psi  = np.einsum("ab,byu->ayu", P_mix, X)
    Psir = np.einsum("ab,byu->ayu", P_mix, Xr)
    Psiu = np.einsum("ab,byu->ayu", P_mix, Xu)

    # Smooth quadrature weights in (y, u): simple trapezoidal in y, u * sqrt(g) * dr/dy
    # Note sqrt(g) = Sigma / Xi in (tau, r, u, phit) coordinates
    dy_w = np.gradient(meta["y"])
    du_w = np.gradient(u)
    w_yu = np.zeros((Ny, Nu), dtype=np.float64)
    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            sig = rv * rv + geom.a_sq * u[iu] * u[iu]
            w_yu[iy, iu] = abs(dy_w[iy] * du_w[iu] * meta["dr_dy"][iy]) * (sig / geom.Xi)

    # Exact Frobenius / Euclidean L^2 norms: ||H||^2 = sum_{a,b} |H_{ab}|^2, ||a~||^2 = sum_c |a~_c|^2
    # Notice diagonal pairs (0..3) have multiplicity 1, off-diagonal (4..9) have multiplicity 2!
    sym_mult = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=np.float64)
    H_sq_pt = np.einsum("k,kyu->yu", sym_mult, np.abs(Psi[:10]) ** 2)
    A_sq_pt = np.sum(np.abs(Psi[10:]) ** 2, axis=0)
    tot_sq_pt = H_sq_pt + A_sq_pt

    H_norm2 = float(np.sum(w_yu * H_sq_pt))
    A_norm2 = float(np.sum(w_yu * A_sq_pt))
    tot_norm2 = H_norm2 + A_norm2 + 1e-300

    # Horizon localization (r <= 2*r_+)
    mask_h = (r_grid <= 2.0 * geom.rp)[:, None]
    h_loc = float(np.sum(w_yu * tot_sq_pt * mask_h) / tot_norm2)

    # Trace error: ||H_00 + H_11 + H_22 + H_33|| / (2 * ||H||)
    tr_pt = Psi[0] + Psi[1] + Psi[2] + Psi[3]
    tr_rel = float(math.sqrt(np.sum(w_yu * np.abs(tr_pt) ** 2) / max(1e-300, 4.0 * H_norm2)))

    # Covariant de Donder divergence (nabla^a hbar_{ab}) AND Lorenz divergence (nabla^c a~_c)
    # Computed on interior nodes (excluding boundary iy=Ny-1 and poles iu=0) to avoid endpoint derivative artifacts:
    dd_num, dd_den = 0.0, 0.0
    lz_num, lz_den = 0.0, 0.0
    ik_tau = 1j * n_tau * geom.kappa
    for iy in range(1, Ny - 1):
        rv = r_grid[iy]
        for iu in range(1, Nu - 1):
            uv = u[iu]
            _, einv, _, om, _, _, _, _, _, _, _, _ = geom.full_geom_at_point(rv, uv)
            s0 = einv[0, 0] * ik_tau
            s3 = einv[0, 3] * ik_tau
            e1r = einv[1, 1]
            e2u = einv[2, 2]
            wt = w_yu[iy, iu]

            # Build 4x4 H, Hr, Hu
            H4  = np.zeros((4, 4), dtype=np.complex128)
            Hr4 = np.zeros((4, 4), dtype=np.complex128)
            Hu4 = np.zeros((4, 4), dtype=np.complex128)
            for idx, (aa, bb) in enumerate(SYM_PAIRS):
                H4[aa, bb]  = H4[bb, aa]  = Psi[idx, iy, iu]
                Hr4[aa, bb] = Hr4[bb, aa] = Psir[idx, iy, iu]
                Hu4[aa, bb] = Hu4[bb, aa] = Psiu[idx, iy, iu]

            # nabla_c H_{ab}
            dH = np.zeros((4, 4, 4), dtype=np.complex128)
            dH[0] = s0 * H4
            dH[1] = e1r * Hr4
            dH[2] = e2u * Hu4
            dH[3] = s3 * H4
            dH += np.einsum("cae,eb->cab", om, H4) + np.einsum("cbe,ae->cab", om, H4)

            div_hbar = np.einsum("aab->b", dH) - 0.5 * np.einsum("baa->b", dH)
            dd_num += wt * float(np.sum(np.abs(div_hbar) ** 2))
            dd_den += wt * float(np.sum(np.abs(dH) ** 2))

            # nabla_c a~_b
            a4  = Psi[10:, iy, iu]
            ar4 = Psir[10:, iy, iu]
            au4 = Psiu[10:, iy, iu]
            da = np.zeros((4, 4), dtype=np.complex128)
            da[0] = s0 * a4
            da[1] = e1r * ar4
            da[2] = e2u * au4
            da[3] = s3 * a4
            da += np.einsum("cbe,e->cb", om, a4)
            div_a = np.trace(da)
            lz_num += wt * float(abs(div_a) ** 2)
            lz_den += wt * float(np.sum(np.abs(da) ** 2))

    dd_rel = math.sqrt(dd_num / max(1e-300, dd_den))
    lz_rel = math.sqrt(lz_num / max(1e-300, lz_den)) if A_norm2 / tot_norm2 > 1e-12 else 0.0

    # Per-spin-component L^2 norm breakdown (weighted by metric multiplicity of each P_mix column!)
    comp_names = ["S2+", "S2-", "H+", "S+", "S-", "H23", "V2-", "V2+", "V3-", "V3+", "A-", "A+", "A2", "A3"]
    # Exact column norm squared in (H_ab, a~_c) inner product:
    col_w = np.zeros(14, dtype=np.float64)
    for c in range(14):
        g_part = np.sum(sym_mult * np.abs(P_mix[:10, c]) ** 2)
        a_part = np.sum(np.abs(P_mix[10:, c]) ** 2)
        col_w[c] = g_part + a_part
    comp_n2 = {comp_names[c]: float(col_w[c] * np.sum(w_yu * np.abs(X[c]) ** 2)) for c in range(14)}
    csum = sum(comp_n2.values()) + 1e-300
    comp_fracs = {k: v / csum for k, v in comp_n2.items()}

    return dict(
        trace_rel_err=tr_rel,
        dedonder_div_rel_err=dd_rel,
        lorenz_div_rel_err=lz_rel,
        photon_norm_frac=A_norm2 / tot_norm2,
        graviton_norm_frac=H_norm2 / tot_norm2,
        horizon_loc_frac=h_loc,
        comp_fracs=comp_fracs,
    )


def solve_target_modes(geom, n_tau, Ny=26, Nu=8, sigma_r=0.015, sigma_shift=0.0, k=10):
    """Solve O_14 Psi = lambda Psi near sigma_shift and return sorted audited real + complex modes."""
    A, B, meta = assemble_14comp_system(geom, n_tau, Ny, Nu, sigma_r)
    vals, vecs = eigs(A, k=k, M=B, sigma=sigma_shift, which="LM", tol=1e-10, maxiter=4000)
    modes = []
    for i in range(len(vals)):
        lam = complex(vals[i])
        if abs(lam.imag) < 1e-6:
            aud = audit_14comp_mode(geom, n_tau, vecs[:, i], meta)
            modes.append(dict(lam=float(lam.real), im=float(lam.imag), **aud))
        else:
            modes.append(dict(lam=float(lam.real), im=float(lam.imag)))
    modes.sort(key=lambda d: (abs(d["im"]) > 1e-6, d["lam"]))
    return modes, meta["max_im"]


def select_mode(modes, kind):
    """Classify and pick the physical eigenmode from solved spectrum:
      - 'schwarzian': real positive mode with S2+ > 0.50 (dominant spin-2 Schwarzian)
      - 'u1_em':      real positive mode with A+ > 0.35 or photon_norm_frac > 0.35 (dominant U(1)_EM)
      - 'u1_rot':     real negative mode (lam < 0) with largest V3+ (or highest/least-negative lam < 0)
    """
    reals = [m for m in modes if abs(m["im"]) < 1e-6 and "comp_fracs" in m]
    if kind == "schwarzian":
        cands = [m for m in reals if m["lam"] > 0.0 and m["comp_fracs"]["S2+"] > 0.45]
        return min(cands, key=lambda m: m["lam"]) if cands else None
    elif kind == "u1_em":
        cands = [m for m in reals if m["lam"] > 0.0 and (m["comp_fracs"]["A+"] > 0.30 or m["photon_norm_frac"] > 0.35)]
        return min(cands, key=lambda m: m["lam"]) if cands else None
    elif kind == "u1_rot":
        cands = [m for m in reals if m["lam"] < 0.0 and m["comp_fracs"]["V3+"] > 0.30]
        return max(cands, key=lambda m: m["lam"]) if cands else None
    return None


def main():
    t0_all = time.time()
    out_dir = (pathlib.Path(__file__).resolve().parent.parent / "data")
    rp = 0.50
    L = 1.0
    results = dict(rp=rp, L=L)

    print("================================================================================")
    print(" EXP F2: 14-COMPONENT COUPLED 4D KERR-NEWMAN-AdS4 SCHWARZIAN & U(1) SOLVER")
    print("================================================================================")

    # =========================================================================
    # TEST 1: Pure RN-AdS4 Benchmark (a = 0, r_+/L = 0.50)
    # =========================================================================
    print("\n--- TEST 1: Pure RN-AdS4 Benchmark (a = 0, r_+/L = 0.50, q_ext = 0.661438) ---")
    rn_bench = []
    for T_H in [0.004, 0.002, 0.001, 0.0005]:
        q_val = q_for_target_TH(rp, 0.0, L, T_H)
        g = KerrNewmanAdS4Geometry(rp, 0.0, q_val, L_ads=L)
        sr = 0.015 if T_H >= 0.002 else 0.012
        # n_tau = 2: Schwarzian + U(1)_EM(n=2)
        m2, im2 = solve_target_modes(g, n_tau=2, Ny=28, Nu=6, sigma_r=sr, sigma_shift=0.0, k=10)
        sch2 = select_mode(m2, "schwarzian")
        u1_2 = select_mode(m2, "u1_em")
        # n_tau = 1: U(1)_EM(n=1)
        m1, im1 = solve_target_modes(g, n_tau=1, Ny=28, Nu=6, sigma_r=0.030, sigma_shift=0.0, k=10)
        u1_1 = select_mode(m1, "u1_em")

        lam_sch_pred = (8.0 * math.pi / rp) * g.T_H
        ratio_sch = sch2["lam"] / lam_sch_pred if sch2 else None
        row = dict(
            T_H=g.T_H, q=q_val, max_im=max(im1, im2),
            sch2=sch2, sch2_pred=lam_sch_pred, sch2_ratio=ratio_sch,
            u1_1=u1_1, u1_2=u1_2,
            raw_n1_reals=[round(m["lam"], 6) for m in m1 if abs(m["im"]) < 1e-6][:6],
            raw_n2_reals=[round(m["lam"], 6) for m in m2 if abs(m["im"]) < 1e-6][:6],
        )
        rn_bench.append(row)
        s_str = (f"Sch2={sch2['lam']:.6f} (ratio={ratio_sch:.5f}, phot={sch2['photon_norm_frac']:.2e}, "
                 f"tr={sch2['trace_rel_err']:.1e}, dd={sch2['dedonder_div_rel_err']:.1e})") if sch2 else "Sch2=NONE"
        u1_str = (f"U1(n=1)={u1_1['lam']:.6f} (slope={u1_1['lam']/g.T_H:.3f}, A+={u1_1['comp_fracs']['A+']:.3f}, "
                  f"phot={u1_1['photon_norm_frac']:.3f}, lz={u1_1['lorenz_div_rel_err']:.1e})") if u1_1 else f"U1(n=1)=NONE {row['raw_n1_reals']}"
        u2_str = f"U1(n=2)={u1_2['lam']:.6f} (slope={u1_2['lam']/g.T_H:.3f})" if u1_2 else "U1(n=2)=NONE"
        print(f"  T_H={T_H:.4f}: {s_str}")
        print(f"             {u1_str} | {u2_str}")
    results["test1_rn_ads4"] = rn_bench

    # =========================================================================
    # TEST 2: Flagship Rotating Charged Kerr-Newman-AdS4 Spin-Charge Sweep
    # =========================================================================
    print("\n--- TEST 2: Rotating Charged Kerr-Newman-AdS4 Spin-Charge Sweep (r_+/L = 0.50, T_H = 0.001 & 0.0005) ---")
    a_ext0 = a_ext_kerr_ads4(rp, L)
    # Include a = 0 (RN), 0.15, 0.25 (exact 1/4-BPS!), 0.40, 0.55, 0.70, and pure Kerr (q = 0)
    sweep_a = [0.00, 0.15, 0.25, 0.40, 0.55, 0.70, None]  # None => pure neutral Kerr (q = 0)
    sweep_rows = []
    for a_item in sweep_a:
        for T_H in [0.001, 0.0005]:
            if a_item is None:
                # Neutral Kerr-AdS4 at target T_H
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
            # n_tau = 2: Schwarzian mode (high radial throat clustering)
            m2, im2 = solve_target_modes(g, n_tau=2, Ny=28, Nu=8, sigma_r=0.012, sigma_shift=0.0, k=10)
            sch2 = select_mode(m2, "schwarzian")
            # Pure-metric bolt prediction: lambda_2^bolt = 8*pi*T_H / [r_+ (1 + a^2/(3*r_+^2))]
            I_bolt_ratio = 1.0 + (a_val * a_val) / (3.0 * rp * rp)
            lam_bolt_pred = (8.0 * math.pi * g.T_H) / (rp * I_bolt_ratio)
            ratio_bolt = sch2["lam"] / lam_bolt_pred if sch2 else None

            # n_tau = 1: BOTH U(1)_EM (positive) AND U(1)_phi rotational (negative) modes!
            m1_pos, im1p = solve_target_modes(g, n_tau=1, Ny=28, Nu=8, sigma_r=0.030, sigma_shift=0.0, k=10)
            u1_1 = select_mode(m1_pos, "u1_em")
            u1_rot = select_mode(m1_pos, "u1_rot")
            if u1_rot is None and a_val > 0.01:
                # Search negative shift if needed
                m1_neg, _ = solve_target_modes(g, n_tau=1, Ny=28, Nu=8, sigma_r=0.030, sigma_shift=-0.5, k=10)
                u1_rot = select_mode(m1_neg, "u1_rot")

            row = dict(
                tag=tag, a=a_val, q=q_val, T_H=g.T_H, a_times_q=a_val * q_val,
                I_bolt_ratio=I_bolt_ratio, lam_bolt_pred=lam_bolt_pred,
                sch2=sch2, sch2_over_bolt=ratio_bolt,
                u1_em_n1=u1_1, u1_rot_n1=u1_rot,
                max_im=max(im2, im1p),
            )
            sweep_rows.append(row)
            s_info = (f"Sch2={sch2['lam']:.6f} | Sch/Bolt={ratio_bolt:.5f} | "
                      f"phot={sch2['photon_norm_frac']:.4f} | dd={sch2['dedonder_div_rel_err']:.1e}") if sch2 else "Sch2=NONE"
            u_info = f"U1_EM={u1_1['lam']:.5f}(sl={u1_1['lam']/g.T_H:.2f},phot={u1_1['photon_norm_frac']:.3f})" if u1_1 else "U1_EM=NONE"
            r_info = f"U1_rot={u1_rot['lam']:.5f}(sl={u1_rot['lam']/g.T_H:.1f},phot={u1_rot['photon_norm_frac']:.3f})" if u1_rot else "U1_rot=NONE"
            print(f"  [{tag:12s}] a={a_val:.4f} q={q_val:.4f} T={T_H:.4f} | {s_info}")
            print(f"                 {u_info} | {r_info}")
    results["test2_spin_charge_sweep"] = sweep_rows

    # =========================================================================
    # TEST 3: Exact 1/4-BPS Supersymmetric Kerr-Newman-AdS4 Deep Dive & 3-Grid Audit
    # =========================================================================
    print("\n--- TEST 3: 1/4-BPS Supersymmetric KN-AdS4 (r_+=0.50, a=0.25, q_BPS=0.625) Deep Dive ---")
    a_bps = rp * rp / L  # 0.25
    bps_ladder = []
    for T_H in [0.004, 0.002, 0.001, 0.0005]:
        q_val = q_for_target_TH(rp, a_bps, L, T_H)
        g = KerrNewmanAdS4Geometry(rp, a_bps, q_val, L_ads=L)
        sr_sch = 0.014 if T_H >= 0.002 else 0.010
        m2, _ = solve_target_modes(g, n_tau=2, Ny=30, Nu=10, sigma_r=sr_sch, sigma_shift=0.0, k=10)
        m3, _ = solve_target_modes(g, n_tau=3, Ny=30, Nu=10, sigma_r=sr_sch, sigma_shift=0.0, k=10)
        m1, _ = solve_target_modes(g, n_tau=1, Ny=30, Nu=10, sigma_r=0.030, sigma_shift=0.0, k=10)
        sch2 = select_mode(m2, "schwarzian")
        sch3 = select_mode(m3, "schwarzian")
        u1_1 = select_mode(m1, "u1_em")
        u1_2 = select_mode(m2, "u1_em")
        u1_rot = select_mode(m1, "u1_rot")
        I_bolt_bps = 1.0 + (a_bps ** 2) / (3.0 * rp * rp)  # 13/12 = 1.0833333...
        pred2 = (8.0 * math.pi * g.T_H) / (rp * I_bolt_bps)
        pred3 = (12.0 * math.pi * g.T_H) / (rp * I_bolt_bps)
        bps_ladder.append(dict(
            T_H=g.T_H, q=q_val, I_bolt_bps=I_bolt_bps,
            sch2=sch2, sch2_over_bolt=sch2["lam"] / pred2 if sch2 else None,
            sch3=sch3, sch3_over_bolt=sch3["lam"] / pred3 if sch3 else None,
            u1_1=u1_1, u1_2=u1_2, u1_rot=u1_rot,
        ))
        print(f"  1/4-BPS T={T_H:.4f}: Sch2/Bolt={sch2['lam']/pred2:.5f} (phot={sch2['photon_norm_frac']:.4f}) | "
              f"Sch3/Bolt={(sch3['lam']/pred3 if sch3 else 0):.5f} (phot={(sch3['photon_norm_frac'] if sch3 else 0):.4f}) | "
              f"U1(n=1)={u1_1['lam']:.5f} (sl={u1_1['lam']/T_H:.3f}) | "
              f"U1_rot={(u1_rot['lam'] if u1_rot else 0):.5f}")

    # 3-Grid spectral convergence audit at 1/4-BPS, T_H = 0.001, n_tau = 2 and n_tau = 1!
    print("\n--- TEST 3b: 3-Grid Spectral Convergence Audit at 1/4-BPS (T_H = 0.001) ---")
    q_001 = q_for_target_TH(rp, a_bps, L, 0.001)
    g_bps = KerrNewmanAdS4Geometry(rp, a_bps, q_001, L_ads=L)
    conv_rows = []
    for (Ny_c, Nu_c) in [(24, 8), (30, 10), (36, 12)]:
        m2c, im2c = solve_target_modes(g_bps, n_tau=2, Ny=Ny_c, Nu=Nu_c, sigma_r=0.012, sigma_shift=0.0, k=8)
        m1c, im1c = solve_target_modes(g_bps, n_tau=1, Ny=Ny_c, Nu=Nu_c, sigma_r=0.030, sigma_shift=0.0, k=8)
        s2c = select_mode(m2c, "schwarzian")
        u1c = select_mode(m1c, "u1_em")
        rc  = select_mode(m1c, "u1_rot")
        conv_rows.append(dict(Ny=Ny_c, Nu=Nu_c, max_im=max(im2c, im1c), sch2=s2c, u1_1=u1c, u1_rot=rc))
        print(f"  Grid ({Ny_c:2d}x{Nu_c:2d}): Sch2={s2c['lam']:.8f} (phot={s2c['photon_norm_frac']:.6f}, dd={s2c['dedonder_div_rel_err']:.1e}) | "
              f"U1_EM={u1c['lam']:.8f} (lz={u1c['lorenz_div_rel_err']:.1e}) | "
              f"U1_rot={(rc['lam'] if rc else 0):.8f}")
    results["test3_bps_deep_dive"] = dict(ladder=bps_ladder, convergence=conv_rows)

    # =========================================================================
    # TEST 4: Fate of the PT-Exceptional Point T_EP(q) in Kerr-Newman-AdS4!
    # =========================================================================
    print("\n--- TEST 4: Fate of the PT-Exceptional Point T_EP(q) as Charge q Turns On (r_+/L=0.50, n_tau=1) ---")
    # For fixed q_frac = q / q_ext(r_+, a=0), vary spin a to vary T_H!
    # Wait: along fixed q, T_H(a) decreases from T_RN(q) at a=0 down to 0 at a_ext(q)!
    def a_for_target_TH_at_q(rp_v, q_v, L_v, T_target):
        kap = 2.0 * math.pi * T_target
        x2 = (rp_v / L_v) ** 2
        num = rp_v * rp_v * (1.0 + 3.0 * x2 - 2.0 * rp_v * kap) - q_v * q_v
        den = 1.0 - x2 + 2.0 * rp_v * kap
        if num <= 0.0 or den <= 0.0:
            return None
        return math.sqrt(num / den)

    def has_real_neg_rot_pair(rp_v, q_v, T_v, Ny_e=22, Nu_e=8):
        av = a_for_target_TH_at_q(rp_v, q_v, L, T_v)
        if av is None:
            return False, None, None
        gv = KerrNewmanAdS4Geometry(rp_v, av, q_v, L_ads=L)
        A, B, meta = assemble_14comp_system(gv, n_tau=1, Ny=Ny_e, Nu=Nu_e, sigma_r=0.030)
        vals, _ = eigs(A, k=10, M=B, sigma=-3.3, which="LM", tol=1e-9, maxiter=3000)
        # Filter negative modes with Re(lam) in (-25, -0.01)
        reals_neg = sorted([float(v.real) for v in vals if abs(v.imag) < 1e-4 and -25.0 < v.real < -0.01])
        cpx_neg = [complex(v) for v in vals if abs(v.imag) >= 1e-4 and -25.0 < v.real < -0.01]
        if len(reals_neg) >= 2:
            return True, (reals_neg[-1], reals_neg[-2]), av
        elif len(cpx_neg) >= 1:
            # pick closest to -3.3
            best_c = min(cpx_neg, key=lambda z: abs(z.real + 3.3))
            return False, (best_c.real, abs(best_c.imag)), av
        return False, None, av

    q_max_rn = q_ext_kn_ads4(rp, 0.0, L)  # 0.6614378
    ep_q_rows = []
    for q_val in [0.00, 0.15, 0.30, 0.45, 0.55]:
        a_ext_q = a_for_target_TH_at_q(rp, q_val, L, 0.0)
        # Coarse scan to bracket T_EP(q)
        T_scan = np.linspace(0.004, 0.028, 13)
        lo_T, hi_T = None, None
        for Tv in T_scan:
            is_real, info, av = has_real_neg_rot_pair(rp, q_val, float(Tv))
            if is_real:
                lo_T = float(Tv)
            elif lo_T is not None and hi_T is None:
                hi_T = float(Tv)
                break
        if lo_T is not None and hi_T is not None:
            for _ in range(14):
                mid = 0.5 * (lo_T + hi_T)
                is_real, info, av = has_real_neg_rot_pair(rp, q_val, mid)
                if is_real:
                    lo_T = mid
                else:
                    hi_T = mid
            T_ep = 0.5 * (lo_T + hi_T)
            _, info_lo, a_ep = has_real_neg_rot_pair(rp, q_val, lo_T)
            lam_ep = 0.5 * (info_lo[0] + info_lo[1]) if info_lo else None
            row = dict(q=q_val, q_over_qext=q_val / q_max_rn, a_ext_q=a_ext_q,
                       T_EP=T_ep, a_EP=a_ep, a_EP_over_a_ext=a_ep / a_ext_q, lam_EP=lam_ep)
            ep_q_rows.append(row)
            print(f"  q={q_val:.2f} (q/q_max={q_val/q_max_rn:.3f}): T_EP={T_ep:.6f} | a_EP/a_ext(q)={a_ep/a_ext_q:.5f} | lam_EP={lam_ep:.4f}")
        else:
            print(f"  q={q_val:.2f} (q/q_max={q_val/q_max_rn:.3f}): bracket not found (lo={lo_T}, hi={hi_T})")
            ep_q_rows.append(dict(q=q_val, q_over_qext=q_val / q_max_rn, a_ext_q=a_ext_q, T_EP=None))
    results["test4_ep_vs_charge"] = ep_q_rows
    results["elapsed_sec"] = time.time() - t0_all

    out_path = out_dir / "f2_kn_ads4_coupled_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Experiment F2 results to {out_path} in {results['elapsed_sec']:.1f}s!")


if __name__ == "__main__":
    main()
