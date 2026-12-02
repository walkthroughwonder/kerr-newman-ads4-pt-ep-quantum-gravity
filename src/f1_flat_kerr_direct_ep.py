#!/usr/bin/env python3
"""
f1_flat_kerr_direct_ep.py
1. Fixes the finite-T_EP mass conversion in the r_+/L -> 0 extrapolation of Exp F1:
     M_EP = (r_+^2 + a_EP^2)*(1 + r_+^2/L^2) / (2 * r_+ * Xi_EP^2)
     chi_EP = a_EP / m_EP  (-> a_EP / M_EP in flat 4D Kerr!)
2. DIRECTLY solves the 10-component zero-FD Carter tetrad Lichnerowicz operator on
   EXACT ASYMPTOTICALLY FLAT 4D KERR (L = infinity, Lambda = 0, m_phi = 0, n_tau = 1)
   using the pole-free entire horizon-clustered map r(y) = r_+ + L_0*(exp(gamma*y^2) - 1)
   to directly locate and 3-grid-verify the flat-space 4D Kerr PT-Exceptional Point
   (chi_EP = a_EP/M, omega_EP*M, lambda_EP*M^2) with ZERO AdS4 extrapolation!
"""
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs


from kerr_tetrad_lichnerowicz import KerrGeometry, SYM_PAIRS
from cheb_utils import cheb_folded_radial, cheb_folded_polar

F2DIR = (pathlib.Path(__file__).resolve().parent.parent / "data")


def assemble_flat_kerr_10comp(chi, n_tau=1, Ny=26, Nu=10, L0=0.4, gamma=4.5, M_val=1.0):
    """Assemble strictly real 10-component 2D (r, u) Lichnerowicz pencil on EXACT FLAT 4D KERR (L = inf)
    at dimensionless spin chi = a/M (M = M_val, r_+ = M*(1 + sqrt(1 - chi^2)), a = chi*M)
    using the pole-free entire map r(y) = r_+ + L0*(exp(gamma*y^2) - 1)!"""
    rp = M_val * (1.0 + math.sqrt(1.0 - chi * chi))
    a_val = chi * M_val
    geom = KerrGeometry(rp, a_val, mode="phys", L_ads=None)

    y, Dy1_ev, Dy2_ev, Dy1_od, Dy2_od = cheb_folded_radial(Ny)
    u, Du1_ev, Du2_ev, Du1_od, Du2_od = cheb_folded_polar(Nu)

    eg = np.exp(gamma * y * y)
    r_grid = rp + L0 * (eg - 1.0)
    dr_dy = 2.0 * L0 * gamma * y * eg
    d2r_dy2 = 2.0 * L0 * gamma * (1.0 + 2.0 * gamma * y * y) * eg
    dy_dr = 1.0 / dr_dy
    d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)

    # Exact spin-weighted PT-symmetric real 10x10 basis (identical to k3_kerr_ads4_schwarzian_modes.py)
    P_mix = np.zeros((10, 10), dtype=np.complex128)
    P_mix[0, 0] = 1; P_mix[1, 0] = -1; P_mix[6, 0] = -1j
    P_mix[0, 1] = 1; P_mix[1, 1] = -1; P_mix[6, 1] = +1j
    P_mix[0, 2] = 1; P_mix[1, 2] =  1
    P_mix[2, 3] = 1; P_mix[3, 3] =  1
    P_mix[2, 4] = 1; P_mix[3, 4] = -1
    P_mix[9, 5] = 1
    P_mix[4, 6] = 1; P_mix[7, 6] = -1j
    P_mix[4, 7] = 1; P_mix[7, 7] = +1j
    P_mix[8, 8] = 1; P_mix[5, 8] = -1j
    P_mix[8, 9] = 1; P_mix[5, 9] = +1j
    P_inv = np.linalg.inv(P_mix)

    bolt_m = [abs(n_tau - 2), n_tau + 2, n_tau, n_tau, n_tau, n_tau,
              n_tau + 1, abs(n_tau - 1), n_tau + 1, abs(n_tau - 1)]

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
        return M0, dy_dr[:, None] * fy1, (dy_dr ** 2)[:, None] * fy2 + d2y_dr2[:, None] * fy1

    def pol_ops_f(g, dg, d2g, D1u, D2u):
        return (np.diag(g),
                g[:, None] * D1u + np.diag(dg),
                g[:, None] * D2u + 2.0 * dg[:, None] * D1u + np.diag(d2g))

    ones_u = np.ones(Nu); zeros_u = np.zeros(Nu)
    su = np.sqrt(1.0 - u * u)
    rad_ops = [rad_ops_for_m(m_c) for m_c in bolt_m]
    pol_ev_1  = pol_ops_f(ones_u, zeros_u, zeros_u, Du1_ev, Du2_ev)
    pol_ev_s2 = pol_ops_f(1 - u * u, -2 * u, -2 * ones_u, Du1_ev, Du2_ev)
    pol_od_s2 = pol_ops_f(1 - u * u, -2 * u, -2 * ones_u, Du1_od, Du2_od)
    pol_od_s1 = pol_ops_f(su, -u / su, -1 / su ** 3, Du1_od, Du2_od)
    pol_ev_s1 = pol_ops_f(su, -u / su, -1 / su ** 3, Du1_ev, Du2_ev)
    pol_ops = [pol_ev_1, pol_ev_1, pol_ev_1, pol_ev_1, pol_ev_s2,
               pol_od_s2, pol_od_s1, pol_od_s1, pol_ev_s1, pol_ev_s1]

    N_grid = Ny * Nu
    N_tot = 10 * N_grid
    rows_l, cols_l, vals_l = [], [], []
    B_diag = np.zeros(N_tot, dtype=np.float64)
    rad_f = [np.diag(rad_ops[c][0]) for c in range(10)]
    pol_g = [np.diag(pol_ops[c][0]) for c in range(10)]
    y_idx = np.arange(Ny); u_idx = np.arange(Nu)
    max_im = 0.0

    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            C_rr, C_uu, C_r, C_u, C_0, _ = geom.lichnerowicz_10x10_coeffs(rv, u[iu], n_tau=n_tau, m_phi=0)
            K_rr = P_inv @ C_rr @ P_mix; K_uu = P_inv @ C_uu @ P_mix
            K_r  = P_inv @ C_r  @ P_mix; K_u  = P_inv @ C_u  @ P_mix
            K_0  = P_inv @ C_0  @ P_mix
            mi = max(float(np.max(np.abs(M.imag))) for M in (K_rr, K_uu, K_r, K_u, K_0))
            if mi > max_im:
                max_im = mi
            K_rr = K_rr.real; K_uu = K_uu.real; K_r = K_r.real; K_u = K_u.real; K_0 = K_0.real
            p_idx = iy * Nu + iu
            for a in range(10):
                row = a * N_grid + p_idx
                B_diag[row] = rad_f[a][iy] * pol_g[a][iu]
                for b in range(10):
                    col_base = b * N_grid; fb = rad_f[b][iy]; gb = pol_g[b][iu]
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

    assert max_im < 1e-13, f"max_im={max_im}"
    A = sparse.coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                          shape=(N_tot, N_tot)).tocsc()
    B = sparse.diags(B_diag, format="csc")
    meta = dict(y=y, u=u, r_grid=r_grid, dr_dy=dr_dy, rad_ops=rad_ops, pol_ops=pol_ops,
                P_mix=P_mix, Ny=Ny, Nu=Nu, geom=geom, r_max=float(r_grid[-1]))
    return A, B, meta


def audit_flat_10comp(vec, meta, n_tau=1):
    geom = meta["geom"]
    Ny, Nu = meta["Ny"], meta["Nu"]
    r_grid, u = meta["r_grid"], meta["u"]
    rad_ops, pol_ops, P_mix = meta["rad_ops"], meta["pol_ops"], meta["P_mix"]
    N_grid = Ny * Nu
    X = np.zeros((10, Ny, Nu), dtype=np.complex128)
    Xr = np.zeros((10, Ny, Nu), dtype=np.complex128)
    Xu = np.zeros((10, Ny, Nu), dtype=np.complex128)
    for c in range(10):
        vc = vec[c * N_grid:(c + 1) * N_grid].reshape(Ny, Nu)
        f0 = np.diag(rad_ops[c][0]); g0 = np.diag(pol_ops[c][0])
        X[c]  = (f0[:, None] * vc) * g0[None, :]
        Xr[c] = (rad_ops[c][1] @ vc) * g0[None, :]
        Xu[c] = f0[:, None] * (vc @ pol_ops[c][1].T)
    H = np.einsum("ab,byu->ayu", P_mix, X)
    Hr = np.einsum("ab,byu->ayu", P_mix, Xr)
    Hu = np.einsum("ab,byu->ayu", P_mix, Xu)
    dy_w = np.gradient(meta["y"]); du_w = np.gradient(u)
    w_yu = np.zeros((Ny, Nu))
    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            w_yu[iy, iu] = abs(dy_w[iy] * du_w[iu] * meta["dr_dy"][iy]) * (rv * rv + geom.a_sq * u[iu] * u[iu])
    sym_mult = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=float)
    H_sq = np.einsum("k,kyu->yu", sym_mult, np.abs(H) ** 2)
    H_n2 = float(np.sum(w_yu * H_sq)) + 1e-300
    tr_rel = float(math.sqrt(np.sum(w_yu * np.abs(H[0] + H[1] + H[2] + H[3]) ** 2) / (4.0 * H_n2)))
    dd_num, dd_den = 0.0, 0.0
    ik_tau = 1j * n_tau * geom.kappa
    for iy in range(1, Ny - 1):
        rv = r_grid[iy]
        for iu in range(1, Nu - 1):
            _, einv, _, om, _, _, _, _, _ = geom.full_geom_at_point(rv, u[iu])
            s0 = einv[0, 0] * ik_tau; s3 = einv[0, 3] * ik_tau
            e1r = einv[1, 1]; e2u = einv[2, 2]; wt = w_yu[iy, iu]
            H4 = np.zeros((4, 4), dtype=np.complex128)
            Hr4 = np.zeros((4, 4), dtype=np.complex128)
            Hu4 = np.zeros((4, 4), dtype=np.complex128)
            for idx, (aa, bb) in enumerate(SYM_PAIRS):
                H4[aa, bb] = H4[bb, aa] = H[idx, iy, iu]
                Hr4[aa, bb] = Hr4[bb, aa] = Hr[idx, iy, iu]
                Hu4[aa, bb] = Hu4[bb, aa] = Hu[idx, iy, iu]
            dH = np.zeros((4, 4, 4), dtype=np.complex128)
            dH[0] = s0 * H4; dH[1] = e1r * Hr4; dH[2] = e2u * Hu4; dH[3] = s3 * H4
            dH += np.einsum("cae,eb->cab", om, H4) + np.einsum("cbe,ae->cab", om, H4)
            div_h = np.einsum("aab->b", dH) - 0.5 * np.einsum("baa->b", dH)
            dd_num += wt * float(np.sum(np.abs(div_h) ** 2))
            dd_den += wt * float(np.sum(np.abs(dH) ** 2))
    # Component norm breakdown for V3+ (c=9) and H+ (c=2)
    col_w = np.array([np.sum(sym_mult * np.abs(P_mix[:, c]) ** 2) for c in range(10)])
    cn = [float(col_w[c] * np.sum(w_yu * np.abs(X[c]) ** 2)) for c in range(10)]
    cs = sum(cn) + 1e-300
    return dict(tr=tr_rel, dd=math.sqrt(dd_num / max(1e-300, dd_den)),
                V3plus=cn[9] / cs, Hplus=cn[2] / cs,
                h_loc=float(np.sum(w_yu * H_sq * (r_grid <= 4.0 * geom.rp)[:, None]) / H_n2))


def main():
    t0 = time.time()
    print("================================================================================")
    print(" PART A: CORRECTED FINITE-T_EP MASS EXTRAPOLATION TO FLAT 4D KERR (r_+/L -> 0)")
    print("================================================================================")
    f1 = json.loads((F2DIR / "f1_pt_exceptional_point_phase_diagram.json").read_text())
    p2 = f1["phase_boundary_rp_sweep"]
    xs2, a_over_rp, chi_ep_arr, om_M_arr, lam_M2_arr, gpy_M2_arr = [], [], [], [], [], []
    corrected_rows = []
    for row in p2:
        x = row["rp_over_L"]
        n1 = row["n1"]
        T1 = n1["T_EP"]
        a_ep = n1["a_EP"]
        lam_ep = n1["lambda_EP"]
        # Exact Boyer-Lindquist mass m_EP and physical mass M_EP = m_EP / Xi_EP^2 at T = T_EP!
        Xi_ep = 1.0 - a_ep * a_ep
        m_ep = (x * x + a_ep * a_ep) * (1.0 + x * x) / (2.0 * x)
        M_ep = m_ep / (Xi_ep * Xi_ep)
        chi_ep = a_ep / m_ep  # -> exact a_EP / M_EP as r_+/L -> 0!
        om_m = 2.0 * math.pi * T1 * m_ep
        lam_m2 = lam_ep * (m_ep * m_ep)
        # Also extremal static GPY in M_ext^2 units (where m_ext -> r_+ as x -> 0)
        a_ext = x * math.sqrt((1.0 + 3.0 * x * x) / (1.0 - x * x))
        m_ext = (x * x + a_ext * a_ext) * (1.0 + x * x) / (2.0 * x)
        gpy_m2 = row["static_GPY_tau0p001"] * (m_ext * m_ext)

        xs2.append(x * x); a_over_rp.append(a_ep / x); chi_ep_arr.append(chi_ep)
        om_M_arr.append(om_m); lam_M2_arr.append(lam_m2); gpy_M2_arr.append(gpy_m2)
        corrected_rows.append(dict(rp_over_L=x, T_EP=T1, a_EP_over_rp=a_ep / x, m_EP=m_ep, M_EP=M_ep,
                                   chi_EP_a_over_m=chi_ep, omega_EP_m=om_m, lam_EP_m2=lam_m2, gpy_mext2=gpy_m2))
        print(f"  x={x:4.2f} | a_EP/r_+={a_ep/x:.5f} | a_EP/m_EP={chi_ep:.5f} | om*m_EP={om_m:.5f} | lam_EP*m_EP^2={lam_m2:.5f} | GPY*m_ext^2={gpy_m2:.4f}")

    extrap = {}
    for name, arr in [("a_EP_over_rp", a_over_rp), ("chi_EP_a_over_M", chi_ep_arr),
                      ("omega_EP_M_EP", om_M_arr), ("lam_EP_M_EP2", lam_M2_arr), ("GPY_M_ext2", gpy_M2_arr)]:
        c = np.polyfit(xs2[-4:], arr[-4:], 2)
        extrap[name] = float(c[2])
        print(f"  >>> Flat-Kerr (r_+/L -> 0) extrap {name:18s} = {c[2]:.6f}")

    # =========================================================================
    # PART B: DIRECT ASYMPTOTICALLY FLAT 4D KERR (L = infinity, M = 1, n_tau = 1)
    # =========================================================================
    print("\n================================================================================")
    print(" PART B: DIRECT FLAT-SPACE 4D KERR (L = inf, M = 1, n_tau = 1) PT-EP SOLVER")
    print("================================================================================")
    # Scan dimensionless spin chi = a/M across [0.975 .. 0.996] around predicted chi_EP ~ 0.9869!
    scan_rows = []
    for chi in [0.975, 0.980, 0.984, 0.986, 0.987, 0.988, 0.990, 0.993, 0.995]:
        A, B, meta = assemble_flat_kerr_10comp(chi, n_tau=1, Ny=26, Nu=10, L0=0.4, gamma=4.5, M_val=1.0)
        vals, vecs = eigs(A, k=8, M=B, sigma=-0.15, which="LM", tol=1e-10, maxiter=4000)
        # Filter negative modes with Re(lam) in (-3.0, -0.001)
        negs = sorted([complex(v) for v in vals if -3.0 < v.real < -1e-4], key=lambda z: -z.real)
        reals = [z.real for z in negs if abs(z.imag) < 1e-5]
        cpx = [z for z in negs if z.imag > 1e-5]
        T_k = meta["geom"].T_H
        om_k = meta["geom"].kappa
        scan_rows.append(dict(chi=chi, T_H_M=T_k, omega_M=om_k, reals=[float(r) for r in reals],
                              cpx=[(float(z.real), float(z.imag)) for z in cpx]))
        print(f"  chi={chi:.4f} (T_H*M={T_k:.5f}, om*M={om_k:.5f}): reals={[round(r,5) for r in reals[:3]]} | "
              f"cpx={[(round(z.real,5), round(z.imag,5)) for z in cpx[:2]]}")

    # Bisect exact flat-space 4D Kerr chi_EP if bracketed!
    def check_flat_pre(chi_v, Ny_b=26, Nu_b=10, L0_b=0.4, gam_b=4.5):
        A, B, meta = assemble_flat_kerr_10comp(chi_v, n_tau=1, Ny=Ny_b, Nu=Nu_b, L0=L0_b, gamma=gam_b, M_val=1.0)
        vals, vecs = eigs(A, k=8, M=B, sigma=-0.15, which="LM", tol=1e-10, maxiter=4000)
        reals = sorted([(float(vals[i].real), i) for i in range(len(vals))
                        if abs(vals[i].imag) < 1e-5 and -3.0 < vals[i].real < -1e-4], key=lambda t: -t[0])
        cpx = [(complex(vals[i]), i) for i in range(len(vals))
               if vals[i].imag > 1e-5 and -3.0 < vals[i].real < -1e-4]
        if len(reals) >= 2:
            return True, reals[:2], vecs, meta
        elif len(cpx) >= 1:
            cpx.sort(key=lambda t: abs(t[0].real + 0.15))
            return False, cpx[0], vecs, meta
        return False, None, vecs, meta

    # Find bracket (remember higher chi = LOWER T_H = PRE-EP with 2 real negative modes; lower chi = HIGHER T_H = POST-EP complex pair!)
    hi_chi = None  # PRE (2 real neg modes, higher chi)
    lo_chi = None  # POST (complex pair, lower chi)
    for row in scan_rows:
        if len(row["cpx"]) >= 1:
            lo_chi = row["chi"]
        elif len(row["reals"]) >= 2 and hi_chi is None:
            hi_chi = row["chi"]

    direct_ep = None
    conv_audit = []
    if lo_chi is not None and hi_chi is not None:
        print(f"\n--- Bisecting EXACT Flat-Space 4D Kerr (L=inf) PT-EP in chi in [{lo_chi:.4f}, {hi_chi:.4f}] ---")
        a_lo, a_hi = lo_chi, hi_chi
        for _ in range(18):
            mid = 0.5 * (a_lo + a_hi)
            is_pre, info, _, _ = check_flat_pre(mid)
            if is_pre:
                a_hi = mid
            else:
                a_lo = mid
        chi_ep = 0.5 * (a_lo + a_hi)
        rp_ep = 1.0 + math.sqrt(1.0 - chi_ep * chi_ep)
        g_ep = KerrGeometry(rp_ep, chi_ep, mode="phys", L_ads=None)
        _, info_hi, vecs_hi, meta_hi = check_flat_pre(a_hi)
        lam_ep_M2 = 0.5 * (info_hi[0][0] + info_hi[1][0])
        direct_ep = dict(
            chi_EP=chi_ep, bracket_halfwidth=0.5 * (a_hi - a_lo),
            a_EP_over_rp=chi_ep / rp_ep,
            T_EP_M=g_ep.T_H, omega_EP_M=g_ep.kappa,
            lam_EP_M2=lam_ep_M2, lam_EP_rp2=lam_ep_M2 * rp_ep * rp_ep,
        )
        print(f"  >>> DIRECT FLAT 4D KERR (L=inf) PT-EP:")
        print(f"      chi_EP = a_EP/M   = {chi_ep:.7f}  (extrap was {extrap['chi_EP_a_over_M']:.6f}, diff={abs(chi_ep-extrap['chi_EP_a_over_M']):.2e}!)")
        print(f"      a_EP / r_+        = {chi_ep/rp_ep:.6f}  (extrap was {extrap['a_EP_over_rp']:.6f})")
        print(f"      omega_EP * M      = {g_ep.kappa:.6f}  (extrap was {extrap['omega_EP_M_EP']:.6f})")
        print(f"      lam_EP * M^2      = {lam_ep_M2:.6f}  (extrap was {extrap['lam_EP_M_EP2']:.6f})")

        # 3-grid + mapping (L0, gamma) convergence & eigenvector audit on BOTH sides of flat-Kerr chi_EP!
        print("\n--- 3-Grid & Map-Invariance Audit of Direct Flat-Space 4D Kerr PT-EP ---")
        chi_pre = min(0.996, chi_ep + 0.001)
        chi_post = chi_ep - 0.001
        for label, Ny_c, Nu_c, L0_c, gam_c in [
            ("G1 (22x8,  L0=0.4, g=4.5)", 22, 8,  0.4, 4.5),
            ("G2 (28x10, L0=0.4, g=4.5)", 28, 10, 0.4, 4.5),
            ("G3 (34x12, L0=0.4, g=4.5)", 34, 12, 0.4, 4.5),
            ("M2 (28x10, L0=0.7, g=4.2)", 28, 10, 0.7, 4.2),
        ]:
            _, ipre, vpre, mpre = check_flat_pre(chi_pre, Ny_c, Nu_c, L0_c, gam_c)
            _, ipost, vpost, mpost = check_flat_pre(chi_post, Ny_c, Nu_c, L0_c, gam_c)
            aud_pre1 = audit_flat_10comp(vpre[:, ipre[0][1]], mpre)
            aud_pre2 = audit_flat_10comp(vpre[:, ipre[1][1]], mpre)
            aud_post = audit_flat_10comp(vpost[:, ipost[1]], mpost)
            c_entry = dict(
                label=label, chi_pre=chi_pre, chi_post=chi_post,
                pre_lam=[ipre[0][0], ipre[1][0]],
                post_re=ipost[0].real, post_im=ipost[0].imag,
                aud_pre1=aud_pre1, aud_pre2=aud_pre2, aud_post=aud_post,
            )
            conv_audit.append(c_entry)
            print(f"  {label}: PRE=[{ipre[0][0]:.7f}, {ipre[1][0]:.7f}] (tr={aud_pre1['tr']:.1e}, dd={aud_pre1['dd']:.1e}) | "
                  f"POST={ipost[0].real:.7f}+-{ipost[0].imag:.7f}i (tr={aud_post['tr']:.1e}, dd={aud_post['dd']:.1e}, V3+={aud_post['V3plus']:.3f})")

    out = dict(
        corrected_ads4_to_flat_rows=corrected_rows,
        corrected_flat_kerr_extrap=extrap,
        direct_flat_kerr_scan=scan_rows,
        direct_flat_kerr_ep=direct_ep,
        direct_flat_kerr_convergence=conv_audit,
        elapsed_sec=time.time() - t0,
    )
    out_path = F2DIR / "f1_flat_kerr_direct_ep.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path} ({out['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
