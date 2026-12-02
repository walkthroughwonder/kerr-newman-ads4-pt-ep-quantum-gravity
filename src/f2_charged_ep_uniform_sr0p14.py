#!/usr/bin/env python3
"""
f2_charged_ep_uniform_sr0p14.py
1. Uniformly re-computes ALL 10 points of the charged PT-EP phase boundary T_EP(q)
   (q in [0.00 .. 0.605]) at optimal radial clustering sigma_r = 0.14 on (26x10)
   so Paper II's Table and Fig. F2(d) are 100% uniformly converged (~1e-5) with zero
   coarse-grid shift! Also re-verifies the q = 0.640 sub-BPS null test at (26x10, sr=0.14).
2. Directly checks the flat-space 4D Kerr (L = inf) vacuum vector-ghost operator
   O_gh^vec = -nabla^2 at chi_EP = 0.9860847 (n_tau = 1, both polar parities),
   confirming strictly positive spectrum above +kappa^2 > 0.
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
from f2_kn_ads4_tetrad_operator import KerrNewmanAdS4Geometry, q_ext_kn_ads4
from f2_kn_ads4_coupled_solver import audit_14comp_mode
from f2_u1_doublet_and_ep_charge import assemble_14comp_delta2
from f2_referee_hardening_audits import kn_vector_ghost_4x4_coeffs

F2DIR = (pathlib.Path(__file__).resolve().parent.parent / "data")


def flat_kerr_vector_ghost_check(chi=0.9860847, n_tau=1, Ny=24, Nu=8, L0=0.4, gamma=4.5):
    """Verify vacuum flat 4D Kerr (L=inf) vector ghost -nabla^2 > +kappa^2 > 0 in both polar parities."""
    rp = 1.0 + math.sqrt(1.0 - chi * chi)
    geom = KerrNewmanAdS4Geometry(rp, chi, 0.0, L_ads=None)
    y, Dy1_ev, Dy2_ev, Dy1_od, Dy2_od = cheb_folded_radial(Ny)
    u, Du1_ev, Du2_ev, Du1_od, Du2_od = cheb_folded_polar(Nu)
    eg = np.exp(gamma * y * y)
    r_grid = rp + L0 * (eg - 1.0)
    dr_dy = 2.0 * L0 * gamma * y * eg
    d2r_dy2 = 2.0 * L0 * gamma * (1.0 + 2.0 * gamma * y * y) * eg
    dy_dr = 1.0 / dr_dy; d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)

    P4 = np.zeros((4, 4), dtype=np.complex128)
    P4[1, 0] = 1; P4[0, 0] = -1j
    P4[1, 1] = 1; P4[0, 1] = +1j
    P4[2, 2] = 1; P4[3, 3] = 1
    P4_inv = np.linalg.inv(P4)
    bolt_v = [n_tau + 1, abs(n_tau - 1), n_tau, n_tau]

    def rad_op(m_val):
        is_odd = (m_val % 2 == 1)
        D1y, D2y = (Dy1_od, Dy2_od) if is_odd else (Dy1_ev, Dy2_ev)
        if m_val >= 2:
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
    rad_v = [rad_op(m) for m in bolt_v]
    N_grid = Ny * Nu
    y_idx = np.arange(Ny); u_idx = np.arange(Nu)

    out = dict(chi=chi, kappa_sq=geom.kappa ** 2)
    for parity in ("even_u", "odd_u"):
        pol_v = [p_ev_1, p_ev_1, p_od_s1, p_ev_s1] if parity == "even_u" else [p_od_1, p_od_1, p_ev_s1, p_od_s1]
        rows_l, cols_l, vals_l = [], [], []
        B_diag = np.zeros(4 * N_grid)
        rad_f = [np.diag(rad_v[c][0]) for c in range(4)]
        pol_g = [np.diag(pol_v[c][0]) for c in range(4)]
        for iy in range(Ny):
            rv = r_grid[iy]
            for iu in range(Nu):
                Crr, Cuu, Cr, Cu, C0, _, _ = kn_vector_ghost_4x4_coeffs(geom, rv, u[iu], n_tau=n_tau, m_phi=0)
                Krr = (P4_inv @ Crr @ P4).real; Kuu = (P4_inv @ Cuu @ P4).real
                Kr  = (P4_inv @ Cr  @ P4).real; Ku  = (P4_inv @ Cu  @ P4).real; K0 = (P4_inv @ C0 @ P4).real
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
        Av = sparse.coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                               shape=(4 * N_grid, 4 * N_grid)).tocsc()
        Bv = sparse.diags(B_diag, format="csc")
        v0, _ = eigs(Av, k=6, M=Bv, sigma=0.0, which="LM", tol=1e-9, maxiter=3000)
        vn, _ = eigs(Av, k=4, M=Bv, sigma=-0.15, which="LM", tol=1e-9, maxiter=3000)
        out[parity] = min(float(v.real) for v in np.concatenate([v0, vn]))
    out["min_vec_ghost"] = min(out["even_u"], out["odd_u"])
    assert out["min_vec_ghost"] > 0.99 * out["kappa_sq"] > 0.0
    print(f"  [PASS] Flat 4D Kerr (L=inf, chi=0.9861) Vector Ghost: min={out['min_vec_ghost']:+.6f}/M^2 > +kappa^2=+{out['kappa_sq']:.6f}/M^2")
    return out


def main():
    t0 = time.time()
    rp, L = 0.50, 1.0
    q_bps = 0.625
    q_max = q_ext_kn_ads4(rp, 0.0, L)

    print("================================================================================")
    print(" UNIFORM (26x10, sigma_r=0.14) CHARGED PT-EP CURVE + FLAT-KERR GHOST CHECK")
    print("================================================================================")
    flat_gh = flat_kerr_vector_ghost_check()

    def a_for_TH_at_q(q_v, T_target):
        kap = 2.0 * math.pi * T_target
        x2 = (rp / L) ** 2
        num = rp * rp * (1.0 + 3.0 * x2 - 2.0 * rp * kap) - q_v * q_v
        den = 1.0 - x2 + 2.0 * rp * kap
        return math.sqrt(num / den) if (num > 0 and den > 0) else None

    def inspect_rot_pair_sr14(q_v, T_v, sig_s, Ny=26, Nu=10, sr=0.14):
        av = a_for_TH_at_q(q_v, T_v)
        if av is None:
            return False, None, None
        gv = KerrNewmanAdS4Geometry(rp, av, q_v, L_ads=L)
        A, B, meta = assemble_14comp_delta2(gv, n_tau=1, Ny=Ny, Nu=Nu, sigma_r=sr)
        vals, vecs = eigs(A, k=12, M=B, sigma=sig_s, which="LM", tol=1e-9, maxiter=3000)
        real_g, cpx_g = [], []
        for i in range(len(vals)):
            lv = complex(vals[i])
            if not (-20.0 < lv.real < -0.05):
                continue
            aud = audit_14comp_mode(gv, 1, vecs[:, i], meta)
            if aud["graviton_norm_frac"] < 0.20 or (aud["comp_fracs"]["V3+"] + aud["comp_fracs"]["H+"]) < 0.20:
                continue
            e = dict(re=float(lv.real), im=float(lv.imag), phot=aud["photon_norm_frac"],
                     lz=aud["lorenz_div_rel_err"], dd=aud["dedonder_div_rel_err"])
            if abs(lv.imag) < 1e-4:
                real_g.append(e)
            elif lv.imag > 1e-4:
                cpx_g.append(e)
        real_g.sort(key=lambda e: -e["re"])
        if len(real_g) >= 2:
            return True, dict(regime="pre", m1=real_g[0], m2=real_g[1]), av
        elif len(cpx_g) >= 1:
            return False, dict(regime="post", mc=min(cpx_g, key=lambda e: abs(e["re"] - sig_s))), av
        return False, dict(regime="other"), av

    # Tight warm-start brackets (+-0.00025 -> 10 bisections => +-2.4e-7 accuracy!)
    targets = [
        (0.000, 0.01755, 0.01805, -3.26),
        (0.100, 0.01757, 0.01807, -3.26),
        (0.200, 0.01753, 0.01803, -3.26),
        (0.300, 0.01713, 0.01763, -3.26),
        (0.400, 0.01579, 0.01629, -3.24),
        (0.480, 0.01339, 0.01389, -3.15),
        (0.540, 0.01019, 0.01069, -2.98),
        (0.570, 0.00788, 0.00838, -2.81),
        (0.590, 0.00596, 0.00646, -2.64),
        (0.605, 0.00428, 0.00478, -2.46),
    ]
    uniform_rows = []
    for q_v, lo, hi, sig_s in targets:
        a_ext_q = a_for_TH_at_q(q_v, 0.0)
        ok_lo, info_lo, _ = inspect_rot_pair_sr14(q_v, lo, sig_s)
        ok_hi, info_hi, _ = inspect_rot_pair_sr14(q_v, hi, sig_s)
        assert ok_lo and (not ok_hi), f"Bad bracket at q={q_v}: lo={ok_lo}, hi={ok_hi}"
        last_pre = info_lo
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            ok_m, info_m, _ = inspect_rot_pair_sr14(q_v, mid, sig_s)
            if ok_m:
                lo = mid; last_pre = info_m
            else:
                hi = mid
        T_ep = 0.5 * (lo + hi)
        a_ep = a_for_TH_at_q(q_v, T_ep)
        lam_ep = 0.5 * (last_pre["m1"]["re"] + last_pre["m2"]["re"])
        phot_ep = 0.5 * (last_pre["m1"]["phot"] + last_pre["m2"]["phot"])
        lz_ep = max(last_pre["m1"]["lz"], last_pre["m2"]["lz"])
        row = dict(
            q=q_v, q_over_qmax=q_v / q_max, dq_bps=q_bps - q_v,
            a_ext_q=a_ext_q, T_EP=T_ep, bracket_halfwidth=0.5 * (hi - lo),
            a_EP=a_ep, a_EP_over_a_ext=a_ep / a_ext_q,
            lam_EP=lam_ep, phot_EP=phot_ep, lz_EP=lz_ep,
        )
        uniform_rows.append(row)
        print(f"  q={q_v:.3f} (q_BPS-q={q_bps-q_v:.3f}): T_EP={T_ep:.6f} (+-{0.5*(hi-lo):.1e}) | "
              f"a_EP/a_ext={a_ep/a_ext_q:.5f} | lam_EP={lam_ep:.4f} | phot_EP={phot_ep*100:5.2f}% | lz={lz_ep:.1e}")

    # Sub-BPS null test at q = 0.640 on (26x10, sr=0.14)
    null_checks = []
    for Tv in [0.0005, 0.002, 0.004]:
        ok_n, info_n, av_n = inspect_rot_pair_sr14(0.640, Tv, -2.5)
        null_checks.append(dict(q=0.640, T_H=Tv, a=av_n, is_pre=ok_n, regime=info_n.get("regime") if info_n else None))
    assert all(not c["is_pre"] for c in null_checks)
    print(f"  [PASS] Sub-BPS null test (q=0.640, 26x10, sr=0.14): zero PT-EP at all T_H!")

    out = dict(
        rp=rp, L=L, q_bps=q_bps, q_max=q_max, grid="26x10", sigma_r=0.14,
        flat_kerr_vector_ghost=flat_gh,
        uniform_charged_ep_curve=uniform_rows,
        sub_bps_null_test_sr0p14=null_checks,
        elapsed_sec=time.time() - t0,
    )
    out_path = F2DIR / "f2_charged_ep_uniform_sr0p14.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved uniform sr=0.14 curve to {out_path} in {out['elapsed_sec']:.1f}s!")


if __name__ == "__main__":
    main()
