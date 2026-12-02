#!/usr/bin/env python3
"""
Render Paper II Figure 1 (Dark OLED + White Print):
  4D Kerr and Kerr-AdS4 PT-Exceptional Point Phase Boundary, Direct Flat-Space Kerr (L=inf),
  GPY Branch Identity, 2nd-Order Jordan-Block Puiseux Scaling & C^infty Determinant Analyticity.
"""
import json
import pathlib
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
PAPER_DIR = ROOT / "paper"


def render_fig1(dark=True):
    d = json.loads((DATA_DIR / "f1_pt_exceptional_point_phase_diagram.json").read_text())

    if dark:
        bg, panel_bg, fg, muted, grid_c, spine_c = "#000000", "#080A0F", "#EAECEF", "#8E96A4", "#1A1F2B", "#2B3242"
        c_cyan, c_mag, c_em, c_vio, c_red, c_silv = "#38BDF8", "#F472B6", "#34D399", "#A78BFA", "#FB7185", "#CBD5E1"
        out_name = "fig1_pt_ep_phase_diagram.png"
    else:
        bg, panel_bg, fg, muted, grid_c, spine_c = "#FFFFFF", "#FAFBFC", "#111827", "#4B5563", "#E5E7EB", "#9CA3AF"
        c_cyan, c_mag, c_em, c_vio, c_red, c_silv = "#0284C7", "#BE185D", "#059669", "#6D28D9", "#DC2626", "#374151"
        out_name = "fig1_pt_ep_phase_diagram_print.png"

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.facecolor": panel_bg, "figure.facecolor": bg,
        "text.color": fg, "axes.labelcolor": fg, "xtick.color": muted, "ytick.color": muted,
        "axes.edgecolor": spine_c, "grid.color": grid_c, "font.size": 9.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8), dpi=220)
    fig.subplots_adjust(left=0.068, right=0.972, top=0.882, bottom=0.068, wspace=0.23, hspace=0.31)
    fig.suptitle(
        r"4D Kerr-$\mathrm{AdS}_4$ $\mathcal{PT}$-Exceptional Point Phase Boundary, GPY Branch Identity & Jordan-Block Analyticity",
        fontsize=13.2, fontweight="bold", color=fg, y=0.968,
    )
    fig.text(
        0.5, 0.932,
        r"Zero-FD 10-Component Carter Tetrad Lichnerowicz Solver  |  Universal $\omega_{\mathrm{EP}} = 2\pi n_\tau T_{\mathrm{EP}}$ Collapse  |  $34\times 12$ High-Res Puiseux & $D_2(T_H)$ Audit",
        ha="center", fontsize=9.2, color=muted,
    )

    # Panel (a)
    ax = axes[0, 0]
    p2 = d["phase_boundary_rp_sweep"]
    xs = np.array([r["rp_over_L"] for r in p2])
    T1 = np.array([r["n1"]["T_EP"] for r in p2])
    T2 = np.array([r["n2"]["T_EP"] for r in p2])
    ax.fill_between(xs, 0.0, T1, color=c_cyan, alpha=0.11, label=r"$\mathcal{PT}$-unbroken ($n_\tau=1$: 2 real neg. modes)")
    ax.fill_between(xs, T1, 0.088, color=c_mag, alpha=0.08, label=r"$\mathcal{PT}$-broken (complex-conjugate pair)")
    ax.plot(xs, T1, "o-", color=c_cyan, lw=2.2, ms=5.5, label=r"$T_{\mathrm{EP}}(r_+/L,\, n_\tau=1)$")
    ax.plot(xs, T2, "s--", color=c_vio, lw=1.9, ms=5.0, label=r"$T_{\mathrm{EP}}(r_+/L,\, n_\tau=2)$")
    ax.plot(xs, 2.0 * T2, "^:", color=c_em, lw=1.4, ms=4.2, alpha=0.9, label=r"$2\,T_{\mathrm{EP}}(n_\tau=2)$ (collapse check)")
    ax.set_xlim(0.13, 0.57); ax.set_ylim(0.0, 0.088)
    ax.set_xlabel(r"Horizon Radius $r_+ / L$"); ax.set_ylabel(r"Exceptional-Point Temperature $T_{\mathrm{EP}} L$")
    ax.set_title(r"(a) $\mathcal{PT}$-EP Phase Diagram across 4D Kerr-$\mathrm{AdS}_4$ Moduli Space", fontsize=10.5, fontweight="bold", loc="left", pad=7)
    ax.grid(True, ls="--", lw=0.6, alpha=0.7)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor=panel_bg, edgecolor=spine_c)

    ins = ax.inset_axes([0.48, 0.35, 0.49, 0.30])
    ins.set_facecolor(bg if dark else "#FFFFFF")
    mt = d["matsubara_tower_rp0p5"]
    ins.plot([r["n_tau"] for r in mt], [r["omega_EP_L"] for r in mt], "o-", color=c_em, lw=1.8, ms=4.8)
    ins.axhline(0.11334, color=c_silv, ls=":", lw=1.0)
    ins.set_xticks([1, 2, 3, 4, 5]); ins.set_ylim(0.1095, 0.1155)
    ins.set_xlabel(r"Matsubara $n_\tau$ ($r_+/L=0.50$)", fontsize=7.3, labelpad=1.5)
    ins.set_ylabel(r"$\omega_{\mathrm{EP}} L$", fontsize=7.3, labelpad=1.5)
    ins.tick_params(labelsize=7.0)
    ins.set_title(r"Universal Collapse $\omega_{\mathrm{EP}}^\infty L = 0.1133$", fontsize=7.4, color=c_em, pad=2.5)
    ins.grid(True, ls=":", lw=0.5, alpha=0.6)

    ax.text(
        0.142, 0.0715,
        r"Direct Flat 4D Kerr ($L=\infty$, 9-digit):" + "\n"
        + r"$a_{\mathrm{EP}}/M = 0.98608,\; \omega_{\mathrm{EP}}M = 0.07127$" + "\n"
        + r"$\lambda_{\mathrm{EP}}M^2 = -0.13323$  ($a_{\mathrm{EP}}/r_+ = 0.8455$)",
        fontsize=7.3, color=fg,
        bbox=dict(boxstyle="round,pad=0.3", fc=panel_bg, ec=c_cyan, lw=0.85, alpha=0.93),
    )

    # Panel (b)
    ax = axes[0, 1]
    b3 = d["branch2_gpy_merger_rp0p5"]
    T3 = np.array([r["T_H"] for r in b3])
    gpy0 = np.array([r["lam_GPY_n0"] for r in b3])
    br2 = np.array([r["lam_Branch2_n1"] for r in b3])
    hp_gpy = np.array([r["Hplus_GPY_n0"] for r in b3]) * 100.0
    hp_br2 = np.array([r["Hplus_Branch2_n1"] for r in b3]) * 100.0
    p4_rows = d["jordan_block_audit_rp0p5_n1"]["rows"]
    T_pre = np.array([r["T_H"] for r in p4_rows if r["regime"] == "pre"])
    l1_pre = np.array([r["lam1_re"] for r in p4_rows if r["regime"] == "pre"])

    ax.plot(T3, gpy0, "s-", color=c_red, lw=2.2, ms=5.2, label=r"Static $n_\tau=0$ Kerr-$\mathrm{AdS}_4$ GPY negative mode")
    ax.plot(T3, br2, "o-", color=c_vio, lw=2.2, ms=5.2, label=r"Colliding Branch 2 ($n_\tau=1$, finite-$\omega$ GPY)")
    ax.plot(np.concatenate([[0.0], T_pre]), np.concatenate([[0.0], l1_pre]), "--", color=c_cyan, lw=1.7,
            label=r"Branch 1 ($n_\tau=1$ $U(1)_\phi$ rotational zero-mode)")
    ax.axvline(0.0177984, color=c_mag, ls=":", lw=1.2)
    ax.scatter([0.0177984], [-3.2611], color=c_mag, s=55, zorder=6, label=r"$\mathcal{PT}$-EP coalescence ($T_{\mathrm{EP}}=0.01780$)")
    ax.set_xlim(-0.0005, 0.0192); ax.set_ylim(-41.0, 2.0)
    ax.set_xlabel(r"Hawking Temperature $T_H L$ ($r_+/L = 0.50$)"); ax.set_ylabel(r"Lichnerowicz Eigenvalue $\lambda L^2$")
    ax.set_title(r"(b) Physical Identity: Branch 2 $\longrightarrow$ Static $n_\tau=0$ GPY Mode", fontsize=10.5, fontweight="bold", loc="left", pad=7)
    ax.grid(True, ls="--", lw=0.6, alpha=0.7)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor=panel_bg, edgecolor=spine_c)

    ins2 = ax.inset_axes([0.09, 0.47, 0.37, 0.33])
    ins2.set_facecolor(bg if dark else "#FFFFFF")
    ins2.plot(T3 * 1e3, hp_gpy, "s--", color=c_red, lw=1.4, ms=3.5)
    ins2.plot(T3 * 1e3, hp_br2, "o-", color=c_vio, lw=1.6, ms=3.8)
    ins2.set_xlabel(r"$T_H L \times 10^3$", fontsize=7.1, labelpad=1.5); ins2.set_ylabel(r"$H_+$ Weight (%)", fontsize=7.1, labelpad=1.5)
    ins2.set_ylim(20, 76); ins2.tick_params(labelsize=6.8)
    ins2.set_title(r"GPY Breathing $H_+$ Merger", fontsize=7.3, color=fg, pad=2.0)
    ins2.grid(True, ls=":", lw=0.5, alpha=0.6)

    # Panel (c)
    ax = axes[1, 0]
    inner = [r for r in p4_rows if abs(r["dT"]) <= 1.1e-4]
    Ts_in = np.array([r["T_H"] for r in inner])
    ssq = np.array([(r["gap_or_2im"] ** 2 if r["regime"] == "pre" else -(r["gap_or_2im"] ** 2)) for r in inner])
    sl_p, ic_p = np.polyfit(Ts_in, ssq, 1)
    T_ep_hr = -ic_p / sl_p
    pre_r = [r for r in p4_rows if r["regime"] == "pre"]
    post_r = [r for r in p4_rows if r["regime"] == "post"]
    dT_pre = np.array([T_ep_hr - r["T_H"] for r in pre_r])
    dT_post = np.array([r["T_H"] - T_ep_hr for r in post_r])

    ax.loglog(dT_pre, [r["gap_or_2im"] for r in pre_r], "o-", color=c_cyan, lw=2.0, ms=5.6, label=r"PRE real gap $\lambda_1-\lambda_2$ ($\beta=0.506$)")
    ax.loglog(dT_post, [r["gap_or_2im"] for r in post_r], "s--", color=c_mag, lw=1.8, ms=5.2, label=r"POST split $2|\mathrm{Im}\,\lambda|$ ($\beta=0.494$)")
    ax.loglog(dT_pre, [r["biorth_cos_LR"] for r in pre_r], "^-", color=c_em, lw=1.9, ms=5.4, label=r"Biorthogonal $\cos\theta_{LR}$ ($\beta=0.473 \to 1/2$)")
    ax.loglog(dT_pre, [1.0 - r["right_collinearity"] for r in pre_r], "d-", color=c_vio, lw=1.9, ms=5.2, label=r"Collinearity $1-|\langle v_1|v_2\rangle|$ ($\beta=1.010$)")
    ref_x = np.array([7e-6, 9e-4])
    ax.loglog(ref_x, 99.5 * np.sqrt(ref_x), ":", color=c_silv, lw=1.1, alpha=0.85, label=r"Exact 2nd-order EP slopes: $|\Delta T|^{1/2},\; |\Delta T|^{1}$")
    ax.loglog(ref_x, 34.0 * ref_x, ":", color=c_silv, lw=1.1, alpha=0.85)
    ax.set_xlabel(r"$|T_H - T_{\mathrm{EP}}|\, L$  (High-Res $34\times 12$ Grid)")
    ax.set_ylabel(r"Spectral Splitting / Jordan-Block Defect")
    ax.set_title(r"(c) 2nd-Order Jordan-Block Puiseux Scaling & Petermann Collapse", fontsize=10.5, fontweight="bold", loc="left", pad=7)
    ax.grid(True, which="both", ls="--", lw=0.5, alpha=0.6)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor=panel_bg, edgecolor=spine_c)
    ax.text(
        9.5e-6, 2.2,
        r"Signed-square linear $R^2 = 0.999976$" + "\n" + r"$\max|\langle v_1|v_2\rangle| = 0.99974$, $\min\,\cos\theta_{LR} = 1.2\times 10^{-3}$",
        fontsize=7.6, color=fg,
        bbox=dict(boxstyle="round,pad=0.3", fc=panel_bg, ec=c_em, lw=0.8, alpha=0.92),
    )

    # Panel (d)
    ax = axes[1, 1]
    T_all = np.array([r["T_H"] for r in p4_rows])
    D_all = np.array([r["det_2mode"] for r in p4_rows])
    c2 = np.polyfit(T_all - T_ep_hr, D_all, 2)
    T_dense = np.linspace(T_all.min() - 4e-5, T_all.max() + 4e-5, 200)
    ax.axvspan(-9.0, 0.0, color=c_cyan, alpha=0.07); ax.axvspan(0.0, 9.0, color=c_mag, alpha=0.07)
    ax.plot((T_dense - T_ep_hr) * 1e4, np.polyval(c2, T_dense - T_ep_hr), "-", color=c_em, lw=2.4, zorder=3,
            label=r"Single smooth analytic fit ($R^2 > 0.9999999$)")
    ax.scatter((np.array([r["T_H"] for r in pre_r]) - T_ep_hr) * 1e4, [r["det_2mode"] for r in pre_r],
               color=c_cyan, s=48, zorder=5, edgecolors=bg, lw=0.6, label=r"PRE-EP: $D_2 = (-\lambda_1)(-\lambda_2) = \lambda_1\lambda_2 > 0$")
    ax.scatter((np.array([r["T_H"] for r in post_r]) - T_ep_hr) * 1e4, [r["det_2mode"] for r in post_r],
               color=c_mag, marker="s", s=44, zorder=5, edgecolors=bg, lw=0.6, label=r"POST-EP: $D_2 = \lambda_+ \lambda_- = |\lambda_\pm|^2 > 0$")
    ax.axvline(0.0, color=c_silv, ls="--", lw=1.2)
    ax.set_xlim(-8.8, 8.8); ax.set_ylim(10.28, 10.98)
    ax.set_xlabel(r"$(T_H - T_{\mathrm{EP}})\, L \times 10^4$  ($T_{\mathrm{EP}} = 0.01779841$)")
    ax.set_ylabel(r"2-Mode One-Loop Determinant Product $D_2(T_H)\, L^4$")
    ax.set_title(r"(d) $C^\infty$ Path-Integral Continuity & Zero UV Phase Catastrophe", fontsize=10.5, fontweight="bold", loc="left", pad=7)
    ax.grid(True, ls="--", lw=0.6, alpha=0.7)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor=panel_bg, edgecolor=spine_c)
    ax.text(
        1.1, 10.35,
        r"$D_2(T_{\mathrm{EP}}) = 10.63565 > 0$" + "\n"
        + r"$\max |D_2 - D_{\mathrm{fit}}| = 1.99\times 10^{-5}$ ($1.9\times 10^{-6}$ rel.)" + "\n"
        + r"Only static $n_\tau=0$ GPY carries GHP phase $\mathrm{i}$!",
        fontsize=7.6, color=fg,
        bbox=dict(boxstyle="round,pad=0.35", fc=panel_bg, ec=c_em, lw=0.9, alpha=0.93),
    )

    out_path = FIG_DIR / out_name
    fig.savefig(out_path, dpi=220, facecolor=bg)
    plt.close(fig)
    if not dark:
        shutil.copy2(out_path, PAPER_DIR / out_name)
    print(f"Rendered {out_path}")


if __name__ == "__main__":
    render_fig1(dark=True)
    render_fig1(dark=False)
