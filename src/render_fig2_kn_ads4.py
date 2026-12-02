#!/usr/bin/env python3
"""
Render Paper II Figure 2 (Dark OLED + White Print):
  14-Component Coupled 4D Kerr-Newman-AdS4 Quantum Gravity:
  Universal Spin-2 Schwarzian Decoupling, 1/4-BPS Simple-Pole Transition,
  Gravito-Electromagnetic Hybridization & Uniformly Converged (sr=0.14) Charged PT-EP Termination.
"""
import json
import math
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


def render_fig2(dark=True):
    f2a = json.loads((DATA_DIR / "f2_kn_ads4_coupled_results.json").read_text())
    f2b = json.loads((DATA_DIR / "f2_u1_doublet_and_ep_charge.json").read_text())
    f2c = json.loads((DATA_DIR / "f2_bps_endpoint_and_f1_extrap.json").read_text())
    f2u = json.loads((DATA_DIR / "f2_charged_ep_uniform_sr0p14.json").read_text())

    if dark:
        bg, panel_bg, fg, muted, grid_c, spine_c = "#000000", "#080A0F", "#EAECEF", "#8E96A4", "#1A1F2B", "#2B3242"
        c_cyan, c_mag, c_em, c_vio, c_red, c_silv = "#38BDF8", "#F472B6", "#34D399", "#A78BFA", "#FB7185", "#CBD5E1"
        out_name = "fig2_kn_ads4_coupled_bps.png"
    else:
        bg, panel_bg, fg, muted, grid_c, spine_c = "#FFFFFF", "#FAFBFC", "#111827", "#4B5563", "#E5E7EB", "#9CA3AF"
        c_cyan, c_mag, c_em, c_vio, c_red, c_silv = "#0284C7", "#BE185D", "#059669", "#6D28D9", "#DC2626", "#374151"
        out_name = "fig2_kn_ads4_coupled_bps_print.png"

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.facecolor": panel_bg, "figure.facecolor": bg,
        "text.color": fg, "axes.labelcolor": fg, "xtick.color": muted, "ytick.color": muted,
        "axes.edgecolor": spine_c, "grid.color": grid_c, "font.size": 9.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8), dpi=220)
    fig.subplots_adjust(left=0.068, right=0.935, top=0.882, bottom=0.068, wspace=0.25, hspace=0.31)
    fig.suptitle(
        r"14-Component Coupled 4D Kerr-Newman-$\mathrm{AdS}_4$: Spin-2 Decoupling, 1/4-BPS Pole & Charged $\mathcal{PT}$-EP Termination",
        fontsize=12.8, fontweight="bold", color=fg, y=0.968,
    )
    fig.text(
        0.5, 0.932,
        r"Zero-FD Einstein-Maxwell-$\Lambda$ Tetrad Solver ($\max|\mathrm{Im}\,\mathcal{O}_{14}|=0$)  |  $r_+/L = 0.50$, Exact 1/4-BPS Locus $a_{\mathrm{BPS}} = r_+^2/L = 0.25$, $q_{\mathrm{BPS}} = 0.625$",
        ha="center", fontsize=9.1, color=muted,
    )

    rp, a_bps, q_bps, q_max = 0.50, 0.25, 0.625, f2u["q_max"]

    # Panel (a)
    ax = axes[0, 0]
    sw = [r for r in f2a["test2_spin_charge_sweep"] if abs(r["T_H"] - 0.0005) < 1e-6]
    sw1 = [r for r in f2a["test2_spin_charge_sweep"] if abs(r["T_H"] - 0.001) < 1e-6]
    a_sw = np.array([r["a"] for r in sw])
    sl_rich = np.array([2.0 * (r5["sch2"]["lam"] / r5["T_H"]) - (r1["sch2"]["lam"] / r1["T_H"]) for r5, r1 in zip(sw, sw1)])
    ratio_rich = np.array([2.0 * r5["sch2_over_bolt"] - r1["sch2_over_bolt"] for r5, r1 in zip(sw, sw1)])
    a_dense = np.linspace(0.0, 0.77, 200)
    ax.axvline(a_bps, color=c_silv, ls="--", lw=1.2, alpha=0.85)
    ax.plot(a_dense, (8.0 * math.pi / rp) / (1.0 + a_dense ** 2 / (3.0 * rp * rp)), "-", color=c_cyan, lw=2.4,
            label=r"Exact theorem: $\frac{8\pi}{r_+(1+a^2/(3r_+^2))}$ (zero $Q$-shift!)")
    ax.scatter(a_sw, sl_rich, color=c_em, s=58, zorder=5, edgecolors=bg, lw=0.7, label=r"14-comp coupled solver ($T_H\to 0$ Richardson)")
    idx_bps = int(np.argmin(np.abs(a_sw - a_bps)))
    ax.scatter([a_sw[idx_bps]], [sl_rich[idx_bps]], color=c_mag, marker="*", s=180, zorder=6, label=r"Exact 1/4-BPS ($r_+^2=aL$): ratio $= 0.99999$")
    ax.set_xlim(-0.03, 0.80); ax.set_ylim(24.0, 54.5)
    ax.set_xlabel(r"Extremal Spin Parameter $a / L$  (with $q = q_{\mathrm{ext}}(r_+, a, L)$)")
    ax.set_ylabel(r"Schwarzian Slope $\lambda_2^{\mathrm{Sch}} / T_H$  ($L^{-1}$)")
    ax.set_title(r"(a) Universal 4-Param. Spin-2 Schwarzian Theorem ($n_\tau=2$)", fontsize=10.3, fontweight="bold", loc="left", pad=7)
    ax.grid(True, ls="--", lw=0.6, alpha=0.7)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor=panel_bg, edgecolor=spine_c)

    ins = ax.inset_axes([0.56, 0.59, 0.41, 0.34])
    ins.set_facecolor(bg if dark else "#FFFFFF")
    ins.axhline(1.0, color=c_silv, ls=":", lw=1.0)
    ins.plot(a_sw, [r["sch2_over_bolt"] for r in sw], "o--", color=c_cyan, lw=1.3, ms=3.8, label=r"$T_H=5\times 10^{-4}$")
    ins.plot(a_sw, ratio_rich, "s-", color=c_em, lw=1.6, ms=4.2, label=r"$T_H\to 0$ Rich.")
    ins.set_ylim(0.9955, 1.0012); ins.set_xlabel(r"$a/L$", fontsize=7.0, labelpad=1.0); ins.set_ylabel(r"$\lambda_2 / \lambda_2^{\mathrm{bolt}}$", fontsize=7.0, labelpad=1.0)
    ins.tick_params(labelsize=6.8); ins.set_title(r"Exact Match to $10^{-5}$ ($\mathrm{phot}\leq 10^{-6}$)", fontsize=7.1, color=c_em, pad=2.0)
    ins.legend(loc="lower left", fontsize=6.4, frameon=False); ins.grid(True, ls=":", lw=0.5, alpha=0.6)

    # Panel (b) & (c) data
    a_r_pts, sl_r_pts, ph_r_pts = [], [], []
    a_p_lo, sl_p_lo, ph_p_lo = [], [], []
    a_p_hi, sl_p_hi, ph_p_hi = [], [], []
    for row in f2b["part1_u1_doublet_arc"]:
        av = row["a"]; ms = row["runs"]["T=0.0005"]["phys_modes"]
        if row["tag"] == "Neutral-Kerr":
            a_p_hi.append(av); sl_p_hi.append(ms[0]["slope"]); ph_p_hi.append(ms[0]["photon_norm_frac"] * 100.0)
        elif row["tag"] == "RN-AdS4":
            a_r_pts.append(av); sl_r_pts.append(ms[0]["slope"]); ph_r_pts.append(ms[0]["photon_norm_frac"] * 100.0)
            a_p_lo.append(av); sl_p_lo.append(ms[1]["slope"]); ph_p_lo.append(ms[1]["photon_norm_frac"] * 100.0)
        elif abs(av - a_bps) < 1e-6:
            m_r = min([m for m in ms if m["lam"] > 0], key=lambda m: m["lam"])
            a_r_pts.append(av); sl_r_pts.append(m_r["slope"]); ph_r_pts.append(m_r["photon_norm_frac"] * 100.0)
        elif av < a_bps:
            ms_pos = sorted([m for m in ms if m["lam"] > 0], key=lambda m: m["lam"])
            a_r_pts.append(av); sl_r_pts.append(ms_pos[0]["slope"]); ph_r_pts.append(ms_pos[0]["photon_norm_frac"] * 100.0)
            a_p_lo.append(av); sl_p_lo.append(ms_pos[1]["slope"]); ph_p_lo.append(ms_pos[1]["photon_norm_frac"] * 100.0)
        else:
            m_neg = min([m for m in ms if m["lam"] < 0], key=lambda m: abs(m["lam"]))
            m_pos = min([m for m in ms if m["lam"] > 0], key=lambda m: m["lam"])
            a_r_pts.append(av); sl_r_pts.append(m_pos["slope"]); ph_r_pts.append(m_pos["photon_norm_frac"] * 100.0)
            a_p_hi.append(av); sl_p_hi.append(m_neg["slope"]); ph_p_hi.append(m_neg["photon_norm_frac"] * 100.0)
    for pr in f2c["bps_pole_audit"]:
        av = pr["a"]
        a_r_pts.append(av); sl_r_pts.append(pr["mode_R"]["slope"]); ph_r_pts.append(pr["mode_R"]["phot"] * 100.0)
        if pr["mode_pole"]:
            if av < a_bps:
                a_p_lo.append(av); sl_p_lo.append(pr["mode_pole"]["slope"]); ph_p_lo.append(pr["mode_pole"]["phot"] * 100.0)
            else:
                a_p_hi.append(av); sl_p_hi.append(pr["mode_pole"]["slope"]); ph_p_hi.append(pr["mode_pole"]["phot"] * 100.0)
    def sort3(x, y, z):
        i = np.argsort(x); return np.array(x)[i], np.array(y)[i], np.array(z)[i]
    a_r, sl_r, ph_r = sort3(a_r_pts, sl_r_pts, ph_r_pts)
    a_lo, sl_lo, ph_lo = sort3(a_p_lo, sl_p_lo, ph_p_lo)
    a_hi, sl_hi, ph_hi = sort3(a_p_hi, sl_p_hi, ph_p_hi)

    # Panel (b)
    ax = axes[0, 1]
    ax.axvspan(-0.03, a_bps, color=c_cyan, alpha=0.07); ax.axvspan(a_bps, 0.80, color=c_mag, alpha=0.07)
    ax.axhline(0.0, color=spine_c, lw=1.0)
    ax.axvline(a_bps, color=c_red, ls="--", lw=1.5, label=r"1/4-BPS pole $a = r_+^2/L = 0.25$ ($\Omega_H L = 1$)")
    ax.plot(a_lo, sl_lo, "s-", color=c_cyan, lw=2.2, ms=5.5, label=r"Mode 2 sub-BPS ($a<a_{\mathrm{BPS}}$: $\lambda_2/T_H \to +\infty$)")
    ax.plot(a_hi, sl_hi, "D-", color=c_mag, lw=2.2, ms=5.3, label=r"Mode 2 super-BPS ($a>a_{\mathrm{BPS}}$: $\lambda_2/T_H < 0$)")
    ax.plot(a_r, sl_r, "o-", color=c_em, lw=2.2, ms=5.2, label=r"Mode 1 smooth $U(1)_R$ ($\lambda_1/T_H = +21.9$ at BPS)")
    ax.set_xlim(-0.03, 0.80); ax.set_ylim(-570, 420)
    ax.set_xlabel(r"Extremal Spin Parameter $a / L$  ($n_\tau = 1$, $\Delta = 2$ Normalizable BC)")
    ax.set_ylabel(r"$U(1)$ Zero-Mode Slope $\lambda / T_H$  ($L^{-1}$)")
    ax.set_title(r"(b) Exact 1/4-BPS Pole Transition in $U(1)_{\mathrm{EM}} \times U(1)_\phi$ Doublet", fontsize=10.3, fontweight="bold", loc="left", pad=7)
    ax.grid(True, ls="--", lw=0.6, alpha=0.7)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor=panel_bg, edgecolor=spine_c)
    ax.text(
        0.31, 240,
        r"$\det\frac{\partial(T_H,\Phi_e,\Omega_H)}{\partial(r_+,a,q)}|_{T=0} \propto (aL - r_+^2)$" + "\n"
        + r"Sub-BPS: $\det K_{QJ}>0$ (2 pos. modes)" + "\n"
        + r"Super-BPS: $\det K_{QJ}<0$ (1 pos. + 1 neg.)",
        fontsize=7.5, color=fg,
        bbox=dict(boxstyle="round,pad=0.35", fc=panel_bg, ec=c_red, lw=0.85, alpha=0.93),
    )

    # Panel (c)
    ax = axes[1, 0]
    ph_sch_pct = np.array([r["sch2"]["photon_norm_frac"] * 100.0 for r in sw])
    ax.axvline(a_bps, color=c_silv, ls="--", lw=1.2, alpha=0.85)
    ax.plot(a_r, ph_r, "o-", color=c_em, lw=2.3, ms=5.5, label=r"Mode 1 ($U(1)_R$): $99.4\% \to 77.2\%$ (BPS) $\to 81.9\%$")
    ax.plot(a_lo, ph_lo, "s-", color=c_cyan, lw=2.2, ms=5.4, label=r"Mode 2 sub-BPS ($SO(3) \to$ $60.8\%$ hybrid near BPS)")
    ax.plot(a_hi, ph_hi, "D-", color=c_mag, lw=2.2, ms=5.2, label=r"Mode 2 super-BPS ($56.5\%$ hybrid $\to 0\%$ neutral Kerr)")
    ax.plot(a_sw, ph_sch_pct, "^--", color=c_vio, lw=2.0, ms=5.2, label=r"Spin-2 Schwarzian ($n_\tau=2$): strictly $0.00\%$ everywhere!")
    ax.set_xlim(-0.03, 0.80); ax.set_ylim(-5.0, 106.0)
    ax.set_xlabel(r"Extremal Spin Parameter $a / L$  (RN-$\mathrm{AdS}_4 \to$ 1/4-BPS $\to$ Kerr-$\mathrm{AdS}_4$)")
    ax.set_ylabel(r"Maxwell Photon $L^2$ Norm Fraction $\|\tilde{a}\|^2 / \|\Psi\|^2$ (%)")
    ax.set_title(r"(c) Gravito-Electromagnetic Hybridization Anatomy ($T_H = 5\times 10^{-4}$)", fontsize=10.3, fontweight="bold", loc="left", pad=7)
    ax.grid(True, ls="--", lw=0.6, alpha=0.7)
    ax.legend(loc="center right", fontsize=7.3, frameon=True, facecolor=panel_bg, edgecolor=spine_c, bbox_to_anchor=(0.99, 0.44))
    ax.text(
        0.27, 89.5,
        r"1/4-BPS $\mathcal{N}=2$ $U(1)_R$:" + "\n" + r"$77.2\%$ photon + $22.8\%$ graviton",
        fontsize=7.5, color=c_em,
        bbox=dict(boxstyle="round,pad=0.28", fc=panel_bg, ec=c_em, lw=0.8, alpha=0.92),
    )

    # Panel (d): UNIFORMLY CONVERGED (26x10, sr=0.14) Charged PT-EP Curve!
    ax = axes[1, 1]
    ep_rows = f2u["uniform_charged_ep_curve"]
    q_ep = np.array([r["q"] for r in ep_rows])
    T_ep = np.array([r["T_EP"] for r in ep_rows])
    ph_ep = np.array([r["phot_EP"] * 100.0 for r in ep_rows])
    q_full = np.append(q_ep, q_bps)
    T_full = np.append(T_ep, 0.0)

    ax.fill_between(q_full, 0.0, T_full, color=c_cyan, alpha=0.12, label=r"Superradiant $\mathcal{PT}$-unbroken dome ($q < q_{\mathrm{BPS}}$)")
    ax.axvspan(q_bps, q_max + 0.015, color=c_em, alpha=0.10, label=r"Sub-BPS $\mathcal{PT}$-EP-free phase ($q > q_{\mathrm{BPS}}$)")
    ax.plot(q_ep, T_ep, "o-", color=c_cyan, lw=2.3, ms=5.8, label=r"Charged $\mathcal{PT}$-EP $T_{\mathrm{EP}}(q)$ ($26\times 10$, $\sigma_r=0.14$)")
    ax.plot([q_ep[-1], q_bps], [T_ep[-1], 0.0], ":", color=c_cyan, lw=1.8)
    ax.scatter([q_bps], [0.0], color=c_red, marker="*", s=190, zorder=7, label=r"1/4-BPS quantum endpoint $(q_{\mathrm{BPS}}=0.625,\, T=0)$")
    ax.axvline(q_bps, color=c_red, ls="--", lw=1.3, alpha=0.85)
    ax.scatter([0.640, 0.640, 0.640], [0.0005, 0.002, 0.004], color=c_em, marker="x", s=45, zorder=6,
               label=r"Sub-BPS null audit ($q=0.640$: zero $\mathcal{PT}$-EP)")
    ax.set_xlim(-0.02, 0.675); ax.set_ylim(-0.0008, 0.0215)
    ax.set_xlabel(r"Electric Charge Parameter $q / L$  ($r_+/L = 0.50$, $q_{\max}^{\mathrm{RN}} = 0.6614$)")
    ax.set_ylabel(r"Exceptional-Point Temperature $T_{\mathrm{EP}}(q)\, L$", color=c_cyan)
    ax.tick_params(axis="y", colors=c_cyan)
    ax.set_title(r"(d) Charged $\mathcal{PT}$-EP Boundary Terminates at 1/4-BPS Endpoint", fontsize=10.3, fontweight="bold", loc="left", pad=7)
    ax.grid(True, ls="--", lw=0.6, alpha=0.7)

    ax2 = ax.twinx()
    ax2.plot(q_ep, ph_ep, "s--", color=c_mag, lw=1.9, ms=4.8, label=r"Photon hybridization $\mathrm{phot}_{\mathrm{EP}}(q)$ (%)")
    ax2.set_ylim(-2.0, 56.0)
    ax2.set_ylabel(r"Photon Norm Fraction at EP $\mathrm{phot}_{\mathrm{EP}}$ (%)", color=c_mag)
    ax2.tick_params(axis="y", colors=c_mag)
    ax2.spines["right"].set_color(c_mag); ax2.spines["top"].set_color(spine_c)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1[:4] + [h1[4], h2[0]], l1[:4] + [l1[4], l2[0]],
              loc="center left", fontsize=6.9, frameon=True, facecolor=panel_bg, edgecolor=spine_c,
              bbox_to_anchor=(0.012, 0.55))

    out_path = FIG_DIR / out_name
    fig.savefig(out_path, dpi=220, facecolor=bg)
    plt.close(fig)
    if not dark:
        shutil.copy2(out_path, PAPER_DIR / out_name)
    print(f"Rendered {out_path}")


if __name__ == "__main__":
    render_fig2(dark=True)
    render_fig2(dark=False)
