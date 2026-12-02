# PT-Symmetry-Breaking Exceptional Points and 1/4-BPS Super-Schwarzian Transitions in Coupled 4D Kerr and Kerr–Newman–AdS₄ Quantum Gravity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24738198.svg)](https://doi.org/10.5281/zenodo.24738198)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Standalone, zero-finite-difference 2D $(r,\theta)$ computational and analytical framework for one-loop quantum gravity on rotating 4D Kerr, Kerr–$\mathrm{AdS}_4$, and coupled Einstein–Maxwell–$\Lambda$ Kerr–Newman–$\mathrm{AdS}_4$ black holes — extending our Paper I vacuum suite ([`kerr-ads4-1loop-quantum-gravity`](https://github.com/walkthroughwonder/kerr-ads4-1loop-quantum-gravity), Zenodo DOI [`10.5281/zenodo.24717016`](https://doi.org/10.5281/zenodo.24717016)).

## Headline Results (`18/18` Automated Consistency Gates Passing)

1. **$\mathcal{PT}$-Exceptional Point Phase Diagram & Direct Asymptotically Flat 4D Kerr ($L = \infty$) Results:**
   - On Kerr–$\mathrm{AdS}_4$ ($r_+/L = 0.50$), across Matsubara sectors $n_\tau = 1 \dots 5$ the exceptional points follow $\omega_{\mathrm{EP}} L = 2\pi n_\tau T_{\mathrm{EP}} L$ (`0.11183/L` at $n_\tau = 1$, converging to `0.1133 ± 0.0002/L` for $n_\tau = 2 \dots 5$; $\lambda_{\mathrm{EP}}^\infty L^2 = -3.407$).
   - **Direct pure-vacuum flat-space 4D Kerr ($R_{\mu\nu} = 0, \Lambda = 0$) calculation:** Using an entire pole-free horizon-clustered map directly at $L = \infty$, we locate a $\mathcal{PT}$-Exceptional Point at dimensionless spin $\chi_{\mathrm{EP}} = a_{\mathrm{EP}}/M = \mathbf{0.9860847}$, $\omega_{\mathrm{EP}} M = \mathbf{0.071273}$, $\lambda_{\mathrm{EP}} M^2 = \mathbf{-0.133232}$ (`|G_3 - G_2| = 3.4e-9`, map difference `3.4e-8`, $\|\mathrm{tr}\| = 3.5\times 10^{-15}$, de Donder divergence `2.4e-8`, vacuum vector ghost $\ge +0.0121/M^2 > +\kappa^2$).
2. **Physical Identity of Colliding Branch 2 & $C^\infty$ 2-Mode Determinant Continuity:**
   - Colliding Branch 2 ($n_\tau = 1$) tracks smoothly into the static $n_\tau = 0$ Kerr–$\mathrm{AdS}_4$ Gross–Perry–Yaffe negative mode as $T_H \to 0$ (breathing weight $H_+$: `27.6% → 61.0%` toward `67.9%`).
   - On a $34\times 12$ grid, Jordan-block coalescence satisfies signed-square linearity $R^2 = 0.999976$ ($|\langle v_1|v_2\rangle| \to 0.99974$, Petermann overlap $\cos\theta_{LR} \to 1.21\times 10^{-3}$) while the 2-mode determinant product $D_2(T_H)$ remains strictly positive and $C^\infty$ smooth across $T_{\mathrm{EP}}$ (quadratic residual $1.9\times 10^{-6}$ relative) — leaving the single static $n_\tau = 0$ GPY mode to carry the Gibbons–Hawking–Perry phase $\mathrm{i}$.
3. **2D Zero-FD 14-Component Coupled 4D Kerr–Newman–$\mathrm{AdS}_4$ Solver & Spin-2 Schwarzian Decoupling:**
   - Coupled Einstein–Maxwell–$\Lambda$ fluctuation operator $\mathcal{O}_{14}$ acting on $(H_{ab}, \tilde{a}_c)$ verified across 5 geometries (`EM ~ 2e-15`, `Max ~ 5e-16`, `Bia ~ 6e-17`, $U(1)$ & full diffeomorphism intertwining `< 6e-7`, literal `0.00e+00` imaginary part in spin-weighted Carter basis `P_mix_14`).
   - Symbolically verifies $G C_{\mathrm{Sch}}(r_+, a, Q, L)\,\Xi_{\mathrm{ext}} \equiv r_+ L_2^2$ (`0 == 0`) and checks across all 7 extremal $(a, q)$ points (including 1/4-BPS) that spin-2 Schwarzian modes ($n_\tau = 2, 3$) decouple from Maxwell photons ($\|\tilde{a}\|^2/\|\Psi\|^2 \le 10^{-6}$) and match $\lambda_n^{\mathrm{Sch}}/T_H = \frac{4\pi |n|}{r_+(1 + a^2/(3r_+^2))}$ to $10^{-5}$ (`~1e-7` 3-grid convergence at 1/4-BPS).
4. **1/4-BPS Simple-Pole Phase Transition & 2D $\mathcal{N}=2$ $U(1)_R$ Graviphoton Zero Mode:**
   - Symbolically verifies (`0 == 0`) that the extremal grand-canonical Jacobian $\det\frac{\partial(T_H,\Phi_e,\Omega_H)}{\partial(r_+,a,q)}\big|_{T=0} \propto (a L - r_+^2)$ vanishes **solely** on the 1/4-BPS / Hawking–Reall superradiance locus $\Omega_H L = 1$, accompanying a simple-pole sign flip of Mode 2 ($\lambda_2/T_H \to +\infty$ sub-BPS $\leftrightarrow$ $-\infty$ super-BPS) out of the $O(T_H)$ sector at 1/4-BPS.
   - Leaves the bosonic $\mathcal{N}=2$ Super-Schwarzian content at 1/4-BPS: the decoupled spin-2 Schwarzian tower plus one smooth positive **$U(1)_R$ graviphoton zero mode** ($\lambda_1^R/T_H = +21.9$, **`77.2%` photon + `22.8%` graviton** in the Carter-tetrad $L^2$ norm at $r_+/L = 0.50, T_H = 5\times 10^{-4}$ [`77.63%` at $T_H = 10^{-3}$], 3-grid & $\sigma_r$-invariant to $2\times 10^{-4}$, Lorenz divergence $2.8\times 10^{-5}$).
5. **Charged $\mathcal{PT}$-EP Boundary Terminating at 1/4-BPS & 5-Component Coupled Ghost Exclusion:**
   - Uniformly converged ($26\times 10, \sigma_r = 0.14$) charged $\mathcal{PT}$-EP boundary $T_{\mathrm{EP}}(q)$ decreases smoothly from $0.01780 \to 0.00454$ across $q \in [0, 0.605]$ while photon hybridization climbs $0\% \to 42.8\%$, terminating at $(q_{\mathrm{BPS}} = 0.625, T_{\mathrm{EP}} = 0)$ with zero $\mathcal{PT}$-EP detected in the sub-BPS check ($q = 0.640$).
   - 5-component coupled Faddeev–Popov ghosts ($4$-vector $\ge +5.867/L^2$, $1$-scalar $U(1) \ge +2.005/L^2$) remain strictly positive throughout.

*(Companion continuation: Paper III — 2D 16-component spin-3/2 Rarita–Schwinger gravitino zero modes & exact $S_T/S_C$ symmetries completing the $\mathrm{SU}(1,1|1)$ multiplet: [`10.5281/zenodo.24760109`](https://doi.org/10.5281/zenodo.24760109).)*

## Quick Verification

```bash
bash reproduce_all.sh --verify-fast
```

Runs all exact symbolic proofs (`0 == 0`), both zero-FD operator self-audits (14-component KN–$\mathrm{AdS}_4$ and 10-component vacuum Kerr), all **18 non-circular verification gates**, and full SHA-256 verification of `MANIFEST_SHA256.txt` in under 30 seconds (requires Python 3.10+, `numpy`, `scipy`, `sympy`, `matplotlib`). Pass `--full` to recompute every dataset and figure from scratch.

## Repository Structure

- `paper/` — Publication manuscript (`paper.tex`, `references.bib`, compiled `kerr_newman_ads4_pt_ep_2026.pdf`, print figures).
- `src/` — Self-contained zero-FD Carter tetrad solvers, symbolic proofs, figure scripts, and `verify_all_paper2.py`.
- `data/` — Archived JSON datasets from all experiments and multi-grid convergence audits.
- `figures/` — High-DPI Dark OLED and White Print 4-panel discovery figures.
- `MANIFEST_SHA256.txt` — Cryptographic SHA-256 hashes of all tracked artifacts.
