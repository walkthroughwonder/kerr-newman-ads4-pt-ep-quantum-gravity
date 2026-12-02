#!/usr/bin/env bash
set -euo pipefail

MODE="${1:---verify-fast}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "================================================================================"
echo " 4D KERR & KERR-NEWMAN-AdS4 PT-EP & 1/4-BPS SUITE — REPRODUCIBILITY ($MODE)"
echo "================================================================================"

echo "[1/5] Running exact symbolic proofs (G*C_Sch*Xi === r_+*L_2^2, Maxwell, First Law, 1/4-BPS Pole)..."
python3 src/f2_00_kn_ads4_sympy_proof.py

echo "[2/5] Running 5-geometry zero-FD 14-component Einstein-Maxwell-Lambda self-audit..."
python3 src/f2_kn_ads4_tetrad_operator.py

echo "[3/5] Running 4-geometry zero-FD 10-component vacuum Carter tetrad self-audit..."
python3 src/kerr_tetrad_lichnerowicz.py

if [[ "$MODE" == "--full" ]]; then
  echo "[3b/5] Full recomputation of all datasets (takes ~35 min on single core)..."
  python3 src/f1_pt_exceptional_point_phase_diagram.py
  python3 src/f1_flat_kerr_direct_ep.py
  python3 src/f2_kn_ads4_coupled_solver.py
  python3 src/f2_u1_doublet_and_ep_charge.py
  python3 src/f2_bps_endpoint_and_f1_extrap.py
  python3 src/f2_referee_hardening_audits.py
  python3 src/f2_charged_ep_precision_lock.py
  python3 src/f2_charged_ep_uniform_sr0p14.py
  python3 src/render_fig1_pt_ep.py
  python3 src/render_fig2_kn_ads4.py
fi

echo "[4/5] Running 18-gate non-circular verification suite..."
python3 src/verify_all_paper2.py

echo "[5/5] Verifying SHA-256 manifest..."
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 -c MANIFEST_SHA256.txt
else
  sha256sum -c MANIFEST_SHA256.txt
fi

echo "ALL CHECKS PASSED CLEANLY!"
