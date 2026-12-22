#!/usr/bin/env bash
# Full reproducible run: leakage test on the given log, analysis, copy into manuscript.
set -euo pipefail
LOG="${1:?usage: ./run_all.sh <path to BPI_Challenge_2019 .csv|.xes|.zip> [horizon_days] [bootstrap_B]}"
H="${2:-90}"
# One replicate count for every module: with the same seed and clusters, the same comparison gets
# the same interval in every table. Grid cells use B / 2.
B="${3:-2000}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ROOT/src"
LOG_ABS="$(cd "$(dirname "$LOG")" && pwd)/$(basename "$LOG")"

echo "== leakage test on $LOG_ABS"
P2P_LOG="$LOG_ABS" python3 "$ROOT/tests/test_leakage.py"

echo "== analysis (horizon $H days)"
python3 -m p2p.run "$LOG_ABS" "$ROOT/out" --horizon "$H" --B "$B"

echo "== descriptive statistics (outcome profile, monthly table)"
python3 -m p2p.descriptives "$LOG_ABS" "$ROOT/out"

echo "== learner comparison (7 models)"
python3 -m p2p.ensembles "$LOG_ABS" "$ROOT/out" --horizon "$H" --B "$B"
python3 -m p2p.costweight "$LOG_ABS" "$ROOT/out" --horizon "$H" --B "$B"

echo "== robustness suite (8 variants)"
python3 -m p2p.robustness "$LOG_ABS" "$ROOT/out" "$B"

echo "== further analyses"
python3 -m p2p.history_ablation "$LOG_ABS" "$ROOT/out" --horizon "$H" --B "$B"
python3 -m p2p.sim_truncation "$ROOT/out"
python3 -m p2p.outcome_types "$LOG_ABS" "$ROOT/out" --horizon "$H" --B "$B"
python3 -m p2p.static_attributes "$LOG_ABS" "$ROOT/out" --horizon "$H" --B "$B"
python3 -m p2p.calibration_check "$LOG_ABS" "$ROOT/out" --horizon "$H" --B "$B"
python3 -m p2p.governance_frontier "$LOG_ABS" "$ROOT/out" --horizon "$H"
python3 -m p2p.tuning "$LOG_ABS" "$ROOT/out" --horizon "$H" --B "$B"

echo "== pre-submission additions (approval steps, processing time, unnecessary checks, error types)"
python3 -m p2p.review_extras "$LOG_ABS" "$ROOT/out" --horizon "$H" --B "$B"

echo "== calibration maps (isotonic, uncalibrated, Platt, smoothed isotonic) and the raw-rate rule"
python3 -m p2p.calibration_variants "$LOG_ABS" "$ROOT/out" --horizon "$H" --B "$B"

echo "== main analysis with vendors as the bootstrap unit"
P2P_CLUSTER=vendor python3 -m p2p.run "$LOG_ABS" "$ROOT/out/vendor_cluster" --horizon "$H" --B "$B"

echo "== copying results into manuscript/generated"
mkdir -p "$ROOT/manuscript/generated"
cp -r "$ROOT/out/tables" "$ROOT/out/figures" "$ROOT/manuscript/generated/"   # merge, never delete
echo "done. Compile manuscript/main.tex (Overleaf or latexmk -pdf)."
