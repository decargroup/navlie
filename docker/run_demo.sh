#!/usr/bin/env bash
# Headless navlie demo (OSRR replication):
#   tests    - full pytest suite (tests/unit, tests/integration, tests/test_examples.py) on N workers
#   examples - every examples/ex_*.py run as a script with MPLBACKEND=Agg (as the upstream CI does)
#   paper    - docker/paper_ranging_example.py: reproduction of paper Figs. 7 and 8 (SE(3) pose +
#              ranging to three anchors; EKF / IterEKF / UKF / CKF / Batch MAP; pos. error and NEES)
# Results go to ${OUT_DIR:-/out}; prints "[demo] RESULT: PASS|FAIL" (exit 0|1).
set -u
cd /navlie
OUT="${OUT_DIR:-/out}"; mkdir -p "$OUT"
STAGES="${DEMO_STAGES:-tests examples paper}"
WORKERS="${PYTEST_WORKERS:-3}"
export MPLBACKEND=Agg
fail=0
summary=()

if [[ " $STAGES " == *" tests "* ]]; then
  echo "[demo] === pytest (-n $WORKERS) ==="
  t0=$(date +%s)
  python -m pytest -n "$WORKERS" -q -rfE -p no:cacheprovider tests 2>&1 | tee "$OUT/pytest.log"
  rc=${PIPESTATUS[0]}
  line=$(grep -E "^(=+ )?[0-9]+ (passed|failed)" "$OUT/pytest.log" | tail -1)
  summary+=("pytest: ${line:-rc=$rc} ($(( $(date +%s) - t0 )) s)")
  [[ $rc -ne 0 ]] && fail=1
fi

if [[ " $STAGES " == *" examples "* ]]; then
  echo "[demo] === examples ==="
  mkdir -p "$OUT/examples"
  ok=0; bad=0; badlist=""
  for f in examples/ex_*.py; do
    name=$(basename "$f" .py)
    t0=$(date +%s)
    # save every figure the example creates (plt.show is a no-op under Agg)
    python - "$f" "$OUT/examples/$name" > "$OUT/examples/$name.log" 2>&1 <<'PY'
import runpy, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
script, prefix = sys.argv[1], sys.argv[2]
sys.argv = [script]
sys.path.insert(0, "examples")
try:
    runpy.run_path(script, run_name="__main__")
finally:
    for i, n in enumerate(plt.get_fignums()):
        plt.figure(n).savefig(f"{prefix}_fig{i}.png", dpi=80)
PY
    rc=$?
    dt=$(( $(date +%s) - t0 ))
    if [[ $rc -eq 0 ]]; then ok=$((ok+1)); echo "[demo] example $name OK (${dt} s)";
    else bad=$((bad+1)); badlist="$badlist $name"; echo "[demo] example $name FAILED rc=$rc (${dt} s)"; tail -5 "$OUT/examples/$name.log"; fi
  done
  summary+=("examples: $ok ok, $bad failed${badlist:+ (${badlist# })}")
  [[ $bad -ne 0 ]] && fail=1
fi

if [[ " $STAGES " == *" paper "* ]]; then
  echo "[demo] === paper Figs. 7/8 (ranging example) ==="
  python docker/paper_ranging_example.py --out "$OUT" --trials "${PAPER_TRIALS:-20}" 2>&1 | tee "$OUT/paper.log"
  rc=${PIPESTATUS[0]}
  summary+=("paper: $(grep '^\[paper\] CHECK' "$OUT/paper.log" | tail -1 || echo rc=$rc)")
  [[ $rc -ne 0 ]] && fail=1
fi

echo "[demo] ===== summary ====="
for s in "${summary[@]}"; do echo "[demo] $s"; done
if [[ $fail -eq 0 ]]; then echo "[demo] RESULT: PASS"; exit 0; else echo "[demo] RESULT: FAIL"; exit 1; fi
