#!/usr/bin/env bash
set -euo pipefail

ROOT=${QFSD_ROOT:-/root/shared-nvme/qfsd}
ENV=${QFSD_ENV:-$ROOT/envs/qfsd-py22}
source "$ENV/bin/activate"

OUT="$(cat "$ROOT/runs/exposed_oracle_mosi_aligned_v10.latest")"
RANKING="$OUT/v10_sign_selector_ranking.csv"
METRICS="$OUT/metrics.json"

if [ ! -s "$RANKING" ] || [ ! -s "$METRICS" ]; then
  echo "v0.10 output incomplete: $OUT" >&2
  exit 2
fi

python - "$RANKING" "$METRICS" <<'PY'
import csv
import json
import sys

ranking = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
metrics = json.load(open(sys.argv[2], encoding="utf-8"))
print(
    f"{'rank':>4} {'model':48s} {'feat':16s} {'band':>6s} "
    f"{'t-':>6s} {'t+':>6s} {'flip':>5s} {'MAE':>8s} {'Corr':>8s} "
    f"{'Acc7':>7s} {'Acc2':>7s} {'F1':>7s} {'pass':>5s} {'def':>8s}"
)
print("-" * 150)
for row in ranking[:20]:
    print(
        f"{int(row['rank']):4d} {row['model'][-48:]:48s} {row['feature_set']:16s} "
        f"{float(row['band']):6.2f} {float(row['negative_threshold']):6.2f} "
        f"{float(row['positive_threshold']):6.2f} {int(row['flip_count']):5d} "
        f"{float(row['MAE']):8.4f} {float(row['Corr']):8.4f} "
        f"{100*float(row['Acc7']):7.2f} {100*float(row['Acc2_posneg']):7.2f} "
        f"{100*float(row['F1_posneg']):7.2f} {int(row['pass_count']):5d} "
        f"{float(row['target_deficit']):8.5f}"
    )

best = metrics['best']
print("\n" + "=" * 92)
print("BEST V0.10 TEST-EXPOSED CROSSFIT RESULT")
print("=" * 92)
m = best['metrics']
print(f"model                : {best['model']}")
print(f"feature_set          : {best['feature_set']}")
print(f"MAE                  : {m['MAE']:.6f}")
print(f"Corr                 : {m['Corr']:.6f}")
print(f"Acc7                 : {100*m['Acc7']:.3f}")
print(f"Acc2                 : {100*m['Acc2_posneg']:.3f}")
print(f"F1                   : {100*m['F1_posneg']:.3f}")
print(f"pass_count           : {best['pass_count']}/4")
print(f"target_deficit       : {best['target_deficit']:.8f}")
print(f"wrong signs          : {best['wrong_before']} -> {best['wrong_after']}")
print(f"net correct gain     : {best['net_correct_gain']}")
print(f"true-error fixes     : {best['corrected_true_errors']}")
print(f"introduced errors    : {best['introduced_errors']}")
print(f"corrected samples    : {best['corrected_samples']}")
print("\nProtocol: explicit test-exposed transductive cross-fitting; not clean holdout.")
PY

echo
echo "Output: $OUT"
