#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 prepare.py
g++ -O3 -std=gnu++20 -fopenmp -I. paired.cpp -L. -lcrtblas -lquadmath -Wl,-rpath,'$ORIGIN' -o paired
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
run_pair() {
  local prefix="trials/$1"
  ./paired --device "${DEVICE:-4070}" --skip-f128 --init-seed "$1" --steps "$2" --log-every 1 --wd 0.001 --hist 50 --csv "$prefix.csv" > "$prefix.log" 2>&1
  sha256sum "$prefix.csv."{init,train,val} > "$prefix.sha256"
}
run_pair 1042 20
python3 - <<'PY'
import csv
rows=lambda p:{(r['precision'],r['step']):r for r in csv.DictReader(open(p))}
ref=rows('pilot.csv')
x=rows('trials/1042.csv')
for p in ['FP32','FP64']:
 for t in ['0','20']:
  for k in ['obj','tr_acc','va_acc','grad_norm','fevals']:
   assert x[p,t][k]==ref[p,t][k],(p,t,k,x[p,t][k],ref[p,t][k])
print('Pilot reproduced')
PY
for seed in {1043..1052}; do
  run_pair "$seed" 400
  echo "Done $seed"
done
