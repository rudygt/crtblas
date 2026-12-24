#!/usr/bin/env bash
# Keep generated files separate from the checked-in measurements.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/precision.XXXXXXXX")
echo "Output directory: $out"
cd "$out"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
export DEVICE=${DEVICE:-4070}

compile() {
    g++ -O3 -std=gnu++20 -fopenmp -I. "$@" -L. -lcrtblas -lquadmath -Wl,-rpath,'$ORIGIN'
}
if [[ ${1:-report} != report ]]; then
    cp "$root/build/libcrtblas.so" "$root/include/crtblas.h" .
    cp "$root/examples/"fp128_{lbfgs,grokking}.cpp .
fi
case ${1:-report} in
report)
    mkdir paired lbfgs adam
    cp -R "$here/paired/." paired/
    cp "$here/lbfgs/"{*.csv,lbfgs_plot.py} lbfgs/
    cp "$here/adam/"{*.csv,analyze.py,plot.py} adam/
    cp "$root/docs/data/fp128_grokking_results.csv" adam/
    (cd adam && python3 plot.py)
    (cd lbfgs && python3 lbfgs_plot.py)
    (cd paired && python3 analyze.py && python3 report.py)
    ;;
gate)
    patch -s fp128_grokking.cpp < "$here/gate/one-step.patch"
    compile fp128_grokking.cpp -o step
    unset FORCEMASK
    ./step --device "$DEVICE" --steps 1 --log-every 1 | tee baseline.log
    FORCEMASK=1 ./step --device "$DEVICE" --steps 1 --log-every 1 | tee matched.log
    ;;
adam)
    cp "$here/adam/"{*.py,driver.inc} .
    cp "$root/docs/data/fp128_grokking_results.csv" .
    python3 prepare.py
    python3 project.py
    compile -march=native -ffp-contract=off experiment.cpp -o experiment
    compile -march=native -ffp-contract=off projection.cpp -o projection
    ./experiment > results.csv
    ./projection > projected.csv
    patch -s -o options.cpp fp128_grokking.cpp < "$here/adam/adam-ablation.patch"
    cp "$here/adam/check_options.cpp" .
    compile check_options.cpp -o check_options
    ./check_options > options-check.log
    python3 - <<'PYTHON'
import csv, math
from pathlib import Path
expected = [float(row['original_val_ce']) for path in ('results.csv', 'projected.csv')
            for row in csv.DictReader(open(path)) if int(row['step']) == 1410]
actual = [float(x) for x in Path('options-check.log').read_text().splitlines()]
assert len(actual) == len(expected) == 4 and all(math.isclose(x, y) for x, y in zip(expected, actual))
PYTHON
    python3 plot.py
    ;;
lbfgs|smoke)
    cp "$here/lbfgs/"*.py .
    python3 lbfgs_control.py
    sed '/std::ofstream csv(csv_path);/a\        csv.precision(17);' fp128_lbfgs.cpp > pilot.cpp
    compile pilot.cpp -o pilot
    compile lbfgs_control.cpp -o control
    ./pilot --device "$DEVICE" --gradcheck | tee gradcheck.log
    steps=400
    if [[ $1 == smoke ]]; then steps=1; fi
    args=(--device "$DEVICE" --steps "$steps" --hist 50 --wd 0.001)
    ./pilot "${args[@]}" --csv lbfgs_results.csv
    ./control "${args[@]}" --csv lbfgs_control.csv
    if [[ $1 == lbfgs ]]; then python3 lbfgs_plot.py; fi
    ;;
paired)
    mkdir trials
    cp "$here/paired/"{*.py,*.js,run.sh} .
    cp "$here/lbfgs/lbfgs_results.csv" pilot.csv
    cp fp128_lbfgs.cpp original.cpp
    bash run.sh
    python3 analyze.py
    python3 report.py
    ;;
newton)
    for name in newton gpu_newton; do
        g++ -std=gnu++20 -O2 -ffp-contract=off -I. "$here/newton/$name.cpp" -L. -lcrtblas -Wl,-rpath,'$ORIGIN' -o "$name"
        "./$name" > "$name.csv"
    done
    diff -u newton.csv gpu_newton.csv
    cat gpu_newton.csv
    ;;
*) echo "Select report, smoke, gate, adam, lbfgs, paired or newton" >&2; exit 2 ;;
esac
