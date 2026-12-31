#!/usr/bin/env bash
# One image's rows: matrix.sh LABEL, with a row a line on stdin. BENCH names the row script
# and with it what a row is: "QUAD PRESCALER SSHIFT [N [IOSPEED]]" for tools/bench.sh (the
# default) and tools/bench_l5.sh, the two playback programs; "ROW [VAR=value ...]" for
# tools/service_row.sh. An empty line and a line that begins with # are skipped. Each row's
# files go under build/<LABEL>/, named by the row script. Every row runs, the last one also
# when no newline ends it; exit status 0 only when there was at least one and all of them
# passed.
cd "$(dirname "$0")/.."
L=$1; mkdir -p "build/$L" || exit 1
rows=0; failed=0
while read -r row || [ -n "$row" ]; do
    case $row in ""|"#"*) continue ;; esac
    rows=$((rows + 1))
    # shellcheck disable=SC2086
    LOGDIR=build/$L ${BENCH:-tools/bench.sh} $row < /dev/null || failed=$((failed + 1))
    lsusb | grep -E '0403:6010|0483:374e' | tr '\n' ' '; echo
done
echo "$L: $((rows - failed)) of $rows rows passed"
[ "$rows" -ge 1 ] && [ "$failed" -eq 0 ]
