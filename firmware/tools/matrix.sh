#!/usr/bin/env bash
# One image's playback rows: matrix.sh LABEL, rows as "QUAD PRESCALER SSHIFT [N [IOSPEED]]" on
# stdin. BENCH names the row script (default tools/bench.sh; tools/bench_l5.sh for the
# two-band program), which writes each row's log under build/<LABEL>/ by its own program's
# name. Every row runs; exit status 0 only when there was at least one and all of them passed.
cd "$(dirname "$0")/.."
L=$1; mkdir -p "build/$L" || exit 1
rows=0; failed=0
while read -r Q P S N IO; do
    [ -z "$Q" ] && continue
    rows=$((rows + 1))
    LOGDIR=build/$L ${BENCH:-tools/bench.sh} $Q $P $S $N $IO || failed=$((failed + 1))
    lsusb | grep -E '0403:6010|0483:374e' | tr '\n' ' '; echo
done
echo "$L: $((rows - failed)) of $rows rows passed"
[ "$rows" -ge 1 ] && [ "$failed" -eq 0 ]
