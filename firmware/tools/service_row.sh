#!/usr/bin/env bash
# One row of the service run: build and flash the service program with the row's make
# variables, start it again, record its console for the run's seconds and ten more, and
# judge the record against the model.
# service_row.sh ROW [VAR=value ...]
# ROW names the row and its files under LOGDIR (default build/rows): ROW.console, the
# record, and ROW.log, what make and the checker printed. The variables are make's, each
# with make's default when left out: QUAD PRESCALER SSHIFT IOSPEED HEADER_ALT CLOCK MOVER
# KERNEL PERIOD_SAMPLES SECONDS SET_READ BULK STANDIN LOOPS OBS OBS_HZ BAUD (the console's
# rate, which the record is read at; left out, the environment's). With LOOPS=1 the
# tracking loops run in the stand-in's place: the row is built and judged with STANDIN=0.
# With OBS=1, which needs LOOPS=1 and SET_READ=1, the observation chain runs too, and the
# records on the console are held to the model's log of the chain's session excerpt
# (tools/check_obs.py).
# From the environment: PYTHON, an interpreter with fpgamodel and pyserial (default
# python3); PORT, the console's serial port (default: the one ST-LINK on the host); BUILD,
# make's build directory (default build), where the checkers then find what the program
# was built with. The image asked for is the one load.sh loaded last (build/loaded-image),
# or CHANNELS and BUILD_ID from the environment.
# Prints one line, the row, its variables and the checker's verdict: HOLDS, DOES NOT HOLD
# with the reasons, UNMARKED MISMATCH or NO VERDICT. Exit status 0 holds, 1 does not hold,
# 2 an unmarked mismatch or no verdict, which is also a row that could not be built,
# flashed or recorded. With the chain the records' verdict follows, EQUAL, DIFFERS with the
# first record that is not the log's, or NOTHING TO COMPARE, and the exit status is the
# worse of the two: 0, 1 for records that differ, 2 for nothing to compare. A log that is
# not the one the program's session header names is no verdict.
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
B=${BUILD:-build}
FIRMWARE_BUILD=$(realpath -m "$B"); export FIRMWARE_BUILD    # the checkers' build directory is make's
[ $# -ge 1 ] || { echo "usage: service_row.sh ROW [VAR=value ...]"; exit 2; }
ROW=$1; shift
QUAD=0; PRESCALER=14; SSHIFT=0; IOSPEED=1; HEADER_ALT=0; CLOCK=hsi; MOVER=blocking; KERNEL=0
PERIOD_SAMPLES=37500; SEC=60; SET_READ=0; BULK=0; STANDIN=; LOOPS=0; OBS=0; OBS_HZ=10
BAUD=${BAUD:-115200}
for arg in "$@"; do
    case $arg in
        SECONDS=*) SEC=${arg#*=} ;;     # the shell keeps a SECONDS of its own
        QUAD=*|PRESCALER=*|SSHIFT=*|IOSPEED=*|HEADER_ALT=*|CLOCK=*|MOVER=*|KERNEL=*|PERIOD_SAMPLES=*|SET_READ=*|BULK=*|STANDIN=*|LOOPS=*|OBS=*|OBS_HZ=*|BAUD=*)
            declare "$arg" ;;
        *) echo "$ROW: '$arg' is not a variable of the service program"; exit 2 ;;
    esac
done
case $CLOCK in hsi) C=0 ;; pll) C=1 ;; *) echo "$ROW: CLOCK is hsi or pll: got '$CLOCK'"; exit 2 ;; esac
case $MOVER in blocking) M=0 ;; dma) M=1 ;; *) echo "$ROW: MOVER is blocking or dma: got '$MOVER'"; exit 2 ;; esac
[ "$SEC" -ge 1 ] 2> /dev/null || { echo "$ROW: SECONDS is the run's length, at least 1: got '$SEC'"; exit 2; }
[ "$BAUD" -ge 1 ] 2> /dev/null || { echo "$ROW: BAUD is the console's rate in baud: got '$BAUD'"; exit 2; }
export BAUD     # the tools open the console at it
case $LOOPS in
    0) STANDIN=${STANDIN:-1} ;;
    1) [ "${STANDIN:-0}" = 0 ] || { echo "$ROW: with LOOPS=1 the loops run in the stand-in's place: STANDIN is 0"; exit 2; }
       STANDIN=0 ;;
    *) echo "$ROW: LOOPS is 0 or 1: got '$LOOPS'"; exit 2 ;;
esac
case $OBS in
    0) ;;
    1) [ "$LOOPS $SET_READ" = "1 1" ] || { echo "$ROW: with OBS=1 the chain runs beside the loops and takes a set at each strobe: LOOPS=1 SET_READ=1"; exit 2; }
       case $OBS_HZ in 1|2|5|10) ;; *) echo "$ROW: OBS_HZ is 1, 2, 5 or 10: got '$OBS_HZ'"; exit 2 ;; esac ;;
    *) echo "$ROW: OBS is 0 or 1: got '$OBS'"; exit 2 ;;
esac
CHANNELS=${CHANNELS:-$(sed -n 's/^CHANNELS=//p' build/loaded-image 2> /dev/null)}
BUILD_ID=${BUILD_ID:-$(sed -n 's/^BUILD_ID=//p' build/loaded-image 2> /dev/null)}
[ -n "$CHANNELS" ] && [ -n "$BUILD_ID" ] || { echo "$ROW: no image on record: run load.sh IMAGE first, or give CHANNELS and BUILD_ID"; exit 2; }
# each variable is one word of make's command line, whatever its value holds
MADE=("QUAD=$QUAD" "PRESCALER=$PRESCALER" "SSHIFT=$SSHIFT" "IOSPEED=$IOSPEED" "HEADER_ALT=$HEADER_ALT" "CLOCK=$CLOCK"
      "MOVER=$MOVER" "KERNEL=$KERNEL" "PERIOD_SAMPLES=$PERIOD_SAMPLES" "SECONDS=$SEC" "SET_READ=$SET_READ" "BULK=$BULK"
      "STANDIN=$STANDIN" "LOOPS=$LOOPS")
[ "$OBS" = 1 ] && MADE+=("OBS=1" "OBS_HZ=$OBS_HZ")
[ "$BAUD" = 115200 ] || MADE+=("BAUD=$BAUD")
VARS=${MADE[*]}
D=${LOGDIR:-build/rows}
mkdir -p "$D" || exit 2
LOG=$D/$ROW.log; CON=$D/$ROW.console
: > "$LOG" || exit 2
rm -f "$CON"
no_verdict() { echo "$ROW $VARS: NO VERDICT ($1, see $LOG)"; exit 2; }

make flash-service BUILD="$B" PYTHON="$PYTHON" "${MADE[@]}" >> "$LOG" 2>&1 || no_verdict "build or flash failed"
grep -q "verified successfully" "$LOG" || no_verdict "flash not verified"
if [ "$OBS" = 1 ]; then
    # the program was built with session.h, which names the log its records are held to
    OLOG=$B/session_$OBS_HZ.olog
    named=$(sed -n '1s/.* sha256 \([0-9a-f]\{64\}\)\..*/\1/p' "$B/session.h" 2>> "$LOG")
    [ -n "$named" ] && [ "$(sha256sum "$OLOG" 2>> "$LOG" | cut -d ' ' -f 1)" = "$named" ] \
        || no_verdict "$OLOG is not the log that $B/session.h names"
fi
# The program has run since the flash and its first run is under way. The record begins
# first: the reader makes the file once the console is open. The board is then started
# again, and the reader counts the row's seconds from the banner the program prints at its
# start, so the record holds the run the restart began, from its first line; the checkers
# judge the first run after that banner.
"$PYTHON" tools/readcon.py $((SEC + 10)) "$CON" "nucleo-evn-service:" >> "$LOG" 2>&1 &
reader=$!
for _ in $(seq 100); do
    [ -e "$CON" ] && break
    kill -0 $reader 2> /dev/null || break
    sleep 0.1
done
[ -e "$CON" ] || { kill $reader 2> /dev/null; wait $reader; no_verdict "the console could not be read"; }
make reset >> "$LOG" 2>&1 || { kill $reader 2> /dev/null; wait $reader; no_verdict "the board could not be started again"; }
wait $reader
case $? in
    0) ;;
    3) no_verdict "the program's banner did not come after the restart" ;;
    *) no_verdict "the console could not be read" ;;
esac
out=$("$PYTHON" tools/check_service.py "$CON" --options "$QUAD" "$PRESCALER" "$SSHIFT" "$IOSPEED" "$HEADER_ALT" "$C" "$M" "$KERNEL" \
    --seconds "$SEC" --set "$SET_READ" --bulk "$BULK" --standin "$STANDIN" --loops "$LOOPS" --build-id "$BUILD_ID" --channels "$CHANNELS" 2>> "$LOG")
status=$?
echo "$out" >> "$LOG"
verdict=$(echo "$out" | tail -n 1)
case "$status $verdict" in
    "0 HOLDS"*|"1 DOES NOT HOLD"*|"2 UNMARKED MISMATCH"*|"2 NO VERDICT"*) ;;
    *) no_verdict "the checker gave no verdict" ;;
esac
if [ "$OBS" = 1 ]; then
    out=$("$PYTHON" tools/check_obs.py "$CON" --log "$OLOG" 2>> "$LOG")
    records=$?
    echo "$out" >> "$LOG"
    said=$(echo "$out" | tail -n 1)
    case "$records $said" in
        "0 EQUAL"*|"1 DIFFERS"*|"2 NOTHING TO COMPARE"*) ;;
        *) no_verdict "the records' checker gave no verdict" ;;
    esac
    verdict="$verdict; records $said"
    [ "$records" -gt "$status" ] && status=$records
fi
echo "$ROW $VARS: $verdict"
exit $status
