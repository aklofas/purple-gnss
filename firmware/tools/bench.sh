#!/usr/bin/env bash
# One row of the link bench run: flash the playback program built with the given lanes, clock
# divider, sample shift and lane drive speed, then compare N passes with the model.
# bench.sh QUAD PRESCALER SSHIFT [N] [IOSPEED]
# From the environment: HEADER_ALT (default 0), CLOCK (hsi, the default, or pll: PRESCALER
# then divides 200 MHz) and MOVER (blocking, the default, or dma); PYTHON, an interpreter
# with pyrx, fpgamodel and pyserial (default python3); PYRX_CAPTURES, the recordings' directory; PORT, the
# console's serial port (default: the one ST-LINK on the host). The image asked for is the one
# load.sh loaded last (build/loaded-image), or CHANNELS and BUILD_ID from the environment
# (and KIND, full or ca, to hold the passes to the image's kind as the record does).
# LOGDIR names the log's directory (default build).
# Exit status 0 only when all N passes equal the model, 1 when one does not, and 2 for a run
# that does not count: no whole pass could be read (a silent port, a port that went away, a
# pass cut short by a restart), which says nothing of the link.
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
[ $# -ge 3 ] && [ $# -le 5 ] || { echo "usage: bench.sh QUAD PRESCALER SSHIFT [N [IOSPEED]]"; exit 1; }
Q=$1; P=$2; S=$3; N=${4:-5}; IO=${5:-1}
for v in "$Q" "$P" "$S" "$N" "$IO"; do
    case $v in ""|*[!0-9]*) echo "a row is numbers, QUAD PRESCALER SSHIFT [N [IOSPEED]]: got '$v'"; exit 1 ;; esac
done
ALT=${HEADER_ALT:-0}; CLOCK=${CLOCK:-hsi}; MOVER=${MOVER:-blocking}
case $CLOCK in hsi) C=0; TAG= ;; pll) C=1; TAG=-pll ;; *) echo "CLOCK is hsi or pll: got '$CLOCK'"; exit 1 ;; esac
case $MOVER in blocking) M=0 ;; dma) M=1; TAG=$TAG-dma ;; *) echo "MOVER is blocking or dma: got '$MOVER'"; exit 1 ;; esac
[ "$N" -ge 1 ] 2> /dev/null || { echo "N is the number of passes, at least 1: got '$N'"; exit 1; }
[ "$ALT" = 0 ] || TAG=-alt$TAG    # a row with the alternate header has a log of its own
# the image's kind is held to as well when the record gives the image, or KIND names it
[ -n "${CHANNELS:-}${BUILD_ID:-}" ] || KIND=${KIND:-$(sed -n 's/^KIND=//p' build/loaded-image 2> /dev/null)}
KIND=${KIND:-}
CHANNELS=${CHANNELS:-$(sed -n 's/^CHANNELS=//p' build/loaded-image 2> /dev/null)}
BUILD_ID=${BUILD_ID:-$(sed -n 's/^BUILD_ID=//p' build/loaded-image 2> /dev/null)}
[ -n "$CHANNELS" ] && [ -n "$BUILD_ID" ] || { echo "no image on record: run load.sh IMAGE first, or give CHANNELS and BUILD_ID"; exit 1; }
mkdir -p "${LOGDIR:-build}" || exit 1
LOG=${LOGDIR:-build}/bench-q$Q-p$P-s$S-io$IO$TAG.log
: > "$LOG" || exit 1
make flash-playback PYTHON="$PYTHON" QUAD=$Q PRESCALER=$P SSHIFT=$S IOSPEED=$IO HEADER_ALT=$ALT CLOCK=$CLOCK MOVER=$MOVER >> "$LOG" 2>&1 || { echo "build or flash failed, see $LOG"; exit 1; }
grep -q "verified successfully" "$LOG" || { echo "flash not verified, see $LOG"; exit 1; }
sleep 2
# The ST-LINK can still hold a pass of the program flashed before: read it away.
"$PYTHON" tools/readcon.py 1 /dev/null || { echo "the console could not be read away: this run does not count"; exit 2; }
pass=0
for i in $(seq "$N"); do
    "$PYTHON" tools/paths.py > /dev/null 2>&1 || { echo "serial port gone before pass $i: this run does not count"; exit 2; }
    "$PYTHON" tools/check.py --channels "$CHANNELS" --build-id "$BUILD_ID" ${KIND:+--kind "$KIND"} \
        --options "$Q" "$P" "$S" "$IO" "$ALT" "$C" "$M" >> "$LOG" 2>&1
    case $? in
        0) pass=$((pass + 1)) ;;
        2) echo "no whole pass read for pass $i, see $LOG: this run does not count"; exit 2 ;;
    esac
done
echo "QUAD=$Q PRESCALER=$P SSHIFT=$S IOSPEED=$IO HEADER_ALT=$ALT CLOCK=$CLOCK MOVER=$MOVER, image N_CHANNELS=$CHANNELS BUILD_ID=$BUILD_ID: $pass of $N passes equal the model | LINK_STATUS lines: $(grep -a -E "LINK_STATUS2? 0x|READ_FAILURES 0x" "$LOG" | sort | uniq -c | tr '\n' ';')"
grep -a "FAIL" "$LOG" | sort | uniq -c | head -8
[ "$pass" -eq "$N" ]
