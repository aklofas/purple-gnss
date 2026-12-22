#!/usr/bin/env bash
# Build the EVN bitstream: build.sh [N_CHANNELS] -> build/n<N>/top.bit and report.txt
# Every channel has code memories of 10,230 chips and the data code. With a second argument
# ca the memories hold 1,023 chips and there is no data code (GPS L1 C/A alone):
# build.sh [N_CHANNELS] ca -> build/ca<N>/
# SEED=s in the environment gives nextpnr another placement seed than 1; the output
# directory of such a build ends in -s<s>.
set -euo pipefail
cd "$(dirname "$0")"
N=${1:-1}
KIND=${2:-}
# checked before anything is removed: the count names the output directory
case "$N" in
    [1-9]|[12][0-9]|3[0-2]) ;;
    *) echo "channel count '$N' is not a number from 1 to 32" >&2; exit 1 ;;
esac
case "$KIND" in
    "") OUT=build/n$N; PARAMS="" ;;
    ca) OUT=build/ca$N; PARAMS="chparam -set CODE_LEN 1023 -set DATA_CODE 0 top;" ;;
    *)  echo "unknown build kind '$KIND' (only ca)" >&2; exit 1 ;;
esac
SEED=${SEED:-1}
case "$SEED" in
    1) ;;
    [1-9]|[1-9][0-9]|[1-9][0-9][0-9]) OUT=$OUT-s$SEED ;;
    *) echo "placement seed '$SEED' is not a number from 1 to 999" >&2; exit 1 ;;
esac
# the image's BUILD_ID word: the commit's first seven hexadecimal digits above four bits,
# the lowest of them set when tracked files differ from the commit; 0 outside a checkout
if HEAD=$(git rev-parse HEAD 2>/dev/null); then
    git update-index -q --refresh > /dev/null 2>&1 || true
    DIRTY=0
    git diff-index --quiet HEAD -- || DIRTY=1
    BUILD_ID=${HEAD:0:7}$DIRTY
else
    BUILD_ID=00000000
fi
RTL=../../rtl
rm -rf "$OUT"   # a failed run must not leave the previous run's bitstream behind
mkdir -p "$OUT"

SOURCES=$(sed "s|^|$RTL/|" "$RTL/sources.txt" | tr '\n' ' ')  # the list the benches build from
yosys -q -l "$OUT/yosys.log" -p "
    read_verilog $SOURCES top.v;
    chparam -set N_CHANNELS $N -set BUILD_ID 32'h$BUILD_ID top;
    $PARAMS
    synth_nexus -top top -json $OUT/top.json"

# nextpnr can abort while writing the PLL's FASM section and leave a truncated file that
# prjoxide would pack without complaint: its exit code (set -e), its closing log line and the
# FASM's PLL and oscillator sections are all checked.
nextpnr-nexus --device LIFCL-40-9BG400C --json "$OUT/top.json" --pdc evn.pdc --seed "$SEED" \
    --fasm "$OUT/top.fasm" --report "$OUT/report.json" -l "$OUT/nextpnr.log" -q
grep -q "Program finished normally" "$OUT/nextpnr.log" || {
    echo "nextpnr did not finish normally, see $OUT/nextpnr.log" >&2; exit 1; }
pll_lines=$(grep -c "^IP_PLL_" "$OUT/top.fasm" || true)
if [ "$pll_lines" -lt 100 ]; then
    echo "PLL section of $OUT/top.fasm has only $pll_lines lines: truncated FASM" >&2
    exit 1
fi
grep -q "OSC_CORE.HF_OSC_EN.ENABLED" "$OUT/top.fasm" || {
    echo "$OUT/top.fasm has no oscillator configuration: truncated FASM" >&2; exit 1; }

# nextpnr drops a port constraint whose selector matches nothing without a warning, so the
# pulls in the FASM are counted against the ones evn.pdc asks for (one port per line there).
check_pulls() {
    want=$(grep -c "^ldc_set_port.*PULLMODE=$1" evn.pdc || true)
    got=$(grep -c "PULLMODE\.$1\$" "$OUT/top.fasm" || true)
    if [ "$want" -ne "$got" ]; then
        echo "evn.pdc asks for PULLMODE=$1 on $want pins, $OUT/top.fasm has it on $got" >&2
        exit 1
    fi
}
check_pulls UP
check_pulls DOWN

# report.py checks the pins, their standards, the clock constraints and the timing against
# evn.pdc. All checks come before the bitstream is packed, so a run that fails one leaves no
# top.bit to load.
python3 report.py "$OUT" "$N" $KIND > "$OUT/report.txt"

# Packed under another name and renamed last: a run that fails from here on leaves no top.bit
# either. The digest and the versions are assigned before they are printed, so that a command
# that fails or prints nothing stops the build (inside an echo it would not).
prjoxide pack --compress "$OUT/top.fasm" "$OUT/top.bit.part"
SOURCE=$(git describe --always --dirty --tags 2>/dev/null || echo unknown)
DIGEST=$(sha256sum "$OUT/top.bit.part" | cut -d' ' -f1)
YOSYS=$(yosys -V | cut -d' ' -f1-2)
NEXTPNR=$(nextpnr-nexus --version 2>&1 | sed -n 's/.*(Version \(.*\))/\1/p')
PRJOXIDE=$(prjoxide --version)
[[ $DIGEST =~ ^[0-9a-f]{64}$ ]] || { echo "no SHA-256 of $OUT/top.bit.part" >&2; exit 1; }
[ -n "$YOSYS" ] && [ -n "$NEXTPNR" ] && [ -n "$PRJOXIDE" ] || {
    echo "a tool gave no version: yosys '$YOSYS', nextpnr '$NEXTPNR', prjoxide '$PRJOXIDE'" >&2
    exit 1; }
{
    echo "source $SOURCE"
    echo "build id 0x$BUILD_ID"
    echo "placement seed $SEED"
    echo "top.bit sha256 $DIGEST"
    echo "tools $YOSYS, $NEXTPNR, $PRJOXIDE"
} >> "$OUT/report.txt"
mv "$OUT/top.bit.part" "$OUT/top.bit"
cat "$OUT/report.txt"
ls -l "$OUT/top.bit"
