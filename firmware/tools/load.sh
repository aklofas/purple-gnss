#!/usr/bin/env bash
# load.sh IMAGE: check IMAGE/top.bit against the hash in its report.txt, load it into the EVN
# and record what was loaded in build/loaded-image for the row scripts, with the loader's own
# log beside it (build/load-IMAGE.log). An image whose report is missing or carries no hash is
# not loaded.
# EVN_BUILD names the directory that holds the images (default: this tree's
# fpga/targets/evn/build).
cd "$(dirname "$0")/.."
B=${EVN_BUILD:-../fpga/targets/evn/build}/$1
mkdir -p build || exit 3
rm -f build/loaded-image
h=$(sha256sum "$B/top.bit" | cut -c1-64)
[ ${#h} -eq 64 ] || { echo "$1: no hash of $B/top.bit"; exit 3; }
grep -q "^top.bit sha256 " "$B/report.txt" 2> /dev/null || { echo "$1: report.txt is missing or carries no hash: not loaded"; exit 3; }
grep -q "^top.bit sha256 $h\$" "$B/report.txt" || { echo "$1: top.bit does not match report.txt"; exit 3; }
openFPGALoader -b crosslinknx_evn "$B/top.bit" > "build/load-$1.log" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
    {
        echo "IMAGE=$1"
        echo "CHANNELS=$(sed -n 's/^N_CHANNELS=\([0-9]*\):.*/\1/p' "$B/report.txt")"
        echo "BUILD_ID=$(sed -n 's/^build id //p' "$B/report.txt")"
        echo "SHA256=$h"
    } > build/loaded-image
fi
echo "$1 ($(grep -m1 source "$B/report.txt"), sha ${h:0:12}): loader exit $rc; $(lsusb | grep -E '0403:6010|0483:374e' | sed 's/ ID.*//' | tr '\n' ' ')"
exit $rc
