#!/usr/bin/env bash
# load.sh IMAGE: check IMAGE/top.bit against the hash in its report.txt, load it into the EVN
# and record what was loaded in build/loaded-image for the row scripts: the image's name, its
# channel count, its kind (full, or ca for one built without the data code), its BUILD_ID and
# its hash, with the loader's own log beside it (build/load-IMAGE.log). An image whose report
# is missing, carries no hash, or does not name one channel count and one build id is not
# loaded.
# EVN_BUILD names the directory that holds the images (default: this tree's
# fpga/targets/evn/build).
set -u
cd "$(dirname "$0")/.."
[ $# -eq 1 ] && [ -n "$1" ] || { echo "usage: load.sh IMAGE"; exit 3; }
B=${EVN_BUILD:-../fpga/targets/evn/build}/$1
mkdir -p build || exit 3
rm -f build/loaded-image
h=$(sha256sum "$B/top.bit" | cut -c1-64)
[ ${#h} -eq 64 ] || { echo "$1: no hash of $B/top.bit"; exit 3; }
grep -q '^top\.bit sha256 ' "$B/report.txt" 2> /dev/null || { echo "$1: report.txt is missing or carries no hash: not loaded"; exit 3; }
grep -q "^top\.bit sha256 $h\$" "$B/report.txt" || { echo "$1: top.bit does not match report.txt"; exit 3; }
# the report's first line names the channels, and the kind of an image built ca
shape=$(grep '^N_CHANNELS=' "$B/report.txt")
[[ $shape =~ ^N_CHANNELS=([0-9]+)(\ \(ca\))?:[^$'\n']*$ ]] || { echo "$1: report.txt does not name one channel count: not loaded"; exit 3; }
channels=${BASH_REMATCH[1]}; kind=full; [ -z "${BASH_REMATCH[2]}" ] || kind=ca
id=$(sed -n 's/^build id //p' "$B/report.txt")
[[ $id =~ ^0x[0-9a-fA-F]{1,8}$ ]] || { echo "$1: report.txt does not name one build id: not loaded"; exit 3; }
openFPGALoader -b crosslinknx_evn "$B/top.bit" > "build/load-$1.log" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
    {
        echo "IMAGE=$1"
        echo "CHANNELS=$channels"
        echo "KIND=$kind"
        echo "BUILD_ID=$id"
        echo "SHA256=$h"
    } > build/loaded-image || { echo "$1: loaded, and build/loaded-image could not be written"; exit 3; }
fi
echo "$1 ($(grep -m1 source "$B/report.txt"), sha ${h:0:12}): loader exit $rc; $(lsusb | grep -E '0403:6010|0483:374e' | sed 's/ ID.*//' | tr '\n' ' ')"
exit $rc
