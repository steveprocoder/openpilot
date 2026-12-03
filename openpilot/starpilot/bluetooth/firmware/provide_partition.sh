#!/usr/bin/env bash
# Provide the Bluetooth firmware "partition" that AGNOS's starpilot-bluetooth-radio unit expects.
#
# /usr/comma/bluetooth-radio mounts its QCA firmware from /dev/disk/by-partlabel/bluetooth<slot>
# and binds <that>/image over /lib/firmware/qca. The comma 4 (mici) partition table has no
# bluetooth partition and the system image ships no QCA firmware, so the radio can never start:
#   Bluetooth: hci0: ROME Downloading file: qca/crbtfw21.tlv -> Failed to download patch (-11)
#
# This builds a small read-only ext4 image in /data holding image/crbtfw21.tlv and image/crnv21.bin
# (linux-firmware, WCN399x; see LICENSE.QualcommAtheros_ath10k and NOTICE.qca), attaches it as a
# read-only loop device and links it at the partition label the radio script looks for. Nothing on
# the system partition changes; the link and loop device are recreated at every boot.
#
# Runs as root (launch_chffrplus.sh calls it through sudo). Any failure only leaves Bluetooth as it was.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIRMWARE=("$HERE/qca/crbtfw21.tlv" "$HERE/qca/crnv21.bin")
IMG=/data/starpilot-bluetooth-firmware.img
RADIO_UNIT=starpilot-bluetooth-radio.service

model="$(tr -d '\0' 2>/dev/null </sys/firmware/devicetree/base/model || true)"
[[ "$model" == *mici* ]] || exit 0

slot="$(sed -n 's/.*androidboot.slot_suffix=\([^ ]*\).*/\1/p' /proc/cmdline)"
label="/dev/disk/by-partlabel/bluetooth${slot}"
[[ -e "$label" ]] && exit 0  # a real partition (or our link from earlier this boot) is already there

for file in "${FIRMWARE[@]}"; do
  [[ -s "$file" ]] || { echo "bluetooth firmware: missing $file" >&2; exit 1; }
done

# (Re)build the image only when the shipped firmware changes.
sum="$(cat "${FIRMWARE[@]}" | sha256sum | cut -d' ' -f1)"
if [[ ! -f "$IMG" || "$(cat "$IMG.sha256" 2>/dev/null || true)" != "$sum" ]]; then
  stage="$(mktemp -d)"
  trap 'umount "$stage/mnt" 2>/dev/null || true; rm -rf "$stage"' EXIT
  mkdir -p "$stage/root/image" "$stage/mnt"
  cp "${FIRMWARE[@]}" "$stage/root/image/"
  rm -f "$IMG.tmp"
  truncate -s 4M "$IMG.tmp"
  if ! mkfs.ext4 -q -F -d "$stage/root" "$IMG.tmp" 2>/dev/null; then
    # Older mkfs without -d: format, then copy the files in through a loop mount.
    mkfs.ext4 -q -F "$IMG.tmp"
    mount -o loop "$IMG.tmp" "$stage/mnt"
    mkdir -p "$stage/mnt/image"
    cp "${FIRMWARE[@]}" "$stage/mnt/image/"
    umount "$stage/mnt"
  fi
  mv -f "$IMG.tmp" "$IMG"
  echo "$sum" >"$IMG.sha256"
  sync
fi

loop="$(losetup -j "$IMG" | cut -d: -f1 | head -n1)"
[[ -n "$loop" ]] || loop="$(losetup -f --show -r "$IMG")"
mkdir -p /dev/disk/by-partlabel
ln -sfn "$loop" "$label"
echo "bluetooth firmware: provided $label -> $loop"

# If Bluetooth is switched on, the radio unit already failed at boot (no partition then): retry it now.
if [[ -r /data/params/d/BluetoothEnabled && "$(</data/params/d/BluetoothEnabled)" == 1 ]] &&
   ! systemctl is-active --quiet "$RADIO_UNIT"; then
  systemctl reset-failed "$RADIO_UNIT" 2>/dev/null || true
  systemctl --no-block start "$RADIO_UNIT" || true
fi
