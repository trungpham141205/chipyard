#!/usr/bin/env bash
set -euo pipefail

if [[ ${EUID} -ne 0 ]]; then
  echo "ERROR: run this script with sudo" >&2
  exit 1
fi
if [[ $# -ne 1 ]]; then
  echo "Usage: sudo $0 /dev/sdX" >&2
  exit 1
fi

device=$(readlink -f -- "$1")
name=$(basename -- "$device")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/../.." && pwd)

firmware="$repo_dir/fpga/sw/build/main.sd.img"
parameters="$script_dir/build/cnn_parameters.img"
samples="$script_dir/build/cnn_samples.img"

[[ -b "$device" ]] || { echo "ERROR: $device is not a block device" >&2; exit 1; }
[[ -r "/sys/class/block/$name/removable" ]] || { echo "ERROR: missing removable flag" >&2; exit 1; }
[[ $(<"/sys/class/block/$name/removable") == 1 ]] || {
  echo "ERROR: refusing non-removable device $device" >&2
  exit 1
}
if lsblk -nrpo MOUNTPOINT "$device" | grep -q '[^[:space:]]'; then
  echo "ERROR: a partition on $device is mounted; unmount it first" >&2
  exit 1
fi

for part in 1 2 3; do
  [[ -b "${device}${part}" ]] || { echo "ERROR: missing ${device}${part}" >&2; exit 1; }
done
[[ $(<"/sys/class/block/${name}1/start") == 2048 ]] || { echo "ERROR: partition 1 must start at sector 2048" >&2; exit 1; }
[[ $(<"/sys/class/block/${name}2/start") == 4096 ]] || { echo "ERROR: partition 2 must start at sector 4096" >&2; exit 1; }
[[ $(<"/sys/class/block/${name}3/start") == 6144 ]] || { echo "ERROR: partition 3 must start at sector 6144" >&2; exit 1; }

[[ $(stat -c%s "$firmware") == 8192 ]] || { echo "ERROR: firmware image must be 8192 bytes" >&2; exit 1; }
[[ $(stat -c%s "$parameters") == 2048 ]] || { echo "ERROR: parameter image must be 2048 bytes" >&2; exit 1; }
sample_size=$(stat -c%s "$samples")
sample_partition_size=$(<"/sys/class/block/${name}3/size")
sample_partition_size=$((sample_partition_size * 512))
(( sample_size > 0 && sample_size % 512 == 0 )) || { echo "ERROR: sample image must be sector aligned" >&2; exit 1; }
(( sample_size <= sample_partition_size )) || { echo "ERROR: sample image is larger than partition 3" >&2; exit 1; }
sample_sectors=$((sample_size / 512))

backup_dir=$(mktemp -d /tmp/cnn-sd-backup.XXXXXX)
echo "Backing up overwritten regions to $backup_dir"
dd if="${device}1" of="$backup_dir/partition1.bin" bs=8192 count=1 status=none
dd if="${device}2" of="$backup_dir/partition2.bin" bs=2048 count=1 status=none
dd if="${device}3" of="$backup_dir/partition3.bin" bs=512 count="$sample_sectors" status=none

echo "Writing firmware -> partition 1"
dd if="$firmware" of="${device}1" bs=8192 count=1 conv=fsync,notrunc status=progress
echo "Writing parameters -> partition 2"
dd if="$parameters" of="${device}2" bs=2048 count=1 conv=fsync,notrunc status=progress
echo "Writing sample -> partition 3"
dd if="$samples" of="${device}3" bs=512 count="$sample_sectors" conv=fsync,notrunc status=progress

dd if="${device}1" of="$backup_dir/partition1.verify" bs=8192 count=1 status=none
dd if="${device}2" of="$backup_dir/partition2.verify" bs=2048 count=1 status=none
dd if="${device}3" of="$backup_dir/partition3.verify" bs=512 count="$sample_sectors" status=none
cmp "$firmware" "$backup_dir/partition1.verify"
cmp "$parameters" "$backup_dir/partition2.verify"
cmp "$samples" "$backup_dir/partition3.verify"
sync

echo "SD_WRITE_VERIFY_PASS device=$device"
echo "Backup retained at $backup_dir"
