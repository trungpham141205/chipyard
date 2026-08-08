#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/../.." && pwd)
cnn_source_dir=${CNN_SOURCE_DIR:-$script_dir/source_data}
riscv_dir=${RISCV:-$repo_dir/.conda-env/riscv-tools}

[[ -x "$riscv_dir/bin/riscv64-unknown-elf-gcc" ]] || {
  echo "ERROR: RISC-V toolchain not found at $riscv_dir" >&2
  exit 1
}
[[ -f "$cnn_source_dir/weight.hex" ]] || {
  echo "ERROR: CNN source data not found at $cnn_source_dir" >&2
  exit 1
}

export RISCV="$riscv_dir"
export PATH="$repo_dir/.conda-env/bin:$repo_dir/.conda-env/lib/jvm/bin:$RISCV/bin:$PATH"

cd "$repo_dir"

python3 fpga/cnn/make_cnn_assets.py \
  --cnn-dir "$cnn_source_dir" \
  --sample-file all_samples_Paced.txt \
  --sample-index 0 \
  --expected-class 0 \
  --header fpga/sw/include/cnn_embedded_data.h \
  --sd-blob fpga/cnn/build/cnn_data.bin \
  --param-image fpga/cnn/build/cnn_parameters.img \
  --sample-image fpga/cnn/build/cnn_samples.img \
  --batch-all

make -C fpga/sw RISCV="$RISCV" sd-image

make -C fpga/src/main/resources/arty100t/sdboot \
  RISCV="$RISCV" \
  XLEN=32 \
  PBUS_CLK=50000000

make -C fpga \
  RISCV="$RISCV" \
  SUB_PROJECT=myarty100 \
  CONFIG=MyRocketArty32TConfig \
  firrtl

if [[ ${SKIP_BITSTREAM:-0} != 1 ]]; then
  command -v vivado >/dev/null || {
    echo "ERROR: Vivado is not available in PATH" >&2
    exit 1
  }
  make -C fpga \
    RISCV="$RISCV" \
    SUB_PROJECT=myarty100 \
    CONFIG=MyRocketArty32TConfig \
    bitstream
fi

stat -c '%n %s bytes' \
  fpga/sw/build/main.bin \
  fpga/sw/build/main.sd.img \
  fpga/cnn/build/cnn_parameters.img \
  fpga/cnn/build/cnn_samples.img \
  fpga/src/main/resources/arty100t/sdboot/build/sdboot.bin

sha256sum \
  fpga/sw/build/main.bin \
  fpga/sw/build/main.sd.img \
  fpga/cnn/build/cnn_parameters.img \
  fpga/cnn/build/cnn_samples.img \
  fpga/src/main/resources/arty100t/sdboot/build/sdboot.bin

if [[ ${SKIP_BITSTREAM:-0} != 1 ]]; then
  sha256sum \
    fpga/generated-src/chipyard.fpga.arty100t.Arty100TwoDDRHarness.MyRocketArty32TConfig/obj/Arty100TwoDDRHarness.bit
fi
