#!/bin/bash
# run_nucfloor.sh -- build and run nucfloor_driver.f90 (the sub-floor nucleus end state of
# var_check) the same way run.sh builds ref_driver: native single precision, big-endian
# table reads, from a scratch build/ directory symlinked to the CM1 lookup tables.
set -euo pipefail

GFORTRAN=/opt/homebrew/bin/gfortran
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CM1_RUN=/Users/mmbell/Development/cm1r21.1/run
BUILD="$HERE/build"

mkdir -p "$BUILD"
cd "$BUILD"
for f in ishmael-qi-qc.bin ishmael-qi-qr.bin ishmael-gamma-tab.bin; do
    ln -sf "$CM1_RUN/$f" "$BUILD/$f"
done
FL="-ffree-form -ffree-line-length-none -fconvert=big-endian"
"$GFORTRAN" -c $FL "$HERE/stub_module_wrf_error.f90" -o stub_module_wrf_error.o
"$GFORTRAN" -c $FL "$HERE/stub_module_input.f90" -o stub_module_input.o
"$GFORTRAN" -c $FL "$HERE/module_mp_jensen_ishmael.F" -o module_mp_jensen_ishmael.o
"$GFORTRAN" -ffree-line-length-none -fconvert=big-endian \
    stub_module_wrf_error.o stub_module_input.o module_mp_jensen_ishmael.o \
    "$HERE/nucfloor_driver.f90" -o nucfloor_driver
./nucfloor_driver | tee "$HERE/nucfloor_driver_output.txt"
