#!/usr/bin/env bash
# E11c: break on the BLAS entry sgemm_ (MKL, linked into libtorch_cpu.so) and read
# the transpose flags torch passes for a@b, a.t()@b and a@b.t() (in that order).
# Shapes are non-square (e11c_cases.py) so m/n/k confirm the register reading.
# Fortran BLAS is column-major, so torch computes C^T = B^T A^T: a transposed
# left operand shows up as transb=T. x86-64 SysV: args 1-5 in rdi rsi rdx rcx r8.
# Run: bash stage2/e11c_sgemm_flags.sh > results/e11c_sgemm_flags.txt
set -euo pipefail
cd "$(dirname "$0")/.."
P='printf "transa=%c transb=%c m=%d n=%d k=%d lda=%d ldb=%d\n", *(char*)$rdi, *(char*)$rsi, *(int*)$rdx, *(int*)$rcx, *(int*)$r8, **(int**)($rsp+16), **(int**)($rsp+32)'
gdb -batch -ex "set debuginfod enabled off" -ex "set breakpoint pending on" -ex "break sgemm_" \
  -ex run -ex "$P" -ex continue -ex "$P" -ex continue -ex "$P" -ex continue \
  --args .venvs/lab/bin/python stage2/e11c_cases.py 2>&1 | grep -E '^CASE|^transa='
