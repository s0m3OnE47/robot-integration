#!/usr/bin/env bash
# Rebuild Contact-GraspNet's PointNet2 TensorFlow ops for TF 2.15 (CUDA 12) on this machine.
#
# Context (docs/DECISIONS.md D1): the repo's ops were built for TF 2.2 / CUDA 10.1 and the
# `cgn` conda env (TF 2.8 / CUDA 11.2) cannot load them. This rebuilds them, outside the
# repo, for a separate venv:
#   * venv  ~/Projects/Work/grasp-candidates/.venv-cgn  (tensorflow[and-cuda]==2.15.1, pip CUDA 12.2 libs)
#   * code  ~/Projects/Work/grasp-candidates/contact_graspnet_tf215  (a copy of the submodule)
#   * nvcc  12.4 from the conda env "foundationpose" (env-local toolkit, not system-wide)
# Memory rules: TMPDIR on disk, one op at a time, no parallel nvcc.
set -euo pipefail
G=${G:-$HOME/Projects/Work/grasp-candidates}
V=$G/.venv-cgn
SP=$V/lib/python3.11/site-packages
E=${CUDA_ENV:-$HOME/miniconda3/envs/foundationpose}
SRC=$G/contact_graspnet_tf215/pointnet2/tf_ops
export TMPDIR=$G/tmp
mkdir -p "$TMPDIR"
NVCC=$E/bin/nvcc
CXX=$E/bin/x86_64-conda-linux-gnu-g++
CUDA_INC="-I$E/targets/x86_64-linux/include -I$SP/nvidia/cuda_runtime/include"
CUDA_LIB="-L$SP/nvidia/cuda_runtime/lib -l:libcudart.so.12 -Wl,-rpath,$SP/nvidia/cuda_runtime/lib"
TF_CFLAGS=$($V/bin/python -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_compile_flags()))' 2>/dev/null)
TF_LFLAGS=$($V/bin/python -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_link_flags()))' 2>/dev/null)
TF_LIBDIR=$SP/tensorflow
ARCH="-gencode=arch=compute_86,code=sm_86"

# TF >= 2.13 removed Status::OK(); patch the COPY (never the repo submodule)
grep -rl "Status::OK()" "$SRC" --include=*.cpp | xargs -r sed -i 's/Status::OK()/::tensorflow::OkStatus()/g'

build_gpu_op () {  # dir name
  local d=$1 n=$2
  cd "$SRC/$d"
  rm -f "${n}_g.cu.o" "${n}_so.so"
  $NVCC -std=c++17 -c -o "${n}_g.cu.o" "${n}_g.cu" $CUDA_INC $TF_CFLAGS -D GOOGLE_CUDA=1 -x cu \
        -Xcompiler -fPIC $ARCH -ccbin "$E/bin/x86_64-conda-linux-gnu-gcc" --threads 1
  $CXX -std=c++17 -shared -o "${n}_so.so" "${n}.cpp" "${n}_g.cu.o" $CUDA_INC $TF_CFLAGS -fPIC \
       $CUDA_LIB $TF_LFLAGS -Wl,-rpath,$TF_LIBDIR -O2
  echo "built $d/${n}_so.so"
}

build_gpu_op sampling tf_sampling
build_gpu_op grouping tf_grouping
cd "$SRC/3d_interpolation"
rm -f tf_interpolate_so.so
$CXX -std=c++17 tf_interpolate.cpp -o tf_interpolate_so.so -shared -fPIC $TF_CFLAGS $TF_LFLAGS -Wl,-rpath,$TF_LIBDIR -O2
echo "built 3d_interpolation/tf_interpolate_so.so"
