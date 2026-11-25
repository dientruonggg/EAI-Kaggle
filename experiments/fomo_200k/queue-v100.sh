#!/usr/bin/env bash
set -euo pipefail
umask 077
run=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$run/.."
exec 9>>sweep/owner.lock
flock -w 900 9
cap=6144
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
(( free_mib >= cap + 1024 ))
test "$(df -Pm "$run" | awk 'NR==2 {print $4}')" -gt 300
(cd "$run" && sha256sum -c inputs.sha256)
source source/gpu-env.sh
compat="$PWD/cuda-compat/nvidia"
export LD_LIBRARY_PATH="$compat/cudnn/lib:$compat/cuda_runtime/lib:$compat/cuda_nvrtc/lib:$LD_LIBRARY_PATH"
export PATH="$compat/cuda_nvcc/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$compat/cuda_nvcc"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
args=(
    --dataset "$PWD/dataset"
    --coco "$run/subset.npz"
    --backbone "$PWD/source/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_128_no_top.h5"
    --baseline "$PWD/long-20261121-205123/fomo/best.weights.h5"
    --baseline-int8 "$run/baseline_int8.tflite"
    --reviewed "$run/reviewed-background-ids.txt"
    --reviewed-val "$run/reviewed-background-val-ids.txt"
    --box "$run/lvis.npz"
    --toy-car "$run/toy.npz"
    --out "$run/result"
)
if [[ -f "$run/skku.npz" ]]; then
    args+=(--toy-car-extra "$run/skku.npz")
fi
script="$PWD/experiments/fomo_200k/run.py"
printf 'TRAIN_START %s\n' "$(date -Is)"
.venv/bin/python "$script" train "${args[@]}" --device gpu --cap "$cap" --batch 128 --epochs 40 --patience 10 > "$run/train.log" 2>&1
printf 'EXPORT_START %s\n' "$(date -Is)"
CUDA_VISIBLE_DEVICES=-1 .venv/bin/python "$script" export "${args[@]}" > "$run/export.log" 2>&1
printf 'COMPLETE %s\n' "$(date -Is)"
