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
test "$(df -Pm "$run" | awk 'NR==2 {print $4}')" -gt 400
(cd "$run" && sha256sum -c inputs.sha256)
sha256sum "$PWD/experiments/fomo_200k/run.py"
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
    --reviewed-dev "$run/reviewed-background-dev-ids.txt"
    --reviewed-val "$run/reviewed-background-val-ids.txt"
    --box "$run/lvis.npz"
    --toy-car "$run/toy.npz"
)
script="$PWD/experiments/fomo_200k/run.py"

seed=20261126
lr=0.0005
negative_scale=2
options=(--out "$run/result" --lr "$lr" --negative-scale "$negative_scale" --seed "$seed")
printf 'TRAIN_START seed=%s LR=%s negative_scale=%s %s\n' "$seed" "$lr" "$negative_scale" "$(date -Is)"
.venv/bin/python "$script" train "${args[@]}" "${options[@]}" --device gpu --cap "$cap" \
    --batch 128 --epochs 400 --patience 25 > "$run/train.log" 2>&1
printf 'EXPORT_START %s\n' "$(date -Is)"
CUDA_VISIBLE_DEVICES=-1 .venv/bin/python "$script" export "${args[@]}" "${options[@]}" > "$run/export.log" 2>&1
printf 'COMPLETE %s\n' "$(date -Is)"
