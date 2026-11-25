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

train() {
    local name=$1 lr=$2 neg=$3 seed=$4 epochs=$5 patience=$6
    printf 'RUN %s lr=%s neg=%s seed=%s cap=%s patience=%s %s\n' "$name" "$lr" "$neg" "$seed" "$epochs" "$patience" "$(date -Is)"
    .venv/bin/python "$script" train "${args[@]}" --out "$run/$name" --device gpu --cap "$cap" \
      --batch 128 --epochs "$epochs" --patience "$patience" --lr "$lr" --negative-scale "$neg" --seed "$seed" \
      > "$run/$name.log" 2>&1
    printf 'DONE %s %s\n' "$name" "$(date -Is)"
}

# Interleave the background settings and rates on the single shared device.
train screen-lr250-neg1 0.00025 1 20261123 8 8
train screen-lr500-neg2 0.00050 2 20261123 8 8
train screen-lr125-neg1 0.000125 1 20261123 8 8
train screen-lr250-neg2 0.00025 2 20261123 8 8
train screen-lr500-neg1 0.00050 1 20261123 8 8
train screen-lr125-neg2 0.000125 2 20261123 8 8
.venv/bin/python "$run/rank.py" screen "$run"
while read -r name lr neg; do
    train "confirm-${name#screen-}" "$lr" "$neg" 20261124 8 8
done < "$run/finalists.txt"
.venv/bin/python "$run/rank.py" confirm "$run"
read -r name lr neg < "$run/winner.txt"
train long-winner "$lr" "$neg" 20261125 400 25
printf 'EXPORT_START %s\n' "$(date -Is)"
CUDA_VISIBLE_DEVICES=-1 .venv/bin/python "$script" export "${args[@]}" --out "$run/long-winner" \
  --lr "$lr" --negative-scale "$neg" --seed 20261125 > "$run/export.log" 2>&1
printf 'COMPLETE %s\n' "$(date -Is)"
