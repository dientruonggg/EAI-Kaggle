#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/eai-gpu-owner-20261121"
umask 077
exec 9>sweep/owner.lock
flock -n 9
source source/gpu-env.sh
compat="$PWD/cuda-compat/nvidia"
test -f "$compat/cudnn/lib/libcudnn.so.9"
export LD_LIBRARY_PATH="$compat/cudnn/lib:$compat/cuda_runtime/lib:$compat/cuda_nvrtc/lib:$LD_LIBRARY_PATH"
export PATH="$compat/cuda_nvcc/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$compat/cuda_nvcc"
export PYTHONUNBUFFERED=1
cap=6144
py=.venv/bin/python
out=sweep/results
mkdir -p "$out"
date -Is
nvidia-smi --query-gpu=uuid,name,memory.free,memory.total,utilization.gpu --format=csv
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
(( free_mib >= cap + 1024 ))
for model in bbox fomo; do
    for batch in 24 64 128; do
        receipt="$out/bench-$model-$batch.json"
        log="$out/bench-$model-$batch.log"
        if test -s "$receipt"; then continue; fi
        echo "BENCH_START $model $batch $(date -Is)"
        if "$py" sweep/run_trial.py benchmark "$model" --batch "$batch" --cap "$cap" --out "$receipt" >"$log" 2>&1; then
            tail -1 "$log"
        elif grep -iqE 'ResourceExhausted|out of memory|OOM when allocating' "$log"; then
            echo "BENCH_OOM $model $batch"
        else
            tail -30 "$log"
            exit 1
        fi
    done
done
for model in bbox fomo; do
    batch=$("$py" - "$out" "$model" <<'PY'
import json,sys
from pathlib import Path
rows = [json.loads(p.read_text()) for p in Path(sys.argv[1]).glob(f"bench-{sys.argv[2]}-*.json")]
print(max(rows,key=lambda r:r['images_per_sec'])['batch'])
PY
)
    echo "BATCH_SELECTED $model $batch"
    mkdir -p "$out/$model"
    if [[ "$model" == bbox ]]; then rates=(0.00035 0.0007 0.0014); else rates=(0.0002 0.0004 0.0008); fi
    for rate in "${rates[@]}"; do
        echo "TRIAL_START $model $rate $batch $(date -Is)"
        "$py" sweep/run_trial.py train "$model" --batch "$batch" --cap "$cap" --lr "$rate" \
          --out "$out/$model/$rate" >"$out/$model/$rate.log" 2>&1
    done
done
"$py" sweep/verify_report.py "$out"
date -Is
