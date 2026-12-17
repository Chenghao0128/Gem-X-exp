#!/usr/bin/env bash
set -euo pipefail
D=/opt/hhi/work/GEM-06/20261217_v02
cd "$D"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export TORCH_CUDA_ARCH_LIST=8.9 XDG_CACHE_HOME="$D/tmp/cache" TMPDIR="$D/tmp" YOLO_CONFIG_DIR="$D/tmp/yolo" YOLO_AUTOINSTALL=false
export HF_HOME="$D/tmp/cache/hf" OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
mkdir -p logs "$TMPDIR" "$XDG_CACHE_HOME" "$YOLO_CONFIG_DIR"
if test -e STOP; then echo 'Paused: STOP present'; exit 1; fi
nohup python3 -B -u scripts/night.py >>logs/night.log 2>&1 </dev/null &
pid=$!
echo "PID=$pid"
sleep 4
tail -n 10 logs/night.log
kill -0 "$pid" 2>/dev/null || exit 1
