#!/bin/bash
# E113 on the GPU machine: untrained reference, then five held-out folds. Resumable: finished parts are skipped.
set -e
W=/media/storage/moonlab/pact-risk
cd $W
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for k in zero 0 1 2 3 4; do
  venv/bin/python -u e113_train.py nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 cb83b363e8cbef0b2345a5f656eee0c5fc820146 e113_data.jsonl e113_out --fold $k
done
echo ALL_DONE
