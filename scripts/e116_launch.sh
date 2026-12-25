#!/bin/bash
# E116: wait for E113 to finish and for the GPU to be free, smoke-test, then pretrain and run five folds. Resumable.
set -e
W=/media/storage/moonlab/pact-risk
cd $W
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f e113_launch.sh > /dev/null; do sleep 60; done
for k in zero 0 1 2 3 4; do [ -f e113_out/done_$k.json ] || { echo "E113 did not finish ($k missing): E116 not started"; exit 1; }; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 1500 ]; do echo "GPU in use, waiting"; sleep 300; done
run() { venv/bin/python -u e116_train.py nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 cb83b363e8cbef0b2345a5f656eee0c5fc820146 "$@"; }
rm -rf e116_smoke
run atbench.jsonl e116_smoke --stage pretrain --limit 4
run e113_data.jsonl e116_smoke --stage 1 --limit 4
echo SMOKE_OK
run atbench.jsonl e116_out --stage pretrain
for k in 0 1 2 3 4; do run e113_data.jsonl e116_out --stage $k; done
echo ALL_DONE
