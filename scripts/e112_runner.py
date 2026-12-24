"""E112 GPU runner: answer exported Nemotron Decision requests with the model's own system_one.

Standalone (no pact import), run on the GPU machine:
    HF_HUB_OFFLINE=1 python e112_runner.py MODEL REVISION requests.jsonl outputs.jsonl
Each input line is {"key": ..., "request": {...}}; each output line is
{"key": ..., "answers": ..., "usage": ..., "seconds": ...}. Already answered keys are skipped,
so an interrupted run resumes. Inference only: torch.no_grad, eval mode, no sampling.
"""
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel


def main(model_id, revision, src, dst):
    dst = Path(dst)
    done = set()
    if dst.exists():
        done = {json.loads(line)["key"] for line in dst.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [json.loads(line) for line in Path(src).read_text(encoding="utf-8").splitlines() if line.strip()]
    todo = [r for r in todo if r["key"] not in done]
    print(f"{len(todo)} requests to answer, {len(done)} already done", flush=True)
    if not todo:
        return
    model = AutoModel.from_pretrained(model_id, revision=revision, trust_remote_code=True,
                                      dtype=torch.bfloat16).to("cuda").eval()
    print("loaded", model_id, revision, torch.cuda.get_device_name(0), flush=True)
    start = time.time()
    with dst.open("a", encoding="utf-8") as f:
        for n, rec in enumerate(todo, 1):
            req = rec["request"]
            t = time.time()
            with torch.no_grad():
                out = model.system_one(state=req["state"], questions=req["questions"])
            f.write(json.dumps({"key": rec["key"], "answers": out["answers"], "usage": out["usage"],
                                "seconds": round(time.time() - t, 3)}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
