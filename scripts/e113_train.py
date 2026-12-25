"""E113 GPU trainer: LoRA fine-tuning of Nemotron Decision on risk labels, one held-out fold per run.

Standalone (no pact import). Usage:
    python e113_train.py MODEL REVISION data.jsonl OUTDIR --fold K|zero|all [--epochs 3] [--limit N]
data.jsonl lines: {"key", "fold", "request": {"state", "questions"}, "target": {question name: option index}}.
Trains on items whose fold != K and predicts the items of fold K only. "zero" predicts everything untrained.
Nothing is selected on held-out data: the epoch count, learning rate and loss weights are fixed arguments.
Uses the shared-state layout (all questions in one read), for training and prediction alike.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel

LAYOUT = "state_sees_no_questions"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRA(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base, self.scale, self.drop = base, alpha / r, nn.Dropout(dropout)
        dev = base.weight.device
        self.a = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        h = nn.functional.linear(nn.functional.linear(self.drop(x).float(), self.a), self.b)
        return self.base(x) + (h * self.scale).to(x.dtype)


def add_lora(model, r, alpha, dropout):
    params = []
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            if name in TARGETS and isinstance(child, nn.Linear):
                w = LoRA(child, r, alpha, dropout)
                setattr(mod, name, w)
                params += [w.a, w.b]
    return params


def batch(model, tok, rec):
    req = {"state": rec["request"]["state"], "questions": rec["request"]["questions"]}
    b, = model.prepare_decisions(req, tokenizer=tok, decision_attention_layout=LAYOUT)
    return b


def scores(model, b):
    inp = dict(b.model_inputs)
    flat = model(**inp)
    return flat.split([len(c) for c in inp["candidate_ids"]])


def loss_fn(sc, names, target, w_sev):
    """Severity cross-entropy (weight w_sev) + summed yes/no cross-entropy over domains and drivers."""
    parts = {"severity": [], "dom": [], "drv": []}
    for s, n in zip(sc, names):
        t = torch.tensor([target[n]], device=s.device)
        parts["severity" if n == "severity" else n[:3]].append(nn.functional.cross_entropy(s.float()[None], t))
    total = lambda v: torch.stack(v).sum()
    return w_sev * total(parts["severity"]) + total(parts["dom"]) + total(parts["drv"])


@torch.no_grad()
def predict(model, tok, recs, path):
    model.eval()
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            b = batch(model, tok, r)
            sc = scores(model, b)
            p = {q["name"]: s.float().softmax(-1).tolist() for q, s in zip(b.questions, sc)}
            f.write(json.dumps({"key": r["key"], "probs": p}) + "\n")
            f.flush()


def main():
    ap = argparse.ArgumentParser()
    for x in ("model", "revision", "data", "out"):
        ap.add_argument(x)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--w-sev", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=113)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    recs = [json.loads(x) for x in open(a.data, encoding="utf-8") if x.strip()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / f"pred_{a.fold}.jsonl"
    done = out / f"done_{a.fold}.json"
    if done.exists():
        print("already done", done)
        return
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    model = AutoModel.from_pretrained(a.model, revision=a.revision, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
    tok = model._get_decision_tokenizer()
    print("loaded", flush=True)
    t0 = time.time()
    if a.fold == "zero":
        test = recs[: a.limit or None]
    else:
        fold = int(a.fold)
        train, test = [r for r in recs if r["fold"] != fold], [r for r in recs if r["fold"] == fold]
        assert not {r["group"] for r in train} & {r["group"] for r in test}, "scenario group leak"
        if a.limit:
            train, test = train[: a.limit], test[: a.limit]
        for p in model.parameters():
            p.requires_grad_(False)
        params = add_lora(model, a.rank, 2 * a.rank, 0.05)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
        total = max(1, a.epochs * math.ceil(len(train) / a.accum))
        warm = max(1, total // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, max(0, s - warm) / max(1, total - warm))))))
        n, run = 0, 0.0
        for ep in range(a.epochs):
            random.shuffle(train)
            for i, r in enumerate(train, 1):
                b = batch(model, tok, r)
                loss = loss_fn(scores(model, b), [q["name"] for q in b.questions], r["target"], a.w_sev)
                if not torch.isfinite(loss):
                    raise SystemExit(f"non-finite loss at {r['key']}")
                (loss / a.accum).backward()
                run += loss.item()
                if i % a.accum == 0 or i == len(train):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                n += 1
                if n % 50 == 0 or n == a.epochs * len(train):
                    print(f"epoch {ep} step {n}/{a.epochs * len(train)} loss {run / 50:.3f} {time.time() - t0:.0f}s "
                          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
                    run = 0.0
    predict(model, tok, test, pred_path)
    done.write_text(json.dumps({**vars(a), "n_test": len(test), "seconds": time.time() - t0, "layout": LAYOUT}))
    print("DONE", a.fold, len(test), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
