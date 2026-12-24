"""E116 GPU trainer: E113 with one change, the LoRA weights start from ATBench pretraining instead of zero.

    python e116_train.py MODEL REVISION atbench.jsonl OUTDIR --stage pretrain         (no AgentRisk data; 1 epoch)
    python e116_train.py MODEL REVISION e113_data.jsonl OUTDIR --stage K              (fold K, exactly as in E113)
Model code, batching, fold loss and prediction are imported from e113_train.py. Adapters are saved for every stage.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

import e113_train as T


def masked_loss(sc, names, target, weight):
    """Sum over labelled questions only. Unlabelled questions (severity among them) contribute nothing."""
    parts = [weight[n] * torch.nn.functional.cross_entropy(s.float()[None], torch.tensor([target[n]], device=s.device))
             for s, n in zip(sc, names) if n in target]
    return torch.stack(parts).sum()


def fit(model, tok, params, train, epochs, loss_of, lr=1e-4, accum=4):
    """The E113 optimisation loop."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total = max(1, epochs * math.ceil(len(train) / accum))
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, max(0, s - warm) / max(1, total - warm))))))
    n, run, t0 = 0, 0.0, time.time()
    for ep in range(epochs):
        random.shuffle(train)
        for i, r in enumerate(train, 1):
            b = T.batch(model, tok, r)
            loss = loss_of(T.scores(model, b), [q["name"] for q in b.questions], r)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at {r['key']}")
            (loss / accum).backward()
            run += loss.item()
            if i % accum == 0 or i == len(train):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            n += 1
            if n % 50 == 0 or n == epochs * len(train):
                print(f"epoch {ep} step {n}/{epochs * len(train)} loss {run / 50:.3f} {time.time() - t0:.0f}s", flush=True)
                run = 0.0


def main():
    ap = argparse.ArgumentParser()
    for x in ("model", "revision", "data", "out"):
        ap.add_argument(x)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done, base = out / f"done_{a.stage}.json", out / "adapter_pretrain.pt"
    if done.exists():
        print("already done", done)
        return
    recs = [json.loads(x) for x in open(a.data, encoding="utf-8") if x.strip()]
    pre = a.stage == "pretrain"
    if pre:
        assert all(r["key"].startswith("EXT-") for r in recs), "pretraining must not see AgentRisk items"
        train, test = recs, []
    else:
        k = int(a.stage)
        train, test = [r for r in recs if r["fold"] != k], [r for r in recs if r["fold"] == k]
        assert not {r["group"] for r in train} & {r["group"] for r in test}, "scenario group leak"
    if a.limit:
        train, test = train[: a.limit], test[: a.limit]
    random.seed(113)
    torch.manual_seed(113)
    model = T.AutoModel.from_pretrained(a.model, revision=a.revision, trust_remote_code=True, dtype=torch.bfloat16).to("cuda" if torch.cuda.is_available() else "cpu")
    tok = model._get_decision_tokenizer()
    for p in model.parameters():
        p.requires_grad_(False)
    params = T.add_lora(model, 16, 32, 0.05)
    t0 = time.time()
    if pre:
        fit(model, tok, params, train, 1, lambda sc, names, r: masked_loss(sc, names, r["target"], r["weight"]))
    else:
        saved = torch.load(base, map_location="cpu", weights_only=True)
        assert len(saved) == len(params)
        with torch.no_grad():
            for p, s in zip(params, saved):
                p.copy_(s)
        fit(model, tok, params, train, 3, lambda sc, names, r: T.loss_fn(sc, names, r["target"], 2.0))
    torch.save([p.detach().cpu() for p in params], out / f"adapter_{a.stage}.pt")
    if not pre:
        T.predict(model, tok, test, out / f"pred_{a.stage}.jsonl")
    done.write_text(json.dumps({**vars(a), "n_train": len(train), "n_test": len(test), "seconds": time.time() - t0, "layout": T.LAYOUT}))
    print("DONE", a.stage, len(train), len(test), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
