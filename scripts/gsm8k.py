"""GSM8K with the released TinyGSM checkpoint: a native 32x1 draft of a Python program per problem, then PRR, each
program scored by running it in a sandbox.

    python scripts/gsm8k.py --checkpoint checkpoints/tinygsm.ckpt --out runs/gsm8k

Defaults are the paper's: 256 test problems, 16 cycles, block 32, 18.75% of the draft's program reopened per cycle.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import prr  # noqa: E402
from prr import tasks  # noqa: E402
from prr.model import UPSTREAM  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", default=None, help="local copy of HuggingFaceTB/SmolLM-135M (default: the hub name)")
    ap.add_argument("--problems", type=int, default=256)
    ap.add_argument("--cycles", type=int, default=16)
    ap.add_argument("--save", default="2,4,8,16")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=6200001)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    save = sorted({int(x) for x in a.save.split(",") if x and int(x) <= a.cycles} | {0})
    model, tok = prr.load_model("tinygsm", a.checkpoint, tokenizer_path=a.tokenizer)
    sep = str(model.config.data.separator)
    problems = tasks.gsm8k_problems(tok, sep, UPSTREAM / "data" / "gsm8k_test.json", n=a.problems)
    specials, eos, pad = tasks.gsm8k_specials(tok), int(tok.eos_token_id), int(tok.pad_token_id)
    tokens = {f"PRR@{j}": [] for j in save}
    nfe = {f"PRR@{j}": [] for j in save}
    t0 = time.time()
    with torch.inference_mode(), prr.exact_attention():
        for b, lo in enumerate(range(0, len(problems), a.batch)):
            probs = problems[lo:lo + a.batch]
            ids = [p["id"] for p in probs]
            prompt, mask, plens = tasks.gsm8k_canvas(probs, pad, model.num_tokens, model.device)
            noise = prr.RowNoise(ids, a.seed, "u62-n32-d0", (len(ids), model.num_tokens, model.vocab_size), model.device, model.dtype)
            draft = prr.native_sample(model, prompt, mask, rounds=32, steps=1, noise=noise)
            loop = prr.PRR(model, draft, ids, prr.Keys(prefix="u62", seed=a.seed, batch=b),
                           prr.PRRConfig(block=32, resolve_steps=4, lam=a.lam, probe_every=2, probe_chunk=16),
                           budget=tasks.gsm8k_budget(draft.tokens, plens, eos, specials), specials=specials,
                           region=tasks.gsm8k_region(plens, eos, specials), draft_nfe=32)
            tokens["PRR@0"] += draft.tokens.tolist(); nfe["PRR@0"] += [32.0] * len(ids)
            for j in range(1, a.cycles + 1):
                loop.step()
                if j in save:
                    tokens[f"PRR@{j}"] += loop.state.tokens.tolist(); nfe[f"PRR@{j}"] += loop.nfe.tolist()
            print(f"problems {lo + len(ids)}/{len(problems)}  {time.time() - t0:.0f}s", flush=True)

    res = {}
    for key, rows in tokens.items():
        texts = tok.batch_decode(rows)
        scored = [tasks.gsm8k_score(t, p["gold"]) for t, p in zip(texts, problems)]
        res[key] = dict(accuracy=100 * float(np.mean([c for c, _ in scored])), nfe=float(np.mean(nfe[key])),
                        correct=[bool(c) for c, _ in scored], pred=[p for _, p in scored])
        print(f"{key:8s} NFE {res[key]['nfe']:5.1f}  accuracy {res[key]['accuracy']:.2f}%", flush=True)
    (out / "gsm8k.json").write_text(json.dumps(dict(ids=[p["id"] for p in problems], tokens=tokens, results=res)))


if __name__ == "__main__":
    main()
