"""TinyStories (L = 128) with the released checkpoint: a native 32x1 draft, then PRR.

    python scripts/tinystories.py --checkpoint checkpoints/tinystories.ckpt --task recon --out runs/ts_recon
    python scripts/tinystories.py --checkpoint checkpoints/tinystories.ckpt --task uncond --out runs/ts_uncond

Tasks (the paper's):
- recon: 128 validation passages ([BOS] + 126 tokens + [EOS]); the first and last token and 63 keyed interior positions
  are given, the other 63 are generated. Scored by the share of generated positions equal to the passage.
- prefix: the first 16 tokens of 96 validation passages are given; 112 positions are generated.
- uncond: 96 samples from noise.
prefix and uncond are scored by GPT-2 Large NLL of the story text (cut at the first end-of-text) and unigram entropy.
(The paper's TinyStories drafts drew their noise on the CPU, so the drafts here differ from the paper's; the loop and
its settings are the same.)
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
from prr.metrics import GPT2Scorer, entropy  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
TASKS = {"recon": dict(seeds=[261018301, 261018302], n=128), "prefix": dict(seeds=[261018501], n=96),
         "uncond": dict(seeds=[261018501], n=96)}


def task_data(task, device):
    """(prompt, prompt_mask, reference or None, ids) for all samples of a task."""
    L = 128
    if task == "recon":
        d = np.load(DATA / "tinystories_recon.npz")
        ref = torch.as_tensor(d["tokens"], device=device); ids = [int(i) for i in d["ids"]]
        mask = tasks.recon_mask(ids, L, device)
        return torch.where(mask, ref, torch.zeros_like(ref)), mask, ref, ids
    n = TASKS[task]["n"]
    prompt = torch.zeros((n, L), dtype=torch.long, device=device)
    mask = torch.zeros_like(prompt, dtype=torch.bool)
    if task == "prefix":
        d = np.load(DATA / "tinystories_prefix.npz")
        prompt[:, :16] = torch.as_tensor(d["prefix"], device=device); mask[:, :16] = True
        return prompt, mask, None, [100000 + f for f in range(n)]
    return prompt, mask, None, list(range(n))


def cut(seq, specials=tasks.TS_SPECIALS):
    """Skip a leading special, then stop at the next one."""
    s = list(seq)[1:] if seq and seq[0] in specials else list(seq)
    for i, t in enumerate(s):
        if t in specials:
            return s[:i]
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--cycles", type=int, default=32)
    ap.add_argument("--save", default="2,4,8,12,16,24,32")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    save = sorted({int(x) for x in a.save.split(",") if x and int(x) <= a.cycles} | {0})
    model, tok = prr.load_model("tinystories", a.checkpoint)
    L, V, dev = model.num_tokens, model.vocab_size, model.device
    prompt_all, mask_all, ref_all, ids_all = task_data(a.task, dev)
    res = {}
    for seed in TASKS[a.task]["seeds"]:
        tokens = {f"PRR@{j}": [] for j in save}
        nfe = {f"PRR@{j}": [] for j in save}
        t0 = time.time()
        with torch.inference_mode(), prr.exact_attention():
            for b, lo in enumerate(range(0, len(ids_all), a.batch)):
                ids, prompt, mask = ids_all[lo:lo + a.batch], prompt_all[lo:lo + a.batch], mask_all[lo:lo + a.batch]
                noise = prr.RowNoise(ids, seed, "u2-draft", (len(ids), L, V), dev, model.dtype)
                draft = prr.native_sample(model, prompt, mask, 32, 1, noise)
                G = int((~mask[0]).sum())
                loop = prr.PRR(model, draft, ids, prr.Keys(prefix="u66", seed=seed, batch=b),
                               prr.PRRConfig(block=16, resolve_steps=4, lam=a.lam, probe_every=2, probe_chunk=8),
                               budget=[tasks.round_half_up(0.1875 * G)] * len(ids), specials=tasks.TS_SPECIALS,
                               region=tasks.generated_region(mask), draft_nfe=32)
                tokens["PRR@0"] += draft.tokens.tolist(); nfe["PRR@0"] += [32.0] * len(ids)
                for j in range(1, a.cycles + 1):
                    loop.step()
                    if j in save:
                        tokens[f"PRR@{j}"] += loop.state.tokens.tolist(); nfe[f"PRR@{j}"] += loop.nfe.tolist()
                print(f"seed {seed}: samples {lo + len(ids)}/{len(ids_all)}  {time.time() - t0:.0f}s", flush=True)
        res[seed] = dict(tokens=tokens, nfe={k: float(np.mean(v)) for k, v in nfe.items()})

    summary = {}
    if a.task == "recon":
        gen = ~mask_all.cpu().numpy()
        ref = ref_all.cpu().numpy()
        for key in res[TASKS[a.task]["seeds"][0]]["tokens"]:
            acc = np.mean([[(np.array(t)[g] == r[g]).mean() for t, g, r in zip(res[s]["tokens"][key], gen, ref)]
                           for s in res], axis=0)
            summary[key] = dict(accuracy=100 * float(acc.mean()), nfe=res[TASKS[a.task]["seeds"][0]]["nfe"][key])
            print(f"{key:8s} NFE {summary[key]['nfe']:6.1f}  reconstruction {summary[key]['accuracy']:.2f}%")
    else:
        scorer = GPT2Scorer(max_length=128)
        r0 = res[TASKS[a.task]["seeds"][0]]
        for key, rows in r0["tokens"].items():
            texts = [tok.decode(cut(s)) for s in rows]
            nonempty = [i for i, t in enumerate(texts) if t]
            nll = np.full(len(texts), 10.0)                 # an empty story scores 10 nats
            nll[nonempty] = scorer.nll([texts[i] for i in nonempty])
            summary[key] = dict(gen_ppl=float(np.exp(nll.mean())), entropy=float(np.mean([entropy(s) for s in rows])),
                                nfe=r0["nfe"][key])
            print(f"{key:8s} NFE {summary[key]['nfe']:6.1f}  Gen.PPL {summary[key]['gen_ppl']:.2f}  entropy {summary[key]['entropy']:.3f}")
    (out / f"{a.task}.json").write_text(json.dumps(dict(runs={str(k): v for k, v in res.items()}, summary=summary)))


if __name__ == "__main__":
    main()
