"""Unconditional OpenWebText: a native 4x32 FMLM+ draft, then PRR, saving tokens and texts at the chosen cycles.

    python scripts/owt.py --checkpoint checkpoints/owt.ckpt --ids 2840000:2840008 --cycles 48 --out runs/owt_bench

The paper's sets: 8 tuning samples ``--ids 2840000:2840008 --prefix u28c``; 48 samples ``--ids 5600000:5600048 --prefix u54``;
256 samples ``--ids 6500000:6500256 --prefix u65``. Score with ``scripts/score_owt.py``.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

import prr  # noqa: E402
from prr.tasks import OWT_SPECIALS, blank  # noqa: E402


def parse_ids(s):
    lo, hi = s.split(":")
    return list(range(int(lo), int(hi)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--ids", default="2840000:2840008", help="sample ids lo:hi; each id keys its own noise")
    ap.add_argument("--prefix", default="u28c", help="key prefix for the probe, tie-break and re-solve noise")
    ap.add_argument("--seed", type=int, default=261102803)
    ap.add_argument("--cycles", type=int, default=48)
    ap.add_argument("--save", default="8,16,24,32,48", help="cycles at which tokens are saved (the draft is always saved)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--no-trim", action="store_true", help="untrimmed draft and loop (slower; tokens differ slightly)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ids, save = parse_ids(a.ids), sorted({int(x) for x in a.save.split(",") if x and int(x) <= a.cycles} | {0})
    model, tok = prr.load_model("owt", a.checkpoint)
    trim, L, V = not a.no_trim, model.num_tokens, model.vocab_size
    tokens = {f"PRR@{j}": [] for j in save}
    nfe = {f"PRR@{j}": [] for j in save}
    t0 = time.time()
    with torch.inference_mode(), prr.exact_attention():
        for lo in range(0, len(ids), a.batch):
            fam = ids[lo:lo + a.batch]
            prompt, mask = blank(len(fam), L, model.device)
            noise = prr.RowNoise(fam, a.seed, f"{a.prefix}-4x32", (len(fam), L, V), model.device, model.dtype)
            draft = prr.native_sample(model, prompt, mask, rounds=4, steps=32, noise=noise, trim=trim)
            loop = prr.PRR(model, draft, fam, prr.Keys(prefix=a.prefix, seed=a.seed),
                           prr.PRRConfig(block=128, resolve_steps=4, lam=a.lam, probe_every=2, probe_chunk=8, trim=trim),
                           budget=[192] * len(fam), specials=OWT_SPECIALS, draft_nfe=128)
            tokens["PRR@0"] += draft.tokens.tolist(); nfe["PRR@0"] += [128.0] * len(fam)
            for j in range(1, a.cycles + 1):
                loop.step()
                if j in save:
                    tokens[f"PRR@{j}"] += loop.state.tokens.tolist(); nfe[f"PRR@{j}"] += loop.nfe.tolist()
            print(f"samples {lo + len(fam)}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    texts = {k: [tok.decode(s) for s in v] for k, v in tokens.items()}
    (out / "tokens.json").write_text(json.dumps(dict(ids=ids, tokens=tokens, nfe=nfe)))
    (out / "texts.json").write_text(json.dumps(texts, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
