"""Sudoku with the released sudoku_hard checkpoint: a native Rx1 draft of each grid, then PRR on the 81 digit cells.

    python scripts/sudoku.py --checkpoint checkpoints/sudoku_hard.ckpt --rounds 4 --out runs/sudoku_r4

Defaults are the paper's: 512 hard puzzles (30 clues, unique solution; data/sudoku_hard_512.npz), block 11, 15 cells
reopened per cycle, a probe every cycle, no count term (lam = 0), 16 cycles.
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

DATA = Path(__file__).resolve().parents[1] / "data" / "sudoku_hard_512.npz"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--rounds", type=int, default=4, help="rounds of the native Rx1 draft")
    ap.add_argument("--cycles", type=int, default=16)
    ap.add_argument("--save", default="1,2,4,8,12,16")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=3012010003)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    save = sorted({int(x) for x in a.save.split(",") if x and int(x) <= a.cycles} | {0})
    d = np.load(DATA)
    puzzles, ids_all = d["input_ids"], [int(i) for i in d["example_id"]]
    model, _ = prr.load_model("sudoku", a.checkpoint)
    L, V, dev = model.num_tokens, model.vocab_size, model.device
    tokens = {f"PRR@{j}": [] for j in save}
    nfe = {f"PRR@{j}": [] for j in save}
    t0 = time.time()
    with torch.inference_mode(), prr.exact_attention():
        for lo in range(0, len(ids_all), a.batch):
            ids = ids_all[lo:lo + a.batch]
            prompt, mask = tasks.sudoku_canvas(puzzles[lo:lo + a.batch], dev)
            noise = prr.RowNoise(ids, a.seed, f"pdp-sudoku-native-{a.rounds}x1", (len(ids), L, V), dev, model.dtype,
                                 label="u30-noise")
            draft = prr.native_sample(model, prompt, mask, rounds=a.rounds, steps=1, noise=noise)
            keys = prr.Keys(prefix="pdp-sudoku", seed=a.seed, noise_label="u30-noise", resolve_template="{prefix}-re-{j}")
            loop = prr.PRR(model, draft, ids, keys,
                           prr.PRRConfig(block=11, resolve_steps=4, lam=0.0, probe_every=1, probe_chunk=256),
                           budget=[15] * len(ids), specials=(), region=tasks.sudoku_region, draft_nfe=a.rounds)
            tokens["PRR@0"] += draft.tokens.tolist(); nfe["PRR@0"] += [float(a.rounds)] * len(ids)
            for j in range(1, a.cycles + 1):
                loop.step()
                if j in save:
                    tokens[f"PRR@{j}"] += loop.state.tokens.tolist(); nfe[f"PRR@{j}"] += loop.nfe.tolist()
            print(f"puzzles {lo + len(ids)}/{len(ids_all)}  {time.time() - t0:.0f}s", flush=True)
    res = {}
    for key, rows in tokens.items():
        solved = [tasks.sudoku_solved(t, x) for t, x in zip(rows, puzzles)]
        res[key] = dict(solved=100 * float(np.mean(solved)), nfe=float(np.mean(nfe[key])))
        print(f"{key:8s} NFE {res[key]['nfe']:5.0f}  solved {res[key]['solved']:.1f}%")
    (out / "sudoku.json").write_text(json.dumps(dict(ids=ids_all, tokens=tokens, results=res)))


if __name__ == "__main__":
    main()
