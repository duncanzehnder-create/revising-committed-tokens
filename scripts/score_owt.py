"""Score an OWT run (the output directory of scripts/owt.py): Gen. PPL under GPT-2 Large, unigram entropy, rep-4 and
overlap3 for each saved cycle. Prints a table and writes ``scores.json`` into the run directory.

    python scripts/score_owt.py runs/owt48
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from prr.metrics import GPT2Scorer, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="directory written by scripts/owt.py")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    run = Path(a.run)
    d = json.loads((run / "tokens.json").read_text())
    texts = json.loads((run / "texts.json").read_text())
    scorer = GPT2Scorer(device=a.device)
    res = {}
    print(f"{'set':8s} {'NFE':>6s} {'Gen.PPL':>8s} {'entropy':>8s} {'rep-4':>6s} {'overlap3':>8s}")
    for key, samples in d["tokens"].items():
        r = summarize(samples, texts[key], scorer)
        r["nfe"] = float(np.mean(d["nfe"][key]))
        res[key] = r
        print(f"{key:8s} {r['nfe']:6.0f} {r['gen_ppl']:8.2f} {r['entropy']:8.3f} {r['rep4']:6.3f} {r['overlap3']:8.3f}", flush=True)
    (run / "scores.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
