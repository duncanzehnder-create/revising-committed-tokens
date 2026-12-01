# Revising Committed Tokens: Inference-Time Scaling for Flow Map Language Models

Code for **PRR (Probe-Reopen-Resolve)**, an inference-time revision loop for flow-map language models (FMLM+).

FMLM+ writes a sequence in a few rounds and commits tokens permanently, so an early mistake stays. PRR starts from a
finished FMLM+ draft and runs cycles. Each cycle:

1. **Probe.** Score every committed token by how surprised the model is to see it when its block is hidden.
2. **Reopen.** Add a repetition term and pick the highest-scoring positions.
3. **Resolve.** Regenerate those positions jointly in a few flow steps, with the rest of the text held fixed.

More cycles keep improving the text, so revision compute becomes an extra scaling axis beyond the native sampler. On
OpenWebText, generative perplexity falls from 65.6 for the draft to 19.8 at 256 function evaluations and 14.2 at 512 (48 samples),
and to 10.6 at 4,096 on the 8 samples used to tune the method, at slightly higher entropy than the draft's.

## Setup

```bash
git clone --recursive https://github.com/duncanzehnder-create/revising-committed-tokens.git
cd revising-committed-tokens
pip install -r requirements.txt   # the upstream FMLM+ requirements (Python >= 3.11)
pip install -e .                  # the prr package (editable: it finds third_party/ next to it)
```

The upstream code also needs flash-attn, installed separately for your GPU (see the upstream requirements file; on AMD
GPUs, flash-attn's Triton backend is enabled with `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`). The first run downloads the
GPT-2 and SmolLM-135M tokenizers and, for scoring, GPT-2 Large (about 3 GB) from the Hugging Face hub.

`third_party/posterior-refinement` is the FMLM+ code of Agarwal et al. (Apache-2.0). It is pinned as a git submodule and
used unchanged.

**Checkpoints.** The released FMLM+ checkpoints (`owt.ckpt`, `tinygsm.ckpt`, `tinystories.ckpt`, `sudoku_hard.ckpt`) are
linked from the [posterior-refinement README](https://github.com/MananAg007/posterior-refinement). Download them into
`checkpoints/`. They are PyTorch pickles: load only files from that source.

## Using it

```python
import torch, prr
from prr.tasks import OWT_SPECIALS, blank

model, tok = prr.load_model("owt", "checkpoints/owt.ckpt")
ids = [0, 1, 2, 3]                                   # one id per sample; it keys the sample's noise
with torch.inference_mode(), prr.exact_attention():
    prompt, mask = blank(len(ids), 1024, model.device)
    noise = prr.RowNoise(ids, seed=0, phase="draft", shape=(len(ids), 1024, model.vocab_size), device=model.device)
    draft = prr.native_sample(model, prompt, mask, rounds=4, steps=32, noise=noise, trim=True)
    loop = prr.PRR(model, draft, ids, prr.Keys(prefix="prr", seed=0), prr.PRRConfig(trim=True),
                   budget=[192] * len(ids), specials=OWT_SPECIALS, draft_nfe=128)
    loop.run(48)                                     # 48 cycles: 128 + 8 x 48 = 512 calls per sample
print(tok.decode(loop.state.tokens[0]))
```

`prr.exact_attention()` runs attention in FP32 with the model's logit softcap. Some flash-attention builds silently
ignore the softcap, and every result in the paper used this attention.

## Reproducing the paper

Each script writes its tokens (and, except `owt.py`, prints and saves its scores) to `--out`; `score_owt.py` scores an
OWT run in place.

| Domain | Command | Paper |
|---|---|---|
| OpenWebText, 48 samples | `python scripts/owt.py --checkpoint checkpoints/owt.ckpt --ids 5600000:5600048 --prefix u54 --out runs/owt48`, then `python scripts/score_owt.py runs/owt48` | Gen. PPL 19.8 at 256 calls and 14.2 at 512; entropy 5.28 |
| OpenWebText, 8 samples, long runs | `python scripts/owt.py --checkpoint checkpoints/owt.ckpt --cycles 496 --save 112,496 --out runs/owt8` | 13.3 at 1,024 calls, 10.6 at 4,096 |
| GSM8K (TinyGSM model) | `python scripts/gsm8k.py --checkpoint checkpoints/tinygsm.ckpt --out runs/gsm8k` (add `--lam 0` for the run without the repetition term) | draft 24.2%; after 16 cycles 23.4%, against 18.4% without the term |
| TinyStories | `python scripts/tinystories.py --checkpoint checkpoints/tinystories.ckpt --task recon --out runs/ts` (also `--task uncond`, `--task prefix`) | reconstruction 69.5% at 224 calls; unconditional Gen. PPL 7.51 → 6.83 |
| Sudoku | `python scripts/sudoku.py --checkpoint checkpoints/sudoku_hard.ckpt --rounds 64 --out runs/sudoku` | 86.3% solved from a 64×1 draft (native 64×1: 84.8%) |

**Exactness.** With their default arguments, the scripts use the same keyed random numbers as the paper's runs. Their
key labels (for example `u28-noise`, `u62`, `pdp-sudoku`) are fixed names from those runs; they are hashed into the
seeds, so renaming them changes the samples. On the same software and hardware (ROCm PyTorch on an AMD gfx1151 GPU) the
scripts reproduce the paper's tokens exactly, except the TinyStories drafts, whose noise the paper drew on the CPU.
Elsewhere, floating-point differences flip near-tied argmaxes and the samples differ, but the statistics should match
within sampling error. Keep `--batch` at its default to reproduce: the probe noise and block tie-break are keyed by the
batch index and each sample's row in its batch.

**Memory.** The defaults were run on a GPU with 96 GB of memory. The largest tensors have shape batch × length ×
vocabulary in FP32: about 0.8 GB for OWT (batch 4) and 3.2 GB for GSM8K (batch 32), several of them at once. A smaller
`--batch` fits a smaller GPU but changes the samples, as above.

## How it works

| File | What it does |
|---|---|
| `prr/sampler.py` | The native FMLM+ sampler: R rounds of K flow steps with fresh noise; confidence-threshold and quota commits |
| `prr/loop.py` | PRR: block probe in commit order, the score u + λ(1 + log n), top-m selection, joint re-solve in K_r flow steps, first-step rescoring between probes |
| `prr/model.py` | Checkpoint loading through the upstream code; FP32 reference attention; TRIM (outputs computed only where read) |
| `prr/rng.py` | Keyed noise: sampler and re-solve noise per (label, seed, sample id, phase, round); probe noise per (prefix, seed, batch, cycle) and tie-breaks per (prefix, seed, batch, cycle, row) |
| `prr/tasks.py` | Canvas layouts and rules for OpenWebText, GSM8K, TinyStories and Sudoku |
| `prr/metrics.py` | GPT-2 Large generative perplexity, unigram entropy, rep-4 and overlap |
| `prr/sandbox.py` | Runs each generated GSM8K program in a separate, resource-limited process without network access where the system allows it. It guards against runaway programs, not adversarial code |

**Settings used in the paper:**

| | OWT | GSM8K | TinyStories | Sudoku |
|---|---|---|---|---|
| Draft | 4×32 (trimmed) | 32×1 | 32×1 | R×1 |
| Block b | 128 | 32 | 16 | 11 |
| Reopened per cycle | 192 | 18.75% of the draft's program | 18.75% of the generated span | 15 |
| Re-solve steps K_r | 4 | 4 | 4 | 4 |
| λ | 1 | 1 | 1 | 0 |
| Probe | odd cycles | odd cycles | odd cycles | every cycle |

## Data

- `data/sudoku_hard_512.npz`: 512 hard puzzles (30 clues, unique solutions), generated for the paper. Puzzles only.
- `data/tinystories_recon.npz`, `data/tinystories_prefix.npz`: token ids of TinyStories validation passages
  (TinyStories, Eldan & Li 2023, CDLA-Sharing-1.0).
- GSM8K test problems are read from the upstream repository (`third_party/posterior-refinement/data/gsm8k_test.json`).

## Citation

```bibtex
@misc{zehnder2026revising,
  title  = {Revising Committed Tokens: Inference-Time Scaling for Flow Map Language Models},
  author = {Zehnder, Duncan},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Apache-2.0. The FMLM+ code in `third_party/posterior-refinement` is Apache-2.0 (Agarwal et al.). TinyStories data is
CDLA-Sharing-1.0.
