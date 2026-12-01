"""Canvas layouts and rules for the four domains in the paper.

| Task        | L     | Region the loop works on                          | Reopened per cycle             |
|-------------|-------|---------------------------------------------------|--------------------------------|
| OWT         | 1,024 | every position (specials never reopened)          | 192                            |
| GSM8K       | 512   | the program: prompt end to the first EOS          | 18.75% of the draft's program  |
| TinyStories | 128   | every generated (non-prompt) position             | 18.75% of the generated span   |
| Sudoku      | 180   | the 81 digit cells of the answer                  | 15                             |
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .rng import keyed

# ---------------------------------------------------------------- OpenWebText
OWT_SPECIALS = frozenset({50256, 50257})        # <|endoftext|>, [PAD]


def blank(n: int, length: int, device):
    """An unconditional canvas: no prompt."""
    prompt = torch.zeros((n, length), dtype=torch.long, device=device)
    return prompt, torch.zeros_like(prompt, dtype=torch.bool)


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


# ---------------------------------------------------------------- GSM8K with the TinyGSM checkpoint
def gsm8k_specials(tokenizer) -> frozenset:
    """Every special id (never reopened, never counted)."""
    return frozenset(int(i) for i in tokenizer.all_special_ids) | {int(tokenizer.pad_token_id), int(tokenizer.eos_token_id),
                                                                  int(tokenizer.bos_token_id)}


def gsm8k_problems(tokenizer, separator: str, json_path, n: int = 256, seed: int = 6200000, length: int = 512):
    """The paper's 256 GSM8K test problems: records whose prompt fits in half the canvas, minus a held-out set
    (record i is held out iff 977 i mod 1319 < 512), in the order of a seeded permutation. Each problem is
    ``dict(id, prompt_ids, prompt_len, gold)``; the prompt is [BOS] question separator."""
    from .model import _upstream_on_path
    _upstream_on_path()
    import gsm8k_test_data as G                     # upstream

    records = json.loads(Path(json_path).read_text())
    sep_ids = tokenizer(separator, add_special_tokens=False).input_ids
    kept = []
    for i, rec in enumerate(records):
        ids = [tokenizer.bos_token_id] + tokenizer(rec["prompt"].strip(), add_special_tokens=False).input_ids + list(sep_ids)
        if len(ids) <= length // 2:
            kept.append(dict(id=i, prompt_ids=[int(x) for x in ids], prompt_len=len(ids),
                             gold=G.parse_gold_numeric(rec["response_ground_truth"])))
    pool = [k for k in kept if (977 * k["id"]) % len(records) >= 512]
    perm = np.random.default_rng(seed).permutation(len(pool))
    return [pool[int(j)] for j in perm[:n]]


def gsm8k_canvas(problems, pad: int, length: int = 512, device="cpu"):
    """(prompt, prompt_mask, prompt_lens): prompt ids then [PAD]; positions before the prompt end are locked."""
    toks = np.full((len(problems), length), int(pad), dtype=np.int64)
    plens = np.array([int(p["prompt_len"]) for p in problems])
    for r, p in enumerate(problems):
        toks[r, :plens[r]] = p["prompt_ids"]
    prompt = torch.as_tensor(toks, device=device)
    mask = torch.arange(length, device=device)[None, :] < torch.as_tensor(plens, device=device)[:, None]
    return prompt, mask, plens


def program_end(seq, P: int, eos: int) -> int:
    """The first position >= P holding EOS (the scorer cuts the text there), else len(seq)."""
    for i in range(int(P), len(seq)):
        if seq[i] == eos:
            return i
    return len(seq)


def gsm8k_region(prompt_lens, eos: int, specials):
    """PRR's region for GSM8K: the program span (prompt end to the first EOS), non-special tokens only."""
    def region(seq, row):
        P = int(prompt_lens[row])
        return [i for i in range(P, program_end(seq, P, eos)) if seq[i] not in specials]
    return region


def gsm8k_budget(draft_tokens, prompt_lens, eos: int, specials, frac: float = 0.1875):
    """Reopened per cycle: 18.75% of the draft's program span, rounded half up, fixed per problem."""
    region = gsm8k_region(prompt_lens, eos, specials)
    return [round_half_up(frac * len(region(seq, r))) for r, seq in enumerate(draft_tokens.tolist())]


def gsm8k_score(text: str, gold, timeout_s: float = 5.0):
    """Run the generated program in a separate, resource-limited Python process and compare its answer with ``gold``
    (upstream ``utils_gsm8k.score_sample``). Returns (correct, predicted answer)."""
    from .sandbox import score
    return score(text, gold, timeout_s)


# ---------------------------------------------------------------- TinyStories
TS_SPECIALS = frozenset({50256, 50257})


def recon_mask(ids, length: int = 128, device="cpu"):
    """Reconstruction: the first and last token and a keyed random 63 of the 126 interior positions are given."""
    out = torch.zeros((len(ids), length), dtype=torch.bool)
    out[:, [0, length - 1]] = True
    for j, sid in enumerate(ids):
        rng = np.random.default_rng(keyed("u2-mask", int(sid)))
        out[j, torch.from_numpy(rng.permutation(length - 2)[:(length - 2) // 2] + 1)] = True
    return out.to(device)


def generated_region(prompt_mask):
    """PRR's region for TinyStories: every position outside the prompt (specials included in the probe)."""
    pm = prompt_mask.cpu().numpy()
    return lambda seq, row: [int(i) for i in np.flatnonzero(~pm[row])]


# ---------------------------------------------------------------- Sudoku (sudoku_hard checkpoint)
SUDOKU_PROMPT_LEN, SUDOKU_LEN, SUDOKU_SEP, SUDOKU_BOS = 91, 180, 10, 11
SUDOKU_DIGITS = [SUDOKU_PROMPT_LEN + o for o in range(89) if o % 10 != 9]      # the 81 answer cells


def sudoku_canvas(input_ids, device="cpu"):
    """(prompt, prompt_mask) from (B, 180) puzzle rows: the 91-token puzzle is locked, the answer is generated."""
    x = torch.as_tensor(np.asarray(input_ids, dtype=np.int64), device=device)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, :SUDOKU_PROMPT_LEN] = True
    return torch.where(mask, x, torch.zeros_like(x)), mask


def sudoku_region(seq, row):
    return list(SUDOKU_DIGITS)


def _grid(cells_with_seps):
    v = [int(t) for o, t in enumerate(cells_with_seps) if o % 10 != 9]
    return np.array(v).reshape(9, 9)


def sudoku_solved(tokens, input_ids) -> bool:
    """True iff the answer is well formed (separators in place, digits 1-9), is a valid Sudoku, and keeps every clue."""
    pred = np.asarray(tokens, dtype=np.int64)[SUDOKU_PROMPT_LEN:]
    for o, t in enumerate(pred):
        if (o % 10 == 9 and t != SUDOKU_SEP) or (o % 10 != 9 and not 1 <= t <= 9):
            return False
    g, clues = _grid(pred), _grid(np.asarray(input_ids, dtype=np.int64)[1:SUDOKU_PROMPT_LEN - 1])
    units = [g[i] for i in range(9)] + [g[:, i] for i in range(9)] + \
            [g[r:r + 3, c:c + 3].ravel() for r in range(0, 9, 3) for c in range(0, 9, 3)]
    return all(sorted(u.tolist()) == list(range(1, 10)) for u in units) and bool(np.all((clues == 0) | (clues == g)))
