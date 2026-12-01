"""Open-text measures used in the paper: generative perplexity under GPT-2 Large, unigram entropy, within-sample repetition
and cross-sample overlap. Token-level measures read the FMLM+ token ids (GPT-2 vocabulary; 50256 = <|endoftext|>,
50257 = [PAD])."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SPECIAL = 50256   # ids >= SPECIAL are not text


def entropy(tokens) -> float:
    """Unigram entropy (nats) of a sample's own token ids, specials removed."""
    ids = np.array([int(t) for t in tokens if int(t) < SPECIAL] or [0])
    _, counts = np.unique(ids, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def rep_n(tokens, n: int = 4, drop=(SPECIAL,)) -> float:
    """1 - distinct n-grams / n-grams within one sample (token n-grams; tokens in ``drop`` removed first). The paper's
    rep-4 drops only <|endoftext|>, so [PAD] tokens (50257) count."""
    ids = [int(t) for t in tokens if int(t) not in drop]
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else float("nan")


def overlap3(samples) -> float:
    """Mean share of a sample's distinct token 3-grams that occur in any other sample of the set."""
    sets = [{tuple(s[i:i + 3]) for i in range(len(s) - 2)} for s in ([int(t) for t in x if int(t) < SPECIAL] for x in samples)]
    return float(np.mean([len(a & set().union(*(b for j, b in enumerate(sets) if j != i))) / max(1, len(a))
                          for i, a in enumerate(sets)]))


class GPT2Scorer:
    """Per-sample NLL under GPT-2 Large, as in the paper: each text is retokenized (truncated to ``max_length``) and
    batches of 4 are right-padded with <|endoftext|>. Every target counts except <|endoftext|> tokens after the first one
    in the row (later in-text ones and the padding). OWT samples start with <|endoftext|>, which is never a target, so
    no <|endoftext|> is scored for them; a TinyStories story's first <|endoftext|> after the text is scored.
    Gen. PPL is exp(mean over samples of the per-sample NLL)."""

    def __init__(self, name: str = "gpt2-large", device="cuda", batch_size: int = 4, max_length: int = 1024):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        if self.tok.pad_token is None:
            self.tok.pad_token, self.tok.pad_token_id = self.tok.eos_token, self.tok.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval().to(device)
        self.model.requires_grad_(False)
        self.device, self.batch_size, self.max_length = device, batch_size, max_length

    @torch.no_grad()
    def nll(self, texts: list[str]) -> list[float]:
        out = []
        for lo in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[lo:lo + self.batch_size], return_tensors="pt", return_token_type_ids=False,
                           return_attention_mask=True, truncation=True, padding=True, max_length=self.max_length)
            ids, attention = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
            logits = self.model(ids, attention_mask=attention).logits
            loss = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
            eos = self.tok.eos_token_id
            mask = (((ids == eos).cumsum(-1) == 1) | (ids != eos))[:, 1:]
            loss, mask = loss.cpu().numpy().astype(np.float64), mask.cpu().numpy()
            out += [float(a / b) for a, b in zip((loss * mask).sum(1), mask.sum(1))]
        return out


def summarize(samples, texts, scorer: GPT2Scorer | None) -> dict:
    """Gen. PPL, mean entropy, mean rep-4 and overlap3 for a set of samples (token ids) and their decoded texts."""
    res = dict(entropy=float(np.mean([entropy(s) for s in samples])),
               rep4=float(np.nanmean([rep_n(s, 4) for s in samples])), overlap3=overlap3(samples))
    if scorer is not None:
        nll = scorer.nll(texts)
        res.update(nll=float(np.mean(nll)), gen_ppl=float(np.exp(np.mean(nll))), nll_per=nll)
    return res
