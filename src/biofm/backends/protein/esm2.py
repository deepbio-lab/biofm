"""ESM-2 backend.

Default protein backbone: MIT licensed, laptop-runnable, and by a wide margin
the most used protein language model, so results are comparable with the
existing literature.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from biofm.backends.base import validate_alphabet
from biofm.contract import Capabilities


class ESM2Backend:
    """Implements the biofm contract over a Hugging Face ESM-2 checkpoint."""

    def __init__(self, cap: Capabilities, device: str = "cpu", dtype: str = "float32"):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self._cap = cap
        self._torch = torch
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(cap.hf_repo)
        self._model = AutoModelForMaskedLM.from_pretrained(
            cap.hf_repo, dtype=getattr(torch, dtype)
        ).eval().to(device)

    def capabilities(self) -> Capabilities:
        return self._cap

    def process_data(self, sequences: Sequence[str]) -> dict:
        validate_alphabet(sequences, "protein")
        too_long = [i for i, s in enumerate(sequences) if len(s) > self._cap.max_context]
        if too_long:
            raise ValueError(
                f"sequences {too_long[:5]} exceed the {self._cap.max_context}-residue "
                f"context of {self._cap.name}"
            )
        return {"sequences": list(sequences)}

    def embed(self, batch: dict) -> np.ndarray:
        torch = self._torch
        out = []
        for seq in batch["sequences"]:
            enc = self._tokenizer(seq, return_tensors="pt").to(self._device)
            with torch.no_grad():
                hidden = self._model(**enc, output_hidden_states=True).hidden_states[-1]
            # drop BOS/EOS, then mean-pool over residues
            out.append(hidden[0, 1:-1].mean(0).float().cpu().numpy())
        return np.vstack(out).astype(np.float32)

    def score(self, batch: dict) -> np.ndarray:
        """Mean per-residue masked-LM log-likelihood of the wild-type sequence."""
        torch = self._torch
        out = []
        for seq in batch["sequences"]:
            enc = self._tokenizer(seq, return_tensors="pt").to(self._device)
            with torch.no_grad():
                logits = self._model(**enc).logits[0, 1:-1]
            logprobs = torch.log_softmax(logits, dim=-1)
            ids = enc["input_ids"][0, 1:-1]
            out.append(logprobs[torch.arange(len(ids)), ids].mean().item())
        return np.asarray(out, dtype=np.float32)
