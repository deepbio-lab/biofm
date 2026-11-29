"""LoRA post-training.

Stage 4. Measured on 14 CPU cores: ESM-2 150M at r=8 over query and value
projections trains 1,025,922 of 149,166,045 parameters (0.688%) at 1.78 s per
step with batch 8 and 291-residue sequences -- about three hours for 5,000
sequences over 10 epochs, with no GPU.

Not yet wired to the CLI. The quote-approve-poll gate lands with it, so that a
run which costs money cannot start without an explicit decision.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LoRAConfig:
    """Defaults chosen to be cheap and legible, not optimal."""

    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("query", "value")
    learning_rate: float = 1e-4
    batch_size: int = 8
    epochs: int = 1
    seed: int = 42

    def estimate_seconds(self, n_sequences: int, sec_per_step: float = 1.78) -> float:
        """Rough CPU wall-clock estimate from the measured 150M step time."""
        steps = (n_sequences / self.batch_size) * self.epochs
        return steps * sec_per_step


def finetune(*args: object, **kwargs: object):
    raise NotImplementedError(
        "LoRA post-training lands in Stage 4, together with the "
        "quote -> approve -> poll -> download gate. See docs/architecture.md."
    )
