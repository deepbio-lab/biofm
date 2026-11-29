"""Model backends.

Each backend lives behind an extra. The core never imports one at module scope,
so ``import biofm`` works on a machine with no torch.
"""

from biofm.backends.base import load_backend

__all__ = ["load_backend"]
