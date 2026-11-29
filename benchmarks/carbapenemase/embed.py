"""Step 2 -- embed the dataset with ESM-2 at two sizes, on CPU.

Measured on 14 CPU cores with no GPU: 150M took 717 s, 650M took 2,015 s for
4,502 sequences.

    python embed.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from biofm.backends.protein.esm2 import ESM2Backend  # noqa: E402
from biofm.contract import Capabilities  # noqa: E402
from biofm.seqio.fasta import read_fasta  # noqa: E402

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data")
MODELS = {"150M": "facebook/esm2_t30_150M_UR50D",
          "650M": "facebook/esm2_t33_650M_UR50D"}


def main() -> None:
    import torch
    torch.set_num_threads(os.cpu_count() or 4)

    recs = read_fasta(os.path.join(DATA, "blactamase.fasta"))
    ids, seqs = list(recs), [recs[i] for i in recs]
    print(f"{len(ids)} sequences")

    for tag, repo in MODELS.items():
        out = os.path.join(DATA, f"emb_{tag}.npz")
        if os.path.exists(out):
            print("skip", tag)
            continue
        cap = Capabilities(name=f"esm2-{tag}", modality="protein", hf_repo=repo,
                           params_m=0, licence="MIT", vram_floor_gib=None,
                           cpu_runnable=True, max_context=1024, extra="protein")
        backend = ESM2Backend(cap, device="cpu")
        t0, chunks = time.time(), []
        for k in range(0, len(seqs), 250):
            chunks.append(backend.embed(backend.process_data(seqs[k:k + 250])))
            print(f"  {tag} {min(k + 250, len(seqs))}/{len(seqs)} "
                  f"{time.time() - t0:.0f}s", flush=True)
        emb = np.vstack(chunks)
        np.savez_compressed(out, ids=np.array(ids), embeddings=emb)
        print(f"{tag}: {emb.shape} in {time.time() - t0:.0f}s")
        del backend


if __name__ == "__main__":
    main()
