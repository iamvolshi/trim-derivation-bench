"""Run the LM mini-benchmark: derived vs dense, held-out perplexity.

Width 512, 2 blocks, 4 heads, tied embeddings, WikiText-103 with
the GPT-2 tokenizer, 131,072 training tokens (the ladder budget),
held-out perplexity on 20,480 validation-split tokens. Writes
lm-results.json. Requires requirements-lm.txt (torch, tokenizers,
huggingface_hub). CPU runtime is minutes, stated in the output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pointer_table.lm_bench import run_lm_bench

RESULTS = Path(__file__).resolve().parent / "lm-results.json"


def main() -> int:
    result = run_lm_bench(width=512, steps=128, seed=11)
    RESULTS.write_text(json.dumps(result, indent=2))
    d, v = result["dense"], result["derived"]
    print()
    print("=" * 62)
    print("LM MINI-BENCHMARK / width 512 / 131,072 tokens / WikiText-103")
    print("=" * 62)
    print(f"dense    held-out ppl {d['heldout']['perplexity']:.2f} "
          f"(loss {d['heldout']['val_loss']:.5f}), "
          f"{d['bundle']['float32_bytes']:,} bytes fp32, "
          f"{d['inference']['tokens_per_sec']:.0f} tok/s")
    print(f"derived  held-out ppl {v['heldout']['perplexity']:.2f} "
          f"(loss {v['heldout']['val_loss']:.5f}), "
          f"{v['bundle']['bundle_bytes']:,} bytes with record "
          f"({v['bundle']['rank_bytes']:,} ranks only)")
    print(f"gain     {result['gain_bundle_pct']:.2f}% smaller with record, "
          f"{result['gain_ranks_only_pct']:.2f}% ranks only")
    print(f"held-out gap (derived - dense): "
          f"{result['heldout_loss_gap_derived_minus_dense']:+.5f} loss")
    print(f"derived inference: render-per-forward "
          f"{v['inference_render_per_forward']['tokens_per_sec']:.0f} tok/s, "
          f"render-once {v['inference_render_once']['tokens_per_sec']:.0f} tok/s "
          f"(max logit diff {v['render_once_max_logit_diff']:.2e})")
    print(f"train time: dense {d['train_seconds']:.0f}s, "
          f"derived {v['train_seconds']:.0f}s (CPU, "
          f"{result['config']['torch_threads']} threads)")
    print(f"wrote {RESULTS.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
