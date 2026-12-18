#!/usr/bin/env python3
"""Quick sanity check of the VRAM estimate for a GGUF model.

Usage:
    python3 verify_estimate.py <model.gguf> [--ctx N] [--actual-cache-gb X]

Prints the KV cache type table, the VBR+VBR estimate for the model, and
back-solves the VBR bytes-per-value that would match an observed cache size.
"""

import sys
from pathlib import Path

# Repo-Wurzel in den Pfad, damit Paket-Imports funktionieren,
# wenn das Skript direkt ausgefuehrt wird.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sys

from engines.gguf_utils import get_model_info, estimate_vram, KV_CACHE_TYPE_SIZES


def main() -> None:
    args = sys.argv[1:]
    if not args:
        sys.exit("usage: verify_estimate.py <model.gguf> [--ctx N] [--actual-cache-gb X]")
    model = args[0]

    ctx = int(args[args.index("--ctx") + 1]) if "--ctx" in args else 262144
    actual_cache_gb = (
        float(args[args.index("--actual-cache-gb") + 1])
        if "--actual-cache-gb" in args
        else 24.0
    )

    info = get_model_info(model)

    print("KV_CACHE_TYPE_SIZES:")
    for k, v in sorted(KV_CACHE_TYPE_SIZES.items()):
        print(f"  {k}: {v} B/v")
    print()

    vram = estimate_vram(
        model_info=info, ngl=-1, ctx_size=ctx, np_slots=1,
        cache_type_k="vbr", cache_type_v="vbr",
    )
    print(f"VBR+VBR estimate: {vram['total_vram_mb'] / 1024:.1f} GB")
    print(f"  model:  {vram['model_vram_mb'] / 1024:.1f} GB")
    print(f"  cache:  {vram['cache_vram_mb'] / 1024:.1f} GB")
    print(f"  overhead: {vram['overhead_mb'] / 1024:.1f} GB")
    print()

    # Back-solve: scale the default VBR bytes-per-value so the estimated
    # cache matches the observed one (cache scales linearly with B/v).
    vbr_default = KV_CACHE_TYPE_SIZES.get("vbr")
    cache_est_gb = vram["cache_vram_mb"] / 1024
    if vbr_default and cache_est_gb > 0:
        scale = actual_cache_gb / cache_est_gb
        print(f"Observed cache {actual_cache_gb:.1f} GB vs estimate {cache_est_gb:.1f} GB")
        print(f"  -> VBR ~{vbr_default * scale:.2f} B/v would match (default {vbr_default})")


if __name__ == "__main__":
    main()