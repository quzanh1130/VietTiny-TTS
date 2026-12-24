#!/usr/bin/env bash
# Synthesize every voice's text.jsonl under $ROOT (default datasets/vi_mv) with VieNeu v3 Turbo.
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-datasets/vi_mv}
python - <<'P' | while IFS=$'\t' read -r slug name; do [ -f "$ROOT/$slug/text.jsonl" ] || continue; python data/vi/generate_vieneu.py --text "$ROOT/$slug/text.jsonl" --out-dir "$ROOT/$slug" --voice "$name" --batch 32 --max-vram-gb 4.5 < /dev/null; echo "done $slug" >> "$ROOT/gen.done"; done
import sys; sys.path.insert(0, "data/vi")
from voices import VOICES
print("\n".join(f"{s}\t{n}" for _, s, n, _ in VOICES))
P
