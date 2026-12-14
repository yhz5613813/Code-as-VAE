#!/bin/bash
# Finish the agent corpus: merge, split, card, test, persist.
# Safe to re-run; every step is idempotent.
set -u
PY=${PY:-python3}
DATA=${DATA:-./data/agent_data}
DEST=${DEST:-./data/agent_data}
cd "$(dirname "$0")"

echo "== merge"
$PY make_sft.py --merge-only 2>&1 | grep -v -i warn | tail -20
echo "== splits"
$PY make_splits.py --clips "$DATA/clips_used.json" --out "$DATA/splits.json" 2>&1 | tail -12
echo "== data card"
$PY data_card.py "$DATA" 2>&1 | tail -1
echo "== tests"
$PY test_agent_data.py "$DATA" 2>&1 | grep -v -i warn | tail -18
echo "== persist"
mkdir -p "$DEST/code" "$DEST/synth"
cp ladder.py proglat.py proglat_text.py reward.py make_sft.py make_synth_data.py \
   make_splits.py export_frames.py format_sft.py select_best.py data_card.py \
   test_agent_data.py ab_teacher.py demo_agent_loop.py bench2.py "$DEST/code/" 2>/dev/null
cp "$DATA"/DATA.md "$DATA"/splits.json "$DATA"/clips_used.json \
   "$DATA"/frames_manifest.jsonl "$DATA"/programs.jsonl "$DATA"/budget_pairs.jsonl "$DEST/" 2>/dev/null
cp "$DATA"/synth/programs.jsonl "$DEST/synth/" 2>/dev/null
if [ "${COPY_BINS:-1}" = "1" ]; then
  echo "-- copying program binaries (this can take a while)"
  ( cd "$DATA" && tar -cf - bin synth/bin ) | ( cd "$DEST" && tar -xf - ) 2>/dev/null
fi
du -sh "$DEST" 2>/dev/null
echo "== done"
