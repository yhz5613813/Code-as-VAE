#!/bin/bash
# Finalize the agent corpus: rendered stage, cards, tests, and persistence as
# single tar files (many small files are very slow over NFS).
set -u
cd ./src
source ./.venv/bin/activate
DEST=./data/agent_data
MAIN=./data/agent_data
PARAM=./data/agent_data_param
REND=./data/agent_data_rendered
mkdir -p "$DEST"

echo "== rendered stage"
if [ ! -f "$REND/programs.jsonl" ]; then
  python prep_rendered.py --out "$REND" --per-family 100 2>&1 | tail -2
  python make_sft.py --clips "$REND/clips.json" --grid core12 --shuffle --workers 150 \
    --out "$REND" 2>&1 | grep -v -i warn | tail -6
  python export_frames.py --clips "$REND/clips.json" --out "$REND" --workers 60 2>&1 | tail -1
  python make_splits.py --clips "$REND/clips.json" --out "$REND/splits.json" 2>&1 | tail -4
fi

echo "== plan fidelity + cards"
python plan_fidelity.py --data "$MAIN" --n 400 --workers 40 2>&1 | grep -v -i warn | tail -12
for D in "$MAIN" "$PARAM" "$REND"; do
  [ -f "$D/programs.jsonl" ] || continue
  python data_card.py "$D" 2>&1 | tail -1
done

echo "== tests"
for D in "$MAIN" "$PARAM" "$REND"; do
  [ -f "$D/programs.jsonl" ] || continue
  echo "-- $D"
  python test_agent_data.py "$D" 2>&1 | grep -v -i warn | tail -4
done

echo "== sft files"
mkdir -p "$MAIN/sft"
python format_sft.py --stage synth --view inline --format llamafactory \
  --out "$MAIN/sft/stage1_synth_inline.jsonl" 2>&1 | tail -1
python format_sft.py --stage budget --view plan --format llamafactory --split train \
  --out "$MAIN/sft/stage3_real_plan_train.jsonl" 2>&1 | tail -1
python format_sft.py --stage budget --view plan --format llamafactory --split val \
  --out "$MAIN/sft/stage3_real_plan_val.jsonl" 2>&1 | tail -1
python format_sft.py --stage budget --view plan --format llamafactory --split ood_val \
  --out "$MAIN/sft/stage3_real_plan_oodval.jsonl" 2>&1 | tail -1
if [ -f "$REND/programs.jsonl" ]; then
  python format_sft.py --data "$REND" --stage budget --view plan --format llamafactory \
    --split train --out "$MAIN/sft/stage2_rendered_plan_train.jsonl" 2>&1 | tail -1
  python format_sft.py --data "$REND" --stage budget --view plan --format llamafactory \
    --split val --out "$MAIN/sft/stage2_rendered_plan_val.jsonl" 2>&1 | tail -1
fi

echo "== persist"
mkdir -p "$DEST/code" "$DEST/sft" "$DEST/param" "$DEST/rendered"
cp ladder.py proglat.py proglat_text.py plan.py reward.py make_sft.py make_synth_data.py \
   prep_rendered.py make_splits.py export_frames.py format_sft.py select_best.py \
   plan_fidelity.py plan_metrics.py data_card.py test_agent_data.py ab_teacher.py \
   demo_agent_loop.py bench2.py finish_agent_data.sh "$DEST/code/" 2>/dev/null
for D in "$MAIN" "$PARAM" "$REND"; do
  [ -f "$D/programs.jsonl" ] || continue
  name=$(basename "$D")
  sub=""
  [ "$D" = "$MAIN" ] && sub=""
  [ "$D" = "$PARAM" ] && sub="param/"
  [ "$D" = "$REND" ] && sub="rendered/"
  cp "$D"/DATA.md "$D"/splits.json "$D"/clips_used.json "$D"/programs.jsonl \
     "$D"/budget_pairs.jsonl "$D"/frames_manifest.jsonl "$D"/plan_fidelity.json \
     "$DEST/$sub" 2>/dev/null
  echo "-- tarring $name bin"
  ( cd "$D" && tar -cf - bin ) > "$DEST/${sub}bin.tar" 2>/dev/null
  ls -la "$DEST/${sub}bin.tar" | awk '{print $5, $9}'
done
cp "$MAIN"/sft/*.jsonl "$DEST/sft/" 2>/dev/null
cp "$MAIN"/synth/programs.jsonl "$DEST/synth/" 2>/dev/null
( cd "$MAIN/synth" && tar -cf - bin ) > "$DEST/synth/bin.tar" 2>/dev/null
du -sh "$DEST" 2>/dev/null
echo FINALIZE_DONE
