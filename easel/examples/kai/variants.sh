#!/bin/bash
# build a ratio-system variant: variants.sh NAME 'JSON'
cd /private/tmp/claude-501/kai; PY=<TOOLS_DIR>/.venv/bin/python
export KAI_RS="$2"
$PY gen_kai3.py > v_a.jsonl && $PY gen_paint3.py > v_b.jsonl && cat v_a.jsonl v_b.jsonl bg_present.jsonl > $1.jsonl
rm -rf $1.easel && ./ez new $1 --w 320 --h 420 --ppu 2 --seed 31 >/dev/null && ./ez batch $1 $1.jsonl --no-preview | grep -E '"result"|"detail": "op' | head -3
./ez export $1 png --scale 2 --out $1@2x.png >/dev/null 2>&1
./ez look $1 construction --side 1000 --out $1_cons.png >/dev/null 2>&1
