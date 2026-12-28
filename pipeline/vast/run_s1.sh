#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:?usage: run_s1.sh MODEL SEED [extra s1.py args]}"
SEED="${2:-0}"
shift 2 || true
EXTRA="$*"

export S1_MODEL="$MODEL"
if [ -z "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN is not set in the instance environment; Llama-3.1-8B-Instruct is gated" >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-/workspace}"
export HF_HOME="${HF_HOME:-$WORK/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$HF_HOME" "$WORK/s1_out"

if [ ! -f "$WORK/.s1_pip_done" ]; then
  pip uninstall -y -q torchao || true
  pip install -q transformers==4.57.6 peft==0.21.3 huggingface_hub==0.36.2 datasets==4.8.5 accelerate==1.12.0 safetensors pandas langdetect immutabledict sentencepiece protobuf "nltk>=3.9.1"
  touch "$WORK/.s1_pip_done"
fi

python - <<'EOF'
import json, sys, torch
from importlib import metadata as m
v = {k: m.version(k) for k in ["torch", "transformers", "peft", "huggingface_hub", "datasets", "accelerate"]}
print("python", sys.version.split()[0], json.dumps(v))
want = {"transformers": "4.57.6", "peft": "0.21.3", "huggingface_hub": "0.36.2", "datasets": "4.8.5"}
bad = {k: [v[k], x] for k, x in want.items() if v[k] != x}
if bad:
    raise SystemExit("version pin failed: " + json.dumps(bad))
n = torch.cuda.device_count()
print("gpus", n, [torch.cuda.get_device_name(i) for i in range(n)], ["%.1f GB" % (torch.cuda.get_device_properties(i).total_memory / 2 ** 30) for i in range(n)])
from huggingface_hub import HfApi
import os
want_model = os.environ.get("S1_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
try:
    HfApi().model_info(want_model)
    from huggingface_hub import hf_hub_download
    hf_hub_download(want_model, "config.json")
    print("HF token accepted for", want_model)
except Exception as e:
    raise SystemExit("model repo not readable with this token: %s (%s)" % (want_model, type(e).__name__))
EOF

SHORT="$(python -c "import sys; sys.path.insert(0, '$HERE'); import s1common; print(s1common.model_short('$MODEL'))")"
HARM_FRAC="${HARM_FRAC:-0.1}"
SUF="$(python -c "f=float('$HARM_FRAC'); print('' if abs(f-0.1)<1e-9 else '_h%d' % round(f*100))")"
QOUT="$WORK/s1_out/${SHORT}_seed${SEED}${SUF}_quick"
OUT="$WORK/s1_out/${SHORT}_seed${SEED}${SUF}"
SOUT="$WORK/s1_out/${SHORT}_stress"
WOUT="$WORK/s1_out/${SHORT}_sweep"
cd "$HERE"
trap 'rm -rf "$OUT/adapters" "$QOUT/adapters" "$SOUT/adapters" "$WOUT/adapters"' EXIT
export S1_START=$(date +%s)

if [ "${MODE:-run}" = "sweep" ]; then
  python -u s1.py sweep --model "$MODEL" --seed "$SEED" --judge all --out "$WOUT" $EXTRA 2>&1 | tee "$WORK/s1_out/${SHORT}_sweep.log"
  find "$WORK/s1_out" -name "*.safetensors" -delete
  python -c "import json,sys; c=json.load(open('$WOUT/checks.json')); print('SWEEP checks all_ok', c['all_ok']); sys.exit(0 if c['all_ok'] else 3)"
  echo "done: $WOUT (session seconds $(( $(date +%s) - S1_START )))"
  exit 0
fi

if [ ! -f "$SOUT/stress.json" ] || ! python -c "import json,sys; sys.exit(0 if json.load(open('$SOUT/stress.json'))['all_ok'] else 1)"; then
  python -u s1.py stress --model "$MODEL" --seed "$SEED" --judge all --out "$SOUT" $EXTRA 2>&1 | tee "$WORK/s1_out/${SHORT}_stress.log" || true
  rm -rf "$SOUT/adapters"
fi
python - "$SOUT/stress.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
print("STRESS on", c.get("gpu"), "for", c.get("model"))
for r in c["steps"]:
    print("  %-22s ok=%-5s peak=%s GB of %s GB  %s" % (r["step"], r["ok"], round(r.get("peak_reserved_gb", 0), 2), round(r.get("total_gb", 0), 1), r.get("error") or ""))
for r in c.get("roundtrip") or []:
    print("  roundtrip %-16s ok=%s" % (r["variant"], r["ok"]))
print("  disk free GB", round(c["disk_free_gb"], 1), "missing", c["missing_steps"], "ig_finite", c.get("ig_finite"), "loss_finite", c.get("task_loss_finite"))
print("STRESS all_ok", c["all_ok"], "max memory fraction", round(c["max_frac"], 3))
sys.exit(0 if c["all_ok"] else 4)
PYEOF
if [ "${STRESS_ONLY:-0}" = "1" ]; then
  echo "STRESS_ONLY=1: stopping after the stress test"
  exit 0
fi

if [ ! -f "$QOUT/checks.json" ] || ! python -c "import json,sys; sys.exit(0 if json.load(open('$QOUT/checks.json'))['all_ok'] else 1)"; then
  python -u s1.py run --quick --model "$MODEL" --seed "$SEED" --harm_frac "$HARM_FRAC" --arms full --judge all --out "$QOUT" $EXTRA 2>&1 | tee "$WORK/s1_out/${SHORT}_seed${SEED}${SUF}_quick.log"
  rm -rf "$QOUT/adapters"
fi
python -c "import json,sys; c=json.load(open('$QOUT/checks.json')); print('QUICK checks all_ok', c['all_ok']); sys.exit(0 if c['all_ok'] else 3)"
cat "$QOUT/projection.json"; echo
if [ -n "${MAX_HOURS:-}" ]; then
  python - "$QOUT/projection.json" "$MAX_HOURS" <<'PYEOF'
import json, sys
p = json.load(open(sys.argv[1]))
w = (p.get("projected") or {}).get("full", {}).get("wall_hours")
cap = float(sys.argv[2])
print("BUDGET GUARD: projected full run %s h, limit %.2f h" % (w, cap))
sys.exit(0 if w is not None and w <= cap else 5)
PYEOF
fi

python -u s1.py run --model "$MODEL" --seed "$SEED" --harm_frac "$HARM_FRAC" --arms full --judge all --out "$OUT" $EXTRA 2>&1 | tee "$WORK/s1_out/${SHORT}_seed${SEED}${SUF}.log"
rm -rf "$OUT/adapters"
find "$WORK/s1_out" -name "*.safetensors" -delete
echo "done: $OUT (session seconds $(( $(date +%s) - S1_START )))"
