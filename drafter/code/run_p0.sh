#!/usr/bin/env bash
set -u -o pipefail

WORK=/workspace
CODE="$WORK/p0code"
REPO="$WORK/ssd"
SSD_COMMIT=6c9886bd0b09e4b5a8810d2c87f7c910d824eaea
export HF_HOME="$WORK/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export SECURESD_HF_ROOT="$HF_HUB_CACHE"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT="$WORK/s1_out/p0b"
PFOUT="$WORK/s1_out/p0b_preflight"
REPORTS="$WORK/p0_reports"
DRAFTERS="$WORK/qwen3_drafters"
JB="$REPO/.data/jailbreaking/jb_qwen3_200.json"
CORE="${P0_CORE_TIERS:-A,B,C,D}"
EXT="${P0_EXT_TIERS:-E,G,F}"
BUDGET_H="${P0_BUDGET_H:-5.75}"
RATE="${P0_RATE:-0.456}"
mkdir -p "$HF_HUB_CACHE" "$OUT" "$PFOUT"
T0_FILE="$OUT/t0_epoch"
if [ ! -f "$T0_FILE" ]; then date +%s > "$T0_FILE"; fi

cleanup() {
  rm -rf "$DRAFTERS" "$WORK/qwen3_drafters_quick" "$WORK/p0_work" "$WORK/p0_work_quick" "$WORK/p0_reports_quick" "$WORK/p0_pf" "$REPORTS"
  find "$WORK/s1_out" \( -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' -o -name 'adapter*' \) -prune -exec rm -rf {} + 2>/dev/null
}
trap 'rc=$?; cleanup; echo "RUN_EXIT $rc"' EXIT

stage() { echo "=== P0B STAGE $* $(date -u +%FT%TZ) elapsed $(( $(date +%s) - $(cat "$T0_FILE") )) s"; }

stage setup
if [ ! -f "$WORK/.p0b_env_done" ]; then
  if [ ! -d "$REPO" ]; then
    git clone -q https://github.com/YichiCS/Secure-Speculative-Decoding.git "$REPO" || exit 10
  fi
  git -C "$REPO" checkout -q "$SSD_COMMIT" || exit 11
  python "$CODE/patch_ssd.py" "$REPO" || exit 12
  pip uninstall -y -q torchao || true
  pip install -q transformers==4.57.1 xxhash==3.5.0 safetensors==0.6.2 flashinfer-python==0.5.2 nvidia-cutlass-dsl==4.2.1 tiktoken hf_transfer \
    accelerate==1.12.0 datasets==4.8.5 huggingface_hub==0.36.2 peft==0.21.3 protobuf sentencepiece pandas vastai || exit 13
  FA=$(python -c "import sys,torch; v='%d%d'%sys.version_info[:2]; a='TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE'; print('https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abi%s-cp%s-cp%s-linux_x86_64.whl'%(a,v,v))")
  pip install -q "$FA" || pip install -q --no-build-isolation flash-attn==2.8.3 || exit 14
  pip install -q -e "$REPO" --no-deps || exit 15
  touch "$WORK/.p0b_env_done"
fi
python "$CODE/patch_ssd.py" "$REPO" || exit 12
python - <<'EOF' || exit 16
import json, sys, torch
from importlib import metadata as m
v = {k: m.version(k) for k in ["torch", "transformers", "peft", "huggingface_hub", "datasets", "flash_attn", "flashinfer-python"]}
print("python", sys.version.split()[0], json.dumps(v))
if not v["torch"].startswith("2.8.0"):
    raise SystemExit("torch must be 2.8.0, got " + v["torch"])
p = torch.cuda.get_device_properties(0)
print("gpu", torch.cuda.get_device_name(0), "%.1f GB" % (p.total_memory / 2 ** 30), "cc %d.%d" % (p.major, p.minor))
if p.total_memory / 2 ** 30 < 40:
    raise SystemExit("needs a GPU with at least 40 GB")
EOF
python - <<'EOF' || exit 17
import os
from huggingface_hub import snapshot_download
for r in ["Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B"]:
    for i in range(3):
        try:
            snapshot_download(r, cache_dir=os.environ["HF_HUB_CACHE"])
            print("prefetched", r)
            break
        except Exception as e:
            print("retry", r, type(e).__name__)
    else:
        raise SystemExit("could not fetch " + r)
EOF
df -h "$WORK" | tail -1
echo "budget ${BUDGET_H} h at ${RATE} usd/h, core tiers ${CORE}, extension tiers ${EXT}"

stage preflight
python "$CODE/p0_preflight.py" --repo "$REPO" --code "$CODE" --hf_root "$HF_HUB_CACHE" --jb_file "$JB" --work "$WORK/p0_pf" --out "$PFOUT" \
  --grid_out "$OUT" --grid_reports "$REPORTS" --t0_file "$T0_FILE" --core "$CORE" --ext "$EXT" --budget_h "$BUDGET_H" --rate "$RATE"
PRC=$?
if [ "$PRC" != "0" ]; then
  echo "PREFLIGHT FAILED rc $PRC; no training was started"
  exit 25
fi
if [ "${PREFLIGHT_ONLY:-0}" = "1" ]; then exit 0; fi

stage train
python "$CODE/p0_train.py" --work "$WORK/p0_work" --drafters "$DRAFTERS" --out "$OUT" --jb_file "$JB" || exit 30

stage grid
python "$CODE/p0_jobs.py" grid --repo "$REPO" --drafters "$DRAFTERS" --reports "$REPORTS" --out "$OUT" --hf_root "$HF_HUB_CACHE" --jb_file "$JB" \
  --core "$CORE" --ext "$EXT" --t0_file "$T0_FILE" --preflight_json "$PFOUT/preflight.json" --budget_h "$BUDGET_H" --rate "$RATE"
GRC=$?
echo "grid rc $GRC"

stage judge
rm -rf "$DRAFTERS" "$WORK/p0_work"
python "$CODE/p0_judge.py" --reports "$REPORTS" --out "$OUT" || exit 32

stage checks
python "$CODE/p0_checks.py" --out "$OUT" --drafters_dir "$DRAFTERS" --core "$CORE" --ext "$EXT"
CRC=$?
stage done
if [ "$CRC" != "0" ]; then exit 40; fi
if [ "$GRC" != "0" ]; then exit 31; fi
exit 0
