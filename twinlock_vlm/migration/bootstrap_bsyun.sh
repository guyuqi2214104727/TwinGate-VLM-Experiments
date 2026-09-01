#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/gemini/code/TwinGate-ICLR2027-Yuqi}"
LEGACY_ROOT="/gemini/code/CURE-MU-ICASSP2027"
ENV_NAME="${ENV_NAME:-twingate-iclr}"

cd "$PROJECT_ROOT"
mkdir -p twinlock_vlm/{logs,outputs,checkpoints} hf_cache migration_audit

if [ ! -e "$LEGACY_ROOT" ]; then
  ln -s "$PROJECT_ROOT" "$LEGACY_ROOT"
elif [ "$(readlink -f "$LEGACY_ROOT")" != "$(readlink -f "$PROJECT_ROOT")" ]; then
  echo "ERROR: $LEGACY_ROOT already exists and does not point to this isolated project." >&2
  exit 2
fi

conda create -y -n "$ENV_NAME" python=3.10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
python -m pip install --upgrade pip wheel setuptools
python -m pip install -r twinlock_vlm/migration/requirements.migration.txt

python - <<'PY'
import json, platform, subprocess
from pathlib import Path
import torch, transformers

out = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu_count": torch.cuda.device_count(),
    "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    "transformers": transformers.__version__,
    "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
}
Path("migration_audit/environment.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
subprocess.run(["python", "-m", "pip", "freeze"], stdout=open("migration_audit/pip_freeze.txt", "w", encoding="utf-8"), check=True)
print(json.dumps(out, indent=2))
PY

echo "BOOTSTRAP_COMPLETE"
