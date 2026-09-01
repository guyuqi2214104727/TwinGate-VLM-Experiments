import os
from huggingface_hub import snapshot_download

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
repo = "HuggingFaceTB/SmolVLM-500M-Instruct"
out = "/gemini/code/CURE-MU-ICASSP2027/hf_cache/SmolVLM-500M-Instruct"
print("DOWNLOAD_START", repo, out, flush=True)
path = snapshot_download(repo_id=repo, local_dir=out, local_dir_use_symlinks=False,
                         resume_download=True, max_workers=2)
print("DOWNLOAD_DONE", path, flush=True)
