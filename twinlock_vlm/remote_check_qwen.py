import transformers
print("transformers", transformers.__version__)
for name in ["Qwen2VLForConditionalGeneration", "Qwen2_5_VLForConditionalGeneration", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"]:
    print(name, hasattr(transformers, name))
try:
    from huggingface_hub import HfApi
    api = HfApi(endpoint="https://hf-mirror.com")
    for repo in ["Qwen/Qwen2-VL-2B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct"]:
        try:
            info = api.model_info(repo, files_metadata=True)
            print("MODEL", repo, "siblings", len(info.siblings))
            for s in info.siblings:
                if s.rfilename.endswith((".safetensors", ".bin")):
                    print("WEIGHT", s.rfilename, getattr(s, "size", None))
        except Exception as e:
            print("MODEL_ERROR", repo, repr(e))
except Exception as e:
    print("API_ERROR", repr(e))
