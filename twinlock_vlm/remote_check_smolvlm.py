import transformers
print("transformers", transformers.__version__)
print("SmolVLM", hasattr(transformers, "SmolVLMForConditionalGeneration"))
print("AutoModelForVision2Seq", hasattr(transformers, "AutoModelForVision2Seq"))
try:
    from huggingface_hub import HfApi
    api = HfApi(endpoint="https://hf-mirror.com")
    info = api.model_info("HuggingFaceTB/SmolVLM-500M-Instruct", files_metadata=True)
    print("model", info.id, "siblings", len(info.siblings))
    for s in info.siblings:
        if s.rfilename.endswith((".safetensors", ".bin", ".json")):
            print(s.rfilename, getattr(s, "size", None))
except Exception as e:
    print("META_ERROR", repr(e))
