import importlib.util
print("modelscope", importlib.util.find_spec("modelscope") is not None)
print("hf_transfer", importlib.util.find_spec("hf_transfer") is not None)
