import os
root = "/gemini/code/CURE-MU-ICASSP2027/hf_cache"
for name in sorted(os.listdir(root)):
    if any(k in name.lower() for k in ("llava", "qwen", "smol")):
        p = os.path.join(root, name)
        print("ENTRY", name, "DIR", os.path.isdir(p), "SIZE", end=" ")
        total = 0
        for dp, _, fs in os.walk(p):
            for f in fs:
                try: total += os.path.getsize(os.path.join(dp, f))
                except OSError: pass
        print(total)
        for dp, _, fs in os.walk(p):
            for f in sorted(fs):
                fp=os.path.join(dp,f)
                try: sz=os.path.getsize(fp)
                except OSError: continue
                if sz > 100_000_000 or f.endswith("config.json"):
                    print("  ", os.path.relpath(fp,p), sz)
