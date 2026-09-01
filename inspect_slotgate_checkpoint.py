import torch
from pathlib import Path

p = Path('/gemini/code/CURE-MU-ICASSP2027/twinlock_vlm/checkpoints/e6_twingate_code_v2_target3_slotgate_u240/twingate.pt')
obj = torch.load(p, map_location='cpu', weights_only=True)
s = obj['state_dict']
print('keys', sorted(s))
for k, v in sorted(s.items()):
    if hasattr(v, 'float'):
        print(k, tuple(v.shape), 'norm', float(v.float().norm()), 'max', float(v.float().abs().max()))
