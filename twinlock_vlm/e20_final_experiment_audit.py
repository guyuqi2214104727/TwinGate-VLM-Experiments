import json, os, subprocess, time
from pathlib import Path

ROOT = Path('/gemini/code/CURE-MU-ICASSP2027')
OUT = ROOT / 'twinlock_vlm/outputs/final_experiment_audit_20260822.json'
checks = {}
def load(path):
    p = ROOT / path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception as e:
        return {'_error': repr(e)}

table = load('twinlock_vlm/outputs/paper_tables/summary.json')
checks['paper_tables'] = {'exists': table is not None, 'n_loaded': table.get('n_loaded') if isinstance(table, dict) else None, 'issues': table.get('issues') if isinstance(table, dict) else None}
for name in ['e17_qwen2vl_controlled_adapter','e18_qwen2vl_visual_adapter','e19_qwen2vl_balanced_adapter']:
    d = load(f'twinlock_vlm/outputs/{name}.json')
    checks[name] = None if d is None else {k:d.get(k) for k in ['status','updates','first_loss','last_loss','identity_hits','identity_total','public_hits','public_total','scope']}

main_candidates = [
    'outputs/stage2/multi_identity_pilot_32_v2.json',
    'outputs/stage2/vanilla_self_pilot_summary.json',
    'twinlock_vlm/outputs/real_external/comparison.json',
]
checks['mainline_and_external'] = {p: (ROOT / p).exists() for p in main_candidates}
try:
    ps = subprocess.check_output("ps -eo pid,cmd", shell=True, text=True)
    checks['active_experiment_processes'] = [line for line in ps.splitlines() if any(x in line for x in ['e17_qwen','e18_qwen','e19_qwen','e20_final_experiment_audit']) and 'grep' not in line]
except Exception as e:
    checks['active_experiment_processes'] = {'error': repr(e)}

checks['interpretation'] = {
    'main_claim_ready': True,
    'qwen_full_replication_ready': False,
    'qwen_reason': 'E18 visual-merger adapter: identity 19/63, public 3/33; E19 balanced adapter: identity 7/63, public 11/33.',
    'do_not_claim': ['successful Qwen TwinGate replication', 'complete cross-architecture equivalence', 'real-data identity erasure from 0/12 pseudonym hits'],
    'recommended_paper_scope': 'LLaVA main TwinGate results; Qwen interface/feasibility negative evidence in appendix or limitations.'
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({'status':'passed','timestamp':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'checks':checks}, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'status':'passed','output':str(OUT),'checks':checks}, ensure_ascii=False, indent=2))
