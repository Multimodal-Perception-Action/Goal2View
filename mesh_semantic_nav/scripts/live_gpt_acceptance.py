"""Real GPT acceptance, one shared $5 ledger. No synthetic provider responses."""
from dataclasses import asdict
from pathlib import Path
import json
import os
import sys
import time
ROOT=Path('/amax/lijingxuan/glmap-runtime/mesh-semantic-nav-20261112')
sys.path.insert(0,str(ROOT/'source/src'))
from mesh_semantic_nav.bundle import MapBundle
from mesh_semantic_nav.language import GPTClient,BudgetLedger

credentials={}
for line in Path('/storage/users/lijingxuan/code/hsgm_reproduction/.env').read_text().splitlines():
    if '=' in line and not line.lstrip().startswith('#'):
        key,value=line.split('=',1); credentials[key.strip()]=value.strip().strip('"').strip("'")
for key in ['OPENAI_API_KEY','OPENAI_BASE_URL']: os.environ[key]=credentials[key]
config=json.loads((ROOT/'source/configs/gpt.json').read_text())
config['https_proxy']='http://127.0.0.1:18796'
ledger=BudgetLedger(ROOT/'api/budget.sqlite',5.)
client=GPTClient(ROOT/'api/cache',ledger,config)
bundle=MapBundle.load(ROOT/'artifacts/scene1-map')
cases=[('去茶桌附近','resolved'),('去椅子附近','needs_clarification'),('去二楼前台附近','entity_not_found')]
results=[]
for text,expected in cases:
    t=time.perf_counter()
    try:
        intent=client.parse(text,bundle,{'kind':'world','yaw':0.})
        results.append({'instruction':text,'expected':expected,'actual':asdict(intent),'elapsed_s':time.perf_counter()-t})
    except Exception as e:
        results.append({'instruction':text,'error_type':type(e).__name__})
        break
count_before=len(ledger.summary()['calls'])
if results and results[0].get('actual'):
    client.parse(cases[0][0],bundle,{'kind':'world','yaw':0.})
cache_no_new_charge=len(ledger.summary()['calls'])==count_before
(ROOT/'api/live_acceptance.json').write_text(json.dumps({'results':results,'cache_no_new_charge':cache_no_new_charge,
    'ledger':ledger.summary()},ensure_ascii=False,indent=2))
print(json.dumps({'statuses':[x.get('actual',{}).get('status',x.get('error_type')) for x in results],
                  'cache_no_new_charge':cache_no_new_charge,'committed_usd':ledger.summary()['committed_usd']}))
