"""Explicit batch launcher: one process/environment at a time, frozen configs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from mesh_semantic_nav.evaluation import run_manifest

p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--bundle',required=True)
p.add_argument('--usd',required=True); p.add_argument('--robot',choices=['jetbot','go2'],required=True)
p.add_argument('--checkpoint'); p.add_argument('--mode',choices=['bbox','mesh','index'],default='mesh')
p.add_argument('--control-profile');p.add_argument('--device',default='cuda:6')
p.add_argument('--output',required=True); p.add_argument('--limit',type=int,default=0)
p.add_argument('--parser',choices=['gold','rule'],default='gold')
a=p.parse_args(); manifest=json.loads(Path(a.manifest).read_text(encoding='utf-8'))
if a.limit: manifest['tasks']=manifest['tasks'][:a.limit]

def one(task,directory):
    from mesh_semantic_nav.bundle import MapBundle
    from mesh_semantic_nav.language import RuleParser
    from dataclasses import asdict
    parsed=None
    if task['class']=='negative_language' or (a.parser=='rule' and 'instruction' in task):
        parsed=RuleParser().parse(task['instruction'],MapBundle.load(a.bundle),None)
        if task['class']=='negative_language':
            return {'status':parsed.status,'arrived':False,'expected':task['expected'],'parser_correct':parsed.status==task['expected']}
        if parsed.status!='resolved': return {'status':parsed.status,'arrived':False}
    cmd=[sys.executable,'-m','mesh_semantic_nav.cli','navigate','--bundle',a.bundle,'--usd',a.usd,'--robot',a.robot,
         '--mode',a.mode,'--device',a.device,'--output',str(directory),'--start',*map(str,task['start'])]
    if a.checkpoint: cmd+=['--checkpoint',a.checkpoint]
    if a.control_profile:cmd+=['--control-profile',a.control_profile]
    if 'goal' in task: cmd+=['--goal',*map(str,task['goal'])]
    else:
        intent_path=directory.parent/(task['id']+'-intent.json')
        intent_path.write_text(json.dumps(asdict(parsed) if parsed else task['gold_intent'],ensure_ascii=False),encoding='utf-8')
        cmd+=['--intent',str(intent_path)]
    if task.get('events'):
        event_path=directory.parent/(task['id']+'-events.json')
        event_path.write_text(json.dumps(task['events']))
        cmd+=['--events',str(event_path)]
    log=directory.parent/(task['id']+'.log')
    with log.open('w') as f: subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1800)
    return json.loads((directory/'result.json').read_text(encoding='utf-8'))

print(json.dumps(run_manifest(manifest,one,a.output),ensure_ascii=False))
