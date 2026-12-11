import json
from pathlib import Path

E = Path(__file__).resolve().parents[1]
V = E / 'matched-hov-stopwatch-v1/data/vocab'
sets = json.loads((V / 'objectnav_goal_sets.json').read_bytes())
for key, value in sets.items():
    print(key, list(value)[:12])
    if isinstance(value, dict):
        for k, v in value.items():
            print(k, str(v)[:140])
names = json.loads((V / 'semantic_540.json').read_bytes())['categories']
members = json.loads((V / 'within_class_members.json').read_bytes())['classes']
frozen = json.loads((E/'mp3d-objectnav-transfer-v1/frozen/freeze.json').read_bytes())
for cat in frozen['categories']:
    term=cat.replace('_',' ')
    print(cat, term in names, [n for n in names if term in {m['label'] for m in members[n]['members']}])
print('pilot',frozen['pilot'])

