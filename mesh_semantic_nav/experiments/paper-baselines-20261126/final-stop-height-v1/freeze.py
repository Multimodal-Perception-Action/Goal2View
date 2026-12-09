"""Create isolated policy modules from the frozen production sources."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
PRIOR = E / 'instance-observability-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_checked(path, text):
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f'Frozen file changed: {path}')
    else:
        path.write_text(text)


def replace_once(source, a, b):
    assert source.count(a) == 1, a
    return source.replace(a,b)


def freeze():
    reference = json.loads((E/'observability-recovery-factor-v1/protocol.json').read_bytes())
    for name,digest in reference['files'].items():
        assert sha(E/name)==digest, name
    nav = (E/'mp3d-multifloor-v1/nav3d.py').read_text()
    policy = (PRIOR/'station_policy.py').read_text()
    predicate = 'if score[0]>=4/48:'
    nav = replace_once(nav,predicate,"if self.accept_stop(score[0]):")
    policy = replace_once(policy,predicate,"if self.accept_stop(score[0]):")
    policy = replace_once(policy,'from nav3d import Navigator','from frozen_nav import Navigator')
    # Per-stand quality (including the spatial quantization of ray tests) must remain fixed
    # under masking. Eligibility and the instance percentile still use eligible stands only.
    policy = replace_once(policy,'quality=catalog(self.surface,self.category,self.pts,self.owners,self.islands)',
                          'quality=catalog(self.surface,self.category,self.pts,self.owners,self.surface.goals(self.category)[2])')
    write_checked(ROOT/'frozen_nav.py',nav)
    write_checked(ROOT/'frozen_policy.py',policy)
    spec=dict(parent=reference['sha256'], tasks=reference['tasks'], height_slack_m=.5,
              arms=['full','no_stop_check','start_height'],sources={name:sha(ROOT/name) for name in
                  ['freeze.py','run.py','campaign.py','analysis.py','frozen_nav.py','frozen_policy.py']})
    spec['hash']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    write_checked(ROOT/'protocol.json',json.dumps(spec,indent=2))
    return spec
