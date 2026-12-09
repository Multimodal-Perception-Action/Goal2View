"""Install prefetched compatible optional packages only between physics runs.

Does not change official Isaac/torch/driver versions. Retains the documented
official FastAPI/Starlette metadata conflict rather than falsifying a clean check.
"""
from pathlib import Path
import subprocess,json
r=Path(__file__).resolve().parents[2];python=str(r/'env/bin/python');out=r/'artifacts/environment-audit'
out.mkdir(exist_ok=True)
with (r/'logs/compat-install.log').open('w') as log:
    subprocess.run([python,'-m','pip','install','--no-deps','--no-index','--find-links',str(r/'wheels/compat'),
        'transformers==4.51.3','huggingface-hub==0.30.2','tokenizers==0.21.2','pytest==8.3.5'],stdout=log,stderr=subprocess.STDOUT,check=True)
    subprocess.run([python,'-m','pip','uninstall','-y','httpx2'],stdout=log,stderr=subprocess.STDOUT,check=True)
check=subprocess.run([python,'-m','pip','check'],capture_output=True,text=True)
(out/'env-pip-check.txt').write_text(check.stdout+check.stderr)
(out/'env-freeze.txt').write_text(subprocess.run([python,'-m','pip','freeze'],capture_output=True,text=True,check=True).stdout)
unexpected=[line for line in check.stdout.splitlines() if 'fastapi 0.115.7 has requirement starlette' not in line]
if check.returncode and unexpected:raise RuntimeError('Unresolved unexpected dependency conflicts: '+str(unexpected))
print(json.dumps({'known_official_metadata_conflict':check.stdout.strip(),'optional_dependency_repair':'completed'}))
