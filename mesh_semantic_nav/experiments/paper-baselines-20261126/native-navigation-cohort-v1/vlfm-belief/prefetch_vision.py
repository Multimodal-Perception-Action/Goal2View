"""Fetch independent small language-runtime dependencies concurrently without changing system Python."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
R=Path("/amax/lijingxuan/glmap-runtime");N=R/"native-navigation-cohort-v1/vlfm-belief"
packages=["wasabi==1.1.3","weasel==0.4.1","typer==0.12.5","spacy-legacy","spacy-loggers","cloudpathlib==0.18.1","langcodes==3.4.0","smart-open==7.0.5","wrapt","language-data","marisa-trie","shellingham","pyyaml-env-tag","rich","text-unidecode"]
def run(pkg):
 return subprocess.run([str(R/"env/bin/python"),"-m","pip","download","--no-deps","--disable-pip-version-check",
    "-d",str(N/"wheels"),"--cache-dir",str(N/"pip-cache"),"-i","https://pypi.org/simple",pkg],check=False).returncode
(N/"wheels").mkdir(exist_ok=True)
with ThreadPoolExecutor(max_workers=5) as p: status=list(p.map(run,packages))
files=[str(p) for p in (N/"wheels").glob("*.whl")]
if files:
 subprocess.run([str(R/"env/bin/python"),"-m","pip","install","--no-index","--no-deps","--target",str(N/"vision"),*files],check=True)
print("status",dict(zip(packages,status)))
