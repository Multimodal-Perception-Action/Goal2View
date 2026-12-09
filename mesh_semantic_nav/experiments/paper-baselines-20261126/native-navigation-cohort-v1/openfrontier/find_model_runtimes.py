from pathlib import Path
import glob,re
base=Path("/amax/lijingxuan/glmap-runtime")
candidates={}
for prefix in (str(base), "/storage/users/lijingxuan/env", "/home/lijingxuan/miniconda3/envs"):
    for pattern in ("*/lib/python*/site-packages/torch/version.py","*/*/lib/python*/site-packages/torch/version.py",
                "*/*/*/lib/python*/site-packages/torch/version.py","*/*/*/*/lib/python*/site-packages/torch/version.py"):
        for name in glob.iglob(prefix+"/"+pattern):
            f=Path(name)
            m=re.search(r"__version__\s*(?::\s*str)?\s*=\s*['\"]([^'\"]+)",f.read_text())
            if m:
                q=f.parents[4]
                if (q/"bin/python").is_file():
                    candidates[str(q)]=m.group(1)
for k,v in sorted(candidates.items()): print(v,k)
