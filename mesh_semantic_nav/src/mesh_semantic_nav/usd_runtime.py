"""Load Isaac's existing USD libraries for offline commands, without a GPU app.

Call before creating output files. Linux's loader reads LD_LIBRARY_PATH at
process start, so a fresh process is required when Kit has not loaded USD.
"""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def ensure_offline_usd():
    try:
        from pxr import Sdf
        return Sdf
    except ImportError as error:
        if os.environ.get('MESHNAV_OFFLINE_USD_BOOTSTRAPPED'):
            raise RuntimeError('Isaac USD libraries could not load') from error
    spec=importlib.util.find_spec('isaacsim')
    if spec is None or spec.origin is None:
        raise RuntimeError('Use the dedicated Isaac Python environment for USD commands')
    candidates=list((Path(spec.origin).parent/'extscache').glob('omni.usd.libs-*'))
    if len(candidates)!=1:
        raise RuntimeError('Expected one pinned Isaac USD library extension')
    usd=candidates[0]
    env=dict(os.environ)
    env['MESHNAV_OFFLINE_USD_BOOTSTRAPPED']='1'
    env['PYTHONPATH']=str(usd)+os.pathsep+env.get('PYTHONPATH','')
    env['LD_LIBRARY_PATH']=os.pathsep.join([str(usd/'bin'),str(Path(sys.prefix)/'lib'),env.get('LD_LIBRARY_PATH','')])
    # Preserve -m or script invocation exactly. Never restart an interactive REPL.
    argv=getattr(sys,'orig_argv',None)
    if not argv or len(argv)<2 or argv[1] in {'-c','-'}:
        raise RuntimeError('Run the USD CLI or downloader as a script/module')
    raise SystemExit(subprocess.run([sys.executable,*argv[1:]],env=env).returncode)
