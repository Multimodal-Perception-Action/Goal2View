"""Independent CPU environment and source export, parallel with GPU install."""
from pathlib import Path
import os
import subprocess
ROOT=Path('/amax/lijingxuan/glmap-runtime/mesh-semantic-nav-20261112')
env=os.environ.copy(); env['PYTHONUNBUFFERED']='1'
python=ROOT/'core-env/bin/python'
if not python.exists(): subprocess.run([str(ROOT/'env/bin/python'),'-m','venv',str(ROOT/'core-env')],check=True)
subprocess.run([str(python),'-m','pip','install','numpy==1.26.4','scipy==1.14.1','shapely==2.1.2','requests','PyYAML','pytest','matplotlib','psutil'],check=True)
subprocess.run([str(python),'-m','pip','install','--no-deps','-e',str(ROOT/'source')],check=True)
blender=ROOT.parent/'scene1-mesh-audit-20261112/tools/blender-5.2.4-linux-x64/blender'
export=ROOT/'artifacts/scene1-evaluated'
if not export.exists():
    subprocess.run([str(blender),'--background','--factory-startup','--disable-autoexec','-t','2','--python-exit-code','1',
        '--python',str(ROOT/'source/scripts/export_blender.py'),'--','--input',
        '/storage/shared/linzhaorui-stage1/1/constructor/scene/final/scene.blend','--output',str(export),'--frame','220'],check=True,env=env)
bundle=ROOT/'artifacts/scene1-map'
if not bundle.exists():
    subprocess.run([str(python),'-m','mesh_semantic_nav.cli','build','--audit',str(export),
        '--annotations',str(ROOT/'source/configs/scene1_annotations.json'),'--output',str(bundle)],check=True)
subprocess.run([str(python),'-m','pytest',str(ROOT/'source/tests'),'-q','--junitxml='+str(ROOT/'logs/core-tests.xml')],check=True)
print('CORE_READY',flush=True)
