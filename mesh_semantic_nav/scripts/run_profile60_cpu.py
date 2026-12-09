"""Run isolated, CPU-only diagnostics or paired timings on frozen query60 inputs."""
from pathlib import Path
import argparse, json, subprocess, os, time, hashlib, traceback, shutil
import xml.etree.ElementTree as ET

p = argparse.ArgumentParser()
for key in ['root', 'source', 'output']: p.add_argument('--' + key, required=True)
p.add_argument('--phase', choices=['diagnostic', 'paired', 'ablation'], required=True)
p.add_argument('--implementation', choices=['baseline', 'optimized'], default='baseline')
p.add_argument('--verified-tests-from')
a = p.parse_args()
r, source, out = map(Path, [a.root, a.source, a.output])
out.mkdir(parents=True, exist_ok=False)
logs = out / 'logs'
logs.mkdir()
inputs = r / 'artifacts/query60-v1/inputs'
manifest = {f.relative_to(source).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for folder in ['src', 'scripts', 'tests'] for f in (source / folder).rglob('*.py')}
(out / 'source_manifest.json').write_text(json.dumps(manifest, indent=2))
(out / 'input_manifest.json').write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                   for p in inputs.iterdir() if p.is_file()}, indent=2))
env = dict(os.environ, PYTHONPATH=str(source / 'src'), OMP_NUM_THREADS='2',
           OPENBLAS_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
python = str(r / 'core-env/bin/python')
started = time.time()
done = []
status = out / 'status.json'

def run(name, args, timeout=600):
    status.write_text(json.dumps({'state': 'running', 'stage': name, 'completed': done, 'started': started}))
    began = time.time()
    with (logs / f'{name}.log').open('w') as stream:
        subprocess.run([python, *map(str, args)], env=env, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=timeout, check=True, cwd=source)
    done.append({'name': name, 'wall_s': time.time() - began})

try:
    if a.verified_tests_from:
        previous = Path(a.verified_tests_from)
        assert json.loads((previous/'status.json').read_text())['failure'] is None
        old_manifest = json.loads((previous/'source_manifest.json').read_text())
        relevant = {k:v for k,v in manifest.items() if k.startswith(('src/','tests/'))}
        assert relevant == {k:v for k,v in old_manifest.items() if k.startswith(('src/','tests/'))}
        suite = ET.parse(previous/'tests.xml').getroot().find('testsuite')
        assert int(suite.get('failures')) == int(suite.get('errors')) == 0
        shutil.copy2(previous/'tests.xml',out/'tests.xml')
        (out/'test_reuse.json').write_text(json.dumps({'source':str(previous),'core_and_test_hashes_equal':True}))
        done.append({'name':'tests-reused-after-hash-verification','wall_s':0})
    else:
        run('tests', ['-m', 'pytest', source / 'tests', '-q', f'--junitxml={out}/tests.xml'], 180)
    repeat_count = 3 if a.phase == 'paired' else 1
    for repeat in range(repeat_count):
        for budget in [262144, 1048576]:
            methods = ['whole', 'memo', 'dependency']
            methods = methods[repeat:] + methods[:repeat]
            for j, method in enumerate(methods):
                variants = [('baseline', 'all'), ('optimized', 'all')]
                if a.phase == 'diagnostic': variants = [(a.implementation, 'all')]
                if a.phase == 'ablation': variants = [('optimized', 'accounting'), ('optimized', 'packing')]
                if (repeat + j) % 2: variants.reverse()
                for implementation, optimization in variants:
                    name = f'{budget}-{repeat}-{method}-{implementation}-{optimization}'
                    args = [source / 'scripts/benchmark_profile60_worker.py', '--bundle', r / 'artifacts/scene1-map',
                        '--inputs', inputs, '--method', method, '--budget', budget, '--repeat', repeat,
                        '--implementation', implementation, '--optimization', optimization,
                        '--output', out / 'workers' / f'{name}.json']
                    if a.phase == 'diagnostic': args.append('--profile')
                    run(name, args)
    status.write_text(json.dumps({'state': 'finished', 'failure': None, 'stages': done,
                                  'wall_s': time.time() - started, 'api_calls': 0, 'physics_tasks': 0}))
except BaseException as exc:
    status.write_text(json.dumps({'state': 'finished', 'failure': repr(exc), 'stages': done,
                                  'wall_s': time.time() - started}))
    traceback.print_exc()
    raise
