"""Run released StopWatch perception, policy, argmax and stuck recovery locally."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent / "matched-hov-stopwatch-v1"
sys.path[:0] = [str(HERE), str(RELEASE), str(RELEASE / "stopwatch-main")]
from goal_adapter import resolve_goal
from vision_storage import install
install()
actor = RELEASE / "stop_actor.py"
code = actor.read_text()
first = code.index('            category=msg["category"]')
last = code.index('            perception.reset()', first)
code = code[:first] + '            goal,canonical,accepted = resolve_goal(vocab,msg["category"],os.environ["NATIVE_DATA"])\n' + code[last:]
reference = 'load_config(S/"configs/eval_hssdov.yaml")'
assert code.count(reference) == 1
code = code.replace(reference, 'load_config(S/"configs"/("eval_"+os.environ["NATIVE_DATA"]+"ov.yaml"))')
exec(compile(code,str(actor),"exec"),dict(__name__="__main__",__file__=str(actor),resolve_goal=resolve_goal))

