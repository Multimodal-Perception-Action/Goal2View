from layout import *
import concurrent.futures,subprocess
def render(s):
    with (HERE/'logs'/f'survey-{s}.log').open('a') as out:
        subprocess.run(['bash',str(PREVIOUS/'stage.sh'),str(HERE/'survey.py'),s],stdout=out,stderr=subprocess.STDOUT,check=True)
with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(render,SCENES))

