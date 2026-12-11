"""Schedule the complementary buildings after the independent paired pilots pass."""
import itertools
from concurrent.futures import ThreadPoolExecutor
from view_assist import HERE,jobs,call

assert (HERE/'verify'/'pilot-passed.json').is_file()
front=[g[:-n] for g,n in zip(jobs('full'),(23,6))]
work=[x for pair in itertools.zip_longest(*front) for x in pair if x]
def execute(j):
    call('view',j[0],j[1],'full')
    print(j[0],j[1],len(j[2]),flush=True)
with ThreadPoolExecutor(max_workers=13) as pool:list(pool.map(execute,work))
