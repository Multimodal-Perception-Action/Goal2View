"""Describe actual multi-instance exposure and first planned target agreement."""
import csv
import time
from pathlib import Path
from report import HERE,DATA,METHODS,csvfile

out=HERE/'results'
while not (out/'checksums.txt').is_file():time.sleep(6)
with (out/'full-episodes.csv').open() as file: rows=list(csv.DictReader(file))
stats=[]
for ds in DATA:
    data={m:{r['episode']:r for r in rows if r['dataset']==ds and r['method']==m} for m in METHODS}
    for m in METHODS:
        if m=='ours':continue
        reference=data['ours']
        multi=[k for k,r in reference.items() if int(r['instances'])>1]
        calls=[k for k in multi if reference[k]['first_instance'] and data[m][k]['first_instance']]
        diff=[k for k in calls if reference[k]['first_instance']!=data[m][k]['first_instance']]
        stats.append(dict(dataset=ds,other=m,n=len(reference),multi_reachable_instances=len(multi),
                     both_planned_in_multi=len(calls),first_planned_instance_differs=len(diff),
                     ours_only_in_diff=sum(reference[k]['success']=='1' and data[m][k]['success']=='0' for k in diff),
                     other_only_in_diff=sum(reference[k]['success']=='0' and data[m][k]['success']=='1' for k in diff)))
csvfile(out/'instance-pairs.csv',stats)
