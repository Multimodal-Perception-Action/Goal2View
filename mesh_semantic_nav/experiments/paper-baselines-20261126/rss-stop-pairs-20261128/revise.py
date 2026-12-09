import re,sys
from pathlib import Path
old,dst=map(Path,sys.argv[1:3])
s=(old/'paper_template.tex').read_text(encoding='utf8')
s=s.replace(r'\usepackage{times}',r'\usepackage[T1]{fontenc}'+'\n'+r'\usepackage{times}')
def replace_between(a,b,value):
    global s
    i=s.index(a);j=s.index(b,i+len(a))
    s=s[:i]+value.strip()+'\n\n'+s[j:]
replace_between(r'\begin{abstract}',r'\end{abstract}',r'''
\begin{abstract}
A robot equipped with an annotated building mesh can reach the right object and still stop in the wrong place. We represent a category goal as a set of visible standing positions linked to a connected navigation surface at multiple heights. The robot chooses a reachable view and retests visibility at its executed pose. On 1,248 HSSD and 2,195 Matterport3D episodes, the complete system achieves 87.58\% and 86.61\% success. Compared with an independently adapted PARTNR navigation skill, its success weighted by path length increases by .0968 and .0639. Under equal proposal limits, our standing regions yield shorter executed paths on joint successes than unobstructed NavMesh proposals. The value of the final visibility test depends on the proposal policy. It rescues 252 HSSD episodes and loses 14 with basic grid endpoints, yet rejects 237 scoring stops that subsequently time out with capped NavMesh proposals across both datasets. Paired action histories distinguish improvements in where the robot goes from errors in deciding when to stop.
''')
replace_between('We first compare complete policies',r'\begin{figure*}',r'''
We test two hypotheses. First, at the same proposal limit, jointly representing which surfaces are visible and which standing positions are reachable improves the quality of available endpoints. Second, verification at the executed pose can correct a poor approach, but may cost successes when visibility disagrees with the benchmark's distance criterion. We compare independent policies, exchange proposal generators under one controller, and align each pair of trajectories up to its first divergent action. A separate shared-pose comparison tests whether an external endpoint ranker can make better use of the same representation.
''')
replace_between(r'\section{Related Work}',r'\section{Method}',r'''
\section{Related Work}
VLMaps grounds object and spatial goals in visual-language features~\cite{vlmaps}. HOV-SG organizes objects, rooms and floors and provides a navigation skeleton~\cite{hovsg}. Knowing the correct category and having a navigable scene still leaves the choice of an approach pose. PARTNR samples feasible stances around furniture~\cite{partnr}, OK-Robot scores proximity and space for manipulation~\cite{okrobot}, and the MT-EQA expert searches for a view that frames the target~\cite{mteqa}. We adapt these mechanisms to the same known input and evaluate their actions through termination.

Visibility also informs belief updates during exploration~\cite{belief}. The known-scene condition permits visibility queries at unvisited poses. It also supplies a second measurement after the controller arrives. In asking when that measurement should influence termination, we distinguish the geometry available to the policy from the reference viewpoints reserved for the evaluator.
''')
s=s.replace(' For the VLMaps author pipeline we report SPL only over completed episodes with finite scores.','')
start=s.index(r'\subsection{Choosing and verifying endpoints on HSSD}')
end=s.index(r'\bibliographystyle{plainnat}',start)
s=s[:start]+'@@RESULTS@@\n'+s[end:]
s=s.replace(r'\bibliography{references}',r'\bibliography{rss-stage1}')
s=s.replace('Local execution errors count as failures for SR.','An episode that exhausts 500 actions without a STOP fails even when the final position is within tolerance.')
s=s.replace('We retain the original episode IDs',r'Both benchmarks run in Habitat~\cite{habitat}. We retain the original episode IDs').replace('SR is the fraction of all episodes that succeed.',r'SR is the fraction of all episodes that succeed. We use the original path-length weighting~\cite{spl}.')
insert=Path(__file__).with_name('analysis-sections.tex').read_text(encoding='utf8')
s=s.replace('@@RESULTS@@',insert)
begin=s.index(r'\begin{table*}')
end=s.index(r'\end{table*}',begin)+len(r'\end{table*}')
main_tables=s[begin:end]
s=s[:begin]+s[end:]
anchor=r'\section{Evaluation}'
s=s.replace(anchor,main_tables+'\n\n'+anchor)
(dst/'paper_template.tex').write_text(s,encoding='utf8')
keys={k for m in re.findall(r'\\cite\{([^}]+)\}',s) for k in m.split(',')}
entries=re.split(r'(?m)(?=^@)',(old/'references.bib').read_text(encoding='utf8'))
sel=[re.sub(r'\\href\{[^{}]*\}\{([^{}]*)\}',r'\1',e.strip()) for e in entries if re.match(r'@\w+\{([^,]+)',e) and re.match(r'@\w+\{([^,]+)',e)[1] in keys]
assert len(sel)==len(keys)
(dst/'rss-stage1.bib').write_text('\n\n'.join(sel).replace('and John Turner and','and John M. Turner and')+'\n',encoding='utf8')
