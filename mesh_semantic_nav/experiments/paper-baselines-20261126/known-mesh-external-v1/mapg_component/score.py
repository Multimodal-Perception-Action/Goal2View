"""MAPG's published MSP core with an isotropic, category-only approach instruction."""
import ast
import importlib.util
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from habitat_sim import MultiGoalShortestPath
from endpoints import EndpointMap

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/"sources/MAPG"
assert subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()=="d6f2afff7cb2ddf5da5a80fe886e814abd62286e"
pdf=REPO/"src/msp/pdf.py"
spec=importlib.util.spec_from_file_location("mapg_msp_pdf",pdf)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
path=REPO/"src/planners/vlm_planner_msp.py"
cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=="MSPEngineSmart")
cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ("__init__","score_point","_get_metric_semantic_params")]
namespace=dict(np=np,Any=Any,Dict=Dict,List=List,Optional=Optional,_combined_logpdf=module.combined_logpdf)
exec(compile(ast.Module(body=[cls],type_ignores=[]),str(path),"exec"),namespace)
engine=namespace["MSPEngineSmart"]()


class MAPGMap(EndpointMap):
    def bim_score(self,*args):
        return 0.

    def choices(self,category,start):
        oid,_,size=super().choices(category,start)
        if oid is None:return None,{},0
        pf=self.surface.pf
        island=pf.get_island(start.astype("f4"))
        pts=self.groups[oid][island][0]
        center=self.centers[oid]
        vertices=self.v[self.f[self.faces[oid]]].reshape(-1,3)
        dimensions=(vertices.max(0)-vertices.min(0)).tolist()
        # The category task specifies no bearing or metric distance. The adapter
        # freezes a 1 m approach distance; zero kappa eliminates orientation bias.
        params=dict(theta=0.,phi=0.,kappa=0.)
        scores=[engine.score_point(pt,center,params,1.,dimensions) for pt in pts]
        best=np.flatnonzero(np.asarray(scores)==max(scores))
        path=MultiGoalShortestPath()
        path.requested_start=start.astype("f4")
        path.requested_ends=pts[best]
        endpoint=pts[best[path.closest_end_point_index]].tolist() if pf.find_path(path) else None
        return oid,{"mapg_near":endpoint},size
