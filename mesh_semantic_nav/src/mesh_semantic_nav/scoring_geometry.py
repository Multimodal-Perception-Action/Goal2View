"""Scorer-only analytic boundaries, independent of the navigation compiler.

Protocol 3 applies ONLY to the reviewed, protocol-derived geometry annotations.
It is not a replacement for free-form human annotations. No polygon buffer or
post-hoc distance tolerance is used for curved semantic boundaries.
"""
import math
import numpy as np
import shapely
from shapely.geometry import Point
from .evaluation import score_physical_endpoint

SCORING_GEOMETRY_PROTOCOL = {
    'version': 3, 'units': 'metres', 'boundary': 'closed analytic distance; anchor footprint excluded',
    'distance_tolerance_m': 0.0, 'polygon_buffer_used_for_scoring': False,
    'scope': 'assistant-reviewed source-Mesh relation protocol, not independent human language GT',
}


class AnalyticAnnotationScorer:
    def __init__(self, bundle):
        self.bundle=bundle; self.map_hash=bundle.fingerprint; self.raw={}; self.floors={}

    def projection(self, entity_id):
        if entity_id not in self.raw:
            triangles=self.bundle.triangles_for(entity_id)[:,:,:2]
            cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            polygons=shapely.polygons(triangles[np.abs(cross)>1e-12])
            lines=shapely.linestrings(triangles[np.abs(cross)<=1e-12])
            pieces=list(polygons)+list(lines)
            self.raw[entity_id]=shapely.union_all([shapely.union_all(pieces[i:i+2048]) for i in range(0,len(pieces),2048)])
        return self.raw[entity_id]

    def relation_contains(self, expression, point):
        op=expression['op']
        if op=='and':return all(self.relation_contains(x,point) for x in expression['children'])
        first=self.projection(expression['anchors'][0]); xy=np.array(point.coords[0]); center=np.array(first.centroid.coords[0])
        outside=not first.covers(point)
        near=outside and point.distance(first)<=float(expression.get('distance',.75))
        if op=='near':return near
        if op in {'front','behind','left','right'}:
            frame=expression['frame']
            if frame=='object':yaw=self.bundle.entity(expression['anchors'][0]).yaw
            elif frame=='world':yaw=0.
            elif frame=='start_view':yaw=expression.get('yaw')
            else:raise ValueError('Unknown reference frame')
            if yaw is None or not math.isfinite(yaw):raise ValueError('Unresolved frame')
            direction=np.array([math.cos(yaw),math.sin(yaw)])
            if op=='behind':direction=-direction
            if op in {'left','right'}:direction=np.array([-direction[1],direction[0]])*(1 if op=='left' else -1)
            return bool(near and np.dot(xy-center,direction)>=0.)
        other=self.projection(expression['anchors'][1])
        if op=='between':
            line=shapely.shortest_line(first,other)
            if line.length<1e-8:return False
            ends=np.array(line.coords);vec=ends[1]-ends[0];fraction=np.dot(xy-ends[0],vec)/np.dot(vec,vec)
            return bool(outside and not other.covers(point) and 0.<=fraction<=1. and point.distance(line)<=expression.get('width',.5)/2)
        if op=='end_near':
            corners=np.array(first.minimum_rotated_rectangle.exterior.coords)[:4]
            edges=np.roll(corners,-1,axis=0)-corners;axis=edges[np.argmax(np.linalg.norm(edges,axis=1))];axis/=np.linalg.norm(axis)
            toward=np.dot(np.array(other.centroid.coords[0])-center,axis)
            if abs(toward)<1e-6:raise ValueError('Ambiguous reference end')
            axis*=np.sign(toward);threshold=np.max((corners-center)@axis)-expression.get('width',.3)
            return bool(near and np.dot(xy-center,axis)>=threshold)
        raise ValueError('Unsupported independently scored relation: '+op)

    def score(self, result, trajectory, expression, annotation):
        if annotation.get('provenance')!='assistant_reviewed_geometry' or annotation.get('map_hash')!=self.map_hash:
            raise ValueError('Reviewed protocol-derived annotation for this exact map required')
        # Preserve completion, approval, safety, and height requirements from v2.
        answer=score_physical_endpoint(result,trajectory,annotation=annotation)
        answer['frozen_polygon_v2_success']=answer['physical_success']
        floor=next(f for f in self.bundle.floors if f.id==annotation['floor'])
        if floor.id not in self.floors:self.floors[floor.id]=shapely.union_all([self.projection(e) for e in floor.entity_ids])
        if not trajectory:return answer
        endpoint=trajectory[-1]['xyz'];point=Point(*endpoint[:2])
        inside=self.relation_contains(expression,point) and self.floors[floor.id].covers(point)
        floor_ok=abs(endpoint[2]-float(annotation['base_z']))<=float(annotation.get('z_tolerance',.15))
        safe=not result.get('body_collision_steps',0) and not result.get('falls',0) and result['status'] not in {'body_collision','fall','wheel_foot_obstacle'}
        answer.update(protocol_version=3,score_status='assistant_reviewed_analytic_geometry_only',
            semantic_success=bool(inside and floor_ok),physical_success=bool(answer['completed_normally'] and safe and inside and floor_ok))
        return answer
