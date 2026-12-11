"""Local geometric reference resolution shared by single-call GPT and Agent.

Selectors use explicit entity IDs and exact 2-D Mesh footprints, never entity
names, centroids, bounding boxes or a language model's guessed coordinates.
Detailed geometry evidence stays local; public tool results use a strict
allowlist compatible with the previously approved compact entity catalog.
"""
from copy import deepcopy
import hashlib
import math
import numpy as np
import shapely
from .agent import NavigationTools, public_tool_result
from .geometry import GeometryStore
from .language import SYSTEM_PROMPT, checked_intent, language_catalog, verify_frozen_frame
from .regions import validate_expression, UnresolvedReference
from .types import GoalIntent, digest


SELECTOR_TIE_METRES = 0.02
CATALOG_FIELDS = ('id', 'label', 'aliases', 'floor', 'yaw')
SEMANTIC_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    'anchors (exact entity IDs)', 'anchors (exact entity IDs or selectors defined below)') + '''
This evaluation uses the following explicitly defined spatial protocol. It is
not a claim that all natural-language uses of these words have one exact shape.
Distances and widths are metres; yaw is radians. Preserve all numeric limits
specified by the user. Only omit a parameter when its stated default is intended.
near: ground positions outside the target's horizontal Mesh footprint and at
shortest planar distance no greater than distance from that footprint. The
default distance is 0.75 m; do not measure from an object's centroid.
front/behind/left/right: the same near-distance constraint, plus the indicated
half-plane through the footprint centroid. In the world frame, front is +X,
behind -X, left +Y, right -Y. In object frame use the known object's yaw; in
start_view use the frozen robot-start yaw supplied in reference_frame.
Reference-frame metadata tells you which frame data are available; it does NOT
silently choose a frame for a bare phrase such as "left of the table". Unless
the instruction explicitly names a frame or declares its directional convention,
return needs_clarification. Unknown object yaw also requires clarification.
between: the band along the shortest segment joining the two Mesh footprints,
restricted to positions between the segment endpoints and outside both objects.
width is the FULL band width (default 0.5 m), so the maximum lateral distance is
width/2. There is no additional default near-distance constraint for between;
use and with near when an additional proximity condition is actually requested.
end_near: anchors[0] is the elongated target and anchors[1] the reference. Choose
the target's long-axis end towards the reference footprint centroid, using the
target's minimum rotated rectangle. Keep positions within the outer width band
along that axis (default width 0.3 m) and within near-distance of the target
footprint (default distance 0.75 m), outside the target itself. If the reference
does not distinguish the two ends, clarification is required.
and means intersection: ALL child conditions must hold simultaneously.
Safe support, clearance and reachability are computed by the local map tools;
do not replace these requirements with a larger distance or different object.
A syntactically and semantically resolved goal may have no safe/reachable region.
The expression remains resolved; navigation feasibility is a separate result.

An anchor may alternatively be a local geometric selector with exactly these fields:
{"select":"nearest|farthest","candidates":["entity_id",...],"reference":"entity_id"}.
Use it when the instruction identifies an instance by proximity to a reference.
All candidates must match the user's described category and be on the same floor
as the reference. List the explicit candidates from the catalog; never rank by
the spelling, numbering or order of IDs. The local solver computes shortest
distance between exact horizontal Mesh footprints. A top-two difference of
0.02 metres or less is ambiguous and requires clarification, not an arbitrary ID.
For ambiguous category-only references, ask clarification; do not invent a
nearest/farthest constraint. Do not introduce a selector absent from the meaning.
Selectors may occur in any anchor of a supported expression, including children
of and. The final local result has ordinary string anchor IDs.
Preserve the requested relation, distance, floor, reference frame and object
identity. An unreachable or unsafe region is a navigation outcome, not permission
to change the user's target, increase the distance, or choose another object.
Map tools run locally. Do not request coordinates, distances, Mesh data or paths
in model messages. Return only the stated JSON goal/status schema, never code.
'''


class SemanticResolutionError(ValueError):
    """Machine-readable failure; details may contain private local evidence."""
    def __init__(self, status, code, details=None):
        if status not in {'needs_clarification', 'entity_not_found', 'parse_error'}:
            raise ValueError('Invalid resolution error status')
        super().__init__(code)
        self.status, self.code, self.details = status, code, details or {}


def _entity(bundle, entity_id):
    if not isinstance(entity_id, str) or not entity_id:
        raise SemanticResolutionError('parse_error', 'invalid_entity_id')
    try:
        return bundle.entity(entity_id)
    except KeyError:
        raise SemanticResolutionError('entity_not_found', 'missing_entity', {'entity_id': entity_id}) from None


def _shape(geometry, entity_id):
    try:
        shape = geometry.footprint(entity_id, 'mesh')
    except (KeyError, ValueError, TypeError) as exc:
        raise SemanticResolutionError('parse_error', 'geometry_unavailable',
                                      {'entity_id': entity_id, 'error_type': type(exc).__name__}) from None
    if shape.is_empty or not shape.is_valid:
        raise SemanticResolutionError('parse_error', 'invalid_geometry', {'entity_id': entity_id})
    return shape


def rank_selector(selector, bundle, geometry=None):
    """Return local distance evidence, or a typed missing/tie/invalid failure.

    The full evidence is NOT an API payload. `public_semantic_tool_result`
    strips distances and other geometry before a tool message is sent.
    """
    if not isinstance(selector, dict) or set(selector) != {'select', 'candidates', 'reference'}:
        raise SemanticResolutionError('parse_error', 'invalid_selector_fields')
    if not isinstance(selector['select'], str) or selector['select'] not in {'nearest', 'farthest'}:
        raise SemanticResolutionError('parse_error', 'unsupported_selector')
    ids = selector['candidates']
    if not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x for x in ids):
        raise SemanticResolutionError('parse_error', 'invalid_candidate_list')
    if len(set(ids)) != len(ids):
        raise SemanticResolutionError('parse_error', 'duplicate_candidates')
    candidates = [_entity(bundle, eid) for eid in ids]
    reference = _entity(bundle, selector['reference'])
    if any(e.floor != reference.floor for e in candidates):
        raise SemanticResolutionError('parse_error', 'cross_floor_selector',
                                      {'reference_floor': reference.floor,
                                       'candidate_floors': {e.id: e.floor for e in candidates}})
    geometry = GeometryStore(bundle) if geometry is None else geometry
    if getattr(geometry, 'bundle', bundle) is not bundle:
        raise SemanticResolutionError('parse_error', 'geometry_bundle_mismatch')
    ref_shape = _shape(geometry, reference.id)
    distances = []
    for entity in candidates:
        distance = float(shapely.distance(_shape(geometry, entity.id), ref_shape))
        if not math.isfinite(distance) or distance < 0:
            raise SemanticResolutionError('parse_error', 'invalid_geometry_distance')
        distances.append({'entity_id': entity.id, 'distance_m': distance})
    direction = 1 if selector['select'] == 'nearest' else -1
    # Lexical order makes recorded evidence deterministic, never breaks a tie.
    distances.sort(key=lambda x: (direction*x['distance_m'], x['entity_id']))
    best = distances[0]['distance_m']
    tied = [r['entity_id'] for r in distances if abs(r['distance_m']-best) <= SELECTOR_TIE_METRES + 1e-12]
    evidence = {'selector': deepcopy(selector), 'ranking': distances,
                'tie_tolerance_m': SELECTOR_TIE_METRES, 'tied_ids': tied}
    if len(tied) > 1:
        raise SemanticResolutionError('needs_clarification', 'geometric_tie', evidence)
    return dict(evidence, status='resolved', selected_id=distances[0]['entity_id'])


def _resolve(expression, bundle, geometry, evidence):
    if not isinstance(expression, dict):
        raise SemanticResolutionError('parse_error', 'expression_must_be_object')
    result = deepcopy(expression)
    if 'anchors' in result:
        if not isinstance(result['anchors'], list):
            raise SemanticResolutionError('parse_error', 'anchors_must_be_list')
        anchors = []
        for anchor in result['anchors']:
            if isinstance(anchor, dict):
                ranked = rank_selector(anchor, bundle, geometry)
                evidence.append(ranked)
                anchors.append(ranked['selected_id'])
            else:
                anchors.append(_entity(bundle, anchor).id)
        result['anchors'] = anchors
    if 'children' in result:
        if not isinstance(result['children'], list):
            raise SemanticResolutionError('parse_error', 'children_must_be_list')
        result['children'] = [_resolve(child, bundle, geometry, evidence) for child in result['children']]
    return result


def resolve_expression_with_evidence(expression, bundle, geometry=None):
    geometry = GeometryStore(bundle) if geometry is None else geometry
    evidence = []
    canonical = _resolve(expression, bundle, geometry, evidence)
    try:
        validate_expression(canonical, bundle)
    except UnresolvedReference as exc:
        raise SemanticResolutionError('needs_clarification', 'unknown_reference_frame',
                                      {'error_type': type(exc).__name__}) from None
    except KeyError:
        raise SemanticResolutionError('entity_not_found', 'missing_entity') from None
    except (ValueError, TypeError, AttributeError) as exc:
        raise SemanticResolutionError('parse_error', 'invalid_expression',
                                      {'error_type': type(exc).__name__}) from None
    pending = [canonical]
    while pending:
        part = pending.pop()
        pending.extend(part.get('children', []))
        if part['op'] != 'end_near':
            continue
        first = _shape(geometry, part['anchors'][0])
        reference = _shape(geometry, part['anchors'][1])
        rectangle = first.minimum_rotated_rectangle
        if rectangle.geom_type != 'Polygon':
            raise SemanticResolutionError('needs_clarification', 'undefined_object_axis')
        corners = np.asarray(rectangle.exterior.coords)[:4]
        edges = np.roll(corners, -1, axis=0)-corners
        lengths = np.linalg.norm(edges, axis=1)
        if not len(lengths) or lengths.max() <= 1e-12:
            raise SemanticResolutionError('needs_clarification', 'undefined_object_axis')
        axis = edges[np.argmax(lengths)]/lengths.max()
        toward = np.asarray(reference.centroid.coords[0])-np.asarray(first.centroid.coords[0])
        if abs(float(toward @ axis)) < 1e-6:
            raise SemanticResolutionError('needs_clarification', 'ambiguous_reference_end')
    return canonical, evidence


def resolve_expression(expression, bundle, geometry=None):
    """Resolve selectors into the existing region algebra without changing it."""
    return resolve_expression_with_evidence(expression, bundle, geometry)[0]


def checked_semantic_intent(payload, bundle, text='', source='gpt', geometry=None):
    """The same validator for single-call GPT and final Agent responses."""
    if not isinstance(payload, dict):
        return GoalIntent('parse_error', instruction=text, explanation='payload_must_be_object', source=source)
    normalized = deepcopy(payload)
    if normalized.get('status') == 'resolved':
        try:
            normalized['expression'] = resolve_expression(normalized.get('expression'), bundle, geometry)
        except SemanticResolutionError as exc:
            return GoalIntent(exc.status, instruction=text, explanation=exc.code, source=source)
    return checked_intent(normalized, bundle, text, source)


def public_semantic_tool_result(name, result):
    """Strict API allowlist; raw details, geometry and runtime metadata stay local."""
    if not isinstance(result, dict) and name != 'entity_query':
        return {'status': 'tool_error'}
    if name == 'rank_entities':
        status = result.get('status', 'tool_error')
        if status not in {'resolved', 'needs_clarification', 'entity_not_found', 'parse_error', 'tool_error'}:
            status = 'tool_error'
        public = {'status': status}
        if status == 'resolved' and isinstance(result.get('selected_id'), str):
            public['selected_id'] = result['selected_id']
        if isinstance(result.get('catalog'), list):
            public['catalog'] = [{k: e[k] for k in CATALOG_FIELDS if k in e}
                                 for e in result['catalog'] if isinstance(e, dict)]
        return public
    if isinstance(result, dict) and 'error' in result:
        status = result.get('status')
        return {'status': status if status in {'needs_clarification','entity_not_found','parse_error'} else 'tool_error'}
    return public_tool_result(name, result)


class SemanticNavigationTools(NavigationTools):
    """Navigation tools with shared selectors and a frozen accepted goal meaning.

    This enforces consistency after the first accepted expression. It cannot
    prove that an initial language interpretation matches the user's intention;
    independent semantic evaluation is still required.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_dialogue()

    def reset_dialogue(self, frame=None):
        self.last = self.last_expression = self.last_plan = None
        self.goal_floor = self.grid.floor
        self.bound_expression = None
        self.last_resolution_evidence = []
        self.selector_history = []
        self.reference_frame = frame or {}
        self.goal_state = self.plan_state = None

    def _state_signature(self):
        grids = self.building_grids or {self.grid.floor: self.grid}
        entries = []
        for floor, grid in sorted(grids.items()):
            payload = grid.supported.tobytes()+grid.static_blocked.tobytes()+grid.dynamic_blocked.tobytes()
            entries.append([floor, grid.origin, grid.resolution, grid.supported.shape,
                            grid.version, hashlib.sha256(payload).hexdigest()])
        return digest([self.bundle.fingerprint, self.compiler.profile.fingerprint, self.start, entries])

    def verified_current_plan(self):
        return self.last is not None and self.last_plan is not None and self.plan_state == self._state_signature()

    def call(self, name, args):
        if name == 'rank_entities':
            try:
                result = rank_selector(args, self.bundle, self.compiler.geometry)
            except SemanticResolutionError as exc:
                result = {'status': exc.status, 'code': exc.code, 'details': exc.details}
            self.selector_history.append(deepcopy(result))
            selected = result.get('selected_id')
            if selected:
                result['catalog'] = [e for e in language_catalog(self.bundle) if e['id'] == selected]
            return result
        if name == 'goal_region':
            if not isinstance(args, dict) or set(args) != {'expression'}:
                raise SemanticResolutionError('parse_error', 'unexpected_goal_arguments')
            canonical, evidence = resolve_expression_with_evidence(args['expression'], self.bundle,
                                                                  self.compiler.geometry)
            intent = verify_frozen_frame(checked_intent({'status':'resolved','expression':canonical},
                                                       self.bundle), self.reference_frame)
            if intent.status != 'resolved':
                raise SemanticResolutionError(intent.status, 'invalid_frozen_reference_frame')
            if self.bound_expression is not None and digest(canonical) != digest(self.bound_expression):
                raise SemanticResolutionError('parse_error', 'meaning_change_rejected')
            if self.bound_expression is None:
                self.bound_expression = deepcopy(canonical)
            self.last_resolution_evidence = evidence
            result = super().call(name, {'expression': canonical})
            self.goal_state = self._state_signature()
            self.plan_state = None
            return dict(result, selector_evidence=evidence)
        if name in {'reachable', 'plan'}:
            if self.last is not None and self.goal_state != self._state_signature():
                raise SemanticResolutionError('parse_error', 'map_changed_recompute_goal')
            result = super().call(name, args)
            if name == 'plan':
                self.plan_state = self._state_signature()
            return result
        return super().call(name, args)
