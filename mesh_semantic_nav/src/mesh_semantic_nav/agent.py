"""Bounded GPT tool use, independent of the physics control loop."""
from dataclasses import asdict
import json
import re
import time
from .types import GoalIntent, digest
from .language import BudgetExhausted, SYSTEM_PROMPT, checked_intent,language_catalog,verify_frozen_frame
from .regions import RELATIONS,dependencies


def plan_found(plan):
    return bool(plan.get('found')) if isinstance(plan,dict) else bool(plan is not None and plan.cells)


def function(name, description, properties, required):
    return {'type': 'function', 'function': {'name': name, 'description': description,
        'parameters': {'type': 'object', 'properties': properties, 'required': required, 'additionalProperties': False}}}


TOOLS = [
    function('entity_query', 'Find entities by literal name, alias or ID; optional alternatives separated by |.', {'text': {'type': 'string'}}, ['text']),
    function('relation_query', 'Inspect supported spatial relation definitions.', {}, []),
    function('goal_region', 'Validate and compute a ground region.', {'expression': {'type': 'object'}}, ['expression']),
    function('reachable', 'Check the last computed region using current observed map.', {}, []),
    function('plan', 'Compute a route to the last region, without executing.', {}, []),
    function('report_unresolved','Report a missing target, ambiguity, or invalid instruction without guessing.',
        {'status':{'type':'string','enum':['needs_clarification','entity_not_found','parse_error']},'explanation':{'type':'string'}},['status','explanation']),
]


def public_tool_result(name,result):
    """Outbound allowlist: catalog fields or minimal tool completion status only.

    Geometry, robot parameters, coordinates, fingerprints, counts, timing, map
    versions and raw errors stay in local history and are never tool messages.
    """
    if isinstance(result,dict) and 'error' in result:return {'status':'tool_error'}
    if name=='entity_query':
        return [{k:e[k] for k in ['id','label','aliases','floor','yaw']} for e in result]
    if name=='relation_query':return {'relations':sorted(RELATIONS)}
    if name=='goal_region':return {'status':result.get('status','tool_error')}
    if name=='reachable':return {'reachable':bool(result.get('reachable'))}
    if name=='plan':return {'found':bool(result.get('found'))}
    return {'status':result.get('status','tool_error')}


class NavigationTools:
    def __init__(self, bundle, grid, compiler, planner, start,building_grids=None,building_compilers=None):
        self.bundle, self.grid, self.compiler, self.planner, self.start = bundle, grid, compiler, planner, start
        self.last = None; self.last_expression=None; self.last_plan=None
        self.building_grids=building_grids;self.building_compilers=building_compilers;self.goal_floor=grid.floor

    def building_route(self):
        from .multifloor import grounded_floor_route
        links,cost=grounded_floor_route(self.bundle,self.compiler.profile,self.building_grids,self.grid.floor,
            self.grid.xy(self.start),self.goal_floor,self.last.standable)
        return {'found':links is not None,'connections':links,'cost_m_equivalent':cost if links is not None else None,
                'goal_floor':self.goal_floor,'type':'grounded_portal_graph_route'}

    def call(self, name, args):
        if name=='report_unresolved':
            if set(args)!={'status','explanation'} or args['status'] not in {'needs_clarification','entity_not_found','parse_error'}:
                raise ValueError('Invalid unresolved report')
            return dict(args)
        if name == 'entity_query':
            if set(args) != {'text'}: raise ValueError('Unexpected arguments')
            text = args['text'].lower()
            terms=[t.strip() for t in text.split('|') if t.strip()]
            if not terms: raise ValueError('Entity query must be nonempty')
            return [e for e in language_catalog(self.bundle) if any(t in s.lower() for t in terms for s in [e['id'], e['label'], *e['aliases']])]
        if name == 'relation_query':
            if args: raise ValueError('No arguments expected')
            return {'relations': sorted(RELATIONS), 'units': 'metres', 'unknown_orientation': 'clarification_required'}
        if name == 'goal_region':
            if set(args) != {'expression'}: raise ValueError('Unexpected arguments')
            intent = checked_intent({'status': 'resolved', 'expression': args['expression']}, self.bundle)
            if intent.status != 'resolved': return asdict(intent)
            anchor_floors={self.bundle.entity(e).floor for e in dependencies(intent.expression)}
            self.goal_floor=intent.expression.get('floor',next(iter(anchor_floors),self.grid.floor))
            if self.goal_floor!=self.grid.floor:
                if self.building_grids is None:raise ValueError('Multi-floor map interface required')
                target_grid=self.building_grids[self.goal_floor]
                self.last=self.building_compilers[self.goal_floor].compile(intent,target_grid,(-1,-1))
            else:self.last = self.compiler.compile(intent, self.grid, self.start)
            self.last_expression=intent.expression; self.last_plan=None
            if self.goal_floor!=self.grid.floor and self.last.standable.any():
                self.last.status='valid' if self.building_route()['found'] else 'no_known_route'
            return {'status': self.last.status, 'semantic_cells': int(self.last.semantic.sum()),
                    'standable_cells': int(self.last.standable.sum()), 'reachable_cells': int(self.last.reachable.sum())}
        if name not in {'reachable', 'plan'}: raise ValueError('Tool not allowed')
        if args: raise ValueError('No arguments expected')
        if self.last is None: raise ValueError('Compute goal_region first')
        if name == 'reachable': return {'reachable':self.building_route()['found'] if self.goal_floor!=self.grid.floor else bool(self.last.reachable.any()),'map_version':self.grid.version}
        if self.goal_floor!=self.grid.floor:
            self.last_plan=self.building_route()
            return self.last_plan
        plan = self.planner.plan(self.grid, self.last, self.start)
        self.last_plan=plan
        return {'found': bool(plan.cells), 'goal_reference': digest(plan.goal), 'waypoint_count': len(plan.waypoints),
                'selection_ms': plan.selection_ms, 'planning_ms': plan.planning_ms}


class BoundedAgent:
    def __init__(self, client, max_rounds=3, max_calls=8, timeout_s=180):
        if max_rounds > 3 or max_calls > 8: raise ValueError('Acceptance limits exceeded')
        self.client, self.max_rounds, self.max_calls, self.timeout = client, max_rounds, max_calls, timeout_s

    def run(self, instruction, tools, frame):
        if frame.get('kind')=='start_view' and 'pose' not in frame:
            raise ValueError('Start-view Agent requires a frozen start pose for local cache identity')
        public_frame={k:frame[k] for k in ['kind','yaw'] if k in frame}
        messages = [{'role': 'system', 'content': SYSTEM_PROMPT+' You can inspect the map with tools. For a resolved instruction, first call goal_region; on the next round call reachable and plan; then finish with the same JSON schema and unchanged grounded expression. At most 3 model rounds. Missing or ambiguous entities require clarification, not a guessed tool call.'},
                    {'role': 'user', 'content': json.dumps({'instruction': instruction, 'frame': public_frame,
                        'catalog': language_catalog(tools.bundle)}, ensure_ascii=False)}]
        started = time.perf_counter(); history = []; count = 0
        context = {'scene': tools.bundle.fingerprint, 'catalog': digest(tools.bundle.catalog), 'frame': frame, 'agent_version': 6,
                   'robot':tools.compiler.profile.fingerprint,'start_cell':tools.start,'observed_grid_version':tools.grid.version,
                   'building_versions':{f:g.version for f,g in (tools.building_grids or {}).items()},
                   'outbound_allowlist_version':1}
        for round_id in range(self.max_rounds):
            if time.perf_counter()-started > self.timeout: return {'status': 'timeout', 'history': history}
            choice=({'type':'function','function':{'name':'plan'}} if tools.last is not None and tools.last_plan is None
                    else 'required' if tools.last_plan is None else 'auto')
            try: response, cached = self.client.request(messages, context, tools=TOOLS, max_output=1600,tool_choice=choice)
            except BudgetExhausted: return {'status': 'budget_exhausted', 'history': history}
            except Exception as e: return {'status': 'api_error', 'error_type': type(e).__name__, 'history': history}
            if time.perf_counter()-started > self.timeout: return {'status': 'timeout', 'history': history}
            try:
                message=response['choices'][0]['message']
                if not isinstance(message,dict):raise ValueError('Malformed model message')
            except (KeyError,IndexError,TypeError,ValueError):
                return {'status':'parse_error','history':history,'calls':count,'rounds':round_id+1}
            messages.append({k:message[k] for k in ['role','content','tool_calls'] if k in message})
            calls = message.get('tool_calls', [])
            if not isinstance(calls,list):return {'status':'parse_error','history':history,'calls':count}
            if not calls:
                try: intent = checked_intent(json.loads(message.get('content', '')), tools.bundle, instruction, 'agent')
                except (ValueError, TypeError): intent = GoalIntent('parse_error', instruction=instruction, source='agent')
                intent=verify_frozen_frame(intent,frame)
                if intent.status=='resolved':
                    if tools.last_plan is None or digest(intent.expression)!=digest(tools.last_expression):
                        return {'status':'grounding_not_verified','intent':asdict(intent),'history':history,'rounds':round_id+1,'calls':count}
                    if not plan_found(tools.last_plan):
                        return {'status':'unreachable','intent':asdict(intent),'history':history,'rounds':round_id+1,'calls':count}
                return {'status': intent.status, 'intent': asdict(intent), 'history': history, 'rounds': round_id+1, 'calls': count}
            for call in calls:
                if count >= self.max_calls: return {'status': 'tool_limit', 'history': history}
                if time.perf_counter()-started > self.timeout: return {'status': 'timeout', 'history': history}
                count += 1
                if not isinstance(call,dict) or not call.get('id') or not isinstance(call.get('function'),dict) or not isinstance(call['function'].get('name'),str):
                    return {'status':'parse_error','history':history,'calls':count,'error_type':'MalformedToolCall'}
                try:
                    args = json.loads(call['function']['arguments'])
                    result = tools.call(call['function']['name'], args)
                except Exception as e: result = {'error': type(e).__name__, 'message': str(e)}
                history.append({'round': round_id+1, 'tool': call['function']['name'], 'result': result, 'cached_model': cached})
                if call['function']['name']=='report_unresolved' and 'error' not in result:
                    return {'status':result['status'],'explanation':result['explanation'],'history':history,'rounds':round_id+1,'calls':count}
                messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(public_tool_result(call['function']['name'],result), ensure_ascii=False)})
        if tools.last_plan is not None:
            intent=verify_frozen_frame(checked_intent({'status':'resolved','expression':tools.last_expression},tools.bundle,instruction,'agent'),frame)
            return {'status':intent.status if plan_found(tools.last_plan) else 'unreachable','intent':asdict(intent),
                    'history':history,'rounds':self.max_rounds,'calls':count,'completed_by':'validated_tool_result'}
        return {'status': 'round_limit', 'history': history, 'calls': count}
