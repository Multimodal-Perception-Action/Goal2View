"""Six-round semantic tool Agent; no physics or real API calls at import time."""
from copy import deepcopy
from dataclasses import asdict
import json
import time
from .agent import TOOLS, function, plan_found
from .language import BudgetExhausted, language_catalog, verify_frozen_frame
from .semantic_tools import (SEMANTIC_SYSTEM_PROMPT, SemanticResolutionError,
                             SemanticNavigationTools, checked_semantic_intent,
                             public_semantic_tool_result)
from .types import GoalIntent, digest


SEMANTIC_TOOLS = deepcopy(TOOLS) + [function(
    'rank_entities', 'Locally select the nearest/farthest explicit candidate by exact Mesh footprint distance; ties require clarification.',
    {'select': {'type':'string','enum':['nearest','farthest']},
     'candidates': {'type':'array','items':{'type':'string'},'minItems':1},
     'reference': {'type':'string'}}, ['select','candidates','reference'])]


class BoundedSemanticAgent:
    def __init__(self, client, max_rounds=6, max_calls=12, timeout_s=180):
        if type(max_rounds) is not int or not 1 <= max_rounds <= 6:
            raise ValueError('Semantic Agent permits one to six model rounds')
        if type(max_calls) is not int or not 1 <= max_calls <= 12:
            raise ValueError('Semantic Agent permits one to twelve tool calls')
        if timeout_s <= 0:
            raise ValueError('Positive timeout required')
        self.client, self.max_rounds, self.max_calls, self.timeout = client, max_rounds, max_calls, timeout_s

    def _final_intent(self, payload, instruction, tools, frame):
        return verify_frozen_frame(checked_semantic_intent(payload, tools.bundle, instruction, 'semantic_agent',
                                                         tools.compiler.geometry), frame)

    def _verified_result(self, intent, tools):
        if intent.status != 'resolved':
            return intent.status
        if (not tools.verified_current_plan() or tools.last_expression is None or
                digest(intent.expression) != digest(tools.last_expression)):
            return 'grounding_not_verified'
        return 'resolved' if plan_found(tools.last_plan) else 'unreachable'

    def run(self, instruction, tools, frame, cache_context=None):
        if not isinstance(tools, SemanticNavigationTools):
            raise TypeError('Use SemanticNavigationTools for shared selector validation')
        if frame.get('kind') == 'start_view' and 'pose' not in frame:
            raise ValueError('Frozen start-view pose required for local cache identity')
        tools.reset_dialogue(frame)
        public_frame = {k: frame[k] for k in ['kind','yaw'] if k in frame}
        prompt = SEMANTIC_SYSTEM_PROMPT + '''
You may use the provided local tools to inspect candidate entities, resolve
selectors, compute a goal region and check a plan. Choose the tool order yourself.
Before reporting a resolved goal, goal_region and plan must both have completed
for that same expression on the current map. A reachable result alone is not a
verified plan. Never change an accepted goal merely because it is unreachable.
Finish with the same JSON status/expression schema. You have at most six model
rounds and twelve tool calls. Missing information requires clarification.
'''
        prompt += f'\nActual limits for this run: {self.max_rounds} model rounds and {self.max_calls} tool calls.\n'
        messages = [{'role':'system','content':prompt},
                    {'role':'user','content':json.dumps({'instruction':instruction,
                        'reference_frame':public_frame,'catalog':language_catalog(tools.bundle)}, ensure_ascii=False)}]
        context = {'scene':tools.bundle.fingerprint,'catalog':digest(tools.bundle.catalog),
                   'frame':frame,'agent_version':'semantic-v2','robot':tools.compiler.profile.fingerprint,
                   'start_cell':tools.start,'observed_grid_version':tools.grid.version,
                   'building_versions':{f:g.version for f,g in (tools.building_grids or {}).items()},
                   'outbound_allowlist_version':'semantic-v1','experiment_context':cache_context or {}}
        started = time.perf_counter()
        history = []
        count = 0
        seen_ids = set()

        def finish(status, rounds, **extra):
            extra.setdefault('intent', None)
            return dict(status=status, history=history, rounds=rounds, calls=count,
                        elapsed_s=time.perf_counter()-started, **extra)

        for round_id in range(self.max_rounds):
            if time.perf_counter()-started > self.timeout:
                return finish('timeout', round_id)
            try:
                response, cached = self.client.request(messages, context, tools=SEMANTIC_TOOLS,
                                                      max_output=2400, tool_choice='auto')
            except BudgetExhausted:
                return finish('budget_exhausted', round_id+1)
            except Exception as exc:
                return finish('api_error', round_id+1, error_type=type(exc).__name__)
            if time.perf_counter()-started > self.timeout:
                return finish('timeout', round_id+1)
            try:
                message = response['choices'][0]['message']
                if not isinstance(message, dict): raise ValueError('Malformed message')
            except (KeyError, IndexError, TypeError, ValueError):
                return finish('parse_error', round_id+1)
            messages.append({k:message[k] for k in ['role','content','tool_calls'] if k in message})
            calls = message.get('tool_calls') or []
            if not isinstance(calls, list):
                return finish('parse_error', round_id+1)
            if not calls:
                try:
                    payload = json.loads(message.get('content', ''))
                    intent = self._final_intent(payload, instruction, tools, frame)
                except (ValueError, TypeError):
                    intent = GoalIntent('parse_error', instruction=instruction, source='semantic_agent')
                return finish(self._verified_result(intent,tools), round_id+1, intent=asdict(intent))
            for call in calls:
                if count >= self.max_calls:
                    return finish('tool_limit', round_id+1)
                if time.perf_counter()-started > self.timeout:
                    return finish('timeout', round_id+1)
                count += 1
                if (not isinstance(call,dict) or not isinstance(call.get('id'),str) or not call['id'] or
                    call['id'] in seen_ids or not isinstance(call.get('function'),dict) or
                    not isinstance(call['function'].get('name'),str)):
                    return finish('parse_error', round_id+1, error_type='MalformedToolCall')
                seen_ids.add(call['id'])
                name = call['function']['name']
                try:
                    args = json.loads(call['function']['arguments'])
                    if not isinstance(args,dict): raise ValueError('Tool arguments must be an object')
                    result = tools.call(name,args)
                except SemanticResolutionError as exc:
                    result = {'status':exc.status,'error':exc.code,'details':exc.details}
                except Exception as exc:
                    result = {'status':'tool_error','error':type(exc).__name__}
                history.append({'round':round_id+1,'tool':name,'result':result,'cached_model':cached})
                if name == 'report_unresolved' and 'error' not in result:
                    intent = GoalIntent(result['status'],instruction=instruction,
                                        explanation=result.get('explanation',''),source='semantic_agent')
                    return finish(result['status'], round_id+1, explanation=intent.explanation,
                                  intent=asdict(intent))
                messages.append({'role':'tool','tool_call_id':call['id'],
                                 'content':json.dumps(public_semantic_tool_result(name,result),ensure_ascii=False)})
        if tools.last_expression is not None and tools.verified_current_plan():
            intent = self._final_intent({'status':'resolved','expression':tools.last_expression},
                                        instruction,tools,frame)
            return finish(self._verified_result(intent,tools),self.max_rounds,intent=asdict(intent),
                          completed_by='validated_tool_result')
        return finish('round_limit',self.max_rounds)
