"""Native Responses transport for the existing RuaHarness tool execution loop."""
from __future__ import annotations

import json
import time

import httpx

from .llm import Gateway, _lines, _sse_data, _whole


class ResponsesGateway(Gateway):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.url = self.url.removesuffix('/chat/completions') + '/responses'
        # Assistant ordinal -> original output, including encrypted reasoning.
        self.outputs = []

    def settings(self):
        return {**super().settings(), "api": "responses", "store": False}

    def body(self, messages, tools):
        items = []
        assistant = 0
        for message in messages:
            role, content = message['role'], message.get('content') or ''
            if role == 'assistant':
                if assistant < len(self.outputs):
                    items.extend(self.outputs[assistant])
                else:
                    if content:
                        items.append({'role': 'assistant', 'content': content})
                    for call in message.get('tool_calls') or []:
                        items.append({'type': 'function_call', 'call_id': call['id'],
                                      **call['function']})
                assistant += 1
            elif role == 'tool':
                items.append({'type': 'function_call_output', 'call_id': message['tool_call_id'],
                              'output': content})
            else:
                if isinstance(content, list):
                    parts = []
                    for part in content:
                        if part['type'] == 'text':
                            parts.append({'type': 'input_text', 'text': part['text']})
                        elif part['type'] == 'image_url':
                            spec = part['image_url']
                            parts.append({'type': 'input_image', 'image_url': spec['url'],
                                          'detail': spec.get('detail', 'auto')})
                        else:
                            raise ValueError(f"Unsupported input part: {part['type']}")
                    content = parts
                items.append({'role': role, 'content': content})
        body = {'model': self.model, 'input': items, 'store': False,
                'include': ['reasoning.encrypted_content'], 'stream': self.stream}
        if tools:
            body.update(tools=[{'type': 'function', **t['function'], 'strict': False} for t in tools],
                        tool_choice='auto')
        if self.reasoning_effort:
            body['reasoning'] = {'effort': self.reasoning_effort}
        if self.max_tokens:
            body['max_output_tokens'] = self.max_tokens
        return body

    def ask(self, *args, **kwargs):
        reply = super().ask(*args, **kwargs)
        self.outputs.append(reply.raw_message['_response_output'])
        return reply

    def _convert(self, data, first_s=None):
        if not isinstance(data, dict) or data.get('status') not in ('completed', 'incomplete'):
            return 0, None, f"Unusable response: {str(data)[:300]}"
        output = data.get('output') or []
        complete = data['status'] == 'completed'
        calls, texts, reasoning = [], [], []
        for item in output:
            if item['type'] == 'function_call' and complete:
                calls.append({'id': item['call_id'], 'type': 'function', 'function': {
                    'name': item['name'], 'arguments': item['arguments']}})
            elif item['type'] == 'message':
                texts.extend(p.get('text', p.get('refusal', '')) for p in item.get('content', []))
            elif item['type'] == 'reasoning':
                reasoning.extend(p.get('text', '') for p in item.get('summary', []))
        # An incomplete action must never execute or be replayed as a pending call.
        if not complete:
            output = [i for i in output if i['type'] != 'function_call']
        usage = data.get('usage') or {}
        result = {'choices': [{'message': {'content': '\n'.join(texts), 'tool_calls': calls,
                   'reasoning': '\n'.join(reasoning), '_response_output': output,
                   'model': data.get('model')},
                   'finish_reason': ('tool_calls' if calls else 'stop') if complete else 'length'}],
                  'usage': {'prompt_tokens': usage.get('input_tokens'),
                            'completion_tokens': usage.get('output_tokens'),
                            'prompt_tokens_details': usage.get('input_tokens_details'),
                            'completion_tokens_details': usage.get('output_tokens_details')}}
        if first_s is not None:
            result['first_s'] = first_s
        return 200, result, None

    def _post(self, payload, timeout_s):
        if not self.stream:
            status, data, error = super()._post(payload, timeout_s)
            return self._convert(data) if status == 200 else (status, data, error)
        started = time.monotonic()
        first_s = None
        final = None
        try:
            with self._http.stream('POST', self.url, content=payload, timeout=timeout_s) as response:
                if response.status_code != 200 or 'event-stream' not in response.headers.get('content-type', ''):
                    response.read()
                    status, data, error = _whole(response)
                    return self._convert(data) if status == 200 else (status, data, error)
                for raw in _sse_data(_lines(response.iter_bytes())):
                    if raw == '[DONE]':
                        continue
                    event = json.loads(raw)
                    first_s = first_s if first_s is not None else time.monotonic() - started
                    if event.get('type') in ('response.completed', 'response.incomplete'):
                        final = event['response']
                    elif event.get('type') in ('error', 'response.failed'):
                        return 0, None, str(event)[:500]
                    if time.monotonic() - started > timeout_s:
                        break
        except (httpx.HTTPError, ValueError) as exc:
            if final is None:
                return 0, None, f'{type(exc).__name__}: {exc}'
        if final is None:
            return 0, None, 'Responses stream ended without a completed response'
        return self._convert(final, first_s)
