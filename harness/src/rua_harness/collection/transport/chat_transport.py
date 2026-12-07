"""Lossless text/image/function-turn mapping for EasyRouter's Responses-only reasoning support."""
import time
def to_responses(body):
    items=[]
    for message in body['messages']:
        role=message['role']
        if role=='tool':
            items.append({'type':'function_call_output','call_id':message['tool_call_id'],'output':message.get('content') or ''});continue
        content=message.get('content')
        if content:
            parts=[]
            for part in ([{'type':'text','text':content}] if isinstance(content,str) else content):
                if part['type']=='text':parts.append({'type':'output_text' if role=='assistant' else 'input_text','text':part['text']})
                elif part['type']=='image_url':
                    value=part['image_url'];parts.append({'type':'input_image','image_url':value['url'],'detail':value.get('detail','auto')})
                else:raise ValueError('Unmapped content type '+part['type'])
            items.append({'role':role,'content':parts})
        for call in message.get('tool_calls',[]):
            items.append({'type':'function_call','call_id':call['id'],'name':call['function']['name'],'arguments':call['function']['arguments']})
    out={'model':body['model'],'input':items,'stream':False}
    for key in ('temperature','parallel_tool_calls'): 
        if key in body:out[key]=body[key]
    if body.get('max_tokens'):out['max_output_tokens']=body['max_tokens']
    if body.get('reasoning_effort'):out['reasoning']={'effort':body['reasoning_effort']}
    if body.get('tools'):out['tools']=[{'type':'function',**t['function']} for t in body['tools']]
    choice=body.get('tool_choice')
    if choice is not None:out['tool_choice']=({'type':'function','name':choice['function']['name']} if isinstance(choice,dict) else choice)
    return out
def to_chat(data):
    content=[];calls=[]
    for item in data.get('output',[]):
        if item['type']=='message':content.extend(p.get('text','') for p in item.get('content',[]) if p.get('type')=='output_text')
        elif item['type']=='function_call':calls.append({'id':item['call_id'],'type':'function','function':{'name':item['name'],'arguments':item['arguments']}})
    message={'role':'assistant','content':'\n'.join(content) or None}
    if calls:message['tool_calls']=calls
    u=data.get('usage') or {};usage={'prompt_tokens':u.get('input_tokens',0),'completion_tokens':u.get('output_tokens',0),'total_tokens':u.get('total_tokens',0)}
    return {'id':data.get('id','response'),'object':'chat.completion','created':int(time.time()),'model':data.get('model'),'choices':[{'index':0,'message':message,'finish_reason':'tool_calls' if calls else ('length' if data.get('status')=='incomplete' else 'stop')}],'usage':usage}
