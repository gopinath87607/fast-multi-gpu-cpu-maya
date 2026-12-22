import json,urllib.request,sys,time,os
port=8080
prompt=sys.argv[1] if len(sys.argv)>1 else "Explain why the sky is blue in one sentence."
b={'model':'deepseek-v4.1-flash','messages':[{'role':'user','content':prompt}],'max_tokens':32,'stream':False,'seed':7,'temperature':0.0,'top_p':1.0,'reasoning_effort':'none'}
t=time.time(); d=json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'}),timeout=180).read())
ch=d['choices'][0]['message'].get('content'); print(json.dumps({'content':ch,'finish':d['choices'][0].get('finish_reason'),'usage':d.get('usage'),'wall':round(time.time()-t,2)}))
