import json,urllib.request,os,re,time
PORT=8080; LOG=os.environ.get('PERF_LOG','/home/gopi/strata-deepseek4/logs/maya-ds4-1214-1m.log')
p=("Repeat the following code exactly, preserving comments and indentation:\n\n"
   "```python\ndef compute_total(items):\n    total = 0\n    for item in items:\n        if item is not None:\n            total += item\n    return total\n```\n\n"
   "Now write the same function exactly again, twice, and end with DONE.")
b={'model':'deepseek-v4.1-flash','messages':[{'role':'user','content':p}],'max_tokens':256,'stream':False,'seed':62,'temperature':0.0,'top_p':1.0,'reasoning_effort':'none'}
req=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
off=os.path.getsize(LOG); t=time.time(); d=json.loads(urllib.request.urlopen(req,timeout=300).read()); dt=time.time()-t
new=open(LOG,'rb').read()[off:].decode('utf-8','replace')
for k in ('maya ds4 serve: prompt ','prompt lookup:','drafts '):
 for l in new.splitlines():
  if k in l: print(l[:240])
print('wall',round(dt,1),'tokens',d.get('usage',{}).get('completion_tokens'))
