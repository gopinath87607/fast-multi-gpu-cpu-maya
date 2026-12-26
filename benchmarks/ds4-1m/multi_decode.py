#!/usr/bin/env python3
import json,urllib.request,time,os,re
PORT=8080; LOG=os.environ.get('PERF_LOG','/home/gopi/strata-deepseek4/logs/maya-ds4-1214-1m-fast.log')
P=[('code','Write a detailed explanation of how RAII works in C++, with examples.'),('ocean','List ten interesting facts about the ocean and explain each in one sentence.')]
def ask(p,mt,seed):
 b={'model':'deepseek-v4.1-flash','messages':[{'role':'user','content':p}],'max_tokens':mt,'stream':False,'seed':seed,'temperature':0.0,'top_p':1.0}
 req=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
 off=os.path.getsize(LOG); t=time.time(); d=json.loads(urllib.request.urlopen(req,timeout=1800).read()); dt=time.time()-t
 new=open(LOG,'rb').read()[off:].decode('utf-8','replace'); l=[x for x in new.splitlines() if 'maya ds4 serve: prompt ' in x and ' generated in ' in x][-1]
 m=re.search(r'generated in (\d+) ms \(([\d.]+) tok/s\); CPU lane ([\d.]+)%',l)
 met=json.loads(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/metrics',timeout=10).read()); r=(met.get('requests') or [{}])[0]
 return float(m.group(2)) if m else 0, float(m.group(3)) if m else 0, r.get('hit_rate'), dt
res=[]
for n,p in P:
 ask(p,512,51); d,c,h,w=ask(p,512,52); res.append((d,c,h)); print(f'{n:5s} dec={d:5.2f} hit={h} cpu={c:4.1f}% wall={w:.1f}s',flush=True)
print('MEAN',round(sum(x[0] for x in res)/len(res),2),'HIT',round(sum(x[2] or 0 for x in res)/len(res),3),'CPU',round(sum(x[1] for x in res)/len(res),1),flush=True)
