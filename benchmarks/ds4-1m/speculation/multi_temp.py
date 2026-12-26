#!/usr/bin/env python3
import json,urllib.request,time,os,re
PORT=8080; LOG=os.environ.get('PERF_LOG','/home/gopi/strata-deepseek4/logs/maya-ds4-1214-1m.log')
TEMP=float(os.environ.get('TEMP','1.0')); TOK=int(os.environ.get('TOK','384'))
P=[('code','Write a detailed explanation of how RAII works in C++, with examples.'),('ocean','List ten interesting facts about the ocean and explain each in one sentence.')]
def ask(p,mt,seed):
 b={'model':'deepseek-v4.1-flash','messages':[{'role':'user','content':p}],'max_tokens':mt,'stream':False,'seed':seed,'temperature':TEMP,'top_p':0.95,'reasoning_effort':'none'}
 req=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
 off=os.path.getsize(LOG); t=time.time(); d=json.loads(urllib.request.urlopen(req,timeout=1800).read()); dt=time.time()-t
 new=open(LOG,'rb').read()[off:].decode('utf-8','replace')
 line=[l for l in new.splitlines() if 'maya ds4 serve: prompt ' in l and ' generated in ' in l][-1]
 return dt,line
res=[]
for n,p in P:
 ask(p,256,51); dt,line=ask(p,TOK,52)
 m=re.search(r'generated in (\d+) ms \(([\d.]+) tok/s\); CPU lane ([\d.]+)%',line); dec=float(m.group(2)) if m else 0; cpu=float(m.group(3)) if m else 0
 met=json.loads(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/metrics',timeout=10).read()); r=(met.get('requests') or [{}])[0]
 res.append(dec); print(f"{n:5s} temp={TEMP} dec={dec:5.2f} hit={r.get('hit_rate')} cpu={cpu:4.1f}% drafts={r.get('drafts_accepted')}/{r.get('drafts_offered')} wall={dt:.1f}",flush=True)
print('MEAN',round(sum(res)/len(res),2))
