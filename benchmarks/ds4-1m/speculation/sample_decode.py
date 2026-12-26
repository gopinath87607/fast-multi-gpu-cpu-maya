#!/usr/bin/env python3
import json,urllib.request,time,os,re
PORT=8080; LOG=os.environ.get('PERF_LOG','/home/gopi/strata-deepseek4/logs/maya-ds4-1214-1m.log')
TEMP=float(os.environ.get('TEMP','1.0')); TOK=int(os.environ.get('TOK','512')); WARM=int(os.environ.get('WARM','256'))
P=os.environ.get('PROMPT','Write a detailed explanation of how RAII works in C++, with examples.')
def ask(p,mt,seed):
 b={'model':'deepseek-v4.1-flash','messages':[{'role':'user','content':p}],'max_tokens':mt,'stream':False,'seed':seed,'temperature':TEMP,'top_p':0.95,'reasoning_effort':os.environ.get('EFFORT','none')}
 req=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
 off=os.path.getsize(LOG); t=time.time(); d=json.loads(urllib.request.urlopen(req,timeout=1800).read()); dt=time.time()-t
 new=open(LOG,'rb').read()[off:].decode('utf-8','replace')
 line=[l for l in new.splitlines() if 'maya ds4 serve: prompt ' in l and ' generated in ' in l][-1]
 dr=[l for l in new.splitlines() if 'drafts ' in l and 'kept' in l]
 lk=[l for l in new.splitlines() if 'prompt lookup:' in l]
 return dt,line,(dr[-1] if dr else ''),(lk[-1] if lk else '')
ask(P,WARM,51); dt,line,dr,lk=ask(P,TOK,52)
met=json.loads(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/metrics',timeout=10).read()); r=(met.get('requests') or [{}])[0]; t=met.get('tiers',{}).get('now',{})
m=re.search(r'generated in (\d+) ms \(([\d.]+) tok/s\); CPU lane ([\d.]+)%',line); dec=float(m.group(2)) if m else 0; cpu=float(m.group(3)) if m else 0
print(f"temp={TEMP} dec={dec:.2f} hit={r.get('hit_rate')} cpu={cpu:.1f}% drafts={r.get('drafts_accepted')}/{r.get('drafts_offered')} rounds={t.get('draft_rounds')} wall={dt:.1f}")
print(line[:230]); print(dr[:220] if dr else 'no drafts'); print(lk[:180] if lk else 'no lookup')
