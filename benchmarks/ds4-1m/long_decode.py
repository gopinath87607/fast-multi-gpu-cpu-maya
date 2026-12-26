#!/usr/bin/env python3
import json,urllib.request,time,os,re
PORT=8080; LOG=os.environ.get('PERF_LOG','/home/gopi/strata-deepseek4/logs/maya-ds4-1214-1m-fast.log')
PROMPT=os.environ.get('PROMPT','Write a detailed explanation of how RAII works in C++, with examples.')
WARM=int(os.environ.get('WARM','512')); MEAS=int(os.environ.get('MEAS','512'))
def ask(mt,seed=52):
 b={'model':'deepseek-v4.1-flash','messages':[{'role':'user','content':PROMPT}],'max_tokens':mt,'stream':False,'seed':seed,'temperature':0.0,'top_p':1.0}
 req=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
 off=os.path.getsize(LOG); t=time.time(); d=json.loads(urllib.request.urlopen(req,timeout=1800).read()); dt=time.time()-t
 new=open(LOG,'rb').read()[off:].decode('utf-8','replace')
 lines=[l for l in new.splitlines() if 'maya ds4 serve: prompt ' in l and ' generated in ' in l]
 m=re.search(r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s',lines[-1] if lines else '')
 return dt,(m.groups() if m else None),new
ask(WARM,51); dt,mg,new=ask(MEAS,52)
met=json.loads(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/metrics',timeout=10).read()); r=(met.get('requests') or [{}])[0]
line=[l for l in new.splitlines() if 'maya ds4 serve: prompt ' in l and ' generated in ' in l][-1] if new else ''
print('WALL',round(dt,2),'DECODE',r.get('decode_tok_s'),'HIT',r.get('hit_rate'),'CPU',([l for l in line.split(';') if 'CPU lane' in l][0].strip() if ';' in line else '?'))
print(line[:240])
