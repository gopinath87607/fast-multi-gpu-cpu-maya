#!/usr/bin/env python3
import json,urllib.request,time,os,re
PORT=8080; LOG=os.environ.get('PERF_LOG','/home/gopi/strata-deepseek4/logs/maya-ds4-1214-1m-fast.log')
LONG=('In a distant valley, engineers built a bridge across a wide river. '*700)+'\nWhat did the engineers build, and where?'
CODE='Write a detailed explanation of how RAII works in C++, with examples.'
def ask(p,mt,seed):
 b={'model':'deepseek-v4.1-flash','messages':[{'role':'user','content':p}],'max_tokens':mt,'stream':False,'seed':seed,'temperature':0.6,'top_p':0.95}
 req=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
 off=os.path.getsize(LOG); t=time.time(); d=json.loads(urllib.request.urlopen(req,timeout=1800).read()); dt=time.time()-t
 new=open(LOG,'rb').read()[off:].decode('utf-8','replace')
 lines=[l for l in new.splitlines() if 'maya ds4 serve: prompt ' in l and ' generated in ' in l]
 lk=[l for l in new.splitlines() if 'prompt lookup:' in l]
 dr=[l for l in new.splitlines() if 'drafts ' in l and 'kept' in l]
 return dt, lines[-1] if lines else '', lk[-1] if lk else '', dr[-1] if dr else ''
def metrics():
 d=json.loads(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/metrics',timeout=10).read()); t=d.get('tiers',{}).get('now',{}); r=(d.get('requests') or [{}])[0]
 return d,t,r
# long prompt
dt,line,lk,dr=ask(LONG,8,54); d,t,r=metrics()
print('LONG',round(dt,1),'s |',line[:210])
print('  request:',{k:r.get(k) for k in ('prompt_tokens','prefill_tok_s','decode_tok_s','hit_rate')})
print('  engram:',{k:t.get(k) for k in ('engram_ms','eg_cache_rows','eg_cache_cap','eg_cache_row_bytes','eg_lookup_rows','eg_lookup_hits','eg_lookup_reads')},'expert:',{k:t.get(k) for k in ('vram_hit','cpu','ram')})
print('  lookup:',lk[:180] if lk else 'none')
# decode code
dt,line,lk,dr=ask(CODE,256,52); d,t,r=metrics()
print('CODE256',round(dt,1),'s |',line[:210])
print('  request:',{k:r.get(k) for k in ('prompt_tokens','prefill_tok_s','decode_tok_s','hit_rate','drafts_offered','drafts_accepted')})
print('  engram:',{k:t.get(k) for k in ('engram_ms','eg_cache_rows','eg_cache_cap','eg_lookup_rows','eg_lookup_hits','eg_lookup_reads')},'expert:',{k:t.get(k) for k in ('vram_hit','cpu','ram')})
print('  lookup:',lk[:180] if lk else 'none')
