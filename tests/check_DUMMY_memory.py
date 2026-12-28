"""Exercise only two unchanged memory definitions with DUMMY tokens and a process-local simulated clock."""
import ast,datetime,json,hashlib,sqlite3,sys,re,types
from pathlib import Path
from typing import Any,Optional,Dict,List
import typing
H=Path(__file__).resolve().parents[1];sys.path.insert(0,str(H))
from audit_project import SHA2,sha,config
from prepare_demo import offline,encoding
p=H/'02_phase2_rag_agent_v6.ipynb'
assert sha(p)==SHA2
offline();encoding()
import tiktoken
D=H/'_selftest'/('DUMMY_memory_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));D.mkdir()
clock=types.SimpleNamespace(instant=1000)
clock.time=lambda:clock.instant
turns={}
env={**vars(typing),'Path':Path,'dt':datetime,'DB_DIR':D,'sqlite3':sqlite3,'hashlib':hashlib,'time':clock,'re':re,'json':json,'THREAD_TURN_HISTORY':turns,'TOKENIZER':tiktoken.get_encoding('cl100k_base')}
nb=json.loads(p.read_bytes())
for index,name in [(15,'CrossThreadMemoryStore'),(17,'build_thread_memory_summary')]:
    node=next(x for x in ast.parse(''.join(nb['cells'][index]['source'])).body if getattr(x,'name',None)==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'frozen memory definition','exec'),env)
store=env['CrossThreadMemoryStore'](D/'DUMMY_cache.sqlite',ttl_days=config()['cache_ttl_days'])
assert store.ttl_seconds==30*86400
payload={'DUMMY':True,'token':'test fixture'}
assert store.get_cached_verdict('DUMMY example') is None
store.put_cached_verdict('DUMMY example',payload)
clock.instant+=store.ttl_seconds-1
assert store.get_cached_verdict(' dummy   EXAMPLE ')==payload
assert store.get_cached_verdict('DUMMY example','DUMMY_kb_version') is None
clock.instant+=2
assert store.get_cached_verdict('DUMMY example') is None
store.conn.close()
summarize=env['build_thread_memory_summary']
turns['DUMMY_thread']=[dict(claim='DUMMY turn '+str(i),verdict='DUMMY placeholder') for i in range(1,5)]
s=summarize('DUMMY_thread')
assert 'turn 1' not in s and all('turn '+str(i) in s for i in (2,3,4)) and not summarize('DUMMY_other')
turns['DUMMY_long']=[dict(claim='DUMMY '*900,verdict='DUMMY placeholder')]
assert len(env['TOKENIZER'].encode(summarize('DUMMY_long')))==300
report={'scope':'DUMMY unit tests, no live graph or labels','before_expiry':'hit','after_expiry':'miss','different_kb_version':'miss','simulated_ttl_days':30,'short_term':s,'other_thread':'empty','max_tokens_verified':300}
(D/'DUMMY_memory_checks.json').write_text(json.dumps(report,indent=2))
print('PASS DUMMY memory unit checks',D.name)
