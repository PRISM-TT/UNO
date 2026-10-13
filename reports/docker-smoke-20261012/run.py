import json,sys,time,traceback,threading
from pathlib import Path
sys.path.insert(0, '/tmp/uno-runpod-organizer-20261012/src')
from triad_uno import event,event_runner
out=Path(__file__).parent
lock=threading.Lock()
def log(name, data):
 with lock:
  with (out/name).open('a') as f:f.write(json.dumps({'time':time.time(),**data})+'\n')
orig=event_runner.AgentProcess.request
def request(proc,message,timeout):
 tick=time.monotonic()
 try:
  reply=orig(proc,message,timeout)
  log('requests.jsonl',{'request':message,'response':reply,'seconds':time.monotonic()-tick})
  return reply
 except BaseException:
  log('errors.jsonl',{'request':message,'traceback':traceback.format_exc(),'stderr':proc.stderr_data.decode(errors='replace')})
  raise
event_runner.AgentProcess.request=request
orig_diag=event_runner.AgentProcess.diagnostics
def diag(proc):
 return {**orig_diag(proc),'stderr':proc.stderr_data.decode(errors='replace')}
event_runner.AgentProcess.diagnostics=diag
start=time.monotonic()
try:
 standings=event.run_event(json.loads((out/'event.json').read_text()),out/'round')
 records=[json.loads(p.read_text()) for p in (out/'round/results').glob('*.json')]
 times=[(r['diagnostics']['execution_end_ns']-r['diagnostics']['execution_start_ns'])/1e9 for r in records]
 summary={'status':'completed','games':len(records),'wall_seconds':time.monotonic()-start,'match_seconds':times,'faults':sum(len(r['faults']) for r in records),'fallbacks':sum(sum(r['fallbacks'].values()) for r in records),'turns':sum(r['turns'] for r in records),'standings':standings}
 for r in records:
  for fault in r['faults']:log('errors.jsonl',{'game':r['game'],**fault})
except BaseException:
 log('errors.jsonl',{'traceback':traceback.format_exc()})
 summary={'status':'failed','wall_seconds':time.monotonic()-start,'traceback':traceback.format_exc()}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
if summary['status']!='completed':sys.exit(1)
