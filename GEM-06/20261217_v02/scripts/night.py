"""Linux controller. Each timed process group belongs only to this job."""
import os,sys,signal,subprocess,time,fcntl,json,hashlib,shutil,zipfile,traceback
from pathlib import Path
from datetime import datetime
D=Path(__file__).resolve().parents[1]
BASE=Path('/opt/hhi')
S=D/'scripts';G=D/'baseline/gvhmr';X=D/'baseline/gemx';E=D/'evaluation';O=D/'optimization';R=D/'renders';L=D/'logs';P=D/'results'
Q=json.loads((D/'manifests/queue.json').read_bytes())
python={k:str(BASE/'envs'/k/'bin/python') for k in ('gemx','gvhmr')}
projects={'gemx':BASE/'projects/GEM-X','gvhmr':BASE/'projects/GVHMR'}
start=time.monotonic()
deadline=start+8*3600
class Pause(Exception):pass
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,x):
 t=p.with_suffix('.writing');t.write_text(json.dumps(x,ensure_ascii=False,indent=1));t.replace(p)
def progress(msg):
 line=datetime.now().isoformat(timespec='seconds')+' '+msg
 print(line,flush=True)
 save(L/'progress.json',dict(message=line,pid=os.getpid(),elapsed=round(time.monotonic()-start)))
def guard():
 if (D/'STOP').exists():raise Pause('STOP requested')
 if time.monotonic()>deadline-100:raise Pause('8h budget')
 if shutil.disk_usage(D).free<12*1024**3:raise Pause('disk below 12 GiB')
def invoke(name,env,script,args,limit):
 guard();progress(name)
 log=L/(name+'.log')
 with log.open('ab') as fp:
  cmd=[python[env],'-B','-u',str(S/script),*map(str,args)]
  begin=time.monotonic()
  p=subprocess.Popen(cmd,cwd=projects[env],stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   while p.poll() is None:
    guard()
    if time.monotonic()-begin>limit:raise TimeoutError(name)
    try:p.wait(timeout=4)
    except subprocess.TimeoutExpired:pass
  finally:
   if p.poll() is None:
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:p.wait(timeout=8)
    except subprocess.TimeoutExpired:pass
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    p.wait()
   with (L/'timing.tsv').open('a') as f:print(name,p.returncode,round(time.monotonic()-begin,2),sep='\t',file=f)
  if p.returncode:raise RuntimeError(name+' exit '+str(p.returncode))
def paths(c,stage):
 j=G/c
 if stage=='prep':
  fs=[j/f for f in ('prep.json','tracks.json','input_30fps.mp4','tracking_history.pt','observation_masks.json','tracking_summary.json')]
  info=read(fs[0]);assert info['both']>0 and len(info['ids'])==2
  assert sha(fs[1])==info['track_hash'] and sha(fs[2])==info['video_hash']
 elif stage=='gem':
  fs=[j/'gem.json']+[X/c/(t+'.pt') for t in 'AB']+[j/('gem_'+t+'.npz') for t in 'AB']
  assert read(fs[0])['sha']==[sha(f) for f in fs[1:3]]
 elif stage in ('A','B'):
  fs=[j/(stage+'.json'),j/f'person_{stage}/input_30fps/hmr4d_results.pt',j/('gv_'+stage+'.npz')]
  assert read(fs[0])['sha']==sha(fs[1])
 elif stage=='flow':fs=[j/'flow.npz']
 elif stage=='render':
  fs=[R/'records'/(c+'.json'),R/'videos'/(c+'.mp4')]
  assert sha(fs[1])==read(fs[0])['sha256']
 else:
  fs=[j/(stage+'.json'),j/(stage+'.npz')]
  if read(fs[0])['decision']!='SKIP(clean)':fs.append(j/('v11_'+stage[-1]+'.pt'))
 return {str(f.relative_to(D)):sha(f) for f in fs}
def stage(i,action):
 row=Q[i];c=row['clip_id'];name=row['code']+'_'+action;marker=L/'checks'/(name+'.json')
 guard()
 if marker.exists():
  if paths(c,action)!=read(marker):raise Pause('checkpoint changed '+name)
  return True
 if action in ('prep','gem','A','B','flow') and (E/'frozen.json').exists():return False
 env='gemx' if action in ('gem','render') else 'gvhmr'
 for attempt in range(2):
  try:
   if action=='flow':invoke(name,env,'capture.py',[G/c],600)
   elif action=='render':invoke(name,env,'render.py',[c],1800)
   else:invoke(name,env,'worker.py',[action,i],1200)
   save(marker,paths(c,action));return True
  except Pause:raise
  except Exception as ex:
   progress('ERROR '+str(ex))
   with (L/'failures.log').open('a') as f:traceback.print_exc(file=f)
   if action=='prep' and (G/c/'prep.json').exists():break
   if attempt or action=='render':break
   time.sleep(3)
 return False
def bundle(label):
 dest=P/(label+'.zip');temp=dest.with_suffix('.partial')
 files=list((D/'manifests').glob('*.json'))+list(E.glob('*.*'))+list(O.glob('*.*'))+list(L.glob('*.log'))+list(L.glob('*.tsv'))+list(L.glob('checks/*.json'))+list(R.glob('records/*.json'))+list(R.glob('jobs/*/logs/*.log'))
 for row in Q:
  job=G/row['clip_id']
  files.extend(job.glob('*.json'));files.extend(job.glob('*.npz'))
 with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for f in files:
   if f.is_file() and f.suffix in ('.csv','.tsv','.json','.npz','.log') and f.stat().st_size<40*1024**2:z.write(f,f.relative_to(D).as_posix())
 with zipfile.ZipFile(temp) as z:assert z.testzip()==None
 temp.replace(dest);print('RETURN',dest,sha(dest),flush=True)
def movies():
 paths=[p for p in sorted((R/'videos').glob('*.mp4')) if (R/'records'/(p.stem+'.json')).exists() and sha(p)==read(R/'records'/(p.stem+'.json'))['sha256']]
 if not paths:return
 tmp=P/'quad.partial'
 with zipfile.ZipFile(tmp,'w') as z:
  for p in paths:z.write(p,p.name)
 with zipfile.ZipFile(tmp) as z:assert z.testzip()==None
 tmp.replace(P/'quad.zip')
def run():
 progress('verifying package')
 assert D==BASE/'work/GEM-06/20261217_v02'
 for n,h in read(D/'manifests/hashes.json').items():
  if sha(D/n)!=h:raise Pause('package mismatch '+n)
 ident=sha(D/'manifests/hashes.json')
 if (L/'identity.json').exists() and read(L/'identity.json')!=ident:raise Pause('version changed')
 save(L/'identity.json',ident)
 assert shutil.which('ffprobe') and shutil.which('ffmpeg')
 if shutil.which('nvidia-smi'):subprocess.run(['nvidia-smi','--query-gpu=name,memory.free,memory.total','--format=csv'],timeout=20)
 assert len(Q)==30 and len({x['clip_id'] for x in Q})==30
 invoke('preflight','gemx','worker.py',['check'],300)
 progress('PREFLIGHT_OK')
 order=sorted(range(len(Q)),key=lambda i:([3,12,16,19,21,23].index(i+1) if i+1 in [3,12,16,19,21,23] else 10+i))
 status={};good=[]
 for i in order:
  r=Q[i];c=r['clip_id'];(G/c).mkdir(exist_ok=True)
  result=status[c]={}
  if stage(i,'prep'):
   for tag in ['gem','A','B','flow']:result[tag]=stage(i,tag)
   if all(result.values()):good.append(i)
  else:result['prep']=False
  save(L/'baseline.json',status);save(E/'coverage.json',status)
  progress(f'baseline {len(status)}/30 paired={len(good)}')
  if len(status)==3 and not good and not (E/'frozen.json').exists():raise Pause('first three baseline pairs failed; inspect logs')
 if not good:raise Pause('no pairs')
 invoke('evaluation','gemx','depth.py',[],3000)
 progress('evaluation '+str(read(E/'summary.json')))
 plan={}
 for i in good:
  c=Q[i]['clip_id'];j=G/c;p=read(j/'prep.json')
  if not (O/(c+'.json')).exists():continue
  plan[c]=[0,p['frames'],p['frames'],p['video_hash'],p['track_hash'],read(j/'A.json')['sha'],read(j/'B.json')['sha'],*read(j/'gem.json')['sha'],read(O/(c+'.json'))['sha']]
 save(E/'plan.json',plan)
 bundle('numeric')
 # Prioritize six visual cases before secondary gate inference.
 def render(ids):
  for i in ids:
   c=Q[i]['clip_id']
   if c in plan:
    stage(i,'render')
    progress('rendered '+str(len(list((R/'records').glob('*.json')))))
 render([i for i in good if i<30 and i+1 in (3,12,16,19,21,23)])
 movies()
 for i in good:
  for t in 'AB':stage(i,'gate_'+t)
 bundle('with_gate')
 render(sorted([i for i in good if i+1 not in (3,12,16,19,21,23)],key=lambda i:Q[i]['group']=='test'))
 return 'QUEUE_FINISHED' if len(plan)==30 and len(list((R/'records').glob('*.json')))==30 else 'QUEUE_PARTIAL'
if __name__=='__main__':
 for folder in (L,L/'checks',G,X,E,O,P,R/'videos',R/'records',R/'jobs',D/'tmp'):folder.mkdir(parents=True,exist_ok=True)
 with (L/'night.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:sys.exit('Already running')
  state='FAILED'
  try:state=run()
  except Pause as e:state='PAUSED '+str(e)
  except Exception:traceback.print_exc()
  progress(state)
  if (E/'coverage.json').exists() and shutil.disk_usage(D).free>3*1024**3:
   try:bundle('GEM06_return');movies()
   except Exception:traceback.print_exc();state+=' PACK_ERROR'
  progress(state+' | videos='+str(len(list((R/'records').glob('*.json')))))
