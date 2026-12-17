"""GEM-06 B. All xyz in camera metres, sample rate 30 Hz."""
import numpy as np
from scipy.ndimage import median_filter,uniform_filter1d
from scipy.signal import savgol_filter
from metrics import measures,alignment
from pathlib import Path
import csv,json,sys,hashlib,traceback
D=Path(__file__).resolve().parents[1]
E=D/'evaluation';O=D/'optimization'
G=D/'baseline/gvhmr'
def read(p):return json.loads(p.read_bytes())
def dump(p,x):
 t=p.with_suffix('.part');t.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8");t.replace(p)
def save(p,rows):
 if not rows:return
 t=p.with_suffix('.part')
 with t.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
 t.replace(p)
def runs(m):
 d=np.diff(np.r_[0,m.astype(int),0])
 return zip(np.flatnonzero(d==1),np.flatnonzero(d==-1))
def clean(z,k):
 mid=median_filter(z,7,mode='nearest')
 mad=median_filter(abs(z-mid),9,mode='nearest')
 flag=abs(z-mid)>np.maximum(.018*z,k*1.4826*mad)
 y=z.copy()
 for a,b in runs(flag):
  if a==0 or b>=len(z) or b-a>3:continue
  if (z[a]-z[a-1])*(z[b]-z[b-1])<0 and abs(z[b]-z[a-1])<.05*z[a]:
   y[a:b]=np.linspace(z[a-1],z[b],b-a+2)[1:-1]
 return y
def euro(z):
 y=z.copy();v=0.
 for j in range(1,len(z)):
  v=.17*30*(z[j]-z[j-1])+.83*v
  fc=1.8+.9*abs(v)
  y[j]=y[j-1]+(z[j]-y[j-1])/(1+30/(2*np.pi*fc))
 return y
def smooth(z,speed,weight,span):
 # Symmetric, local and zero-phase on the interior. Keep endpoints.
 if len(z)<span:return z.copy()
 low=uniform_filter1d(z,span,mode='nearest')
 edge=np.minimum(np.arange(len(z)),np.arange(len(z))[::-1])
 k=np.clip(weight*(1-.88*speed),0,.96)*np.minimum(1,edge/(span//2))
 return z+k*(low-z)
def apply(r,name):
 method,span,strength,k=name.split('_');span=int(span);strength=float(strength);k=float(k)
 x,m=r['x'],r['m'];z=x[:,2];new=z.copy()
 if method=='B10' and not r['verified']:return None
 for a,b in runs(m):
  if b-a<5:continue
  q=z[a:b];sl=slice(a,b)
  trend=median_filter(np.diff(np.log(q),prepend=np.log(q[0])),5,mode='nearest')
  image=median_filter(r['motion'][sl],3,mode='nearest')
  size=median_filter(np.gradient(np.log(r['crop'][sl,2])),5,mode='nearest')
  speed=np.clip(np.maximum.reduce([abs(trend)/.012,image/.021,abs(size)/.018]),0,1)
  if method=='B02' or method=='B03':y=uniform_filter1d(q,span,mode='nearest')
  elif method=='B04':y=savgol_filter(q,span,2) if len(q)>=span else q
  elif method=='B05':y=euro(q)
  elif method=='B06':y=clean(q,k)
  elif method=='B10':
   scale=r['cam'][sl,0]
   if np.min(scale)<=0:return None
   y=2*r['K'][sl,0,0]/(smooth(clean(scale,k),speed,strength,span)*r['crop'][sl,2]+1e-9)
  else:
   obs=1-r['conf'][sl]
   w=strength if method!='B11' else strength*(1+.45*r['overlap'][sl]+.25*obs)
   y=smooth(q if method=='B07' else clean(q,k),speed,w,span)
  new[sl]=y
 if method in ('B09','B10','B11'):return x*(new/z)[:,None]
 y=x.copy();y[:,2]=new;return y
def project(x,K):return (x[:,:2]/x[:,2:])*K[:,[0,1],[0,1]]+K[:,:2,2]
def calc(x,r):
 m=r['m'];flow=r['flow'];K=r['K']
 a=measures(x,m);a.update(alignment(x,m,flow))
 dv=np.diff(x[:,2]);valid=m[2:]&m[1:-1]&m[:-2]
 a['reverse']=float(((dv[1:]*dv[:-1]<0)&(np.minimum(abs(dv[1:]),abs(dv[:-1]))>.01))[valid].mean())
 a['zmax']=float(abs(dv[m[1:]&m[:-1]]).max())
 return a
def setup(r):
 x=r['x'];m=r['m'];flow=r['flow'];K=r['K']
 if m.sum()<45 or np.min(x[:,2])<=0 or not np.isfinite(x).all():raise ValueError('insufficient valid depth')
 r['motion']=np.r_[0,np.nan_to_num(np.linalg.norm(flow,axis=1)/r['crop'][1:,2])]
 r['conf']=np.clip(np.nan_to_num(r['kp'][:,:,-1].mean(1)),0,1)
 r['px']=project(x,K);r['base']=calc(x,r)
 f=np.linalg.norm(flow,axis=1)
 ok=np.isfinite(f)&m[1:]&m[:-1]
 r['fast']=ok&(f>=max(.5,float(np.percentile(f[ok],90)))) if ok.any() else ok
 r['long']=np.convolve(m.astype(int),np.ones(16),'valid')==16
 return r
def evaluate(y,r):
 b=r['base'];m=r['m'];x=r['x'];flow=r['flow']
 if y is None or not np.isfinite(y).all() or np.min(y[:,2])<=0:return dict(ok=False,reason='missing_scale_or_invalid',score=-1.)
 a=calc(y,r);px=project(y,r['K']);mask=r['fast'];long=r['long']
 def gain(p):
  f=flow[mask]
  return float(np.sum(np.diff(p,axis=0)[mask]*f)/max(1e-12,np.sum(f*f)))
 def amp(p):return np.percentile(np.abs(p[15:,2]-p[:-15,2])[long],95) if long.any() else 0.
 g0=gain(r['px']);g=gain(px)
 dr=float(np.max(np.linalg.norm(px[m]-r['px'][m],axis=1)/r['crop'][m,2]))
 changes=[1-a[key]/max(1e-10,b[key]) if b[key]>1e-9 else 0. for key in ['z95','zAcc95','zJerk95','reverse','zmax']]
 issues=[]
 if mask.sum()<10 or g0<=.05 or (a.get('flowCorr0') or 0)<.15:issues.append('weak_flow')
 if g<.95*g0:issues.append('fast_loss')
 if dr>.01:issues.append('reprojection')
 if m.mean()<.9 or long.sum()<30:issues.append('coverage')
 change=float(abs(amp(y)-amp(x))/max(.02,amp(x)))
 if change>.05:issues.append('long_motion')
 if a.get('lagFrames')!=0:issues.append('lag')
 if min(changes[:3])<-.02 or min(changes[1:3])<.10 or changes[4]<-.05:issues.append('stability')
 if not np.array_equal(y[~m],x[~m]) and not np.allclose(y[~m],x[~m]):issues.append('gap')
 score=float(np.dot(np.clip(changes,-1,1),[.15,.3,.3,.15,.1]))
 return dict(a,ok=not issues,reason=','.join(issues),score=score,fast0=g0,fast=g,longChange=change,reprojection=dr,**dict(zip(['dropZ','dropAcc','dropJerk','dropReverse','dropMax'],map(float,changes))))
def load(q):
 job=G/q['clip_id']
 with np.load(job/'flow.npz') as f:box=f['boxes'];flow=f['flow']
 aa,bb=box
 overlap=np.maximum(0,np.minimum(aa[:,2:],bb[:,2:])-np.maximum(aa[:,:2],bb[:,:2])).prod(1)/np.minimum((aa[:,2:]-aa[:,:2]).prod(1),(bb[:,2:]-bb[:,:2]).prod(1))
 result=[]
 for i,t in enumerate('AB'):
  with np.load(job/f'gem_{t}.npz') as f:r={k:f[k] for k in f.files}
  with np.load(job/f'gv_{t}.npz') as f:r['gv']=f['x'].astype(float)
  for k in ['x','crop','K','cam']:r[k]=r[k].astype(float)
  r.update(flow=flow[i],overlap=np.nan_to_num(overlap),conflict=bool(read(job/'gem.json').get('conflict_candidates')) if (job/'gem.json').exists() else False)
  result.append(setup(r))
 return result
def trial(rs,name):
 ys=[apply(r,name) for r in rs];a=[evaluate(y,r) for y,r in zip(ys,rs)]
 both=rs[0]['m']&rs[1]['m']
 drift=999.
 if both.any() and all(y is not None for y in ys):
  delta=(ys[0]-ys[1])-(rs[0]['x']-rs[1]['x'])
  drift=float(np.percentile(np.linalg.norm(delta[both],axis=1),95))
 safe=bool(not rs[0]['conflict'] and both.mean()>=.85 and drift<=.08 and all(i['ok'] for i in a))
 for i in a:i.update(pair=safe,drift95=drift,identityReview=rs[0]['conflict'])
 return ys,a
def grid():
 fixed=['B02_3_1_3','B03_5_1_3','B04_5_1_3','B05_5_1_3','B06_5_1_3']
 return fixed+[f'B{i:02}_{w}_{s}_{k}' for i in range(7,12) for w in (3,5) for s in (.55,.9) for k in ((3,) if i==7 else (2.5,4))]
def main():
 q=read(D/'manifests/queue.json')
 baseline=[];errors=[];records=[];final=[];pool={};state=E/'frozen.json'
 def get(row):
  c=row['clip_id']
  if c not in pool:
   try:pool[c]=load(row)
   except Exception as ex:
    errors.append([c,str(ex)]);pool[c]=None
  return pool[c]
 def search(split,names):
  scores={n:[] for n in names}
  for row in q:
   if row['group']!=split:continue
   rs=get(row)
   if not rs:continue
   print(split,row['code'],flush=True)
   for name in names:
    try:
     ys,a=trial(rs,name)
     for t,value in zip('AB',a):records.append(dict(code=row['code'],split=split,person=t,method=name,**value))
     if row['scope']=='一般' and all(i['score']!=-1 for i in a):
      scores[name].append(float(np.mean([i['score'] for i in a])) if a[0]['pair'] else 0.)
    except Exception as ex:errors.append([row['code'],name,str(ex)])
  return {k:dict(n=len(vals),passed=sum(x>0 for x in vals),score=float(np.mean(vals)) if vals else -1.) for k,vals in scores.items()}
 if not state.exists():
  dev=search('dev',grid());best=[]
  for i in range(2,12):
   opts=[n for n in dev if n.startswith(f'B{i:02}_') and dev[n]['n']>=3]
   if opts:best.append(max(opts,key=lambda n:dev[n]['score']))
  val=search('val',best)
  ok=[n for n in best if dev[n]['passed']>=2 and val[n]['n']>=3 and val[n]['passed']>=2]
  winner=max(ok,key=lambda n:val[n]['score']) if ok else None
  save(E/'search.csv',records)
  dump(state,dict(dev=dev,val=val,winner=winner,policy='both persons safe; min two accepted general clips per split'))
 winner=read(state)['winner']
 print('FROZEN',winner,flush=True)
 for row in q:
  c=row['clip_id'];rs=get(row)
  if not rs:continue
  try:
   for t,r in zip('AB',rs):
    for alg,val in [('B00',r['base']),('B01',calc(r['gv'],r))]:
     baseline.append(dict(code=row['code'],clip=c,split=row['group'],scope=row['scope'],person=t,method=alg,**val))
    size=r['crop'][:,2];m=r['m'];valid=m[:-2]&m[1:-1]&m[2:]
    def rms(x):return float(np.sqrt(np.mean(np.diff(np.log(x),2)[valid]**2)))
    baseline[-2].update(scaleVerified=bool(r['verified']),logDepthRMS=rms(r['x'][:,2]),logBoxRMS=rms(size),logScaleRMS=rms(r['cam'][:,0]) if r['verified'] and np.all(r['cam'][:,0]>0) else None)
   f=O/(c+'.npz');mark=O/(c+'.json')
   if mark.exists():
    meta=read(mark);assert meta['winner']==winner and meta['sha']==hashlib.sha256(f.read_bytes()).hexdigest()
   else:
    if winner:ys,a=trial(rs,winner)
    else:ys=[r['x'] for r in rs];a=[dict(pair=False,reason='no_validated_winner') for r in rs]
    accepted=bool(a[0]['pair'] and row['scope']=='一般')
    delta=np.stack([y-r['x'] if accepted else np.zeros_like(r['x']) for y,r in zip(ys,rs)]).astype('float32')
    np.savez_compressed(f,delta=delta)
    meta=dict(code=row['code'],clip=c,split=row['group'],scope=row['scope'],winner=winner,accepted=accepted,sha=hashlib.sha256(f.read_bytes()).hexdigest(),candidate=a)
    dump(mark,meta)
   for t,x,r in zip('AB',meta['candidate'],rs):
    effective=x if meta['accepted'] else r['base']
    final.append(dict(code=row['code'],person=t,split=row['group'],scope=row['scope'],accepted=meta['accepted'],winner=winner,**x,**{'effective_'+k:effective[k] for k in ('z95','zAcc95','zJerk95','zmax','reverse')}))
  except Exception as ex:errors.append([c,traceback.format_exc()])
 save(E/'baseline.csv',baseline);save(E/'final.csv',final);dump(E/'errors.json',errors)
 dump(E/'summary.json',dict(winner=winner,paired=len(final)//2,accepted=sum(x['accepted'] for x in final)//2,errors=len(errors),test=sum(x['split']=='test' for x in final)//2))
 print(read(E/'summary.json'))
if __name__=='__main__':main()
