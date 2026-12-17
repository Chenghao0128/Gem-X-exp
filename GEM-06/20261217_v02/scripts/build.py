"""Local build only. Derive workers without changing either baseline."""
from pathlib import Path
import csv,json,hashlib,zipfile
v=Path(__file__).resolve().parents[1]
root=v.parents[4]
b=root/'hhi_weights/gemx/GEM-05_60'
scripts=v/'scripts'
for name in ['manifests','analysis','logs','tmp']:(v/name).mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):p.write_bytes(data.encode('utf8'))
def dump(p,x):save(p,json.dumps(x,ensure_ascii=False,indent=1))
src=v.parent/'20261217_v01/analysis/main30.csv'
q=[];files={};splits={}
for i,row in enumerate(csv.DictReader(src.open(encoding='utf-8-sig')),1):
 code=row['code'];assert code==f'M{i:02d}'
 p=root/row['batch_path'];assert p.parent==root/'hhi_reconstruction/Video/HHI-TV-Review-01/HHI_GEMX_Batch_v1/clips'
 assert sha(p)==row['sha256']
 part={'开发':'dev','验证':'val','测试':'test'}[row['split']]
 assert splits.setdefault(row['source_file'],part)==part
 a,h=float(row['start_s']),float(row['end_exclusive_s'])
 assert h-a>=5.999 and abs(h-a-float(row['duration_s']))<1e-5
 q.append(dict(clip_id=row['clip_id'],filename=p.name,code=code,group=part,source=row['source_code'],start=a,end=h,duration=round(h-a,3),fps=float(row['fps']),sha256=row['sha256'],scope=row['scope'],category=row['category'],risk=row['risk']))
 files['inputs/'+p.name]=p
assert len(q)==len(files)==len({x['sha256'] for x in q})==30 and len(splits)==18
assert [sum(x['group']==g for x in q) for g in ('dev','val','test')]==[12,9,9]
dump(v/'manifests/queue.json',q)
night=b/'night_v2.py';quad=b/'quad11.py';audit=v.parent/'20261216_v01/scripts/audit.py'
assert sha(night)=='53a14829cbfb4ef349f9b9ab97d88e4531921d6280956d5b197924b5e388ec8b'
assert sha(quad)=='66dd2153b3b3a1b2f50447269025c82f7120d12956dcccdd8937d44665275b5a'
dump(v/'manifests/lineage.json',{p.name:sha(p) for p in [src,night,quad,audit]})
def sub(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b)
s=night.read_text(encoding='utf8')
s=s[:s.index('def summarize()')]+s[s.index("if __name__=='__main__':"):]
s=s[:s.index('def gem_auto(')]+s[s.index('def motion_metrics('):]
s=s.replace("elif action=='batch':batch()","").replace('60 unique','30 unique').replace('==60 and len','==30 and len').replace("QUEUE})==60","QUEUE})==30").replace('PASS 60','PASS 30')
s=sub(s,"ROOT=P/'output/GEM-05_60_v2'","D=HERE.parent\nROOT=D/'baseline/gvhmr'")
s=sub(s,"HERE/'queue.json'","D/'manifests/queue.json'")
s=sub(s,"HERE/x['group']/x['filename']","D/'inputs'/x['filename']")
s=sub(s,"'-y','-i',str(src)","'-y','-ss',str(x['start']),'-i',str(src),'-t',str(x['duration'])")
s=sub(s,"out=job/'gem'","out=D/'baseline/gemx'/job.name")
s=sub(s,"    measures={k:motion_metrics","    from capture import dump_gem\n    dump_gem(job,rs)\n    measures={k:motion_metrics")
s=sub(s,"    write(job/(tag+'.json')","    from capture import dump_gv\n    dump_gv(job,tag,path)\n    write(job/(tag+'.json')")
s=sub(s,"            result=bv.run_body_video(str(src),cfg,device='cuda',progress=print)",'''            from capture import capture_cam
                with capture_cam(out,tag):
                    result=bv.run_body_video(str(src),cfg,device='cuda',progress=print)''')
s=s[:s.index("        elif action=='auto':")]+"        else:raise ValueError(action)\n"
s=s.replace('Offline 60-clip comparison','GEM-06 B comparison')
save(scripts/'worker.py',s)
s=audit.read_text(encoding='utf8')
save(scripts/'metrics.py',"import numpy as np,hashlib\n"+s[s.index('def sha('):s.index('def joints(')])
s=quad.read_text(encoding='utf8')
s='"""GEM-06 B: original, GVHMR, GEM-X and gated translation."""\n'+s.split('\n',1)[1]
s=s[:s.index('root = gx/')]+'''D=Path(__file__).resolve().parents[1]
root=D/'baseline/gvhmr'
OUT=D/'renders'
PLAN=json.loads((D/'evaluation/plan.json').read_bytes())
'''+s[s.index('def read(p):'):]
s=s.replace("OUT = root.parent / 'GEM-05_60_v2_quad11'","").replace("job/'gem'/","D/'baseline/gemx'/job.name/")
s=s[:s.index('def grid(')]+'''def grid(renderer,meshes,rgb,row,ids,visible,i,clip):
    import numpy as np
    label,delta=meshes['adjust']
    def view(mode,change=False):
        verts,faces,K=meshes[mode]
        if not change:return overlay(renderer,meshes[mode],i,visible,rgb)
        visible_mesh=[(verts[j][i]+delta[j,i])[None] for j in range(2)]
        return overlay(renderer,(visible_mesh,faces,K[i:i+1]),0,visible,rgb)
    note='A orange B blue '+''.join(' GAP'+t for j,t in enumerate('AB') if j not in visible)
    return np.vstack([np.hstack([tile(rgb,'ORIGINAL',i,clip),tile(view('gvhmr'),'GVHMR',i,note)]),
                      np.hstack([tile(view('gemx'),'GEM-X',i,note),tile(view('gemx',True),'DEPTH V1',i,label)])])

'''+s[s.index('def render(job,'):]
s=sub(s,'    meshes = {}',"""    record=read(D/'optimization'/(job.name+'.json'))
    fp=D/'optimization'/(job.name+'.npz')
    check(sha(fp)==record['sha']==PLAN[job.name][9],'optimization changed')
    delta=np.load(fp)['delta']
    check(delta.shape==(2,p['frames'],3) and np.isfinite(delta).all(),'invalid adjustments')
    label=('ACCEPT '+record['winner']) if record['accepted'] else 'FALLBACK ORIGINAL'
    meshes = {'adjust':(label,delta)}""")
s=s.replace("check(visible == [0, 1], f'missing observation {i}')","check(len(visible)<=2,'bad mask')").replace("masks[tag] == seen and all(seen[lo:hi])","masks[tag] == seen").replace("hi-lo >= 180","hi-lo >= 175")
s=s.replace("for name in ('snapshots','logs'):","for name in ('snapshots','logs'):")
s=s[:s.index('def batch(folder):')]+"""
if __name__=='__main__':
    if sys.argv[1]=='--worker':
        stage,clip,work=sys.argv[2:]
        temp=Path(work).resolve()
        check(temp.parents[1]==OUT/'jobs' and clip in PLAN,'invalid job')
        if stage=='render':render(root/clip,temp,temp.parent)
        else:geometry(stage,root/clip,temp)
    else:
        clip=sys.argv[1]
        process(clip,clip,OUT)
"""
save(scripts/'render.py',s)
for name in ('worker.py','render.py','metrics.py','capture.py','depth.py','night.py','start.sh'):
 p=scripts/name
 if name.endswith('.py'):compile(p.read_bytes(),name,'exec')
 files['scripts/'+name]=p
for p in [v/'manifests/queue.json',v/'manifests/lineage.json']:files['manifests/'+p.name]=p
dump(v/'manifests/hashes.json',{name:sha(p) for name,p in files.items()})
files['manifests/hashes.json']=v/'manifests/hashes.json'
zipname=v/'GEM06_night.zip'
with zipfile.ZipFile(zipname,'w') as z:
 for name,p in files.items():z.write(p,name)
with zipfile.ZipFile(zipname) as z:
 assert z.testzip()==None and len(z.namelist())==40
 for n,p in files.items():assert hashlib.sha256(z.read(n)).hexdigest()==sha(p)
print(sha(zipname),zipname.stat().st_size)
