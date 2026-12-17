import numpy as np,hashlib
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def arr(x):
    if hasattr(x,'detach'):x=x.detach().cpu().numpy()
    return np.asarray(x)
def diff(x,m,k):
    ok=np.convolve(m.astype(int),np.ones(k+1),'valid')==k+1
    return np.diff(x,n=k,axis=0)[ok]
def pct(x):
    return float(np.percentile(x,95)) if len(x) else None
def corr(x,y):
    if len(x)<20 or min(np.std(x),np.std(y))<1e-9:return None
    return float(np.corrcoef(x,y)[0,1])
def measures(x,m):
    v,a,j=[diff(x,m,k) for k in (1,2,3)]
    norm=lambda y:np.linalg.norm(y,axis=1)
    out=dict(n1=len(v),n2=len(a),n3=len(j),step95=pct(norm(v)),stepMax=float(norm(v).max()),
             speed95=pct(norm(v)*30),acc95=pct(norm(a)*900),jerk95=pct(norm(j)*27000),
             xy95=pct(norm(v[:,:2])),zEnergy=float((v[:,2]**2).sum()/max(1e-18,(v**2).sum())),
             zAcc95=pct(abs(a[:,2])*900),zJerk95=pct(abs(j[:,2])*27000))
    for i,k in enumerate('xyz'):out[k+'95']=pct(abs(v[:,i]))
    return out
def alignment(x,m,flow):
    # Apparent 2D direction in a pinhole camera. Positive lag means prediction trails flow.
    proj=x[:,:2]/x[:,2:3]
    delta=np.diff(proj,axis=0)
    good=m[1:]&m[:-1]&(x[1:,2]>.01)&(x[:-1,2]>.01)
    ok=np.isfinite(flow).all(1)&good
    values={}
    for lag in range(-5,6):
        ix=np.arange(max(0,-lag),len(delta)-max(0,lag))
        ix=ix[ok[ix]&good[ix+lag]]
        ix=ix[[bool(m[min(i,i+lag):max(i,i+lag)+2].all()) for i in ix]] if len(ix) else ix
        if len(ix)<30:continue
        u,w=flow[ix],delta[ix+lag]
        u=u-u.mean(0);w=w-w.mean(0)
        den=np.linalg.norm(u)*np.linalg.norm(w)
        if den>1e-10:values[lag]=float((u*w).sum()/den)
    out={'flowN':int(ok.sum()),'flowCorr0':values.get(0)}
    if values:
        best=max(values,key=lambda k:(values[k],-abs(k)))
        out.update(lagFrames=best,peakCorr=values[best])
    # Compare fast/typical motion within each signal. Unknown focal length cancels.
    if ok.sum()>=30:
        f=np.linalg.norm(flow[ok],axis=1);v=np.linalg.norm(delta[ok],axis=1)
        mid=(f>=np.percentile(f,35))&(f<=np.percentile(f,65))
        fast=f>=np.percentile(f,90)
        if np.median(f[mid])>.2 and np.median(v[mid])>1e-9:
            out['fastGainRatio']=float(np.median(v[fast])/np.median(v[mid])*np.median(f[mid])/np.median(f[fast]))
    return out
def optical(job,boxes,p):
    import cv2
    cv2.setNumThreads(1)
    path=job/'input_30fps.mp4'
    require(sha(path)==p['video_hash'],'video hash')
    cap=cv2.VideoCapture(str(path))
    out=np.full((2,p['frames']-1,2),np.nan)
    try:
        for i in range(p['frames']):
            ok,frame=cap.read();require(ok,'decode')
            cur=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            if i:
                for k,b in enumerate(boxes):
                    if not np.isfinite(b[i-1:i+1]).all():continue
                    x,y,r,s=b[i-1]
                    xx,yy=np.meshgrid(np.linspace(x+.32*(r-x),x+.68*(r-x),6),np.linspace(y+.32*(s-y),y+.6*(s-y),6))
                    pts=np.stack([xx.ravel(),yy.ravel()],1).astype('float32')
                    q,a,_=cv2.calcOpticalFlowPyrLK(prev,cur,pts,None)
                    back,h,_=cv2.calcOpticalFlowPyrLK(cur,prev,q,None)
                    good=(a.ravel()>0)&(h.ravel()>0)&(np.linalg.norm(back-pts,axis=1)<1.5)
                    if good.sum()>=10:out[k,i-1]=np.median((q-pts)[good],axis=0)
            prev=cur
        require(not cap.read()[0],'extra frames')
    finally:cap.release()
    return out
