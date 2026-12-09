"""USF 0.9 research prototype. Blind P/M alignment, anchored BA, neural pose refinement.
No GT reads in blind build/align/BA/train; evaluation and controlled mode explicit.
"""
import argparse, itertools, sqlite3, subprocess, time
from common import *
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from usf08 import Field, integrate, load_rays
import usf08
from PIL import Image


def map_poses(a):
    return {k:np.array(v,float) for k,v in read(a.out/'track_p/raw/poses.json')['sensor_to_map'].items()}

def transform_pose(T,s,R,t):
    U=T.copy(); U[:3,:3]=R@T[:3,:3]; U[:3,3]=s*R@T[:3,3]+t; return U

def build(a):
    a.work.mkdir(parents=True,exist_ok=True)
    if (a.work/'field.npz').exists(): raise FileExistsError('Choose a new --work; existing field protected')
    # identity alignment explicitly bypasses GT branch in V08 loader
    identity=a.work/'identity.json'; save(identity,dict(R=np.eye(3).tolist(),t=[0,0,0])); a.geometry='raw'; a.alignment=identity
    rays,_=load_rays(a); field=integrate(rays,a.voxel,a.trunc); field.save(a.work/'field.npz'); np.savez_compressed(a.work/'lidar_rays.npz',**rays); ply(a.work/'surface.ply',field.surface()); save(a.work/'field.json',dict(frame='P1 raw scan_0000',gt_used=False,voxel_m=a.voxel,truncation_m=a.trunc,stride=a.stride,rays=len(rays['r']))); p=field.surface(); q=confidence(field,p); np.savez_compressed(a.work/'surface_confidence.npz',xyz=p,confidence=q); ply(a.work/'surface_confidence.ply',p,np.uint8(np.c_[1-q,q,np.zeros_like(q)]*255)); print('Native metric field saved',a.work,flush=True)

def parse_model(folder):
    poses={}; obs={}; points={}; lines=(folder/'images.txt').read_text(encoding='utf-8').splitlines(); j=0
    while j<len(lines):
        line=lines[j].strip(); j+=1
        if not line or line.startswith('#'): continue
        x=line.split(); image_id=int(x[0]); q=list(map(float,x[1:5])); R=Rotation.from_quat(q[1:]+q[:1]).as_matrix(); T=np.eye(4); T[:3,:3]=R.T; T[:3,3]=-R.T@np.array(x[5:8],float); k=Path(x[9]).stem; poses[k]=T
        vals=lines[j].split() if j<len(lines) else []; j+=1; obs[k]=dict(image_id=image_id,uv=np.array([float(v) for v in vals[0::3]]+ [float(v) for v in vals[1::3]]).reshape(2,-1).T,pid=np.array(vals[2::3],dtype=np.int64))
    for line in (folder/'points3D.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'): continue
        x=line.split(); points[int(x[0])]=dict(xyz=np.array(x[1:4],float),rgb=np.array(x[4:7],np.uint8),error=float(x[7]),track=len(x[8:])//2)
    return poses,obs,points

def components(a):
    root=a.sfm or a.out/'track_m/raw_sensitive'; src=root/'sparse'; cache=a.work/'colmap_text'; cache.mkdir(parents=True,exist_ok=True)
    for folder in sorted(src.iterdir()):
        if not folder.is_dir(): continue
        target=folder
        if not (folder/'images.txt').exists():
            target=cache/folder.name; target.mkdir(exist_ok=True)
            subprocess.run([a.colmap,'model_converter','--input_path',str(folder),'--output_path',str(target),'--output_type','TXT'],check=True)
        yield folder.name,parse_model(target)

def robust_plane(p,rng):
    # dominant plane used only to estimate a candidate object bounding region
    sample=p[rng.choice(len(p),min(5000,len(p)),replace=False)]; best=None; count=0
    for _ in range(180):
        a,b,c=sample[rng.choice(len(sample),3,replace=False)]; n=np.cross(b-a,c-a); norm=np.linalg.norm(n)
        if norm<1e-8: continue
        n/=norm; h=n@a; k=np.sum(abs(sample@n-h)<.025)
        if k>count: best=(n,h); count=k
    if best is None or count<.2*len(sample): return p
    n,h=best; q=p[abs(p@n-h)>.04]; return q if len(q)>100 else p

def score_alignment(p,centers,R,s,t,tree,field,weight):
    x=s*p@R.T+t; dist=tree.query(x)[0]; e=field.evidence(x); free=(e['free_count']>0)&(e['hit_count']==0)&(e['band_weight']==0)
    # Surface fit plus contradiction in observed free space; unknown not penalized as empty.
    cost=np.average(np.minimum(dist,.18),weights=weight)+.025*np.average(free,weights=weight)
    c=s*centers@R.T+t; d=tree.query(c)[0]; cost+=.15*np.mean(np.maximum(.12-d,0))
    return float(cost),float(np.mean(dist<.05)),float(np.median(dist)),float(np.mean(free))

def fit_similarity_legacy(p,centers,field,weight,starts=48,seed=2026,visibility=None):
    rng=np.random.default_rng(seed); surf=field.surface(); tree=cKDTree(surf); obj=robust_plane(surf,rng); mu=np.median(p,0); target=np.median(obj,0); spread=lambda x:np.quantile(np.linalg.norm(x-np.median(x,0),axis=1),.8)
    base=spread(obj)/max(spread(p),1e-8); lo,hi=.45*base,2.2*base
    # robust nearest-surface ICP on Sim(3), multiple independent rotation/scale starts
    _,_,V=np.linalg.svd(p-mu,full_matrices=False); _,_,U=np.linalg.svd(obj-target,full_matrices=False)
    rotations=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1,1],repeat=3):
            R=U.T@np.eye(3)[:,perm]@np.diag(signs)@V
            if np.linalg.det(R)>0: rotations.append(R)
    rotations=(rotations+list(Rotation.random(max(0,starts-len(rotations)),random_state=rng).as_matrix()))[:starts]; candidates=[]
    for i,R in enumerate(rotations):
        s=base*[1.,.7,1.4][i%3]; t=target-s*R@mu
        for _ in range(35):
            x=s*p@R.T+t; d,ix=tree.query(x); keep=d<=np.quantile(d,.85); w=weight[keep]/np.maximum(d[keep],.015); a=p[keep]; b=surf[ix[keep]]; w=w/w.sum(); ac=np.sum(a*w[:,None],0); bc=np.sum(b*w[:,None],0); A=a-ac; B=b-bc; u,sv,v=np.linalg.svd((B*w[:,None]).T@A); D=np.eye(3); D[-1,-1]=np.linalg.det(u@v); R=u@D@v; s=float(np.clip((sv*np.diag(D)).sum()/max(np.sum(w[:,None]*A*A),1e-12),lo,hi)); t=bc-s*R@ac
        cost,coverage,median,free=score_alignment(p,centers,R,s,t,tree,field,weight); candidates.append(dict(s=s,R=R,t=t,cost=cost,coverage=coverage,median=median,free=free))
    # Re-rank plausible geometric candidates using first-hit visibility of actual feature tracks.
    candidates.sort(key=lambda c:c['cost'])
    if visibility is not None:
        origins,ends=visibility; selected=[]
        for c in candidates:
            X=c['s']*p@c['R'].T+c['t']
            if any(np.median(np.linalg.norm(X-y,axis=1))<.04 for _,y in selected): continue
            selected.append((c,X))
            if len(selected)>=16: break
        for c,_ in selected:
            O=c['s']*origins@c['R'].T+c['t']; E=c['s']*ends@c['R'].T+c['t']; D=E-O; r=np.linalg.norm(D,axis=1); D/=np.maximum(r[:,None],1e-8); z=field.raycast(O,D,far=min(8.,float(r.max()+.15))); valid=np.isfinite(z); good=valid&(abs(z-r)<.06); occluded=valid&(z<r-.08); c['visibility_support']=float(valid.mean()); c['visibility_agreement']=float(good.sum()/max(1,valid.sum())); c['occluded_fraction']=float(occluded.mean()); c['cost']+=.05*(1-c['visibility_agreement'])+.05*c['occluded_fraction']+.02*(1-c['visibility_support'])
        candidates=[c for c,_ in selected]; candidates.sort(key=lambda c:c['cost'])
    best=candidates[0]; x=best['s']*p@best['R'].T+best['t']; alt=next((c for c in candidates[1:] if np.median(np.linalg.norm(c['s']*p@c['R'].T+c['t']-x,axis=1))>.08),None); gap=(alt['cost']-best['cost'])/max(best['cost'],1e-9) if alt else None
    best['ambiguity_gap']=gap; best['accepted']=bool(best['coverage']>=.65 and best['median']<=.035 and best['free']<=.15 and (gap is None or gap>=.15) and lo*1.02<best['s']<hi*.98); best['scale_bounds']=[lo,hi]; best['accepted']=bool(best['accepted'] and visibility is not None and best.get('visibility_support',0)>=.35 and best.get('visibility_agreement',0)>=.65 and best.get('occluded_fraction',1)<=.15); best['gate_failures']=[name for name,ok in [('surface_coverage',best['coverage']>=.65),('median_distance',best['median']<=.035),('free_conflict',best['free']<=.15),('ambiguity',gap is None or gap>=.15),('scale_bounds',lo*1.02<best['s']<hi*.98),('visibility_support',best.get('visibility_support',0)>=.35),('visibility_agreement',best.get('visibility_agreement',0)>=.65),('occlusion',best.get('occluded_fraction',1)<=.15)] if not ok]; return best,candidates

from usf10_core import ray_similarity as fit_similarity

def pack(c): return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in c.items()}

def controlled_similarity(a,poses):
    # Explicit oracle experiment, never used in blind mode.
    g={r['id']:pose(r) for r in read(a.data/'ground_truth/camera_poses.json')}; l={r['id']:pose(r) for r in read(a.data/'ground_truth/lidar_poses.json')}; m=map_poses(a); ids=sorted(set(l)&set(m)); _,R,t=align(np.array([l[k][:3,3] for k in ids]),np.array([m[k][:3,3] for k in ids])); ids=sorted(set(poses)&set(g)); s,A,b=align(np.array([poses[k][:3,3] for k in ids]),np.array([R@g[k][:3,3]+t for k in ids]),True); return dict(s=s,R=A,t=b,accepted=True,oracle=True)

def alignment(a):
    field=Field.load(a.work/'field.npz'); train=set(read(a.data/'splits.json')['train']); result=[]
    if (a.work/a.mode/'alignment_summary.json').exists(): raise FileExistsError('Existing alignment; use a new --work or archive this mode directory')
    for name,(ps,obs,pts) in components(a):
        if not set(ps)<=train: raise ValueError('SfM contains held-out images')
        if len(pts)<10 or len(ps)<3: continue
        if np.linalg.matrix_rank(np.array([x['xyz'] for x in pts.values()])-np.mean([x['xyz'] for x in pts.values()],axis=0))<2: continue
        keys=list(pts); p=np.array([pts[k]['xyz'] for k in keys]); weight=np.array([min(pts[k]['track'],8)/max(.5,pts[k]['error']) for k in keys]); weight=np.clip(weight,.2,10)
        if a.mode=='controlled': best=controlled_similarity(a,ps); candidates=[]
        else:
            pairs=[(ps[k][:3,3],pts[int(pid)]['xyz']) for k,v in obs.items() for pid in v['pid'] if int(pid) in pts]; rng=np.random.default_rng(2026); sample=[pairs[j] for j in rng.choice(len(pairs),min(128,len(pairs)),replace=False)] if pairs else []; visibility=tuple(map(np.array,zip(*sample))) if sample else None
            best,candidates=fit_similarity(p,np.array([T[:3,3] for T in ps.values()]),field,weight,a.starts,visibility=visibility)
        s,R,t=best['s'],best['R'],best['t']; q=s*p@R.T+t; folder=a.work/a.mode/f'component_{name}'; folder.mkdir(parents=True,exist_ok=True); ply(folder/'aligned.ply',q,np.array([pts[k]['rgb'] for k in keys])); save(folder/'alignment.json',dict(best=pack(best),candidates=[pack(c) for c in candidates],gt_used=a.mode=='controlled')); data=dict(name=name,accepted=best['accepted'],poses={k:transform_pose(T,s,R,t).tolist() for k,T in ps.items()},points={str(k):dict(xyz=q[i].tolist(),rgb=pts[k]['rgb'].tolist(),track=pts[k]['track'],error=pts[k]['error']) for i,k in enumerate(keys)},observations={k:dict(image_id=v['image_id'],uv=v['uv'].tolist(),pid=v['pid'].tolist()) for k,v in obs.items()}); save(folder/'model.json',data); result.append(dict(name=name,registered=len(ps),points=len(pts),**pack(best))); print('Component',name,pack(best),flush=True)
    save(a.work/a.mode/'alignment_summary.json',result)


def confidence(field,p):
    e=field.evidence(p); v=e['scan_count'].astype(float); h=e['hit_count'].astype(float); f=e['free_count'].astype(float); w=e['band_weight']; return np.clip((1-np.exp(-v/3))*(1-np.exp(-(h+w)/5))*np.exp(-f/(h+w+1)),.03,1.)

def bundle(ps,points,obs,K,field,adaptive=True,iterations=3):
    # joint sparse BA: camera and landmark updates, fixed metric LiDAR reference.
    ids=list(ps); keys=list(points); ci={k:i for i,k in enumerate(ids)}; pi={k:i for i,k in enumerate(keys)}; C=np.array([ps[k] for k in ids]); P=np.array([points[k]['xyz'] for k in keys]); I=[]; J=[]; UV=[]
    for k,v in obs.items():
        if k not in ci: continue
        for j,uv in zip(v['pid'],v['uv']):
            if str(j) in pi: I.append(ci[k]); J.append(pi[str(j)]); UV.append(uv)
    I,J,UV=np.array(I,int),np.array(J,int),np.array(UV,float); n,m=len(C),len(P); tree=cKDTree(field.surface()); logs=[]; C0=C.copy(); P0=P.copy()
    if not len(I): return ps,points,logs
    x=np.zeros(6*n+3*m); x[6*n:]=P.ravel(); S=lil_matrix((2*len(I)+3*m+6*n+3*m,len(x)),dtype=int)
    for z,(i,j) in enumerate(zip(I,J)): S[2*z:2*z+2,6*i:6*i+6]=1; S[2*z:2*z+2,6*n+3*j:6*n+3*j+3]=1
    for j in range(m): S[2*len(I)+3*j:2*len(I)+3*j+3,6*n+3*j:6*n+3*j+3]=1; S[2*len(I)+3*m+6*n+3*j:2*len(I)+3*m+6*n+3*j+3,6*n+3*j:6*n+3*j+3]=1
    S[2*len(I)+3*m:2*len(I)+3*m+6*n,:6*n]=__import__('scipy').sparse.eye(6*n)
    def unpack(x):
        z=x[:6*n].reshape(n,6); R=Rotation.from_rotvec(z[:,:3]).as_matrix()@C0[:,:3,:3]; t=C0[:,:3,3]+z[:,3:]; return R,t,x[6*n:].reshape(m,3)
    def project(R,t,p):
        q=np.einsum('bi,bij->bj',p[J]-t[I],R[I]); return q[:,:2]/np.maximum(q[:,2:],.03)*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
    for it in range(iterations):
        R,t,p=unpack(x); dist,nn=tree.query(p); near=field.surface()[nn]; q=confidence(field,near) if adaptive else np.ones(m); q*=np.where(dist<.10,1.,.05); w=np.sqrt(q)*35.; ow=np.sqrt(np.clip(np.array([points[keys[j]]['track'] for j in J])/4,.4,1.5)) if adaptive else np.ones(len(J))
        def residual(x):
            R,t,p=unpack(x); uv=project(R,t,p); return np.r_[((uv-UV)*ow[:,None]).ravel(),((p-near)*w[:,None]).ravel(),x[:6*n]*8,((p-P0)*5).ravel()]
        before=float(np.mean(abs(residual(x)[:2*len(I)]))); sol=least_squares(residual,x,jac_sparsity=S.tocsr(),loss='soft_l1',f_scale=2.,max_nfev=35,x_scale='jac'); x=sol.x; logs.append(dict(iteration=it,before_px=before,after_px=float(np.mean(abs(residual(x)[:2*len(I)]))),cost=float(sol.cost),nfev=sol.nfev))
    R,t,p=unpack(x); out={k:np.eye(4) for k in ids}
    for i,k in enumerate(ids): out[k][:3,:3]=R[i]; out[k][:3,3]=t[i]
    for j,k in enumerate(keys): points[k]['xyz']=p[j].tolist(); points[k]['confidence']=float(q[j])
    return out,points,logs

def localize(dbpath, models,K,train):
    import cv2
    cv2.setRNGSeed(2026); db=sqlite3.connect(str(dbpath)); names={i:Path(n).stem for i,n in db.execute('SELECT image_id,name FROM images')}; rev={n:i for i,n in names.items()}; kp={i:np.frombuffer(b,dtype='<f4').reshape(r,c)[:,:2].copy() for i,r,c,b in db.execute('SELECT image_id,rows,cols,data FROM keypoints') if r and b}; links={}; base=2147483647
    for pair,r,c,b in db.execute('SELECT pair_id,rows,cols,data FROM two_view_geometries WHERE rows>0'):
        i,j=divmod(pair,base); v=np.frombuffer(b,dtype='<u4').reshape(r,c); links[i,j]=v; links[j,i]=v[:,::-1]
    db.close(); allposes={}; allobs={}; reports=[]; proposals={}
    for model in models:
        for k,T in model['poses'].items(): proposals.setdefault(k,[]).append((np.array(T),model['name']))
    for k,opts in proposals.items():
        T,name=opts[0]; conflict=any(np.linalg.norm(T[:3,3]-U[:3,3])>.08 or Rotation.from_matrix(T[:3,:3].T@U[:3,:3]).magnitude()>.15 for U,_ in opts[1:]);
        if conflict: reports.append(dict(id=k,status='component_pose_conflict',sources=[n for _,n in opts])); continue
        allposes[k]=T; allobs[k]=name
    pnp_proposals={}
    for model in models:
        ps=model['poses']; pts=model['points']; obs=model['observations']; name=model['name'];
        for k in train:
            if k in proposals or k not in rev or rev[k] not in kp: continue
            i=rev[k]; cand={}
            for jname,v in obs.items():
                j=v['image_id']; match=links.get((i,j));
                if match is None: continue
                for a,b in match:
                    if b>=len(v['pid']) or a>=len(kp[i]): continue
                    pid=str(v['pid'][b]);
                    if pid in pts: cand.setdefault(int(a),set()).add(pid)
            pairs=[(a,next(iter(v))) for a,v in cand.items() if len(v)==1]; counts={}
            for _,p in pairs: counts[p]=counts.get(p,0)+1
            pairs=[(a,p) for a,p in pairs if counts[p]==1]
            if len(pairs)<12: continue
            X=np.array([pts[p]['xyz'] for _,p in pairs],np.float64); uv=np.array([kp[i][a] for a,_ in pairs],np.float64); ok,r,t,inl=cv2.solvePnPRansac(X,uv,K,None,iterationsCount=1000,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if not ok or inl is None: continue
            ix=inl.ravel(); ratio=len(ix)/len(X); extent=np.ptp(uv[ix],axis=0); rank=np.linalg.svd(X[ix]-X[ix].mean(0),compute_uv=False); 
            if len(ix)<12 or ratio<.4 or min(extent)<30 or rank[1]<.02: continue
            r,t=cv2.solvePnPRefineLM(X[ix],uv[ix],K,None,r,t); R=cv2.Rodrigues(r)[0]; T=np.eye(4); T[:3,:3]=R.T; T[:3,3]=-R.T@t.ravel(); pred=cv2.projectPoints(X[ix],r,t,K,None)[0].reshape(-1,2); err=float(np.sqrt(np.mean(np.sum((pred-uv[ix])**2,axis=1)))); cheir=float(np.mean(((X[ix]-T[:3,3])@T[:3,:3])[:,2]>0));
            if err>3 or cheir<.95: continue
            reports.append(dict(id=k,component=name,inliers=len(ix),ratio=ratio,rmse_px=err));
            pnp_proposals.setdefault(k,[]).append((T,name+' PnP',len(ix),err))
    for k,opts in pnp_proposals.items():
        opts.sort(key=lambda x:(-x[2],x[3])); T,name,_,_=opts[0]; conflict=any(np.linalg.norm(T[:3,3]-U[:3,3])>.08 or Rotation.from_matrix(T[:3,:3].T@U[:3,:3]).magnitude()>.15 for U,_,_,_ in opts[1:]);
        if conflict: reports.append(dict(id=k,status='pnp_component_conflict')); continue
        allposes[k]=T; allobs[k]=name
    return allposes,allobs,reports


def refine(a):
    field=Field.load(a.work/'field.npz'); root=a.work/a.mode;
    if (root/'poses.json').exists(): raise FileExistsError('Existing refined poses; archive mode directory before repeating')
    K=np.array(read(a.data/'observations/intrinsics.json')['K'],float); train=read(a.data/'splits.json')['train']; models=[]; logs={}
    for file in sorted(root.glob('component_*/model.json')):
        m=read(file)
        if not m['accepted'] and not a.allow_ambiguous: continue
        ps={k:np.array(v) for k,v in m['poses'].items()}; ps,pts,log=bundle(ps,m['points'],m['observations'],K,field,not a.uniform,a.ba_iterations); m['poses']={k:v.tolist() for k,v in ps.items()}; m['points']=pts; logs[m['name']]=log; models.append(m); save(file.parent/'refined.json',m); ply(file.parent/'refined.ply',np.array([p['xyz'] for p in pts.values()]),np.array([p['rgb'] for p in pts.values()])); print('BA',m['name'],log,flush=True)
    if not models: print('No accepted alignment. Stop; inspect candidates or run controlled mode.',flush=True); save(root/'refine_status.json',dict(status='no_accepted_components')); return
    db=(a.sfm or a.out/'track_m/raw_sensitive')/'database.db'; ps,src,reports=localize(db,models,K,train) if db.exists() and not a.no_pnp else ({},{},[])
    if a.no_pnp or not db.exists():
        candidates={}
        for m in models:
            for k,v in m['poses'].items(): candidates.setdefault(k,[]).append((np.array(v),m['name']))
        for k,opts in candidates.items():
            T,name=opts[0]
            if any(np.linalg.norm(T[:3,3]-U[:3,3])>.08 or Rotation.from_matrix(T[:3,:3].T@U[:3,:3]).magnitude()>.15 for U,_ in opts[1:]): reports.append(dict(id=k,status='component_pose_conflict')); continue
            ps[k]=T; src[k]=name
    save(root/'poses.json',dict(frame='P1 raw scan_0000',gt_assisted=a.mode=='controlled',ambiguous_override=a.allow_ambiguous,camera_to_map={k:v.tolist() for k,v in ps.items()},sources=src,registered=len(ps),total=len(train),missing=sorted(set(train)-set(ps)))); save(root/'refine_status.json',dict(status='ok',ba=logs,pnp=reports,registered=len(ps),total=len(train))); print('Localized',len(ps),'/',len(train),flush=True)


def train_neural(a):
    import torch
    import torch.nn.functional as F
    from track_n import NeRF
    root=a.work/a.mode; info=read(root/'poses.json'); ps={k:np.array(v) for k,v in info['camera_to_map'].items()}; ids=sorted(set(ps)&set(read(a.data/'splits.json')['train']));
    if len(ids)<3: raise ValueError('Too few localized training views')
    if info['gt_assisted']!=(a.mode=='controlled'): raise ValueError('Provenance mismatch')
    out=root/a.run_name; out.mkdir(parents=True,exist_ok=True)
    if (out/'checkpoint.pt').exists(): raise FileExistsError('Choose new --run-name')
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device',dev,flush=True); torch.manual_seed(2026); rng=np.random.default_rng(2026); T=lambda x:torch.as_tensor(x,dtype=torch.float32,device=dev); intr=read(a.data/'observations/intrinsics.json'); K=np.array(intr['K'],float); H=W=a.resolution; K[0]*=W/intr['width']; K[1]*=H/intr['height']; imgs=np.stack([np.asarray(Image.open(a.data/'observations/rgb'/f'{k}.png').convert('RGB').resize((W,H),Image.Resampling.LANCZOS),np.float32)/255 for k in ids]); yy,xx=np.meshgrid(np.arange(H)+.5,np.arange(W)+.5,indexing='ij'); dirs=F.normalize(T(np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1)),dim=-1); Ts=T(np.array([ps[k] for k in ids])); delta=torch.nn.Parameter(torch.zeros(len(ids),6,device=dev)); net=NeRF().to(dev); opt=torch.optim.Adam(net.parameters(),lr=a.lr); poseopt=torch.optim.Adam([delta],lr=a.pose_lr); z=np.load(a.work/'lidar_rays.npz'); ro,rd,rr=[z[k] for k in ['o','d','r']]; field=Field.load(a.work/'field.npz'); q=confidence(field,ro+rd*rr[:,None]) if not a.uniform else np.ones(len(rr)); band=max(read(a.work/'field.json')['truncation_m'],.025); hist=[]
    direct_field=field
    parent=getattr(a,'field_run',None)
    if parent:
        if parent==a.run_name: raise ValueError('Parent must be a different run')
        parent_dir=root/parent; parent_cfg=read(parent_dir/'configuration.json'); parent_info=read(parent_dir/'poses.json')
        if parent_info['gt_assisted']!=info['gt_assisted'] or set(parent_cfg['train'])!=set(ids): raise ValueError('Parent provenance or train set mismatch')
        Ts=T(np.array([parent_info['camera_to_map'][k] for k in ids])); ck=torch.load(parent_dir/'checkpoint.pt',map_location=dev,weights_only=True); net.load_state_dict(ck['state_dict']); field=Field.load(parent_dir/'fused_field.npz')
    def current(i):
        v=delta[i,:3]; x,y,z=v.unbind(-1); zero=torch.zeros_like(x); skew=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],-1).reshape(-1,3,3); R=torch.matrix_exp(skew)@Ts[i,:3,:3]; return R,Ts[i,:3,3]+delta[i,3:]
    # All modes start from scratch in native coordinates; no GT-frame checkpoint leakage.
    # Pose anchor reprojection uses existing BA landmarks, not a separate RGB sensor.
    anchor=[]; ix={k:i for i,k in enumerate(ids)}
    for file in sorted(root.glob('component_*/refined.json')):
        m=read(file)
        for k,v in m['observations'].items():
            if k not in ix or info['sources'].get(k)!=m['name']: continue
            for pid,uv in zip(v['pid'],v['uv']):
                if str(pid) in m['points']: anchor.append((ix[k],m['points'][str(pid)]['xyz'],[uv[0]*W/intr['width'],uv[1]*H/intr['height']]))
    # Full fixed anchor set, per-camera guard; no GT. PnP-only views frozen until anchors available.
    guard=getattr(a,'guard',False); accepted_steps=rejected_steps=0
    if anchor:
        ai=np.array([k[0] for k in anchor]); ax=T([k[1] for k in anchor]); au=T([k[2] for k in anchor]); acount=torch.bincount(torch.as_tensor(ai,dtype=torch.long,device=dev),minlength=len(ids)); anchored=acount>=6
        def anchor_errors():
            A,B=current(ai); p=torch.bmm((ax-B)[:,None,:],A)[:,0,:]; uv=p[:,:2]/p[:,2:].clamp_min(.03)*T([K[0,0],K[1,1]])+T([K[0,2],K[1,2]]); err=(uv-au).square().sum(1); err=torch.where(p[:,2]>.03,err,torch.full_like(err,1e6)); sums=torch.zeros(len(ids),device=dev); sums.scatter_add_(0,torch.as_tensor(ai,dtype=torch.long,device=dev),err); return (sums/acount.clamp_min(1)).sqrt()
        with torch.no_grad(): base_error=anchor_errors()
    else: anchored=torch.zeros(len(ids),dtype=torch.bool,device=dev)
    # Periodic fixed training-ray gate on original P-only field. No GT and no derived field confidence inflation.
    ray_blocks=ray_rollbacks=0
    if guard and anchor:
        arng=np.random.default_rng(2028); sel=np.concatenate([arng.choice(np.flatnonzero(ai==j),min(24,int(acount[j])),replace=False) for j in range(len(ids)) if bool(anchored[j])]) if bool(anchored.any()) else np.empty(0,int)
        ri=ai[sel]; rx=np.array([anchor[j][1] for j in sel],float).reshape(-1,3)
        def ray_errors():
            if not len(ri): return np.empty(0),np.empty(0,bool)
            with torch.no_grad(): _,C=current(ri); O=C.cpu().numpy()
            D=rx-O; r=np.linalg.norm(D,axis=1); D/=np.maximum(r[:,None],1e-8); z=direct_field.raycast(O,D,near=.05,far=5.); valid=np.isfinite(z); err=np.where(valid,np.minimum(abs(z-r),.20),.20); return err,valid
        initial_ray_error,initial_ray_valid=ray_errors()
    else: ri=np.empty(0,int)
    safe_delta=delta.detach().clone()
    cache=None; crng=np.random.default_rng(2027)
    def refresh_camera():
        if not a.camera_rays: return None
        co=[]; cd=[]; cr=[]; cq=[]
        with torch.no_grad():
            for i in range(len(ids)):
                y=crng.integers(H,size=a.camera_rays); x=crng.integers(W,size=a.camera_rays); R,C=current(np.array([i])); D=(dirs[y,x]@R[0].T).cpu().numpy(); O=np.broadcast_to(C[0].cpu().numpy(),D.shape); r=field.raycast(O,D,near=.15,far=5.); good=np.isfinite(r); q=confidence(direct_field,O[good]+D[good]*r[good,None]) if not a.uniform else np.ones(good.sum()); co.append(O[good]); cd.append(D[good]); cr.append(r[good]); cq.append(q)
        arrays=tuple(map(np.concatenate,(co,cd,cr,cq))); print('Camera supervision rays',len(arrays[2]),flush=True); return arrays if len(arrays[2]) else None
    for step in range(1,a.steps+1):
        if step==1 or (step-1)%a.refresh==0: cache=refresh_camera()
        i=rng.integers(len(ids),size=a.batch); y=rng.integers(H,size=a.batch); x=rng.integers(W,size=a.batch); R,o=current(i); d=torch.bmm(R,dirs[y,x,:,None])[:,:,0]; rgb,_,_=net.render(o,d,a.samples,.15,5.,True); rgb_loss=F.mse_loss(rgb,T(imgs[i,y,x])); j=rng.integers(len(rr),size=a.geo_batch); O,D,r=T(ro[j]),T(rd[j]),T(rr[j]); w=T(q[j]); n=48;m=32; u=torch.linspace(0,1,n+1,device=dev); v=torch.linspace(-band,band,m+1,device=dev); edges=torch.cat([(r-band).clamp_min(.001)[:,None]*u,(r[:,None]+v)[:,1:]],1); dt=edges[:,1:]-edges[:,:-1]; tt=(edges[:,1:]+edges[:,:-1])*.5; sig,_=net(O[:,None]+D[:,None]*tt[...,None],D[:,None].expand(-1,n+m,-1)); tau=sig*dt; weights=-torch.expm1(-tau)*torch.exp(-torch.cat([torch.zeros_like(tau[:,:1]),tau.cumsum(1)[:,:-1]],1)); mass=weights[:,n:].sum(1); dep=(weights*tt).sum(1)/weights.sum(1).clamp_min(1e-8); geo=(w*(.1*tau[:,:n].sum(1)-.1*torch.log(mass.clamp_min(1e-8))+.25*F.smooth_l1_loss(dep,r,beta=.02,reduction='none')/.04)).sum()/w.sum(); prior=delta.square().mean(); repro=torch.zeros((),device=dev)
        if anchor:
            aa=[anchor[k] for k in rng.integers(len(anchor),size=min(128,len(anchor)))]; ii=np.array([k[0] for k in aa]); A,B=current(ii); p=torch.bmm((T([k[1] for k in aa])-B)[:,None,:],A)[:,0,:]; uv=p[:,:2]/p[:,2:].clamp_min(.03)*T([K[0,0],K[1,1]])+T([K[0,2],K[1,2]]); repro=F.smooth_l1_loss(uv,T([k[2] for k in aa]),beta=2.)
        cam=torch.zeros((),device=dev)
        if cache is not None:
            co,cd,cr,cq=cache; j=crng.integers(len(cr),size=max(1,a.geo_batch//2)); _,depth,opacity=net.render(T(co[j]),T(cd[j]),a.samples,.15,5.,True); w=T(cq[j]); cam=(w*(F.smooth_l1_loss(depth,T(cr[j]),beta=.03,reduction='none')/.04-.1*torch.log(opacity.clamp_min(1e-8)))).sum()/w.sum()
        loss=rgb_loss+a.geometry_weight*(geo+.25*cam)+.1*prior+(getattr(a,"reprojection_weight",.0001))*repro; opt.zero_grad(); poseopt.zero_grad(); loss.backward();
        active=step>a.warmup and a.optimize!='fixed';
        if a.optimize!='alternating' or not active or step%2==0: opt.step()
        if active and (a.optimize=='joint' or step%2==1):
            with torch.no_grad(): previous=delta.detach().clone()
            poseopt.step()
            with torch.no_grad():
                delta[:,:3].clamp_(-.12,.12); delta[:,3:].clamp_(-.12,.12)
                if guard:
                    delta[~anchored]=previous[~anchored]
                    if anchor:
                        proposed=delta.clone(); allowed=base_error+torch.maximum(base_error*.10,torch.full_like(base_error,.15*W/intr['width']))
                        for _ in range(4):
                            bad=anchored&(anchor_errors()>allowed)
                            if not bad.any(): break
                            delta[bad]=(delta[bad]+previous[bad])*.5
                        bad=anchored&(anchor_errors()>allowed); delta[bad]=previous[bad]
                        changed=(delta-previous).abs().amax(1)>1e-10; accepted_steps+=int(changed.sum()); rejected_steps+=int((anchored&~changed).sum())
                        # discard momentum for clipped/rejected rows
                        clipped=(delta-proposed).abs().amax(1)>1e-10
                        for key in ('exp_avg','exp_avg_sq'):
                            if key in poseopt.state[delta]: poseopt.state[delta][key][clipped]=0

        if guard and active and len(ri) and (step%a.refresh==0 or step==a.steps):
            errors,valid=ray_errors(); ray_blocks+=1
            with torch.no_grad():
                for j in np.unique(ri):
                    ixj=ri==j; supported=ixj&initial_ray_valid
                    if supported.sum()<6: continue
                    if errors[supported].mean()>initial_ray_error[supported].mean()+.01 or valid[supported].mean()<.90:
                        delta[j]=safe_delta[j]; ray_rollbacks+=1
                        for key in ('exp_avg','exp_avg_sq'):
                            if key in poseopt.state[delta]: poseopt.state[delta][key][j]=0
                safe_delta=delta.detach().clone()
        if step==1 or step%100==0 or step==a.steps:
            row=dict(step=step,loss=float(loss.detach()),rgb=float(rgb_loss.detach()),geometry=float(geo.detach()),camera_depth=float(cam.detach()),reprojection=float(repro.detach()),pose_delta_max=float(delta.detach().abs().max())); hist.append(row); print(row,flush=True)
    with torch.no_grad(): R,C=current(np.arange(len(ids))); P=Ts.detach().cpu().numpy(); P[:,:3,:3]=R.cpu().numpy(); P[:,:3,3]=C.cpu().numpy()
    torch.save(dict(state_dict=net.state_dict(),mode='native_usf09',near=.15,far=5.,steps=a.steps),out/'checkpoint.pt'); save(out/'poses.json',dict(**{k:v for k,v in info.items() if k!='camera_to_map'},camera_to_map={k:v.tolist() for k,v in zip(ids,P)})); save(out/'history.json',hist); save(out/'pose_guard.json',dict(enabled=guard,accepted_camera_updates=accepted_steps,rejected_or_zero_camera_updates=rejected_steps,anchored_cameras=int(anchored.sum()),total_cameras=len(ids),ray_gate_blocks=ray_blocks,ray_gate_rollbacks=ray_rollbacks,criterion='fixed training landmark reprojection plus periodic original LiDAR first-hit agreement; no GT')); save(out/'configuration.json',dict(frame=info['frame'],gt_assisted=info['gt_assisted'],ambiguous_override=info['ambiguous_override'],train=ids,optimize=a.optimize,steps=a.steps,adaptive=not a.uniform,geometry_fixed=True,network_initialization='parent checkpoint' if parent else 'scratch',parent_run=parent,pose_guard=guard,reprojection_weight=getattr(a,'reprojection_weight',.0001),resolution=W,samples=a.samples,camera_rays=a.camera_rays,refresh=a.refresh)); print('Saved',out,flush=True)


def evaluate_poses(a):
    # Align native LiDAR to GT only here, not with camera trajectories (avoids masking alignment error).
    root=a.work/a.mode; path=root/a.run_name/'poses.json' if (root/a.run_name/'poses.json').exists() else root/'poses.json'; info=read(path); P={k:np.array(v) for k,v in info['camera_to_map'].items()}; g={r['id']:pose(r) for r in read(a.data/'ground_truth/camera_poses.json')}; l={r['id']:pose(r) for r in read(a.data/'ground_truth/lidar_poses.json')}; m=map_poses(a); ids=sorted(set(l)&set(m)); _,R,t=align(np.array([m[k][:3,3] for k in ids]),np.array([l[k][:3,3] for k in ids])); rows=[]
    for k,T in P.items():
        U=transform_pose(T,1.,R,t); rows.append(dict(id=k,translation_mm=float(np.linalg.norm(U[:3,3]-g[k][:3,3])*1000),rotation_deg=float(Rotation.from_matrix(g[k][:3,:3].T@U[:3,:3]).magnitude()*180/np.pi)))
    metrics=dict(evaluation_only=True,alignment='SE3 from LiDAR centers only',registered=len(rows),total=info['total'],ate_rmse_mm=float(np.sqrt(np.mean([r['translation_mm']**2 for r in rows]))),rotation_mean_deg=float(np.mean([r['rotation_deg'] for r in rows])),per_pose=rows); save(path.parent/'pose_metrics.json',metrics); print({k:v for k,v in metrics.items() if k!='per_pose'},flush=True)


def native_rgb(a,ps,ids):
    intr=read(a.data/'observations/intrinsics.json'); K=np.array(intr['K'],float); H=W=a.resolution; K[0]*=W/intr['width']; K[1]*=H/intr['height']; y,x=np.meshgrid(np.arange(H)+.5,np.arange(W)+.5,indexing='ij'); d=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1); d/=np.linalg.norm(d,axis=-1,keepdims=True)
    def image(i): return np.asarray(Image.open(a.data/'observations/rgb'/f'{i}.png').convert('RGB').resize((W,H),Image.Resampling.LANCZOS),np.float32)/255
    return K,ps,ids,d.astype('f4'),image

def color_native(a):
    root=a.work/a.mode; out=root/a.run_name; info=read(out/'poses.json'); ps={k:np.array(v) for k,v in info['camera_to_map'].items()}; train=sorted(set(ps)&set(read(a.data/'splits.json')['train'])); a.work=root; a.field_path=out/'fused_field.npz' if (out/'fused_field.npz').exists() else root.parent/'field.npz'; a.surface_xyz=out/'fused_zero_crossings.npy' if (out/'fused_zero_crossings.npy').exists() else None; usf08.setup_rgb=lambda aa,dev:native_rgb(aa,ps,{'train':train}); usf08.color(a)

def render_evaluation(a):
    import torch
    from track_n import NeRF
    root=a.work/a.mode/a.run_name; ck=torch.load(root/'checkpoint.pt',map_location='cpu',weights_only=True); config=read(root/'configuration.json'); a.resolution=config['resolution']; a.samples=config['samples']; l={r['id']:pose(r) for r in read(a.data/'ground_truth/lidar_poses.json')}; m=map_poses(a); ids=sorted(set(l)&set(m)); _,R,t=align(np.array([l[k][:3,3] for k in ids]),np.array([m[k][:3,3] for k in ids])); ps={r['id']:transform_pose(pose(r),1.,R,t) for r in read(a.data/'ground_truth/camera_poses.json')}; splits=read(a.data/'splits.json'); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); net=NeRF().to(dev); net.load_state_dict(ck['state_dict']); usf08.setup_rgb=lambda aa,device:native_rgb(aa,ps,splits); dest=root/('evaluation_only_test' if a.test else 'evaluation_only_validation'); dest.mkdir(exist_ok=True); usf08.evaluate(a,net,dev,ck['near'],ck['far'],dest); save(dest/'provenance.json',dict(gt_camera_pose_for_rendering=True,gt_lidar_alignment_for_evaluation_only=True,not_localization_accuracy=True))

def main():
    ap=args_base(argparse.ArgumentParser()); ap.add_argument('stage',choices=['build','align','refine','train','evaluate','color','render']); ap.add_argument('--work',type=Path); ap.add_argument('--sfm',type=Path); ap.add_argument('--colmap',default=r'E:\A0Render\COLMAP\COLMAP.bat'); ap.add_argument('--mode',choices=['blind','controlled'],default='blind'); ap.add_argument('--voxel',type=float,default=.01); ap.add_argument('--trunc',type=float,default=.04); ap.add_argument('--stride',type=int,default=3); ap.add_argument('--starts',type=int,default=48); ap.add_argument('--ba-iterations',type=int,default=3); ap.add_argument('--allow-ambiguous',action='store_true'); ap.add_argument('--no-pnp',action='store_true'); ap.add_argument('--uniform',action='store_true'); ap.add_argument('--run-name',default='joint'); ap.add_argument('--optimize',choices=['fixed','alternating','joint'],default='joint'); ap.add_argument('--steps',type=int,default=5000); ap.add_argument('--warmup',type=int,default=500); ap.add_argument('--resolution',type=int,default=400); ap.add_argument('--batch',type=int,default=512); ap.add_argument('--geo-batch',type=int,default=256); ap.add_argument('--samples',type=int,default=96); ap.add_argument('--lr',type=float,default=5e-4); ap.add_argument('--pose-lr',type=float,default=1e-4); ap.add_argument('--geometry-weight',type=float,default=.02); ap.add_argument('--camera-rays',type=int,default=64); ap.add_argument('--refresh',type=int,default=250); ap.add_argument('--test',action='store_true'); a=ap.parse_args(); a.work=a.work or a.out/'usf_v10';
    if min(a.voxel,a.trunc,a.stride,a.starts,a.ba_iterations,a.steps,a.batch,a.geo_batch,a.samples,a.resolution)<=0 or a.trunc<a.voxel or a.camera_rays<0 or a.refresh<1 or a.geometry_weight<0: ap.error('Invalid configuration')
    {'build':build,'align':alignment,'refine':refine,'train':train_neural,'evaluate':evaluate_poses,'color':color_native,'render':render_evaluation}[a.stage](a)
if __name__=='__main__': main()
