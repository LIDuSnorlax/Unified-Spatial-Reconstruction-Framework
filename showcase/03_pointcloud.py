"""USF Showcase stage 03. GT / perturbed-pose ICP / blind FPFH registration.
Requires numpy, scipy; Open3D is required only for blind mode.
Input: capture-01 dataset. Never modifies capture or validation files.
"""
import argparse, json, itertools, importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def load_io():
    spec=importlib.util.spec_from_file_location('capture_io',Path(__file__).with_name('02_validate.py'))
    if spec is None or spec.loader is None: raise RuntimeError('Keep 02_validate.py beside this script')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def Tmake(R,C):
    T=np.eye(4); T[:3,:3]=R; T[:3,3]=C; return T


def inv(T): return Tmake(T[:3,:3].T,-T[:3,:3].T@T[:3,3])
def apply(T,p): return p@T[:3,:3].T+T[:3,3]
def pack(T): return np.r_[Rotation.from_matrix(T[:3,:3]).as_rotvec(),T[:3,3]]
def unpack(x): return Tmake(Rotation.from_rotvec(x[:3]).as_matrix(),x[3:])
def rigid(a,b):
    ac=a.mean(0); bc=b.mean(0); U,_,Vt=np.linalg.svd((a-ac).T@(b-bc)); R=Vt.T@U.T
    if np.linalg.det(R)<0: Vt[-1]*=-1; R=Vt.T@U.T
    return Tmake(R,bc-R@ac)


def down(p,v):
    _,idx=np.unique(np.floor(p/v).astype(np.int64),axis=0,return_index=True); return p[idx]


def score(src,dst,tree,T,d):
    q=apply(T,src); ds=tree.query(q)[0]; dt=cKDTree(q).query(dst)[0]
    a=ds<=d; b=dt<=d
    rmse=float(np.sqrt((np.sum(ds[a]**2)+np.sum(dt[b]**2))/max(1,a.sum()+b.sum()))) if a.any() and b.any() else None
    return float(min(a.mean(),b.mean())),rmse


def icp(src,dst,tree,T,distances,iterations):
    T=T.copy()
    for d in distances:
        for _ in range(iterations):
            q=apply(T,src); ds,idx=tree.query(q); good=ds<d
            if good.sum()<20: break
            # Trim distant matches to limit non-overlap influence.
            cutoff=np.quantile(ds[good],.90); good &= ds<=cutoff+1e-12
            if good.sum()<20: break
            D=rigid(q[good],dst[idx[good]]); T=D@T
            if np.linalg.norm(D[:3,3])<1e-6 and np.linalg.norm(pack(D)[:3])<1e-6: break
    return T


def graph(n,edges):
    # Edge T maps local i -> local j. Pose X maps local -> anchor frame.
    parent=list(range(n))
    def root(x):
        while parent[x]!=x: x=parent[x]
        return x
    tree=[]
    for e in sorted(edges,key=lambda e:(-e['fitness'],e['rmse_m'])):
        i,j=e['i'],e['j']; a,b=root(i),root(j)
        if a!=b: parent[a]=b; tree.append(e)
    X=[None]*n; X[0]=np.eye(4)
    while True:
        changed=False
        for e in tree:
            i,j=e['i'],e['j']; T=e['T']
            if X[i] is not None and X[j] is None: X[j]=X[i]@inv(T); changed=True
            elif X[j] is not None and X[i] is None: X[i]=X[j]@T; changed=True
        if not changed: break
    return X,tree


def optimize(X,edges,voxel,angle_gate,translation_gate):
    X0=[x.copy() for x in X]; _,tree=graph(len(X),edges); treeids={(e['i'],e['j']) for e in tree}; kept=[]
    for e in edges:
        i,j=e['i'],e['j']; err=inv(e['T'])@inv(X[j])@X[i]; r=np.linalg.norm(pack(err)[:3]); t=np.linalg.norm(err[:3,3]); e['cycle_rotation_deg']=float(np.degrees(r)); e['cycle_translation_m']=float(t)
        e['used']=bool((i,j) in treeids or (r<=np.radians(angle_gate) and t<=translation_gate))
        if e['used']: kept.append(e)
    # Fixed gauge: scan 0. Robust pose graph residual (rotation in radians, translation in metres).
    def poses(x): return [np.eye(4)]+[unpack(v) for v in x.reshape(-1,6)]
    def residual(x):
        P=poses(x); return np.concatenate([np.sqrt(e['fitness'])*pack(inv(e['T'])@inv(P[e['j']])@P[e['i']]) for e in kept])
    sp=lil_matrix((6*len(kept),6*(len(X)-1)),dtype=int)
    for k,e in enumerate(kept):
        for i in (e['i'],e['j']):
            if i: sp[6*k:6*k+6,6*(i-1):6*i]=1
    x=np.concatenate([pack(t) for t in X[1:]]); before=float(np.linalg.norm(residual(x)))
    res=least_squares(residual,x,jac_sparsity=sp.tocsr(),loss='soft_l1',f_scale=2*voxel,max_nfev=100)
    after=float(np.linalg.norm(residual(res.x))); P=poses(res.x)
    return P,dict(edges_used=len(kept),tree_edges=len(tree),initial_residual_norm=before,final_residual_norm=after,solver_success=bool(res.success),solver_message=str(res.message))


def guarded_assisted(clouds, init, a):
    """Joint multi-view ICP, fixed prior anchor, no GT labels or GT poses in solver.
    Corrections are expressed about each sensor centre, not the world origin.
    """
    n=len(clouds); v=a.voxel; rng=np.random.default_rng(a.seed+1)
    # Local PCA normals; horizontal surfaces are downweighted, not deleted.
    normals=[]; weights=[]; samples=[]
    for p,T in zip(clouds,init):
        _,idx=cKDTree(p).query(p,k=min(16,len(p)))
        q=p[idx]; q=q-q.mean(1,keepdims=True)
        ev,U=np.linalg.eigh(np.einsum('nki,nkj->nij',q,q)); normal=U[:,:,0]
        quality=np.clip((ev[:,1]-ev[:,0])/np.maximum(ev[:,2],1e-12),.1,1.)
        horizontal=np.abs((normal@T[:3,:3].T)[:,2])>.92
        weights.append(quality*np.where(horizontal,.20,1.)); normals.append(normal)
        samples.append(rng.choice(len(p),min(len(p),2000),replace=False))
    init_world=[apply(T,p) for T,p in zip(init,clouds)]; itrees=[cKDTree(p) for p in init_world]
    edges=[]; rejected=[]
    for i,j in itertools.combinations(range(n),2):
        di=itrees[j].query(init_world[i][samples[i]])[0]; dj=itrees[i].query(init_world[j][samples[j]])[0]
        overlap=float(min(np.mean(di<.20),np.mean(dj<.20)))
        e=dict(i=i,j=j,initial_overlap=overlap)
        if overlap>=a.min_fitness: edges.append(e)
        else: rejected.append({**e,'reason':'low_initial_overlap'})
    if not edges: raise RuntimeError('No initial overlap edges')
    reached={0}
    while True:
        old=len(reached)
        for e in edges:
            if e['i'] in reached or e['j'] in reached: reached.update((e['i'],e['j']))
        if len(reached)==old: break
    if len(reached)!=n: raise RuntimeError('Initial overlap graph disconnected')
    # A fixed pair set and fixed samples make initial/final scores comparable.
    # Capped nearest-neighbour distances penalize loss of overlap.
    def geometry(P):
        world=[apply(T,p) for T,p in zip(P,clouds)]; trees=[cKDTree(p) for p in world]; vals=[]
        for e in edges:
            i,j=e['i'],e['j']
            for s,t in [(i,j),(j,i)]:
                ids=samples[s]; ds=trees[t].query(world[s][ids])[0]; w=weights[s][ids]
                vals.append(np.average(np.minimum(ds,.12)**2,weights=w))
        return float(np.sqrt(np.mean(vals)))
    initial_score=geometry(init); P=[T.copy() for T in init]; history=[]
    sigma_t=max(a.perturb_mm/1000/np.sqrt(3),.003); sigma_r=max(np.radians(a.perturb_deg)/np.sqrt(3),np.radians(.3))
    # Hard trust region based on nominal prior, not actual GT errors.
    cap_t=max(2*a.perturb_mm/1000,.012); cap_r=max(np.radians(2*a.perturb_deg),np.radians(1))
    def prior(P):
        return np.mean([np.sum(((T[:3,3]-I[:3,3])/sigma_t)**2)+np.sum((Rotation.from_matrix(T[:3,:3]@I[:3,:3].T).as_rotvec()/sigma_r)**2) for T,I in zip(P[1:],init[1:])])
    prior_weight=0.000025
    def objective(P): return geometry(P)**2+prior_weight*prior(P)
    best=[T.copy() for T in P]; best_obj=objective(P)
    for dist in [max(.15,8*v),max(.07,4*v),max(.035,2*v)]:
        for step in range(min(a.iterations,12)):
            world=[apply(T,p) for T,p in zip(P,clouds)]; trees=[cKDTree(p) for p in world]; nr=[q@T[:3,:3].T for q,T in zip(normals,P)]
            H=np.zeros((6*(n-1),6*(n-1))); g=np.zeros(6*(n-1)); mass=0.
            # Symmetric point-to-plane, with robust weighting and fixed correspondence linearization.
            for e in edges:
                i,j=e['i'],e['j']
                for s,t in [(i,j),(j,i)]:
                    ids=samples[s]; ds,ix=trees[t].query(world[s][ids]); good=ds<dist
                    if good.sum()<20: continue
                    ids=ids[good]; ix=ix[good]; q=world[s][ids]; b=world[t][ix]; nn=nr[t][ix]
                    consistent=np.abs(np.sum(nr[s][ids]*nn,axis=1))>.75
                    w=np.sqrt(weights[s][ids]*weights[t][ix])*np.where(consistent,1.,.05)
                    r=np.sum((q-b)*nn,axis=1); w*=np.minimum(1.,max(v,.008)/np.maximum(abs(r),1e-9)); mass+=w.sum()
                    A=np.c_[np.cross(q-P[s][:3,3],nn),nn]
                    # target normal rotates with target pose; exact first derivative of signed plane distance.
                    B=-np.c_[np.cross(q-P[t][:3,3],nn),nn]
                    for u,J in [(s,A),(t,B)]:
                        if not u: continue
                        su=slice(6*(u-1),6*u); g[su]+=J.T@(w*r)
                        for z,K in [(s,A),(t,B)]:
                            if z: H[su,slice(6*(z-1),6*z)]+=J.T@(w[:,None]*K)
            if mass<=0: break
            H/=mass; g/=mass
            diag=np.r_[np.repeat(prior_weight/(n-1)/sigma_r**2,3),np.repeat(prior_weight/(n-1)/sigma_t**2,3)]
            for i in range(1,n):
                sl=slice(6*(i-1),6*i); delta=np.r_[Rotation.from_matrix(P[i][:3,:3]@init[i][:3,:3].T).as_rotvec(),P[i][:3,3]-init[i][:3,3]]
                H[sl,sl]+=np.diag(diag); g[sl]+=diag*delta
            update=np.linalg.solve(H+np.eye(len(g))*1e-7,-g).reshape(-1,6)
            accepted=False
            for alpha in [1.,.5,.25,.125]:
                Q=[P[0].copy()]
                for i,x in enumerate(update,1):
                    R=Rotation.from_rotvec(alpha*x[:3]).as_matrix()@P[i][:3,:3]; C=P[i][:3,3]+alpha*x[3:]
                    r=Rotation.from_matrix(R@init[i][:3,:3].T).as_rotvec(); t=C-init[i][:3,3]
                    r*=min(1.,cap_r/max(np.linalg.norm(r),1e-12)); t*=min(1.,cap_t/max(np.linalg.norm(t),1e-12))
                    Q.append(Tmake(Rotation.from_rotvec(r).as_matrix()@init[i][:3,:3],init[i][:3,3]+t))
                obj=objective(Q)
                if obj<best_obj-1e-10:
                    P=Q; best=[T.copy() for T in Q]; best_obj=obj; accepted=True; break
            history.append(dict(distance_m=dist,iteration=step,accepted=accepted,objective=best_obj))
            if not accepted: break
            print(f'Guarded ICP distance={dist:.3f} iter={step+1} score={geometry(P)*1000:.2f} mm',flush=True)
    final_score=geometry(best); rollback=final_score>initial_score+1e-12
    if rollback: best=[T.copy() for T in init]; final_score=initial_score
    for e in edges:
        i,j=e['i'],e['j']; T=inv(best[j])@best[i]; fit,rmse=score(clouds[i],clouds[j],cKDTree(clouds[j]),T,2*v); e.update(T=T.tolist(),fitness=fit,rmse_m=rmse,used=True)
    report=dict(method='joint_guarded_point_to_plane',edges_used=len(edges),solver_success=True,initial_geometry_score_mm=initial_score*1000,final_geometry_score_mm=final_score*1000,rollback=rollback,accepted_iterations=sum(h['accepted'] for h in history),translation_cap_mm=cap_t*1000,rotation_cap_deg=float(np.degrees(cap_r)),prior_weight=prior_weight,horizontal_weight=.20,history=history)
    return best,report,dict(accepted=edges,rejected=rejected)


def refine_submaps(clouds, poses, init, a):
    """Leave-one-out scan-to-map refinement; no GT or target labels.
    Rank scans by held-out weighted nearest-neighbour error. Fixed reference
    for each update, disjoint optimization/validation samples, bounded motion.
    """
    P=[t.copy() for t in poses]; n=len(P); v=a.voxel
    rng=np.random.default_rng(a.seed+37); normals=[]; weights=[]; train=[]; test=[]
    for p,T in zip(clouds,P):
        _,ix=cKDTree(p).query(p,k=min(16,len(p))); q=p[ix]; q-=q.mean(1,keepdims=True)
        ev,U=np.linalg.eigh(np.einsum('nki,nkj->nij',q,q)); nr=U[:,:,0]
        w=np.clip((ev[:,1]-ev[:,0])/np.maximum(ev[:,2],1e-12),.1,1.)
        w*=np.where(abs((nr@T[:3,:3].T)[:,2])>.92,.15,1.)
        normals.append(nr); weights.append(w)
        perm=rng.permutation(len(p)); mid=len(p)//2; train.append(perm[:mid][:4000]); test.append(perm[mid:][:2500])
    def reference(i):
        # Use all other scans, balanced by voxel rather than point multiplicity.
        q=np.concatenate([apply(P[j],clouds[j]) for j in range(n) if j!=i]); q=down(q,v)
        tree=cKDTree(q); return q,tree
    def value(i,T,tree,ids):
        d=tree.query(apply(T,clouds[i][ids]))[0]; w=weights[i][ids]
        return float(np.sqrt(np.average(np.minimum(d,.20)**2,weights=w))),float(np.average(d<2*v,weights=w))
    def rank():
        return [value(i,P[i],reference(i)[1],test[i])[0] for i in range(n)]
    before=rank(); logs=[]
    cap_t=max(3*a.perturb_mm/1000,.025); cap_r=max(np.radians(4*a.perturb_deg),np.radians(2))
    def bounded(i,T):
        return np.linalg.norm(T[:3,3]-init[i][:3,3])<=cap_t and Rotation.from_matrix(T[:3,:3]@init[i][:3,:3].T).magnitude()<=cap_r
    for sweep in range(a.submap_passes):
        scores=rank(); order=sorted(range(1,n),key=lambda i:scores[i],reverse=True); count=0
        for i in order:
            q,tree=reference(i); base=P[i].copy(); old,oldfit=value(i,base,tree,test[i]); best=base; bestscore=old; bestfit=oldfit
            # Optimize point-to-point and point-to-plane candidates separately.
            _,ix=tree.query(q,k=min(16,len(q))); z=q[ix]; z-=z.mean(1,keepdims=True)
            _,U=np.linalg.eigh(np.einsum('nki,nkj->nij',z,z)); nr=U[:,:,0]
            ids=train[i]; src=clouds[i][ids]; sw=weights[i][ids]
            for method in ('plane','point'):
                T=base.copy()
                for dist in (max(.24,10*v),max(.10,5*v),max(.045,3*v),max(.024,2*v)):
                    for it in range(15):
                        x=apply(T,src); d,ix=tree.query(x); good=d<dist
                        if good.sum()<30: break
                        xx=x[good]; yy=q[ix[good]]; nn=nr[ix[good]]; ww=sw[good]*np.minimum(1.,max(v,.008)/np.maximum(d[good],1e-9))
                        if method=='plane':
                            ww*=np.where(abs(nn[:,2])>.92,.2,1.)
                            J=np.c_[np.cross(xx-T[:3,3],nn),nn]; r=np.sum((xx-yy)*nn,axis=1)
                            step=np.linalg.solve(J.T@(ww[:,None]*J)+np.eye(6)*1e-6,-J.T@(ww*r))
                        else:
                            w=ww/ww.sum(); cx=np.sum(xx*w[:,None],axis=0); cy=np.sum(yy*w[:,None],axis=0)
                            U,_,Vt=np.linalg.svd(((xx-cx)*w[:,None]).T@(yy-cy)); R=Vt.T@U.T
                            if np.linalg.det(R)<0: Vt[-1]*=-1; R=Vt.T@U.T
                            step=np.r_[Rotation.from_matrix(R).as_rotvec(),cy+R@(T[:3,3]-cx)-T[:3,3]]
                        step[:3]*=min(1.,np.radians(3)/max(np.linalg.norm(step[:3]),1e-12)); step[3:]*=min(1.,.05/max(np.linalg.norm(step[3:]),1e-12))
                        moved=False
                        current,_=value(i,T,tree,ids)
                        for alpha in (1.,.5,.25,.125):
                            Q=Tmake(Rotation.from_rotvec(alpha*step[:3]).as_matrix()@T[:3,:3],T[:3,3]+alpha*step[3:])
                            if not bounded(i,Q): continue
                            val,_=value(i,Q,tree,ids)
                            if val<current-1e-7: T=Q; moved=True; break
                        if not moved: break
                val,fit=value(i,T,tree,test[i])
                if val<bestscore and fit>=oldfit-.01: best,bestscore,bestfit=T,val,fit
            accepted=bestscore<old-max(.0003,.015*old)
            if accepted: P[i]=best; count+=1
            logs.append(dict(sweep=sweep,id_index=i,accepted=bool(accepted),before_mm=old*1000,after_mm=(bestscore if accepted else old)*1000,fitness_before=oldfit,fitness_after=bestfit if accepted else oldfit))
            if accepted: print(f'Submap {sweep+1} scan {i:04d}: {old*1000:.2f} -> {bestscore*1000:.2f} mm',flush=True)
        if not count: break
    after=rank(); rollback=np.mean(np.square(after))>np.mean(np.square(before))
    if rollback: P=[t.copy() for t in poses]; after=before
    return P,dict(method='leave_one_out_submap',before_mm=[x*1000 for x in before],after_mm=[x*1000 for x in after],rollback=bool(rollback),updates=logs,translation_cap_mm=cap_t*1000,rotation_cap_deg=float(np.degrees(cap_r)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--mode',choices=['gt','assisted','blind'],required=True); ap.add_argument('--voxel',type=float,default=.012)
    ap.add_argument('--min-fitness',type=float,default=.35); ap.add_argument('--perturb-mm',type=float,default=30); ap.add_argument('--perturb-deg',type=float,default=3)
    ap.add_argument('--seed',type=int,default=2026); ap.add_argument('--iterations',type=int,default=20); ap.add_argument('--ransac-iterations',type=int,default=30000)
    ap.add_argument('--submap-passes',type=int,default=2); a=ap.parse_args()
    if a.submap_passes<0: ap.error('submap-passes must be nonnegative')
    if a.voxel<=0 or not 0<a.min_fitness<=1 or min(a.perturb_mm,a.perturb_deg)<0 or min(a.iterations,a.ransac_iterations)<1: ap.error('Invalid numerical parameters')
    io=load_io(); d=a.data; obs=d/'observations/lidar'; gt=d/'ground_truth'; meta=json.loads((d/'metadata.json').read_text(encoding='utf-8'))
    if meta.get('version')!='capture-01' or meta.get('capture_state',{}).get('lidar')!='complete': raise ValueError('Expected completed capture-01 LiDAR')
    files=sorted(obs.glob('*.ply')); ids=[p.stem for p in files]; n=len(ids)
    if n<2 or n!=meta['lidar_count']: raise ValueError('Scan count mismatch')
    out=a.out/a.mode
    if out.exists(): raise FileExistsError(f'Output exists: {out}; choose a new --out or rename previous results')
    out.mkdir(parents=True); raw=[io.read_ply(p) for p in files]; clouds=[down(p,a.voxel) for p in raw]; trees=[cKDTree(p) for p in clouds]
    def read_gt():
        records=json.loads((gt/'lidar_poses.json').read_text(encoding='utf-8')); by={str(p['id']):p for p in records}
        if set(by)!=set(ids) or len(records)!=n: raise ValueError('GT pose IDs mismatch')
        return [Tmake(np.array(by[k]['R_camera_to_world']),np.array(by[k]['center_world_m'])) for k in ids]
    G=read_gt() if a.mode!='blind' else None
    edges=[]; report=dict(mode=a.mode,scan_count=n,voxel_m=a.voxel,min_fitness=a.min_fitness,fitness_distance_m=2*a.voxel,seed=a.seed,gt_used_for_estimation=a.mode!='blind',target_labels_used_for_estimation=False)
    print('Mode:',a.mode,'Scans:',n,'Pairs:',n*(n-1)//2,flush=True)
    if a.mode=='gt': X=G; report['graph']=None
    else:
        init=None; features=None
        if a.mode=='assisted':
            rng=np.random.default_rng(a.seed); init=[]
            for i,T in enumerate(G):
                delta=np.zeros(6) if i==0 else np.r_[rng.normal(0,np.radians(a.perturb_deg)/np.sqrt(3),3),rng.normal(0,a.perturb_mm/1000/np.sqrt(3),3)]
                # Rotate around sensor centre (not world origin).
                init.append(T@unpack(delta))
            report['perturbation_rms_parameters']=dict(translation_mm=a.perturb_mm,rotation_deg=a.perturb_deg)
        else:
            import open3d as o3d
            o3d.utility.random.seed(a.seed); reg=o3d.pipelines.registration; features=[]
            for p in clouds:
                pc=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)); pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4*a.voxel,max_nn=50)); pc.orient_normals_towards_camera_location(np.zeros(3)); f=reg.compute_fpfh_feature(pc,o3d.geometry.KDTreeSearchParamHybrid(radius=8*a.voxel,max_nn=100)); features.append((pc,f))
        if a.mode=='assisted':
            X,report['graph'],edge_report=guarded_assisted(clouds,init,a)
            X,report['submap']=refine_submaps(clouds,X,init,a)
            for e in edge_report['accepted']:
                i,j=e['i'],e['j']; T=inv(X[j])@X[i]; fit,rmse=score(clouds[i],clouds[j],trees[j],T,2*a.voxel); e.update(T=T.tolist(),fitness=fit,rmse_m=rmse)
            edge_report['ids']=ids; dump(out/'edges.json',edge_report)
            dump(out/'submap.json',report['submap'])
        else:
            pairs=list(itertools.combinations(range(n),2)); rejected=[]
            for k,(i,j) in enumerate(pairs):
                src,dst=clouds[i],clouds[j]; tree=trees[j]
                if init is not None:
                    T=inv(init[j])@init[i]
                    pre,_=score(src,dst,tree,T,max(.20,8*a.voxel))
                    if pre<.20: rejected.append(dict(i=i,j=j,reason='low_initial_overlap',fitness=pre)); continue
                else:
                    pc,fi=features[i]; qc,fj=features[j]; dist=3*a.voxel
                    r=reg.registration_ransac_based_on_feature_matching(pc,qc,fi,fj,True,dist,reg.TransformationEstimationPointToPoint(False),3,[reg.CorrespondenceCheckerBasedOnEdgeLength(.9),reg.CorrespondenceCheckerBasedOnDistance(dist)],reg.RANSACConvergenceCriteria(a.ransac_iterations,.999)); T=np.asarray(r.transformation)
                T=icp(src,dst,tree,T,[max(.15,8*a.voxel) if init is not None else 4*a.voxel,4*a.voxel,2*a.voxel],a.iterations)
                fit,rmse=score(src,dst,tree,T,2*a.voxel)
                if fit>=a.min_fitness and rmse is not None: edges.append(dict(i=i,j=j,T=T,fitness=fit,rmse_m=rmse)); verdict='accepted'
                else: rejected.append(dict(i=i,j=j,reason='fitness_gate',fitness=fit,rmse_m=rmse)); verdict='rejected'
                print(f'{k+1}/{len(pairs)} {ids[i]} -> {ids[j]} fitness={fit:.3f} {verdict}',flush=True)
            def save_edges(): dump(out/'edges.json',dict(accepted=[{**e,'T':e['T'].tolist()} for e in edges],rejected=rejected,ids=ids))
            X,tree=graph(n,edges)
            if any(t is None for t in X):
                report.update(status='disconnected',unconnected=[ids[i] for i,t in enumerate(X) if t is None]); save_edges(); dump(out/'metrics.json',report); raise RuntimeError('Disconnected graph; no merged cloud written. See edges.json and metrics.json')
            X,report['graph']=optimize(X,edges,a.voxel,12,max(.08,6*a.voxel)); save_edges()
            if not report['graph']['solver_success']:
                report['status']='optimizer_failed'; dump(out/'metrics.json',report); raise RuntimeError('Pose graph optimizer did not converge; see metrics.json')
            # Assisted has an explicit GT anchor. Blind output stays in scan-0 coordinates.
            if a.mode=='assisted': X=[G[0]@t for t in X]
            if a.mode=='blind': G=read_gt() if (gt/'lidar_poses.json').exists() else None
    def pose_records(P): return [dict(id=k,R_camera_to_world=t[:3,:3].tolist(),center_world_m=t[:3,3].tolist(),T_local_to_output=t.tolist()) for k,t in zip(ids,P)]
    report['output_frame']='GT world' if a.mode!='blind' else 'scan_0000 local'
    dump(out/'poses.json',pose_records(X)); merged=np.concatenate([apply(t,p) for t,p in zip(X,raw)]); io.write_ply(out/'merged_raw.ply',merged)
    if G is not None:
        # Anchor-only alignment for blind evaluation, never used in estimation or raw output.
        E=X if a.mode!='blind' else [G[0]@t for t in X]
        def errors(P):
            trans=np.array([np.linalg.norm(t[:3,3]-g[:3,3]) for t,g in zip(P,G)]); rot=np.array([np.degrees(Rotation.from_matrix(g[:3,:3].T@t[:3,:3]).magnitude()) for t,g in zip(P,G)])
            return dict(translation_rmse_mm=float(np.sqrt(np.mean(trans**2))*1000),rotation_rmse_deg=float(np.sqrt(np.mean(rot**2))),per_scan=[dict(id=k,translation_mm=float(t*1000),rotation_deg=float(r)) for k,t,r in zip(ids,trans,rot)])
        report['evaluation']=errors(E)
        if a.mode=='assisted': report['initial_evaluation']=errors(init)
        if a.mode=='blind': dump(out/'poses_gt_aligned_evaluation.json',pose_records(E))
    masks=[gt/'lidar_target_ids'/f'{k}.npy' for k in ids]
    if all(p.exists() for p in masks):
        target=[]; colors=[]
        for i,(p,t,m) in enumerate(zip(raw,X,masks)):
            mask=np.load(m)
            if mask.dtype!=bool or mask.shape!=(len(p),): raise ValueError(f'Invalid target mask: {m}')
            q=apply(t,p[mask]); target.append(q); colors.append(np.tile(np.array([127+120*np.cos(i*2.399+j*2.094) for j in range(3)],dtype=np.uint8),(len(q),1)))
        io.write_ply(out/'merged_target.ply',np.concatenate(target)); io.write_ply(out/'target_by_scan.ply',np.concatenate(target),np.concatenate(colors)); report['target_output_gt_labels']=True
    report['status']='completed'; report['limitations']='Graph connectivity is not proof of correct registration. Symmetric/repetitive geometry can produce false matches. Target masks used only for post-estimation display. Blind all-pairs search is quadratic.'; dump(out/'metrics.json',report); print(json.dumps({k:report[k] for k in ('status','graph','output_frame')},indent=2)); print('Outputs:',out.resolve())

if __name__=='__main__': main()
