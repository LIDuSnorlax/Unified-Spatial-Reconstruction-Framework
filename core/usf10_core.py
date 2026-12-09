"""USF 1.0 additions: ray-constrained Sim3 and conservative reverse evidence."""
from common import *
from scipy.optimize import least_squares
import itertools


def ray_similarity(p,centers,field,weight,starts=48,seed=2026,visibility=None):
    import usf09 as v9
    rng=np.random.default_rng(seed); surf=field.surface(); tree=cKDTree(surf)
    obj=v9.robust_plane(surf,rng); mu=np.median(p,0); target=np.median(obj,0)
    spread=lambda x:np.quantile(np.linalg.norm(x-np.median(x,0),axis=1),.8)
    base=spread(obj)/max(spread(p),1e-8); lo,hi=.35*base,3.*base
    # Generate independent ICP hypotheses as well as noncollapsed PCA starts.
    _,old=v9.fit_similarity_legacy(p,centers,field,weight,starts,seed,visibility=None)
    _,_,V=np.linalg.svd(p-mu,full_matrices=False); _,_,U=np.linalg.svd(obj-target,full_matrices=False)
    seeds=list(old[:max(8,min(16,starts//3))]); rotations=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1,1],repeat=3):
            R=U.T@np.eye(3)[:,perm]@np.diag(signs)@V
            if np.linalg.det(R)>0: rotations.append(R)
    for i,R in enumerate(rotations):
        for factor in (.8,1.4):
            s=float(np.clip(base*factor,lo,hi)); seeds.append(dict(s=s,R=R,t=target-s*R@mu))
    if visibility is None:
        best=dict(old[0],accepted=False,gate_failures=['no_visibility'],scale_bounds=[lo,hi]); return best,old
    O,E=visibility; perm=rng.permutation(len(O)); _,group=np.unique(np.round(O,7),axis=0,return_inverse=True); groups=rng.permutation(np.unique(group)); cut=max(1,int(.75*len(O))); fit=perm[:cut]; check=perm[cut:]; grouped=False
    if len(groups)>=4:
        held=groups[:max(1,len(groups)//4)]; ci=np.flatnonzero(np.isin(group,held)); fi=np.flatnonzero(~np.isin(group,held))
        if len(ci)>=8 and len(fi)>=16: fit=rng.permutation(fi); check=rng.permutation(ci); grouped=True
    independent_count=len(check)
    if len(check)<8: check=perm # explicitly reject insufficient check rays below
    def rays(c,idx):
        s,R,t=c['s'],c['R'],c['t']; o=s*O[idx]@R.T+t; e=s*E[idx]@R.T+t; d=e-o; r=np.linalg.norm(d,axis=1); d/=np.maximum(r[:,None],1e-8); z=field.raycast(o,d,far=min(8.,float(r.max()+.2))); good=np.isfinite(z); return o,d,r,z,good
    def score(c,idx):
        cost,cov,med,free=v9.score_alignment(p,centers,c['R'],c['s'],c['t'],tree,field,weight); o,d,r,z,g=rays(c,idx); err=np.where(g,np.minimum(abs(z-r),.25),.25); agree=float(np.sum(g&(abs(z-r)<.06))/max(1,g.sum())); occ=float(np.mean(g&(z<r-.08))); support=float(g.mean()); return dict(s=float(c['s']),R=c['R'],t=c['t'],cost=float(cost+0.8*err.mean()+.05*occ),coverage=cov,median=med,free=free,visibility_support=support,visibility_agreement=agree,occluded_fraction=occ,ray_mae_capped=float(err.mean()))
    # Preliminary ray scoring keeps hypotheses across scales, not just nearest-point minima.
    shortlist=sorted((score(c,fit[:min(32,len(fit))]) for c in seeds),key=lambda c:c['cost']); chosen=[]
    for c in shortlist:
        X=c['s']*p@c['R'].T+c['t']
        if any(np.median(np.linalg.norm(X-y,axis=1))<.05 for _,y in chosen): continue
        chosen.append((c,X))
        if len(chosen)>=12: break
    results=[]
    for c,_ in chosen:
        c=score(c,fit)
        for _ in range(6):
            o,d,r,z,g=rays(c,fit); x=c['s']*p@c['R'].T+c['t']; dist,nn=tree.query(x); keep=dist<=np.quantile(dist,.85); targets=surf[nn[keep]]; w=np.sqrt(weight[keep]/weight[keep].mean()); rr=np.flatnonzero(g); hit=o[rr]+d[rr]*z[rr,None]; R0=c['R']; t0=c['t']; s0=c['s']
            if len(rr)<6: break
            def unpack(v): return s0*np.exp(v[0]),Rotation.from_rotvec(v[1:4]).as_matrix()@R0,t0+v[4:]
            def fun(v):
                s,R,t=unpack(v); x=s*p[keep]@R.T+t; ee=s*E[fit[rr]]@R.T+t; oo=s*O[fit[rr]]@R.T+t; dd=ee-oo; rn=np.linalg.norm(dd,axis=1); dd/=np.maximum(rn[:,None],1e-8); # frozen hit, refreshed each outer iteration
                depth=rn-np.einsum('ij,ij->i',hit-oo,dd); lateral=ee-hit
                return np.r_[((x-targets)*w[:,None]/np.sqrt(len(x))).ravel(),1.4*depth/np.sqrt(len(rr)),.6*lateral.ravel()/np.sqrt(len(rr)),.02*v]
            lower=[max(np.log(lo/s0),-.18),*([-0.18]*3),*([-0.15]*3)]; upper=[min(np.log(hi/s0),.18),*([.18]*3),*([.15]*3)]
            if lower[0]>=upper[0]: break
            sol=least_squares(fun,np.zeros(7),bounds=(lower,upper),loss='soft_l1',f_scale=.015,max_nfev=25)
            accepted=False
            for alpha in (1.,.5,.25):
                s,R,t=unpack(sol.x*alpha); trial=score(dict(s=s,R=R,t=t),fit)
                if trial['cost']<c['cost']-1e-7: c=trial; accepted=True; break
            if not accepted: break
        results.append(c)
    results.sort(key=lambda c:c['cost']); best=dict(results[0]); x=best['s']*p@best['R'].T+best['t']; alt=next((c for c in results[1:] if np.median(np.linalg.norm(c['s']*p@c['R'].T+c['t']-x,axis=1))>.08),None); gap=None if alt is None else (alt['cost']-best['cost'])/max(best['cost'],1e-9)
    held=score(best,check); best['fit_ray_mae_capped']=best['ray_mae_capped']; best['heldout_ray_mae_capped']=held['ray_mae_capped']; best['heldout_ray_count']=int(independent_count); best['heldout_camera_grouped']=grouped; best['ambiguity_gap']=gap; best['scale_bounds']=[lo,hi]
    checks={'surface_coverage':best['coverage']>=.65,'median_distance':best['median']<=.035,'free_conflict':best['free']<=.15,'ambiguity':gap is not None and gap>=.15,'scale_bounds':lo*1.02<best['s']<hi*.98,'visibility_support':held['visibility_support']>=.35,'visibility_agreement':held['visibility_agreement']>=.65,'occlusion':held['occluded_fraction']<=.15,'heldout_count':independent_count>=8}
    best.update(heldout_visibility_support=held['visibility_support'],heldout_visibility_agreement=held['visibility_agreement'],heldout_occluded_fraction=held['occluded_fraction'],gate_failures=[k for k,v in checks.items() if not v],accepted=all(checks.values()))
    return best,results


def reverse_update(field, sources, trunc=.04):
    """Sparse, separate per-source band evidence. Only update existing observed bands.
    No free-space carving by inferred geometry; no source-count inflation.
    sources maps M/N to (origins, unit directions, ranges, per-ray weights).
    """
    from usf08 import Field
    shape=field.tsdf.shape; records={}; total=np.zeros(shape,'f4'); weighted=np.zeros(shape,'f4')
    for name,(o,d,r,q) in sources.items():
        o,d,r,q=map(np.asarray,(o,d,r,q)); valid=np.isfinite(r)&(r>0)&np.isfinite(q)&(q>0); o,d,r,q=o[valid],d[valid],r[valid],q[valid]; end=o+d*r[:,None]; ev=field.evidence(end); ok=(ev['band_weight']>0)&(abs(ev['tsdf_m'])<=trunc*.75)&~ev['conflict']; o,d,r,q=o[ok],d[ok],r[ok],q[ok]; idxs=[]; vals=[]; weights=[]
        for offset in np.arange(-trunc,trunc+field.voxel*.25,field.voxel):
            x=o+d*(r+offset)[:,None]; ix=np.floor((x-field.origin)/field.voxel).astype(int); good=((ix>=0)&(ix<shape)).all(1); ix=ix[good]; flat=np.ravel_multi_index(ix.T,shape); center=field.origin+(ix+.5)*field.voxel; val=np.clip(r[good]-np.sum((center-o[good])*d[good],1),-trunc,trunc); keep=(field.weight.ravel()[flat]>0)&(abs(val-field.tsdf.ravel()[flat])<=trunc)&~((field.free.ravel()[flat]>0)&(field.hits.ravel()[flat]>0)); idxs.append(flat[keep]); vals.append(val[keep]); weights.append(q[good][keep])
        flat=np.concatenate(idxs); val=np.concatenate(vals); w=np.concatenate(weights); unique,inv=np.unique(flat,return_inverse=True); sw=np.bincount(inv,weights=w); sv=np.bincount(inv,weights=w*val); avg=sv/np.maximum(sw,1e-12); cap=(.15 if name=='M' else .10)*field.weight.ravel()[unique]; effective=np.minimum(sw,cap); total.ravel()[unique]+=effective; weighted.ravel()[unique]+=effective*avg; records[name]=dict(index=unique,tsdf=avg,raw_weight=sw,effective_weight=effective,accepted_rays=int(ok.sum()),input_rays=int(len(valid)))
    new=(field.tsdf*field.weight+weighted)/np.maximum(field.weight+total,1e-8); new=np.where(field.weight>0,new,field.tsdf).astype('f4'); out=Field(field.origin,field.voxel,new,field.weight+total,field.free.copy(),field.hits.copy(),field.views.copy()); return out,records
