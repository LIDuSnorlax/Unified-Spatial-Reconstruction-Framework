"""USF 06: RGB + LiDAR ray-supervised fine tuning of stage-05 hash field.
Known RGB poses/masks/bounds and GT LiDAR target labels; estimated or GT LiDAR poses.
No GT depth in training. Optional known-pose SfM tracks add visual range constraints.
"""
import argparse, importlib.util, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

def module(name):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py')); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
n=module('05_nerf'); io=module('02_validate')

def lidar_data(ds, folder):
    report=n.read(folder/'metrics.json')
    if report['status']!='completed' or report['output_frame']!='GT world' or report['mode'] not in ('gt','assisted'): raise ValueError('Need completed world-frame GT or Assisted pointcloud')
    poses=n.read(folder/'poses.json'); ids=[p['id'] for p in poses]; root=ds.root
    if len(set(ids))!=len(ids) or set(ids)!={p.stem for p in (root/'observations/lidar').glob('*.ply')}: raise ValueError('LiDAR IDs mismatch')
    origins=[]; directions=[]; ranges=[]
    for p in poses:
        k=p['id']; xyz=io.read_ply(root/'observations/lidar'/f'{k}.ply'); mask=np.load(root/'ground_truth/lidar_target_ids'/f'{k}.npy'); R=np.asarray(p['R_camera_to_world']); C=np.asarray(p['center_world_m'])
        if mask.dtype!=bool or mask.shape!=(len(xyz),) or R.shape!=(3,3) or C.shape!=(3,) or not np.isfinite(C).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or np.linalg.det(R)<.999: raise ValueError('Invalid LiDAR inputs '+k)
        q=xyz[mask]; r=np.linalg.norm(q,axis=1); d=q@R.T/np.maximum(r[:,None],1e-9); world=C+d*r[:,None]; valid=(r>0)&((world>=ds.lo)&(world<=ds.hi)).all(1)
        origins.append(np.broadcast_to(C,(valid.sum(),3)).copy()); directions.append(d[valid]); ranges.append(r[valid]); print('LiDAR',k,int(valid.sum()),flush=True)
    if not sum(map(len,ranges)): raise ValueError('No target returns in bounds')
    return tuple(np.concatenate(x).astype(np.float32) for x in (origins,directions,ranges)),report['mode']

def geometry_loss(net,o,d,r,lo,hi,band,free_n,surf_n):
    # Clip free-space sampling to the field's AABB. Only sample before the observed surface.
    par=d.abs()<1e-8; safe=torch.where(par,torch.ones_like(d),d); t0=(lo-o)/safe; t1=(hi-o)/safe
    near=torch.where(par,torch.full_like(t0,-float('inf')),torch.minimum(t0,t1)).amax(-1).clamp_min(0)
    far=torch.where(par,torch.full_like(t0,float('inf')),torch.maximum(t0,t1)).amin(-1)
    end=torch.minimum(r-band,far); length=(end-near).clamp_min(0)
    def density(z):
        p=o[:,None,:]+d[:,None,:]*z[...,None]; inside=((p>=lo)&(p<=hi)).all(-1); x=((p-lo)/(hi-lo)).clamp(0,1)
        s,_=net(x.reshape(-1,3),d[:,None,:].expand_as(p).reshape(-1,3)); return s.reshape_as(z)*inside
    u=(torch.arange(free_n,device=o.device)[None,:]+torch.rand((len(o),free_n),device=o.device))/free_n
    free=(density(near[:,None]+u*length[:,None]).mean(1)*length).mean()
    start=torch.maximum(near,r-band); stop=torch.minimum(far,r+band); width=(stop-start).clamp_min(0)
    u=(torch.arange(surf_n,device=o.device)[None,:]+.5)/surf_n
    tau=density(start[:,None]+u*width[:,None]).mean(1)*width
    surface=-torch.log((-torch.expm1(-tau)).clamp_min(1e-6)).mean()
    # Encourage the actual radiance-field expected range to agree with LiDAR, not just high density at returns.
    _,dep,op=n.render(net,o,d,lo,hi,96,True)
    depth=F.smooth_l1_loss(dep,r,beta=band)
    return free,surface,depth

def sfm_data(ds, folder):
    report=n.read(folder/'metrics.json')
    if report['status']!='completed' or report['frame']!='GT world' or report['gt_depth_used']:
        raise ValueError('Expected completed known-pose triangulation without GT depth')
    tracks=n.read(folder/'tracks.json'); train=set(ds.splits['train']); K=np.asarray(ds.intr['K'],float); inv=np.linalg.inv(K)
    orig=[]; dirs=[]; ranges=[]; used=0
    for tr in tracks:
        X=np.asarray(tr['xyz_world_m'],float)
        if X.shape!=(3,) or not np.isfinite(X).all() or not ((X>=ds.lo)&(X<=ds.hi)).all(): continue
        if tr['reprojection_rmse_px']>1.5 or len(tr['observations'])<3: continue
        obs=[]
        for ob in tr['observations']:
            i=ob['id']
            if i not in train: raise ValueError('Non-training SfM observation: '+i)
            uv=np.asarray(ob['xy'],float); R,C=ds.pose(i); q=R.T@(X-C)
            if q[2]<=0: continue
            pred=K@q; pred=pred[:2]/pred[2]
            if np.linalg.norm(pred-uv)>2: continue
            d=R@(inv@np.r_[uv,1.]); d/=np.linalg.norm(d); r=float((X-C)@d)
            if r>0: obs.append((C,d,r))
        if len(obs)<3: continue
        # At most four observations per track, avoiding excessive weight on long tracks.
        for j in np.linspace(0,len(obs)-1,min(4,len(obs)),dtype=int):
            C,d,r=obs[j]; orig.append(C); dirs.append(d); ranges.append(r)
        used+=1
    if used<10: raise ValueError(f'Only {used} reliable tracks; inspect triangulation before fusion')
    print(f'SfM: {used} tracks, {len(ranges)} rays',flush=True)
    return tuple(np.asarray(x,dtype=np.float32) for x in (orig,dirs,ranges)),used


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',type=Path,required=True); p.add_argument('--pointcloud',type=Path,required=True); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--steps',type=int,default=3000,help='additional fine-tuning steps'); p.add_argument('--batch',type=int,default=512); p.add_argument('--lidar-batch',type=int,default=128); p.add_argument('--resolution',type=int,default=1024); p.add_argument('--samples',type=int,default=96); p.add_argument('--band-mm',type=float,default=35); p.add_argument('--lr',type=float,default=.0003); p.add_argument('--geometry-weight',type=float,default=.01); p.add_argument('--seed',type=int,default=2026); p.add_argument('--device',default='auto'); p.add_argument('--eval-resolution',type=int,default=512); p.add_argument('--eval-samples',type=int,default=128); p.add_argument('--chunk',type=int,default=512); p.add_argument('--evaluate',action='store_true'); p.add_argument('--sfm',type=Path); p.add_argument('--sfm-weight',type=float,default=.01); p.add_argument('--sfm-batch',type=int,default=64); a=p.parse_args()
    if min(a.steps,a.batch,a.lidar_batch,a.resolution,a.samples,a.band_mm,a.lr,a.eval_resolution,a.eval_samples,a.chunk)<=0: p.error('positive parameters required')
    if a.geometry_weight<0 or a.sfm_weight<0 or a.sfm_batch<=0: p.error('invalid weights/batch')
    if a.out.exists(): raise FileExistsError(a.out)
    ds=n.Dataset(a.data); dev=n.device(a.device); torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed); net,c=n.load_model(a.checkpoint,dev); cfg=dict(c['config']); first=c['step']
    if cfg['data']!=str(ds.root.resolve()) or cfg['train_ids']!=ds.splits['train'] or not np.allclose(cfg['bounds_min_m'],ds.lo) or not np.allclose(cfg['bounds_max_m'],ds.hi): raise ValueError('Checkpoint/data mismatch')
    (orig,dr,rr),mode=lidar_data(ds,a.pointcloud); sf,nt=sfm_data(ds,a.sfm) if a.sfm else (None,0); srng=np.random.default_rng(a.seed+1); lo,hi=n.tensors(ds,dev); opt=torch.optim.Adam(net.parameters(),lr=a.lr); ids=ds.splits['train']; images=[]; masks=[]; fg=[]; Rs=[]; Cs=[]
    for i in ids:
        im,m=ds.image(i,a.resolution); images.append(im.reshape(-1,3)); masks.append(m.reshape(-1)); fg.append(np.flatnonzero(m.reshape(-1)>=128)); R,C=ds.pose(i); Rs.append(R); Cs.append(C)
    dirs=ds.dirs(a.resolution,dev).reshape(-1,3); Rs=torch.tensor(np.stack(Rs),device=dev); Cs=torch.tensor(np.stack(Cs),device=dev)
    a.out.mkdir(parents=True); cfg.update(lidar_used=a.geometry_weight>0,lidar_pose_source=mode,lidar_target_labels_source='Blender GT',gt_depth_used_for_training=False,sfm_used=bool(a.sfm and a.sfm_weight>0),sfm_weight=a.sfm_weight if a.sfm else 0,sfm_tracks=nt,base_checkpoint=str(a.checkpoint),fusion_steps=a.steps,geometry_weight=a.geometry_weight,band_mm=a.band_mm,lidar_returns=len(rr),resolution=a.resolution,samples=a.samples); n.save(a.out/'configuration.json',cfg); hist=[]; net.train(); band=a.band_mm/1000
    for j in range(1,a.steps+1):
        vi=rng.integers(len(ids),size=a.batch); px=rng.integers(len(images[0]),size=a.batch)
        for k in range(a.batch//2): px[k]=rng.choice(fg[vi[k]])
        v=torch.as_tensor(vi,device=dev); q=torch.as_tensor(px,device=dev); d=torch.bmm(Rs[v],dirs[q,:,None])[:,:,0]; o=Cs[v]; target=torch.tensor(np.array([images[i][k] for i,k in zip(vi,px)]),device=dev,dtype=torch.float32)/255; mask=torch.tensor(np.array([masks[i][k] for i,k in zip(vi,px)]),device=dev,dtype=torch.float32)/255
        rgb,_,op=n.render(net,o,d,lo,hi,a.samples,True); mse=F.mse_loss(rgb,target); ml=F.binary_cross_entropy(op.clamp(1e-5,1-1e-5),mask)
        ix=rng.integers(len(rr),size=a.lidar_batch); O,D,R=[torch.tensor(z[ix],device=dev) for z in (orig,dr,rr)]; free,surf,depth=geometry_loss(net,O,D,R,lo,hi,band,32,8); geo=free+.2*surf+10*depth; loss=mse+.05*ml+a.geometry_weight*geo
        sl=loss.new_zeros(())
        if sf is not None and a.sfm_weight>0:
            ix=srng.integers(len(sf[2]),size=a.sfm_batch); O,D,R=[torch.tensor(z[ix],device=dev) for z in sf]; _,dep,opacity=n.render(net,O,D,lo,hi,a.samples,True)
            sl=10*F.smooth_l1_loss(dep,R,beta=.035)+.2*(-torch.log(opacity.clamp_min(1e-6))).mean(); loss=loss+a.sfm_weight*sl
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite fusion loss')
        for g in opt.param_groups: g['lr']=a.lr*(.2+.8*.5*(1+math.cos(math.pi*j/a.steps)))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),10); opt.step()
        if j==1 or j%100==0 or j==a.steps:
            row=dict(step=first+j,rgb_mse=float(mse.detach()),mask_bce=float(ml.detach()),free=float(free.detach()),surface=float(surf.detach()),lidar_range_loss=float(depth.detach()),sfm_loss=float(sl.detach()),loss=float(loss.detach())); hist.append(row); print(row,flush=True)
        if j%1000==0 or j==a.steps: n.checkpoint(a.out/'checkpoint.pt',net,opt,first+j,cfg); n.save(a.out/'history.json',hist)
    if a.evaluate:
        net.eval(); n.evaluate(net,ds,a.out/'validation','validation',a.eval_resolution,a.eval_samples,a.chunk,dev); m=n.read(a.out/'validation/metrics.json'); m.update(lidar_used_for_training=a.geometry_weight>0,lidar_pose_source=mode,lidar_target_labels_source='Blender GT',sfm_used=bool(a.sfm and a.sfm_weight>0),sfm_tracks=nt,sfm_pose_source="Blender GT" if a.sfm else None); n.save(a.out/'validation/metrics.json',m)

if __name__=='__main__': main()
