"""USF V1.0: unified command interface; controlled and blind provenance kept separate."""
import argparse, shutil
from common import *
import usf09 as v9
from usf08 import Field
from usf10_core import reverse_update


def update(a):
    import torch
    from track_n import NeRF
    root=a.work/a.mode; out=root/a.run_name; info=read(out/'poses.json'); cfg=read(out/'configuration.json'); assert info['gt_assisted']==(a.mode=='controlled')
    field=Field.load(a.work/'field.npz'); poses={k:np.array(v) for k,v in info['camera_to_map'].items()}; train=set(read(a.data/'splits.json')['train']); assert set(poses)<=train
    if (out/'fused_field.npz').exists(): raise FileExistsError('Existing fused field; choose another run')
    mo=[]; md=[]; mr=[]; mq=[]
    for file in sorted(root.glob('component_*/refined.json')):
        model=read(file)
        for k,obs in model['observations'].items():
            if k not in poses or info['sources'].get(k)!=model['name']: continue
            T=poses[k]; K=np.array(read(a.data/'observations/intrinsics.json')['K']);
            for pid,uv in zip(obs['pid'],obs['uv']):
                p=model['points'].get(str(pid));
                if p is None: continue
                x=np.array(p['xyz']); c=T[:3,3]; d=x-c; r=np.linalg.norm(d); local=d@T[:3,:3]
                if r<=.15 or local[2]<=0: continue
                pred=local[:2]/local[2]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
                if np.linalg.norm(pred-uv)>2.0 or p['track']<3: continue
                mo.append(c); md.append(d/r); mr.append(r); mq.append(min(p['track']/5,1)*float(p.get('confidence',1)))
    def gate(o,d,r,q):
        o=np.asarray(o).reshape(-1,3); d=np.asarray(d).reshape(-1,3); r=np.asarray(r); q=np.asarray(q); z=[]
        for i in range(0,len(r),512): z.extend(field.raycast(o[i:i+512],d[i:i+512],near=.15,far=5.))
        z=np.asarray(z); ok=np.isfinite(z)&(abs(z-r)<.04); return o[ok],d[ok],r[ok],q[ok]
    M=gate(mo,md,mr,mq); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); net=NeRF().to(dev); ck=torch.load(out/'checkpoint.pt',map_location=dev,weights_only=True); net.load_state_dict(ck['state_dict']); net.eval(); a.resolution=cfg['resolution']; K,_,_,dirs,_=v9.native_rgb(a,poses,sorted(poses)); rng=np.random.default_rng(2026); no=[]; nd=[]; nr=[]; nq=[]; nv=[]
    # Model-inferred depth: require sharp termination plus LiDAR first-hit agreement and another view's endpoint support.
    with torch.no_grad():
        for i,k in enumerate(sorted(poses)):
            T=poses[k]; y=rng.integers(a.resolution,size=a.update_rays); x=rng.integers(a.resolution,size=a.update_rays); d=dirs[y,x]@T[:3,:3].T; o=np.broadcast_to(T[:3,3],d.shape).copy(); O=torch.as_tensor(o,dtype=torch.float32,device=dev); D=torch.as_tensor(d,dtype=torch.float32,device=dev); edges=torch.linspace(.15,5.,max(128,cfg['samples'])+1,device=dev); dt=edges[1:]-edges[:-1]; z=(edges[1:]+edges[:-1])*.5
            for j in range(0,len(o),128):
                oo,dd=O[j:j+128],D[j:j+128]; sig,_=net(oo[:,None]+dd[:,None]*z[None,:,None],dd[:,None].expand(-1,len(z),-1)); tau=sig*dt; w=-torch.expm1(-tau)*torch.exp(-torch.cat([torch.zeros_like(tau[:,:1]),tau.cumsum(1)[:,:-1]],1)); op=w.sum(1); dep=(w*z).sum(1)/op.clamp_min(1e-8); std=((w*(z-dep[:,None]).square()).sum(1)/op.clamp_min(1e-8)).sqrt(); ok=(op>=.9)&(std<=.06); good=ok.cpu().numpy(); no.extend(o[j:j+128][good]); nd.extend(d[j:j+128][good]); nr.extend(dep[ok].cpu().numpy()); nq.extend((op[ok]*torch.exp(-std[ok]/.06)).cpu().numpy()); nv.extend([i]*int(good.sum()))
    o=np.asarray(no).reshape(-1,3); d=np.asarray(nd).reshape(-1,3); r=np.asarray(nr); q=np.asarray(nq); v=np.asarray(nv); x=o+d*r[:,None]; keep=np.zeros(len(r),bool)
    if len(r):
        tree=cKDTree(x)
        for j,neighbors in enumerate(tree.query_ball_point(x,.025)):
            keep[j]=any(v[k]!=v[j] for k in neighbors)
    N=gate(o[keep],d[keep],r[keep],q[keep]); updated,records=reverse_update(field,{'M':M,'N':N},read(a.work/'field.json')['truncation_m']); updated.save(out/'fused_field.npz'); arrays={f'{m}_{k}':v for m,rec in records.items() for k,v in rec.items() if isinstance(v,np.ndarray)}; np.savez_compressed(out/'reverse_evidence.npz',**arrays)
    # Export zero crossings along grid edges (not old hit voxel centers).
    xyz=[]
    for axis in range(3):
        l=[slice(None)]*3; h=l.copy(); l[axis]=slice(None,-1); h[axis]=slice(1,None); l=tuple(l); h=tuple(h); A=updated.tsdf[l]; B=updated.tsdf[h]; ok=(updated.weight[l]>0)&(updated.weight[h]>0)&((A>0)!=(B>0)); ix=np.argwhere(ok).astype(float); av=A[ok]; bv=B[ok]; ix[:,axis]+=av/(av-bv); xyz.append(updated.origin+(ix+.5)*updated.voxel)
    p=np.concatenate(xyz); ply(out/'fused_zero_crossings.ply',p); np.save(out/'fused_zero_crossings.npy',p); report={m:{k:v for k,v in rec.items() if not isinstance(v,np.ndarray)}|{'updated_voxels':int(len(rec['index']))} for m,rec in records.items()}; report.update(changed_voxels=int(np.count_nonzero(abs(updated.tsdf-field.tsdf)>1e-7)),max_tsdf_change_mm=float(abs(updated.tsdf-field.tsdf).max()*1000),zero_crossings=len(p),gt_assisted=info['gt_assisted'],inferred_not_independent=True,unknown_space_unchanged=True,source_counts_unchanged=True); save(out/'field_update.json',report); print(report,flush=True)


def evaluate_field(a):
    """Evaluation only: compare original and fused TSDF on the same held-out target rays."""
    root=a.work/a.mode/a.run_name; f=Field.load(a.work/'field.npz'); g=Field.load(root/'fused_field.npz'); ps={r['id']:pose(r) for r in read(a.data/'ground_truth/camera_poses.json')}; l={r['id']:pose(r) for r in read(a.data/'ground_truth/lidar_poses.json')}; m=v9.map_poses(a); ids=sorted(set(l)&set(m)); _,R,t=align(np.array([l[k][:3,3] for k in ids]),np.array([m[k][:3,3] for k in ids])); split='test' if a.test else 'validation'; ids=read(a.data/'splits.json')[split]; intr=read(a.data/'observations/intrinsics.json'); H=W=a.field_eval_resolution; K=np.array(intr['K'],float); K[0]*=W/intr['width']; K[1]*=H/intr['height']; y,x=np.meshgrid(np.arange(H)+.5,np.arange(W)+.5,indexing='ij'); dirs=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1); dirs/=np.linalg.norm(dirs,axis=-1,keepdims=True); rows=[]
    def stat(z,gt,mask):
        e=z[mask]-gt[mask]; return dict(count=int(mask.sum()),rmse_mm=float(np.sqrt(np.mean(e**2))*1000) if len(e) else None,mae_mm=float(np.mean(abs(e))*1000) if len(e) else None,bias_mm=float(np.mean(e)*1000) if len(e) else None)
    for k in ids:
        T=v9.transform_pose(ps[k],1.,R,t); ref=np.load(a.data/'ground_truth/range'/f'{k}.npy'); mask=np.load(a.data/'ground_truth/target_masks'/f'{k}.npy').astype(bool); yy=((np.arange(H)+.5)*ref.shape[0]/H).astype(int); xx=((np.arange(W)+.5)*ref.shape[1]/W).astype(int); ref=ref[np.ix_(yy,xx)]; mask=mask[np.ix_(yy,xx)]&np.isfinite(ref); r=ref[mask]; D=dirs[mask]@T[:3,:3].T; O=np.broadcast_to(T[:3,3],D.shape); vals=[]
        for field in (f,g):
            vals.append(np.concatenate([field.raycast(O[j:j+512],D[j:j+512],near=.15,far=5.) for j in range(0,len(r),512)]) if len(r) else np.empty(0))
        x,y=vals; mx,my=np.isfinite(x),np.isfinite(y); common=mx&my; row=dict(id=k,target_rays=len(r),original_coverage=float(mx.sum()/max(1,len(r))),fused_coverage=float(my.sum()/max(1,len(r))),common_coverage=float(common.sum()/max(1,len(r))),original=stat(x,r,mx),fused=stat(y,r,my),original_common=stat(x,r,common),fused_common=stat(y,r,common)); rows.append(row); print(row,flush=True)
    save(root/f'field_evaluation_{split}.json',dict(evaluation_only=True,split=split,resolution=W,gt_pose_for_raycast=True,gt_target_mask_for_evaluation=True,rows=rows)); return rows


def parser():
    p=args_base(argparse.ArgumentParser()); p.add_argument('stage',choices=['build','align','refine','train','update','color','evaluate','render','reconstruct','export','benchmark','field-evaluate']); p.add_argument('--work',type=Path); p.add_argument('--sfm',type=Path); p.add_argument('--colmap',default=r'E:\A0Render\COLMAP\COLMAP.bat'); p.add_argument('--mode',choices=['blind','controlled'],default='blind'); p.add_argument('--voxel',type=float,default=.01); p.add_argument('--trunc',type=float,default=.04); p.add_argument('--stride',type=int,default=3); p.add_argument('--starts',type=int,default=48); p.add_argument('--ba-iterations',type=int,default=3); p.add_argument('--no-pnp',action='store_true'); p.add_argument('--uniform',action='store_true'); p.add_argument('--run-name',default='guarded'); p.add_argument('--optimize',choices=['fixed','alternating','joint'],default='alternating'); p.add_argument('--no-guard',action='store_true'); p.add_argument('--steps',type=int,default=5000); p.add_argument('--warmup',type=int,default=500); p.add_argument('--resolution',type=int,default=400); p.add_argument('--batch',type=int,default=512); p.add_argument('--geo-batch',type=int,default=256); p.add_argument('--samples',type=int,default=96); p.add_argument('--lr',type=float,default=5e-4); p.add_argument('--pose-lr',type=float,default=1e-4); p.add_argument('--geometry-weight',type=float,default=.02); p.add_argument('--reprojection-weight',type=float,default=.001); p.add_argument('--camera-rays',type=int,default=64); p.add_argument('--refresh',type=int,default=250); p.add_argument('--update-rays',type=int,default=512); p.add_argument('--field-eval-resolution',type=int,default=200); p.add_argument('--field-run',help='optional parent run in same mode: reuse refined poses, checkpoint and fused field for next training round'); p.add_argument('--test',action='store_true'); p.add_argument('--reuse-native',type=Path,help='copy V09 native P-only field, no camera results'); return p

def build(a):
    if not a.reuse_native: return v9.build(a)
    src=a.reuse_native; meta=read(src/'field.json'); assert meta['gt_used'] is False and meta['frame']=='P1 raw scan_0000'; a.work.mkdir(parents=True,exist_ok=True)
    if (a.work/'field.npz').exists(): raise FileExistsError('Field already exists')
    for name in ['field.npz','field.json','lidar_rays.npz','surface.ply','surface_confidence.ply','surface_confidence.npz']: shutil.copy2(src/name,a.work/name)
    save(a.work/'reuse.json',dict(source=str(src),gt_used=False,assumption='same dataset and P1 pose revision')); print('Copied native field',a.work)

def main():
    p=parser(); a=p.parse_args(); a.work=a.work or a.out/'usf_v10'; a.guard=not a.no_guard; a.allow_ambiguous=False
    if min(a.voxel,a.trunc,a.stride,a.starts,a.ba_iterations,a.steps,a.batch,a.geo_batch,a.samples,a.resolution,a.update_rays,a.refresh,a.field_eval_resolution)<=0 or a.trunc<a.voxel or a.camera_rays<0 or a.geometry_weight<0 or a.reprojection_weight<0: p.error('Invalid configuration')
    root=a.work/a.mode; run=root/a.run_name
    if a.stage=='evaluate' and a.run_name!='initial' and not (run/'poses.json').exists(): raise FileNotFoundError(run/'poses.json (use --run-name initial for BA/PnP poses)')
    if a.stage=='field-evaluate': evaluate_field(a); return 0
    if a.stage=='reconstruct':
        if not (a.work/'field.npz').exists(): build(a)
        if not (root/'alignment_summary.json').exists(): v9.alignment(a)
        if not (root/'poses.json').exists(): v9.refine(a)
        if not (root/'poses.json').exists(): print('STOP: no accepted alignment; no fallback to GT.'); return 2
        if not (run/'checkpoint.pt').exists(): v9.train_neural(a)
        if not (run/'fused_field.npz').exists(): update(a)
        if not (run/'appearance.npz').exists(): v9.color_native(a)
        return 0
    if a.stage=='benchmark':
        # Explicit evaluation only, never train from GT. Keep validation and test separate.
        rows=[]
        for mode in ('blind','controlled'):
            for r in sorted((a.work/mode).glob('*/configuration.json')):
                b=argparse.Namespace(**vars(a)); b.mode=mode; b.run_name=r.parent.name; v9.evaluate_poses(b); v9.render_evaluation(b); metrics=read(r.parent/('evaluation_only_test' if a.test else 'evaluation_only_validation')/('test_metrics.json' if a.test else 'metrics.json')); row=dict(mode=mode,run=b.run_name,pose=read(r.parent/'pose_metrics.json'),render=metrics); rows.append(row)
        save(a.work/('benchmark_test.json' if a.test else 'benchmark_validation.json'),rows); print('Evaluated runs',len(rows)); return 0
    if a.stage=='export':
        if not (run/'checkpoint.pt').exists(): raise FileNotFoundError(run/'checkpoint.pt')
        if not (run/'fused_field.npz').exists(): update(a)
        v9.color_native(a); return 0
    if a.stage in ('evaluate','render','color','update') and a.stage!='evaluate' and not (run/'checkpoint.pt').exists(): raise FileNotFoundError(run/'checkpoint.pt')
    {'build':build,'align':v9.alignment,'refine':v9.refine,'train':v9.train_neural,'update':update,'color':v9.color_native,'evaluate':v9.evaluate_poses,'render':v9.render_evaluation}[a.stage](a); return 0
if __name__=='__main__': raise SystemExit(main())
