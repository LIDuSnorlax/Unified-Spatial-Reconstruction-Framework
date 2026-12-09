"""USF Showcase stage 05: bounded, target-mask-assisted, known-pose hash-grid NeRF.
PyTorch + NumPy + Pillow only. No COLMAP poses, LiDAR or GT depth in training.
GT target bounds, camera poses and silhouettes are explicitly used.
World convention: meters, OpenCV camera axes, pixel centers x+0.5,y+0.5.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p, v):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(p)
def png(p, rgb): Image.fromarray(np.uint8(np.clip(rgb,0,1)*255+.5)).save(p)
def device(s): return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if s=='auto' else s)

class HashField(nn.Module):
    def __init__(self, levels=10, log2_size=15, max_res=384):
        super().__init__(); self.levels=levels; self.size=1<<log2_size
        self.register_buffer('res',torch.tensor([round(8*(max_res/8)**(i/max(1,levels-1))) for i in range(levels)],dtype=torch.float32))
        self.register_buffer('corners',torch.tensor([[x,y,z] for x in (0,1) for y in (0,1) for z in (0,1)],dtype=torch.long))
        self.register_buffer('offset',torch.arange(levels,dtype=torch.long)*self.size)
        self.table=nn.Embedding(levels*self.size,2); nn.init.uniform_(self.table.weight,-1e-4,1e-4)
        self.trunk=nn.Sequential(nn.Linear(levels*2+3,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.density=nn.Linear(64,1); nn.init.constant_(self.density.bias,-1.0)
        self.color=nn.Sequential(nn.Linear(64+27,64),nn.ReLU(),nn.Linear(64,3))
    def forward(self, x, d):
        # x is normalized to the padded target AABB, inside [0,1]^3.
        q=x[:,None,:]*self.res[None,:,None]; base=q.floor(); frac=q-base
        v=base.long()[:,:,None,:]+self.corners[None,None,:,:]
        idx=((v[...,0]*73856093)^(v[...,1]*19349663)^(v[...,2]*83492791)) & (self.size-1)
        idx=idx+self.offset[None,:,None]
        w=torch.where(self.corners[None,None,:,:].bool(),frac[:,:,None,:],1-frac[:,:,None,:]).prod(-1)
        enc=(self.table(idx)*w[...,None]).sum(-2).flatten(1)
        h=self.trunk(torch.cat([x,enc],-1)); sig=F.softplus(self.density(h)[...,0])
        f=d[...,None]*(math.pi*2.**torch.arange(4,device=d.device)); de=torch.cat([d,f.sin().flatten(1),f.cos().flatten(1)],-1)
        return sig,self.color(torch.cat([h,de],-1)).sigmoid()


def render(net,o,d,lo,hi,n,random=False):
    """Unit rays in meters; density per meter; expected range conditional on opacity."""
    parallel=d.abs()<1e-8; safe=torch.where(parallel,torch.ones_like(d),d)
    t0=(lo-o)/safe; t1=(hi-o)/safe
    a=torch.where(parallel,torch.full_like(t0,-float('inf')),torch.minimum(t0,t1)); b=torch.where(parallel,torch.full_like(t0,float('inf')),torch.maximum(t0,t1))
    near=a.amax(-1).clamp_min(0); far=b.amin(-1); hit=(far>near)&(~(parallel&((o<lo)|(o>hi))).any(-1))
    ids=hit.nonzero(as_tuple=True)[0]; rgb=o.new_zeros((len(o),3)); dep=o.new_zeros(len(o)); op=o.new_zeros(len(o))
    if not len(ids): return rgb,dep,op
    o=o[ids]; d=d[ids]; near=near[ids]; far=far[ids]; dt=(far-near)/n
    u=torch.arange(n,device=o.device,dtype=o.dtype)[None,:]+(torch.rand((len(o),n),device=o.device) if random else .5)
    z=near[:,None]+dt[:,None]*u; p=o[:,None,:]+d[:,None,:]*z[...,None]; p=((p-lo)/(hi-lo)).clamp(0,1)
    s,c=net(p.reshape(-1,3),d[:,None,:].expand(-1,n,-1).reshape(-1,3)); s=s.reshape(-1,n); c=c.reshape(-1,n,3)
    alpha=-torch.expm1(-s.float()*dt[:,None]); trans=torch.cumprod(torch.cat([torch.ones_like(alpha[:,:1]),1-alpha+1e-10],1),1)[:,:-1]; w=alpha*trans
    opacity=w.sum(1); color=(w[...,None]*c.float()).sum(1); depth=(w*z).sum(1)/opacity.clamp_min(1e-8)
    return rgb.index_copy(0,ids,color),dep.index_copy(0,ids,depth),op.index_copy(0,ids,opacity)

class Dataset:
    def __init__(self, root):
        self.root=root; self.meta=read(root/'metadata.json'); self.intr=read(root/'observations/intrinsics.json'); self.splits=read(root/'splits.json')
        if self.meta.get('capture_state',{}).get('rgb')!='complete': raise ValueError('RGB capture incomplete')
        self.poses={r['id']:r for r in read(root/'ground_truth/camera_poses.json')}; self.center=np.asarray(self.meta['target_center_m'],np.float32); extent=np.asarray(self.meta['target_dimensions_m'],np.float32)
        if not np.isfinite(extent).all() or np.any(extent<=0): raise ValueError('Invalid target dimensions')
        pad=max(.08,float(extent.max())*.08); self.lo=self.center-extent/2-pad; self.hi=self.center+extent/2+pad
        ids=sum([self.splits[k] for k in ('train','validation','test')],[])
        if len(set(ids))!=len(ids) or set(ids)!=set(self.poses): raise ValueError('Invalid pose/split IDs')
        for i in ids:
            R=np.asarray(self.poses[i]['R_camera_to_world']); C=np.asarray(self.poses[i]['center_world_m'])
            if R.shape!=(3,3) or not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<.999 or not np.isfinite(C).all(): raise ValueError('Invalid camera pose '+i)
    def shape(self,res):
        w,h=self.intr['width'],self.intr['height']; return max(1,round(res*w/max(w,h))),max(1,round(res*h/max(w,h)))
    def dirs(self,res,dev):
        w,h=self.shape(res); K=np.asarray(self.intr['K'],dtype=np.float64).copy(); K[0]*=w/self.intr['width']; K[1]*=h/self.intr['height']; y,x=np.meshgrid(np.arange(h)+.5,np.arange(w)+.5,indexing='ij')
        return F.normalize(torch.tensor(np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1),dtype=torch.float32,device=dev),dim=-1)
    def image(self,i,res):
        size=self.shape(res); p=self.root/'observations/rgb'/f'{i}.png'; m=np.load(self.root/'ground_truth/target_masks'/f'{i}.npy')
        with Image.open(p) as im: rgb=np.asarray(im.convert('RGB')).copy()
        if rgb.shape[:2]!=m.shape or rgb.shape[:2]!=(self.intr['height'],self.intr['width']): raise ValueError('Mask/RGB dimension mismatch '+i)
        rgb[~m.astype(bool)]=0
        rgb=np.asarray(Image.fromarray(rgb).resize(size,Image.Resampling.BOX)).copy(); mask=np.asarray(Image.fromarray(m.astype(np.uint8)*255).resize(size,Image.Resampling.BOX)).copy()
        if not mask.any(): raise ValueError('Empty target mask '+i)
        return rgb,mask
    def pose(self,i):
        r=self.poses[i]; return np.asarray(r['R_camera_to_world'],np.float32),np.asarray(r['center_world_m'],np.float32)


def tensors(ds,dev): return tuple(torch.tensor(x,device=dev,dtype=torch.float32) for x in (ds.lo,ds.hi))
def checkpoint(path,net,opt,step,config):
    tmp=path.with_suffix('.tmp'); torch.save(dict(state_dict=net.state_dict(),optimizer=opt.state_dict(),step=step,config=config),tmp); tmp.replace(path)
def load_model(path,dev):
    # Only load trusted local checkpoints produced by this script.
    c=torch.load(path,map_location=dev,weights_only=True); cfg=c['config']; net=HashField(**cfg['model']).to(dev); net.load_state_dict(c['state_dict']); net.eval(); return net,c

@torch.no_grad()
def frame(net,ds,R,C,res,samples,chunk,dev):
    dirs=ds.dirs(res,dev); h,w=dirs.shape[:2]; d=dirs.reshape(-1,3)@torch.as_tensor(R,device=dev,dtype=torch.float32).T; o=torch.as_tensor(C,device=dev,dtype=torch.float32); lo,hi=tensors(ds,dev); parts=[[],[],[]]
    for q in d.split(chunk):
        for k,v in enumerate(render(net,o.expand_as(q),q,lo,hi,samples)): parts[k].append(v.cpu().numpy())
    rgb=np.concatenate(parts[0]).reshape(h,w,3); dep=np.concatenate(parts[1]).reshape(h,w); op=np.concatenate(parts[2]).reshape(h,w); dep[op<.5]=np.nan
    return rgb,dep,op


def evaluate(net,ds,out,split,res,samples,chunk,dev):
    out.mkdir(parents=True,exist_ok=False); rows=[]
    for i in ds.splits[split]:
        rgb,dep,op=frame(net,ds,*ds.pose(i),res,samples,chunk,dev); ref,mask=ds.image(i,res); ref=ref.astype(np.float32)/255; m=mask>=128; err=(rgb-ref)**2
        gt=np.load(ds.root/'ground_truth/range'/f'{i}.npy'); h,w=dep.shape; yy=np.minimum(((np.arange(h)+.5)*gt.shape[0]/h).astype(int),gt.shape[0]-1); xx=np.minimum(((np.arange(w)+.5)*gt.shape[1]/w).astype(int),gt.shape[1]-1); gt=gt[np.ix_(yy,xx)]; valid=m&np.isfinite(gt)&np.isfinite(dep); denom=(m&np.isfinite(gt)).sum()
        row=dict(id=i,psnr_db=float(-10*np.log10(max(float(err.mean()),1e-12))),target_psnr_db=float(-10*np.log10(max(float(err[m].mean()),1e-12))) if m.any() else None,target_range_rmse_mm=float(1000*np.sqrt(np.mean((dep[valid]-gt[valid])**2))) if valid.any() else None,target_range_coverage=float(valid.sum()/max(1,denom)))
        try:
            from skimage.metrics import structural_similarity
            if min(h,w)>=7: row['ssim']=float(structural_similarity(ref,rgb,channel_axis=2,data_range=1))
        except ImportError: pass
        rows.append(row); png(out/f'{i}_rgb.png',rgb); png(out/f'{i}_reference.png',ref); png(out/f'{i}_opacity.png',op); np.save(out/f'{i}_range.npy',dep); np.save(out/f'{i}_opacity.npy',op); print(row,flush=True)
    mean={k:float(np.mean([r[k] for r in rows if r.get(k) is not None])) for k in rows[0] if k!='id' and any(r.get(k) is not None for r in rows)} if rows else {}
    save(out/'metrics.json',dict(split=split,mean=mean,per_view=rows,gt_depth_used_for_training=False,gt_depth_used_for_evaluation=True,reference='GT target-masked RGB on black background',range='conditional expected ray range, meters; NaN opacity < 0.5')); print('Mean:',mean,flush=True)


def train(a,ds,dev):
    if a.out.exists(): raise FileExistsError(f'Output exists: {a.out}; choose new --out')
    a.out.mkdir(parents=True); torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed); start=time.time()
    config=dict(model=dict(levels=a.levels,log2_size=a.log2_size,max_res=a.max_res),bounds_min_m=ds.lo.tolist(),bounds_max_m=ds.hi.tolist(),data=str(ds.root.resolve()),pose_source='Blender GT',target_mask_source='Blender GT',bounds_source='Blender GT',lidar_used=False,gt_depth_used_for_training=False,train_ids=ds.splits['train'],resolution=a.resolution,samples=a.samples,seed=a.seed,background='black',field='hash_grid_radiance_field',density_unit='1/m')
    net=HashField(**config['model']).to(dev); opt=torch.optim.Adam(net.parameters(),lr=a.lr); first=0
    if a.resume:
        old,c=load_model(a.resume,dev); cfg=c['config']
        if cfg['model']!=config['model'] or cfg['train_ids']!=config['train_ids'] or any(not np.allclose(cfg[k],config[k]) for k in ('bounds_min_m','bounds_max_m')) or cfg['data']!=config['data']: raise ValueError('Resume dataset/model mismatch')
        net.load_state_dict(old.state_dict()); opt.load_state_dict(c['optimizer']); first=c['step']; config['resumed_from']=str(a.resume)
    if a.steps<=first: raise ValueError('--steps is total step count, must exceed checkpoint step')
    save(a.out/'configuration.json',config); ids=ds.splits['train']; images=[]; masks=[]; fg=[]; Rs=[]; Cs=[]
    for i in ids:
        im,m=ds.image(i,a.resolution); images.append(im); masks.append(m); fg.append(np.flatnonzero(m.reshape(-1)>=128)); R,C=ds.pose(i); Rs.append(R); Cs.append(C)
    images=np.stack(images).reshape(len(ids),-1,3); masks=np.stack(masks).reshape(len(ids),-1); dirs=ds.dirs(a.resolution,dev).reshape(-1,3); Rs=torch.tensor(np.stack(Rs),device=dev); Cs=torch.tensor(np.stack(Cs),device=dev); lo,hi=tensors(ds,dev)
    if not all(len(x) for x in fg): raise ValueError('Training resolution too small for foreground')
    print(f'Device {dev}; train {len(ids)}; resolution {ds.shape(a.resolution)}; rays {a.batch}; samples {a.samples}',flush=True); history=[]; net.train()
    for step in range(first+1,a.steps+1):
        vi=rng.integers(len(ids),size=a.batch); px=rng.integers(images.shape[1],size=a.batch); count=a.batch//2
        for j in range(count): px[j]=rng.choice(fg[vi[j]])
        v=torch.as_tensor(vi,device=dev); p=torch.as_tensor(px,device=dev); d=torch.bmm(Rs[v],dirs[p,:,None])[:,:,0]; o=Cs[v]; target=torch.tensor(images[vi,px],device=dev,dtype=torch.float32)/255; mask=torch.tensor(masks[vi,px],device=dev,dtype=torch.float32)/255
        rgb,dep,op=render(net,o,d,lo,hi,a.samples,True); mse=F.mse_loss(rgb,target); ml=F.binary_cross_entropy(op.clamp(1e-5,1-1e-5),mask); loss=mse+a.mask_weight*ml
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        lr=a.lr*(.15+.85*.5*(1+math.cos(math.pi*(step-first)/(a.steps-first))))
        for g in opt.param_groups: g['lr']=lr
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),10.); opt.step()
        if step==first+1 or step%100==0 or step==a.steps:
            row=dict(step=step,loss=float(loss.detach()),rgb_mse=float(mse.detach()),mask_bce=float(ml.detach()),batch_psnr_db=float(-10*torch.log10(mse.detach().clamp_min(1e-12))),lr=lr); history.append(row); print(row,flush=True)
        if step%a.save_every==0 or step==a.steps: checkpoint(a.out/'checkpoint.pt',net,opt,step,config); save(a.out/'history.json',history)
    config.update(steps=a.steps,runtime_s=time.time()-start); save(a.out/'configuration.json',config); net.eval()
    if a.evaluate: evaluate(net,ds,a.out/'validation', 'validation',a.eval_resolution,a.eval_samples,a.chunk,dev)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    def common(q):
        q.add_argument('--data',type=Path,required=True); q.add_argument('--out',type=Path,required=True); q.add_argument('--device',default='auto'); q.add_argument('--chunk',type=int,default=512)
    t=sub.add_parser('train'); common(t); t.add_argument('--steps',type=int,default=15000); t.add_argument('--batch',type=int,default=768); t.add_argument('--samples',type=int,default=64); t.add_argument('--resolution',type=int,default=512); t.add_argument('--levels',type=int,default=10); t.add_argument('--log2-size',type=int,default=15); t.add_argument('--max-res',type=int,default=384); t.add_argument('--lr',type=float,default=.003); t.add_argument('--mask-weight',type=float,default=.05); t.add_argument('--seed',type=int,default=2026); t.add_argument('--save-every',type=int,default=1000); t.add_argument('--resume',type=Path); t.add_argument('--evaluate',action='store_true'); t.add_argument('--eval-resolution',type=int,default=512); t.add_argument('--eval-samples',type=int,default=128)
    e=sub.add_parser('evaluate'); common(e); e.add_argument('--checkpoint',type=Path,required=True); e.add_argument('--split',choices=['validation','test'],default='validation'); e.add_argument('--resolution',type=int,default=512); e.add_argument('--samples',type=int,default=128)
    r=sub.add_parser('orbit'); common(r); r.add_argument('--checkpoint',type=Path,required=True); r.add_argument('--resolution',type=int,default=1024); r.add_argument('--samples',type=int,default=128); r.add_argument('--frames',type=int,default=36); r.add_argument('--elevation',type=float,default=20.); r.add_argument('--radius',type=float,default=None)
    a=p.parse_args(); ds=Dataset(a.data); dev=device(a.device)
    for k in ('chunk','steps','batch','samples','resolution','eval_samples','eval_resolution','save_every','frames','levels','log2_size','max_res'):
        if hasattr(a,k) and getattr(a,k)<=0: p.error(k+' must be positive')
    if a.command=='train': train(a,ds,dev); return
    net,c=load_model(a.checkpoint,dev); cfg=c['config']
    if any(not np.allclose(cfg[k],v) for k,v in [('bounds_min_m',ds.lo),('bounds_max_m',ds.hi)]) or cfg['data']!=str(ds.root.resolve()): raise ValueError('Checkpoint/dataset mismatch')
    if a.command=='evaluate': evaluate(net,ds,a.out,a.split,a.resolution,a.samples,a.chunk,dev); return
    a.out.mkdir(parents=True,exist_ok=False); radius=a.radius if a.radius is not None else float(np.median([np.linalg.norm(ds.pose(i)[1]-ds.center) for i in ds.splits['train']]))
    if radius<=0 or abs(a.elevation)>=89.9: p.error('invalid radius/elevation')
    poses=[]; el=math.radians(a.elevation)
    for j in range(a.frames):
        az=2*math.pi*j/a.frames; C=ds.center+radius*np.array([math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)]); f=ds.center-C; f/=np.linalg.norm(f); x=np.cross(f,[0,0,1]); x/=np.linalg.norm(x); y=np.cross(f,x); R=np.stack([x,y,f],axis=1); rgb,dep,op=frame(net,ds,R,C,a.resolution,a.samples,a.chunk,dev); name=f'{j:04d}'; png(a.out/f'{name}.png',rgb); np.save(a.out/f'{name}_range.npy',dep); np.save(a.out/f'{name}_opacity.npy',op); poses.append(dict(id=name,R_camera_to_world=R.tolist(),center_world_m=C.tolist())); print(f'Orbit {j+1}/{a.frames}',flush=True)
    save(a.out/'camera_poses.json',poses)

if __name__=='__main__': main()
