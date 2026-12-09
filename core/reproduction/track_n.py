import argparse,time,math
from common import *
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

def encode(x,L):
 f=2.**torch.arange(L,device=x.device)*math.pi; z=x[...,None]*f; return torch.cat((x,z.sin().flatten(-2),z.cos().flatten(-2)),-1)
class NeRF(nn.Module):
 def __init__(self):
  super().__init__(); self.trunk=nn.Sequential(nn.Linear(63,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU()); self.density=nn.Linear(128,1); self.color=nn.Sequential(nn.Linear(128+27,64),nn.ReLU(),nn.Linear(64,3)); self.bg=nn.Sequential(nn.Linear(27,32),nn.ReLU(),nn.Linear(32,3))
 def forward(self,x,d):
  h=self.trunk(encode(x,10)); return F.softplus(self.density(h)-1)[...,0],self.color(torch.cat([h,encode(d,4)],-1)).sigmoid()
 def render(self,o,d,n,near,far,random=False):
  edges=torch.linspace(near,far,n+1,device=o.device); dt=edges[1:]-edges[:-1]; z=edges[:-1]+dt*(torch.rand(len(o),n,device=o.device) if random else .5); z=z.expand(len(o),n); sig,c=self(o[:,None]+d[:,None]*z[...,None],d[:,None].expand(-1,n,-1)); alpha=-torch.expm1(-sig*dt); w=alpha*torch.cumprod(torch.cat([torch.ones_like(alpha[:,:1]),1-alpha+1e-10],1),1)[:,:-1]; op=w.sum(1); rgb=(w[...,None]*c).sum(1)+(1-op[:,None])*self.bg(encode(d,4)).sigmoid(); depth=(w*z).sum(1)/op.clamp_min(1e-8); return rgb,depth,op

def main():
 ap=args_base(argparse.ArgumentParser()); ap.add_argument('--mode',choices=['gt','target','sfm'],default='gt'); ap.add_argument('--sfm-poses',type=Path); ap.add_argument('--steps',type=int,default=20000); ap.add_argument('--batch',type=int,default=1024); ap.add_argument('--samples',type=int,default=96); ap.add_argument('--resolution',type=int,default=400); ap.add_argument('--near',type=float,default=.15); ap.add_argument('--far',type=float,default=5.); ap.add_argument('--device',default='auto'); ap.add_argument('--evaluate',action='store_true'); ap.add_argument('--export-density',action='store_true'); ap.add_argument('--test',action='store_true',help='include final held-out test evaluation'); a=ap.parse_args(); torch.manual_seed(2026); np.random.seed(2026); dev=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device); print('Device',dev,flush=True); start=time.time(); out=a.out/'track_n'/a.mode; out.mkdir(parents=True,exist_ok=True)
 splits=read(a.data/'splits.json'); intr=read(a.data/'observations/intrinsics.json'); K=np.array(intr['K']); H=W=a.resolution; K[0]*=W/intr['width']; K[1]*=H/intr['height']; train=splits['train']; gt=None
 if a.mode=='sfm':
  if not a.sfm_poses: ap.error('--sfm-poses required');
  ps={k:np.array(v) for k,v in read(a.sfm_poses)['camera_to_map'].items()}; train=[i for i in train if i in ps]; assert len(train)>=3
  # use arbitrary SfM scale; normalize by camera center spread, no GT
  centers=np.array([ps[i][:3,3] for i in train]); center=centers.mean(0); scale=np.median(np.linalg.norm(centers-center,axis=1)); assert scale>0
  for T in ps.values(): T[:3,3]=(T[:3,3]-center)/scale
  save(out/'sfm_normalization.json',dict(center=center.tolist(),scale=float(scale)))
 else: gt={r['id']:pose(r) for r in read(a.data/'ground_truth/camera_poses.json')}; ps=gt
 def image(i): return np.asarray(Image.open(a.data/'observations/rgb'/f'{i}.png').convert('RGB').resize((W,H),Image.Resampling.LANCZOS),np.float32)/255
 def mask(i):
  p=a.data/'ground_truth/target_masks'/f'{i}.png'; m=Image.open(p).convert('L') if p.exists() else Image.fromarray(np.load(p.with_suffix('.npy')).astype('uint8')*255); return np.asarray(m.resize((W,H),Image.Resampling.NEAREST))>0
 def tensor(x): return torch.as_tensor(np.array(x),dtype=torch.float32,device=dev)
 imgs=torch.from_numpy(np.stack([image(i) for i in train])); masks=np.stack([mask(i) for i in train]) if a.mode=='target' else None
 if masks is not None: imgs*=torch.from_numpy(masks[...,None]); fg=np.argwhere(masks)
 Ts=tensor([ps[i] for i in train]); y,x=np.meshgrid(np.arange(H)+.5,np.arange(W)+.5,indexing='ij'); dirs=tensor(np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1)); dirs=F.normalize(dirs,dim=-1); net=NeRF().to(dev); opt=torch.optim.Adam(net.parameters(),lr=5e-4); history=[]
 for step in range(1,a.steps+1):
  idx=np.column_stack([np.random.randint(len(train),size=a.batch),np.random.randint(H,size=a.batch),np.random.randint(W,size=a.batch)])
  if masks is not None: idx[:a.batch//2]=fg[np.random.randint(len(fg),size=a.batch//2)]
  i,y,x=idx.T; T=Ts[i]; d=torch.bmm(T[:,:3,:3],dirs[y,x,:,None])[:,:,0]; o=T[:,:3,3]; target=imgs[i,y,x].to(dev); rgb,dep,op=net.render(o,d,a.samples,a.near,a.far,True); loss=F.mse_loss(rgb,target); loss=loss if masks is None else loss+.05*F.binary_cross_entropy(op.clamp(1e-6,1-1e-6),tensor(masks[i,y,x])); opt.zero_grad(); loss.backward(); opt.step()
  if step==1 or step%100==0 or step==a.steps:
   row={'step':step,'loss':float(loss.detach()),'psnr_batch':float(-10*torch.log10(F.mse_loss(rgb.detach(),target).clamp_min(1e-12)))}; history.append(row); print(row,flush=True)
  if step%1000==0 or step==a.steps: torch.save({'state_dict':net.state_dict(),'steps':step,'near':a.near,'far':a.far,'mode':a.mode},out/'checkpoint.pt'); save(out/'history.json',history)
 save(out/'configuration.json',dict(mode=a.mode,train=train,resolution=W,steps=a.steps,samples=a.samples,near=a.near,far=a.far,device=str(dev),runtime_s=time.time()-start,frame='normalized_sfm' if a.mode=='sfm' else 'blender_world_m'))
 if a.export_density:
  net.eval()
  with torch.no_grad():
    # extract density samples only; no held-out RGB or masks used
    center=np.mean([ps[i][:3,3] for i in train],0); xyz=np.stack(np.meshgrid(*[np.linspace(c-1.5,c+1.5,80) for c in center],indexing='ij'),-1).reshape(-1,3); sig=[]
    for j in range(0,len(xyz),8192):
     x=tensor(xyz[j:j+8192]); s,_=net(x,torch.zeros_like(x)); sig.append(s.cpu().numpy())
    np.savez_compressed(out/'density_grid.npz',xyz=xyz.astype('float32'),sigma=np.concatenate(sig),shape=[80]*3)
 if not a.evaluate: return
 if a.mode=='sfm': print('SfM novel-view evaluation requires explicit held-out localization or evaluation-only Sim3 alignment; not performed.'); return
 from skimage.metrics import structural_similarity
 metrics=[]; points=[]; colors=[]; net.eval()
 with torch.no_grad():
  for i in splits['validation']+(splits['test'] if a.test else []):
   T=tensor(ps[i]); d=dirs.reshape(-1,3)@T[:3,:3].T; o=T[:3,3].expand_as(d); chunks=[net.render(o[j:j+512],d[j:j+512],a.samples,a.near,a.far) for j in range(0,len(d),512)]; rgb,dep,op=[torch.cat([c[k] for c in chunks]).cpu().numpy() for k in range(3)]; rgb=rgb.reshape(H,W,3); dep=dep.reshape(H,W); op=op.reshape(H,W); ref=image(i); m=mask(i); ref=ref*m[...,None] if a.mode=='target' else ref; err=(rgb-ref)**2; gt_range=np.load(a.data/'ground_truth/range'/f'{i}.npy'); yy=np.minimum((np.arange(H)+.5)*gt_range.shape[0]/H,gt_range.shape[0]-1).astype(int); xx=np.minimum((np.arange(W)+.5)*gt_range.shape[1]/W,gt_range.shape[1]-1).astype(int); g=gt_range[np.ix_(yy,xx)]; valid=m&np.isfinite(g)&(op>.5); row=dict(id=i,split='test' if i in splits['test'] else 'validation',psnr=float(-10*np.log10(max(err.mean(),1e-12))),target_psnr=float(-10*np.log10(max(err[m].mean(),1e-12))),ssim=float(structural_similarity(ref,rgb,channel_axis=2,data_range=1)),target_depth_rmse_m=float(np.sqrt(np.mean((dep[valid]-g[valid])**2))) if valid.any() else None,target_depth_coverage=float(valid.sum()/max(1,(m&np.isfinite(g)).sum()))); metrics.append(row); Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)).save(out/f'{i}_rgb.png'); np.save(out/f'{i}_range.npy',dep); np.save(out/f'{i}_opacity.npy',op)
 save(out/'metrics.json',metrics)
if __name__=='__main__': main()
