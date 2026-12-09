"""USF 0.8: controlled-frame LiDAR field, radiance supervision and appearance."""
import argparse, time
from common import *
from scipy.ndimage import map_coordinates


def load_rays(a):
    gt=a.data/'ground_truth/lidar_poses.json'
    if a.geometry=='gt':
        ps={r['id']:pose(r) for r in read(gt)}; provenance='GT lidar poses'
    else:
        ps={k:np.array(v) for k,v in read(a.out/'track_p/raw/poses.json')['sensor_to_map'].items()}
        if a.alignment:
            v=read(a.alignment); R=np.array(v['R']); t=np.array(v['t']); provenance='external SE3: '+str(a.alignment)
        else:
            # Explicit oracle control; never call this blind alignment.
            ref={r['id']:pose(r) for r in read(gt)}; ev=pose_eval(ps,ref); R=np.array(ev['R']); t=np.array(ev['t']); provenance='GT-assisted SE3 alignment of estimated lidar poses'
        if not np.allclose(R.T@R,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1,atol=1e-5): raise ValueError('invalid SE3')
        for k,T in ps.items(): T[:3,:3]=R@T[:3,:3]; T[:3,3]=R@T[:3,3]+t
    origins=[]; directions=[]; ranges=[]; scans=[]
    for j,(k,T) in enumerate(sorted(ps.items())):
        # Capture V1.1 raw binary little-endian XYZ float32 PLY.
        p=a.data/'observations/lidar'/f'{k}.ply'
        with p.open('rb') as f:
            lines=[]
            while True:
                l=f.readline(); lines.append(l.strip())
                if not l: raise ValueError(p)
                if l.strip()==b'end_header': break
            if b'format binary_little_endian 1.0' not in lines or [l for l in lines if l.startswith(b'property ')]!=[b'property float x',b'property float y',b'property float z']: raise ValueError(f'Unexpected PLY schema: {p}')
            n=int(next(l.split()[-1] for l in lines if l.startswith(b'element vertex '))); x=np.fromfile(f,dtype='<f4',count=n*3).reshape(n,3)
        x=x[::a.stride]; r=np.linalg.norm(x,axis=1); ok=np.isfinite(r)&(r>max(a.trunc,.025)+.001); x=x[ok]; r=r[ok]; directions.append((x/r[:,None])@T[:3,:3].T); ranges.append(r); origins.append(np.broadcast_to(T[:3,3],x.shape)); scans.append(np.full(len(r),j,np.int16))
    return dict(o=np.concatenate(origins).astype('f4'),d=np.concatenate(directions).astype('f4'),r=np.concatenate(ranges).astype('f4'),scan=np.concatenate(scans)),provenance


class Field:
    def __init__(self, origin, voxel, tsdf, weight, free, hits, views):
        self.origin=np.asarray(origin); self.voxel=float(voxel); self.tsdf=tsdf; self.weight=weight; self.free=free; self.hits=hits; self.views=views; self._weighted=(tsdf*weight).astype("f4")
    def query(self,x):
        q=((np.asarray(x)-self.origin)/self.voxel-.5).T
        w=map_coordinates(self.weight,q,order=1,mode='constant',cval=0)
        val=map_coordinates(self._weighted,q,order=1,mode='constant',cval=0)/np.maximum(w,1e-8)
        free=map_coordinates(self.free,q,order=0,mode='constant',cval=0)
        hit=map_coordinates(self.hits,q,order=0,mode='constant',cval=0)
        return val,w,free,hit
    def raycast(self,o,d,near=.05,far=5.):
        # First supported zero crossing, no interpolation across unknown cells.
        out=np.full(len(o),np.nan,np.float32); prev=np.zeros(len(o)); pw=np.zeros(len(o)); step=self.voxel*.5
        lo=self.origin; hi=lo+np.array(self.tsdf.shape)*self.voxel; inv=np.divide(1.,d,out=np.full_like(d,1e15,dtype=float),where=np.abs(d)>1e-12); t0=(lo-o)*inv; t1=(hi-o)*inv; entry=np.maximum(near,np.minimum(t0,t1).max(1)); exit=np.minimum(far,np.maximum(t0,t1).min(1)); eligible=entry<=exit
        if not eligible.any(): return out
        near=max(near,float(entry[eligible].min())-step); far=min(far,float(exit[eligible].max())+step)
        for t in np.arange(near,far,step):
            ids=np.flatnonzero(~np.isfinite(out)&eligible&(t>=entry)&(t<=exit))
            if not len(ids): continue
            v,w,_,_=self.query(o[ids]+d[ids]*t); good=(pw[ids]>0)&(w>0)&(prev[ids]>0)&(v<=0)
            ii=ids[good]; out[ii]=t-step+step*prev[ii]/np.maximum(prev[ii]-v[good],1e-8); prev[ids]=v; pw[ids]=w
        return out
    def evidence(self,x):
        val,w,free,hit=self.query(x); q=((np.asarray(x)-self.origin)/self.voxel-.5).T; views=map_coordinates(self.views,q,order=0,mode='constant',cval=0); return dict(tsdf_m=val,band_weight=w,free_count=free,hit_count=hit,scan_count=views,unknown=(w==0)&(free==0)&(hit==0),conflict=(free>0)&(hit>0))
    def surface(self):
        # Observed hit voxels, not hallucinated closed mesh.
        return (self.origin+(np.argwhere(self.hits>0)+.5)*self.voxel).astype('f4')
    def save(self,p): np.savez_compressed(p,origin=self.origin,voxel=self.voxel,tsdf=self.tsdf,weight=self.weight,free=self.free,hits=self.hits,views=self.views)
    @classmethod
    def load(cls,p):
        with np.load(p) as z: return cls(*(z[k] for k in ['origin','voxel','tsdf','weight','free','hits','views']))


def integrate(rays,v=.01,mu=.04):
    o,d,r,s=(rays[k] for k in ['o','d','r','scan']); p=o+d*r[:,None]; lo=np.floor((np.minimum(o.min(0),p.min(0))-mu)/v)*v; hi=np.maximum(o.max(0),p.max(0))+mu; shape=np.ceil((hi-lo)/v).astype(int); N=int(np.prod(shape)); print('Grid',shape,'voxels',N,flush=True)
    if N>20_000_000: raise ValueError('Grid too large; increase voxel size')
    sums=np.zeros(N,'f4'); w=np.zeros(N,'f4'); free=np.zeros(N,'u4'); hits=np.zeros(N,'u4'); views=np.zeros(N,'u2')
    def indices(x):
        ix=np.floor((x-lo)/v).astype(int); ok=((ix>=0)&(ix<shape)).all(-1); return np.ravel_multi_index(ix[ok].T,shape),ok
    for scan in np.unique(s):
        ids=np.flatnonzero(s==scan); seen=np.zeros(N,bool)
        for start in range(0,len(ids),2048):
            k=ids[start:start+2048]; a,b,c=o[k],d[k],r[k]; ix,_=indices(p[k]); np.add.at(hits,ix,1)
            for delta in np.linspace(-mu,mu,int(np.ceil(2*mu/(v*.5)))+1):
                ix,ok=indices(a+b*(c+delta)[:,None]); centers=lo+(np.array(np.unravel_index(ix,shape)).T+.5)*v; sdf=np.clip(c[ok]-np.einsum("ij,ij->i",centers-a[ok],b[ok]),-mu,mu); np.add.at(sums,ix,sdf); np.add.at(w,ix,1); seen[ix]=True
            # Free-space evidence only before surface band, not behind hit.
            for t in np.arange(v*.5,float(c.max())-mu,v):
                good=t<c-mu
                if good.any():
                    ix,_=indices(a[good]+b[good]*t); np.add.at(free,ix,1); seen[ix]=True
        views+=seen; print('Integrated scan',int(scan),flush=True)
    tsdf=sums/np.maximum(w,1); return Field(lo,v,tsdf.reshape(shape),w.reshape(shape),free.reshape(shape),hits.reshape(shape),views.reshape(shape))


def build(a):
    folder=a.work; folder.mkdir(parents=True,exist_ok=True);
    if (folder/'field.npz').exists() and not a.overwrite: raise FileExistsError(f'{folder}: use --overwrite or another --work')
    rays,source=load_rays(a); field=integrate(rays,a.voxel,a.trunc); field.save(folder/'field.npz'); np.savez_compressed(folder/'lidar_rays.npz',**rays); ply(folder/'surface.ply',field.surface()); save(folder/'field.json',dict(version='0.8.0',frame='blender_world_m (controlled)',geometry=a.geometry,alignment=source,voxel_m=a.voxel,truncation_m=a.trunc,rays=len(rays['r']),surface_voxels=len(field.surface()),free_voxels=int((field.free>0).sum()),band_voxels=int((field.weight>0).sum()),unknown_voxels=int(((field.free==0)&(field.weight==0)).sum()),confidence='counts, not calibrated probabilities',stride=a.stride)); print('Saved',folder,flush=True)


def setup_rgb(a,device):
    import torch
    from PIL import Image
    intr=read(a.data/'observations/intrinsics.json'); K=np.array(intr['K'],dtype=float); H=W=a.resolution; K[0]*=W/intr['width']; K[1]*=H/intr['height']; ps={r['id']:pose(r) for r in read(a.data/'ground_truth/camera_poses.json')}; splits=read(a.data/'splits.json'); y,x=np.meshgrid(np.arange(H)+.5,np.arange(W)+.5,indexing='ij'); dirs=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1); dirs/=np.linalg.norm(dirs,axis=-1,keepdims=True)
    def image(i): return np.asarray(Image.open(a.data/'observations/rgb'/f'{i}.png').convert('RGB').resize((W,H),Image.Resampling.LANCZOS),np.float32)/255
    return K,ps,splits,dirs.astype('f4'),image


def train(a):
    import torch
    import torch.nn.functional as F
    from track_n import NeRF
    from PIL import Image
    torch.manual_seed(2026); rng=np.random.default_rng(2026); geo_rng=np.random.default_rng(2027); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device',dev,flush=True); tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=dev)
    meta=read(a.work/'field.json'); z=np.load(a.work/'lidar_rays.npz'); ro,rd,rr=[z[k] for k in ['o','d','r']]; K,ps,splits,dirs,image=setup_rgb(a,dev); ids=splits['train']; imgs=np.stack([image(i) for i in ids]); Ts=np.array([ps[i] for i in ids]); net=NeRF().to(dev); near,far=.15,5.
    if not a.scratch:
        ck=torch.load(a.checkpoint,map_location=dev,weights_only=True)
        if ck['mode']!='gt': raise ValueError('Expected N1 GT RGB checkpoint')
        net.load_state_dict(ck['state_dict']); near,far=ck['near'],ck['far']
    if a.appearance_only and a.scratch: raise ValueError('appearance-only requires a trained checkpoint')
    if a.appearance_only:
        for layer in [net.trunk,net.density]: layer.requires_grad_(False)
    # Sparse camera rays projected through the common field; no RGB depth GT.
    co=[]; cd=[]; cr=[]
    if a.geometry_weight>0 and a.camera_rays>0 and not a.appearance_only:
        field=Field.load(a.work/'field.npz'); cache_rng=np.random.default_rng(91)
        for i,T in enumerate(Ts):
            y=cache_rng.integers(a.resolution,size=a.camera_rays); x=cache_rng.integers(a.resolution,size=a.camera_rays); d=dirs[y,x]@T[:3,:3].T; o=np.broadcast_to(T[:3,3],d.shape); r=field.raycast(o,d,near=near,far=far); valid=np.isfinite(r); co.append(o[valid]); cd.append(d[valid]); cr.append(r[valid])
        co,cd,cr=map(np.concatenate,(co,cd,cr)); print('TSDF camera depth supervision rays',len(cr),flush=True); del field
        if not len(cr): print('WARNING: no supported TSDF crossings; using lidar rays only',flush=True)
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=a.lr); out=a.work/a.run_name; out.mkdir(parents=True,exist_ok=True); history=[];
    if (out/'checkpoint.pt').exists() and not a.overwrite: raise FileExistsError(f'{out}: choose --run-name or --overwrite')
    for step in range(1,a.steps+1):
        i=rng.integers(len(ids),size=a.batch); y=rng.integers(a.resolution,size=a.batch); x=rng.integers(a.resolution,size=a.batch); T=Ts[i]; d=tensor(np.einsum('bij,bj->bi',T[:,:3,:3],dirs[y,x])); o=tensor(T[:,:3,3]); rgb,_,_=net.render(o,d,a.samples,near,far,True); rgb_loss=F.mse_loss(rgb,tensor(imgs[i,y,x])); loss=rgb_loss; free_loss=surface_loss=depth_loss=camera_loss=torch.zeros((),device=dev)
        if not a.appearance_only and a.geometry_weight>0:
            j=geo_rng.integers(len(rr),size=a.geo_batch); o,d,r=tensor(ro[j]),tensor(rd[j]),tensor(rr[j]); band=max(meta['truncation_m'],.025); n=48; m=32
            # Nonuniform bins: free segment followed by observed termination band.
            u=torch.linspace(0,1,n+1,device=dev); v=torch.linspace(-band,band,m+1,device=dev); edges=torch.cat([(r-band).clamp_min(.001)[:,None]*u,(r[:,None]+v)[:,1:]],1); dt=edges[:,1:]-edges[:,:-1]; t=(edges[:,1:]+edges[:,:-1])*.5; xx=o[:,None]+d[:,None]*t[...,None]; sig,_=net(xx,d[:,None].expand_as(xx)); tau=sig*dt; alpha=-torch.expm1(-tau); weights=alpha*torch.exp(-torch.cat([torch.zeros_like(tau[:,:1]),tau.cumsum(1)[:,:-1]],1)); free_loss=tau[:,:n].sum(1).mean(); mass=weights[:,n:].sum(1); surface_loss=-torch.log(mass.clamp_min(1e-8)).mean(); dep=(weights*t).sum(1)/weights.sum(1).clamp_min(1e-8); depth_loss=F.smooth_l1_loss(dep,r,beta=.02)/.04; loss=loss+a.geometry_weight*(.1*free_loss+.1*surface_loss+.25*depth_loss)
            if len(cr):
                k=geo_rng.integers(len(cr),size=max(1,a.geo_batch//2)); _,dep,op=net.render(tensor(co[k]),tensor(cd[k]),a.samples,near,far,True); camera_loss=F.smooth_l1_loss(dep,tensor(cr[k]),beta=.03)/.04+.1*(-torch.log(op.clamp_min(1e-8))).mean(); loss=loss+a.geometry_weight*.25*camera_loss
        opt.zero_grad(); loss.backward(); opt.step()
        if step==1 or step%100==0 or step==a.steps:
            row=dict(step=step,loss=float(loss.detach()),rgb_mse=float(rgb_loss.detach()),free=float(free_loss.detach()),surface=float(surface_loss.detach()),depth=float(depth_loss.detach()),camera_depth=float(camera_loss.detach())); history.append(row); print(row,flush=True)
        if step%500==0 or step==a.steps:
            torch.save(dict(state_dict=net.state_dict(),steps=step,near=near,far=far,mode='gt'),out/'checkpoint.pt'); save(out/'history.json',history)
    save(out/'configuration.json',dict(geometry_weight=a.geometry_weight,geometry=meta,gt_camera_poses=True,train=ids,steps=a.steps,scratch=a.scratch,appearance_only=a.appearance_only,resolution=a.resolution,samples=a.samples,near=near,far=far,camera_depth_rays=len(cr),camera_depth_source="TSDF raycast, train cameras only"))
    if a.evaluate: evaluate(a,net,dev,near,far,out)


def evaluate(a,net,dev,near,far,out):
    import torch
    from PIL import Image
    from skimage.metrics import structural_similarity
    K,ps,splits,dirs,image=setup_rgb(a,dev); H=W=a.resolution; rows=[]; net.eval()
    with torch.no_grad():
        for i in splits['test' if a.test else 'validation']:
            T=ps[i]; d=torch.as_tensor(dirs.reshape(-1,3)@T[:3,:3].T,dtype=torch.float32,device=dev); o=torch.as_tensor(T[:3,3],dtype=torch.float32,device=dev).expand_as(d); chunks=[net.render(o[j:j+256],d[j:j+256],a.samples,near,far) for j in range(0,len(d),256)]; rgb,dep,op=[torch.cat([c[k] for c in chunks]).cpu().numpy() for k in range(3)]; rgb=rgb.reshape(H,W,3); dep=dep.reshape(H,W); op=op.reshape(H,W); ref=image(i); g=np.load(a.data/'ground_truth/range'/f'{i}.npy'); mask=np.load(a.data/'ground_truth/target_masks'/f'{i}.npy').astype(bool); yy=((np.arange(H)+.5)*g.shape[0]/H).astype(int); xx=((np.arange(W)+.5)*g.shape[1]/W).astype(int); g=g[np.ix_(yy,xx)]; mask=mask[np.ix_(yy,xx)]&np.isfinite(g); valid=mask&(op>=.8); err=(rgb-ref)**2; e=dep[valid]-g[valid]; row=dict(id=i,psnr=float(-10*np.log10(max(err.mean(),1e-12))),target_psnr=float(-10*np.log10(max(err[mask].mean(),1e-12))),ssim=float(structural_similarity(ref,rgb,channel_axis=2,data_range=1)),coverage=float(valid.sum()/max(1,mask.sum())),rmse_mm=float(np.sqrt(np.mean(e**2))*1000) if len(e) else None,mae_mm=float(np.mean(abs(e))*1000) if len(e) else None,bias_mm=float(e.mean()*1000) if len(e) else None); rows.append(row); print(row,flush=True); Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)).save(out/f'{i}_rgb.png'); np.save(out/f'{i}_range.npy',dep); np.save(out/f'{i}_opacity.npy',op)
    save(out/('test_metrics.json' if a.test else 'metrics.json'),rows)


def color(a):
    import torch
    from track_n import NeRF
    field=Field.load(getattr(a,'field_path',a.work/'field.npz')); p=np.load(a.surface_xyz) if getattr(a,'surface_xyz',None) else field.surface(); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); K,ps,splits,dirs,image=setup_rgb(a,dev); n=len(p); rgb=np.zeros((n,3)); nrgb=np.zeros((n,3)); counts=np.zeros(n,int); sq=np.zeros((n,3)); net=NeRF().to(dev); ck=torch.load(a.work/a.run_name/'checkpoint.pt',map_location=dev,weights_only=True); net.load_state_dict(ck['state_dict']); net.eval(); H=W=a.resolution
    for i in splits['train']:
        T=ps[i]; q=(p-T[:3,3])@T[:3,:3]; z=q[:,2]; uv=q[:,:2]/np.maximum(z[:,None],1e-6)*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]; xy=np.floor(uv).astype(int); ix=np.flatnonzero((z>0)&(xy[:,0]>=0)&(xy[:,0]<W)&(xy[:,1]>=0)&(xy[:,1]<H)); pix=xy[ix,1]*W+xy[ix,0]; buf=np.full(H*W,np.inf); np.minimum.at(buf,pix,z[ix]); ix=ix[z[ix]<=buf[pix]+field.voxel*1.5]; x,y=xy[ix].T; c=image(i)[y,x]; rgb[ix]+=c; sq[ix]+=c*c; counts[ix]+=1; d=p[ix]-T[:3,3]; d/=np.linalg.norm(d,axis=1,keepdims=True)
        with torch.no_grad():
            for j in range(0,len(ix),8192):
                k=ix[j:j+8192]; _,c=net(torch.as_tensor(p[k],dtype=torch.float32,device=dev),torch.as_tensor(d[j:j+8192],dtype=torch.float32,device=dev)); nrgb[k]+=c.cpu().numpy()
    w=np.maximum(counts,1)[:,None]; rgb/=w; nrgb/=w; var=np.maximum(sq/w-rgb**2,0).mean(1); known=counts>0; blend=.5*(rgb+nrgb); out=a.work/a.run_name; ply(out/'surface_rgb.ply',p[known],np.uint8(np.clip(rgb[known],0,1)*255)); ply(out/'surface_nerf.ply',p[known],np.uint8(np.clip(nrgb[known],0,1)*255)); ply(out/'surface_fused.ply',p[known],np.uint8(np.clip(blend[known],0,1)*255)); np.savez_compressed(out/'appearance.npz',xyz=p,rgb=rgb,nerf_rgb=nrgb,fused=blend,views=counts,color_variance=var,known=known); save(out/'appearance.json',dict(surface_points=n,visible_points=int(known.sum()),coverage=float(known.mean()),mean_views=float(counts[known].mean()) if known.any() else 0,visibility='approximate projected point z-buffer; unobserved occluders not guaranteed',blend='equal weights; not calibrated confidence',train_only=True)); print('Saved appearance',out,flush=True)


def main():
    ap=args_base(argparse.ArgumentParser()); ap.add_argument('stage',choices=['build','train','color','evaluate']); ap.add_argument('--geometry',choices=['gt','raw'],default='raw'); ap.add_argument('--alignment',type=Path,help='external R,t mapping raw to GT camera frame'); ap.add_argument('--work',type=Path); ap.add_argument('--voxel',type=float,default=.01); ap.add_argument('--trunc',type=float,default=.04); ap.add_argument('--stride',type=int,default=3); ap.add_argument('--checkpoint',type=Path); ap.add_argument('--run-name',default='guided'); ap.add_argument('--steps',type=int,default=5000); ap.add_argument('--batch',type=int,default=512); ap.add_argument('--geo-batch',type=int,default=256); ap.add_argument('--samples',type=int,default=96); ap.add_argument('--resolution',type=int,default=400); ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--geometry-weight',type=float,default=.02); ap.add_argument('--camera-rays',type=int,default=512); ap.add_argument('--scratch',action='store_true'); ap.add_argument('--appearance-only',action='store_true'); ap.add_argument('--evaluate',action='store_true'); ap.add_argument('--test',action='store_true'); ap.add_argument('--overwrite',action='store_true'); a=ap.parse_args(); a.work=a.work or a.out/'usf_v08'/a.geometry; a.checkpoint=a.checkpoint or a.out/'track_n/gt/checkpoint.pt'; assert a.stride>0 and a.voxel>0 and a.trunc>=a.voxel
    if a.steps<1 or a.batch<1 or a.geo_batch<1 or a.samples<2 or a.resolution<8 or a.camera_rays<0 or a.geometry_weight<0: ap.error('invalid training parameters')
    if a.stage=='build': build(a)
    elif a.stage=='train': train(a)
    elif a.stage=='color': color(a)
    else:
        import torch
        from track_n import NeRF
        dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); out=a.work/a.run_name; ck=torch.load(out/'checkpoint.pt',map_location=dev,weights_only=True); net=NeRF().to(dev); net.load_state_dict(ck['state_dict']); evaluate(a,net,dev,ck['near'],ck['far'],out)
if __name__=='__main__': main()
