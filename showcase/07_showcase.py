"""USF cinematic compositor. Existing synchronized orbit renders + world-coordinate PLYs.
Requires numpy, Pillow; optional imageio-ffmpeg or system ffmpeg for MP4.
No training, no modification of input data. Visual transitions are not new fusion algorithms.
"""
import argparse,json,math,shutil,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def cloud(p):
    with p.open('rb') as f:
        h=[]
        while True:
            b=f.readline()
            if not b: raise ValueError(f'Incomplete PLY: {p}')
            s=b.decode('ascii').strip(); h.append(s)
            if s=='end_header': break
        n=int(next(s.split()[-1] for s in h if s.startswith('element vertex ')))
        props=[s.split()[1:] for s in h if s.startswith('property ')]
        if h[1]!='format binary_little_endian 1.0' or any(s.startswith('element ') and not s.startswith('element vertex ') for s in h): raise ValueError(f'Expected binary vertex-only PLY: {p}')
        types={'float':'<f4','double':'<f8','uchar':'u1','float32':'<f4','uint8':'u1'}
        a=np.fromfile(f,dtype=np.dtype([(name,types[t]) for t,name in props]),count=n)
    xyz=np.stack([a[k] for k in ('x','y','z')],1).astype(float)
    if len(xyz)!=n or not n or not np.isfinite(xyz).all(): raise ValueError(f'Invalid cloud: {p}')
    rgb=np.stack([a[k] for k in ('red','green','blue')],1) if 'red' in a.dtype.names else None
    return xyz,rgb

def orbit(p):
    rows=read(p/'camera_poses.json')
    if not rows or len({r['id'] for r in rows})!=len(rows): raise ValueError('Invalid orbit IDs')
    for r in rows:
        R=np.asarray(r['R_camera_to_world']); C=np.asarray(r['center_world_m'])
        if R.shape!=(3,3) or C.shape!=(3,) or not np.isfinite(C).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or np.linalg.det(R)<.999: raise ValueError('Invalid orbit pose')
        for ext in ('.png','_range.npy','_opacity.npy'):
            if not (p/(r['id']+ext)).is_file(): raise FileNotFoundError(p/(r['id']+ext))
    return rows

def splat(xyz,col,R,C,K,w,h,radius=1,axis=None):
    if axis is not None: col=np.column_stack((col,xyz[:,axis]))
    q=(xyz-C)@R; good=q[:,2]>.01; q=q[good]; col=col[good]
    x=np.floor(q[:,0]/q[:,2]*K[0,0]+K[0,2]).astype(int); y=np.floor(q[:,1]/q[:,2]*K[1,1]+K[1,2]).astype(int); z=q[:,2]
    good=(x>=0)&(x<w)&(y>=0)&(y<h); x,y,z,col=x[good],y[good],z[good],col[good]
    # nearest sample wins at each pixel, including point footprint
    pix=[]; zz=[]; cc=[]
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            if dx*dx+dy*dy>radius*radius: continue
            xx=x+dx; yy=y+dy; g=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
            pix.append(yy[g]*w+xx[g]); zz.append(z[g]); cc.append(col[g])
    pix=np.concatenate(pix); zz=np.concatenate(zz); cc=np.concatenate(cc); order=np.argsort(zz); _,first=np.unique(pix[order],return_index=True); pick=order[first]
    im=np.zeros((h*w,3),np.uint8); im[pix[pick]]=cc[pick,:3]; im=im.reshape(h,w,3)
    if axis is None: return im
    coords=np.full(h*w,np.nan,np.float32); coords[pix[pick]]=cc[pick,3]; return im,coords.reshape(h,w)

def load_frame(folder,i):
    with Image.open(folder/(i+'.png')) as im: rgb=np.asarray(im.convert('RGB')).copy()
    z=np.load(folder/(i+'_range.npy')); op=np.load(folder/(i+'_opacity.npy'))
    if z.shape!=rgb.shape[:2] or op.shape!=z.shape: raise ValueError('Orbit array shape mismatch')
    return rgb,z,op

def colorize_cloud(xyz,folder,rows,intr,tolerance=.10):
    # Keep LiDAR XYZ fixed. Use neural expected range for visibility, not camera Z.
    sums=np.zeros((len(xyz),3),np.float64); weights=np.zeros(len(xyz)); counts=np.zeros(len(xyz),np.int32)
    for j,r in enumerate(rows):
        rgb,ran,op=load_frame(folder,r['id']); h,w=ran.shape
        K=np.asarray(intr['K'],float).copy(); K[0]*=w/intr['width']; K[1]*=h/intr['height']
        R=np.asarray(r['R_camera_to_world']); C=np.asarray(r['center_world_m']); q=(xyz-C)@R
        ids=np.flatnonzero(q[:,2]>.01); v=q[ids]
        x=np.floor(v[:,0]/v[:,2]*K[0,0]+K[0,2]).astype(int); y=np.floor(v[:,1]/v[:,2]*K[1,1]+K[1,2]).astype(int)
        ok=(x>=0)&(x<w)&(y>=0)&(y<h); ids,x,y,v=ids[ok],x[ok],y[ok],v[ok]
        distance=np.linalg.norm(v,axis=1); d=ran[y,x]; alpha=op[y,x]; err=np.abs(distance-d)
        ok=np.isfinite(d)&np.isfinite(alpha)&(alpha>=.85)&(err<=tolerance)
        ids,x,y,alpha,err=ids[ok],x[ok],y[ok],alpha[ok],err[ok]
        weight=alpha*np.exp(-.5*(err/(tolerance*.5))**2)
        # RGB is composited over black by 05_nerf; undo that premultiplication.
        color=np.clip(rgb[y,x].astype(float)/alpha[:,None],0,255)
        sums[ids]+=color*weight[:,None]; weights[ids]+=weight; counts[ids]+=1
        if (j+1)%10==0 or j+1==len(rows): print(f'Color projection {j+1}/{len(rows)}',flush=True)
    valid=weights>0; colors=np.tile(np.array([63,205,235],np.uint8),(len(xyz),1)); colors[valid]=np.uint8(np.clip(np.round(sums[valid]/weights[valid,None]),0,255))
    return colors,valid,counts

def save_colored_ply(path,xyz,rgb):
    a=np.empty(len(xyz),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    for j,k in enumerate(('x','y','z')): a[k]=xyz[:,j]
    for j,k in enumerate(('red','green','blue')): a[k]=rgb[:,j]
    with path.open('wb') as f:
        f.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'.encode('ascii')); a.tofile(f)

def depth(z,op,near,far):
    g=np.isfinite(z)&(op>=.5); t=np.zeros_like(z); t[g]=np.clip((z[g]-near)/(far-near),0,1)
    a=np.stack([40+210*t,220-100*t,255-200*t],-1); a[~g]=0; return a.astype(np.uint8)

def mix(a,b,t): return np.uint8(np.clip(a.astype(float)*(1-t)+b.astype(float)*t,0,255))
def smooth(t): t=np.clip(t,0,1); return t*t*(3-2*t)
def range_coords(ran,op,R,C,K,axis):
    h,w=ran.shape; x=(np.arange(w)+.5-K[0,2])/K[0,0]; y=(np.arange(h)+.5-K[1,2])/K[1,1]
    norm=np.sqrt(1+x[None,:]**2+y[:,None]**2)
    coord=C[axis]+ran*(R[axis,0]*x[None,:]+R[axis,1]*y[:,None]+R[axis,2])/norm
    coord[~(np.isfinite(ran)&(op>=.5))]=np.nan
    return coord.astype(np.float32)

def object_scan(old,new,t,lo,hi):
    # Both representations are rendered at the CURRENT orbit pose. A fixed world-space plane
    # moves along the longest horizontal object axis; only observed object pixels receive glow.
    if t<=0: return old[0]
    if t>=1: return new[0]
    a,xa=old; b,xb=new; width=max((hi-lo)*.018,.008); cut=lo-3*width+t*(hi-lo+6*width)
    va=np.isfinite(xa); vb=np.isfinite(xb)
    # On overlap choose the new surface coordinate to give one coherent boundary.
    x=np.where(vb,xb,xa); valid=va|vb; delta=np.where(valid,x-cut,0)
    alpha=np.clip(.5-delta/(2*width),0,1); alpha[~valid]=0
    result=a.astype(np.float32)*(1-alpha[...,None])+b.astype(np.float32)*alpha[...,None]
    glow=np.exp(-.5*(delta/(width*.42))**2)*valid
    result+=glow[...,None]*np.array([45,165,210],np.float32)
    return np.uint8(np.clip(result,0,255))

def font(n):
    for p in ('C:/Windows/Fonts/arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists(): return ImageFont.truetype(p,n)
    return ImageFont.load_default()

def sfm_scene(folder, intr, limit=40):
    poses=read(folder/'poses.json')['camera_to_map']
    tracks=read(folder/'tracks.json')
    ids=sorted(poses); chosen=[ids[i] for i in np.linspace(0,len(ids)-1,min(limit,len(ids)),dtype=int)]
    cameras={i:np.asarray(poses[i],float) for i in chosen}
    # Only draw genuine observations, selecting a few long, accurate tracks.
    good=sorted(tracks,key=lambda t:(-len(t['observations']),t['reprojection_rmse_px']))
    rays=[]
    for tr in good:
        obs=[o['id'] for o in tr['observations'] if o['id'] in cameras]
        if len(obs)<2: continue
        X=np.asarray(tr['xyz_world_m']); rays.append((X,obs[:3]))
        if len(rays)>=8: break
    return cameras,rays,len(ids),len(tracks)

def sfm_overview(m,mc,R,C,K,w,h,center,scene,highlight=(),return_anchors=False,zoom=1.0):
    cams,rays,_,_=scene
    # Pull back and raise the virtual observer, not the acquisition cameras.
    delta=C-center; xy=delta.copy(); xy[2]=0; xy/=np.linalg.norm(xy)
    radius=max(np.linalg.norm(T[:3,3]-center) for T in cams.values())
    # Fit all acquisition camera positions into the square view.
    distance=radius*(1+max(K[0,0]/w,K[1,1]/h)*2.7)
    el=np.deg2rad(36); dest=center+distance*(np.cos(el)*xy+np.sin(el)*np.array([0,0,1])); C=C*(1-zoom)+dest*zoom
    f=center-C; f/=np.linalg.norm(f); right=np.cross(f,[0,0,1]); right/=np.linalg.norm(right); down=np.cross(f,right); R=np.stack([right,down,f],1)
    im=Image.new('RGB',(w,h)); d=ImageDraw.Draw(im)
    def project(X):
        q=(np.asarray(X)-C)@R
        if q[2]<=.01: return None
        return (float(q[0]/q[2]*K[0,0]+K[0,2]),float(q[1]/q[2]*K[1,1]+K[1,2]))
    def line(A,B,col,width=1):
        x,y=project(A),project(B)
        if x is not None and y is not None: d.line([x,y],fill=tuple(round(c*zoom) for c in col),width=width)
    # True camera centers and viewing directions; no fabricated trajectory.
    for X,obs in rays:
        for i in obs: line(cams[i][:3,3],X,(75,65,38))
    # Connect sampled positions within each elevation ring, not between rings.
    rings={}
    for T in cams.values():
        O=T[:3,3]; rings.setdefault(round(float(O[2]),3),[]).append(O)
    for ring in rings.values():
        ring.sort(key=lambda O:np.arctan2(O[1]-center[1],O[0]-center[0]))
        if len(ring)>=3:
            for A,B in zip(ring,ring[1:]+ring[:1]): line(A,B,(28,61,72))
    size=radius*.085
    for i,T in sorted(cams.items(),key=lambda kv:-np.linalg.norm(kv[1][:3,3]-C)):
        O=T[:3,3]; B=T[:3,:3]; corners=O+np.array([[-.65,-.65,1],[.65,-.65,1],[.65,.65,1],[-.65,.65,1]])@B.T*size
        for j in range(4):
            color=(250,194,94) if i in highlight else (100,174,194)
            line(O,corners[j],color,2 if i in highlight else 1); line(corners[j],corners[(j+1)%4],color)
        q=project(O)
        if q is not None: d.ellipse((q[0]-2,q[1]-2,q[0]+2,q[1]+2),fill=tuple(round(c*zoom) for c in (180,231,242)))
    # Feature points remain visible over the schematic lines.
    points=splat(m,mc,R,C,K,w,h,max(1,round(w/450))); arr=np.asarray(im).copy(); mask=np.any(points,axis=2); arr[mask]=points[mask]
    if return_anchors: return arr,{i:project(cams[i][:3,3]) for i in highlight}
    return arr


def capture(data,i):
    with Image.open(data/'observations/rgb'/f'{i}.png') as im:
        return im.convert('RGB')

def paste_fit(canvas,im,rect):
    x,y,w,h=rect; im=im.copy(); scale=min(w/im.width,h/im.height)
    im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.LANCZOS)
    x+=(w-im.width)//2; y+=(h-im.height)//2; canvas.paste(im,(x,y)); return x,y,im.width,im.height

def metric(path):
    d=read(path)
    if d.get('split')!='test': raise ValueError(f'Expected independent test metrics: {path}')
    ids=[v['id'] for v in d['per_view']]; m=d['mean']; keys=['target_range_rmse_mm','target_psnr_db','ssim']
    if not ids or len(set(ids))!=len(ids) or not all(np.isfinite(m[k]) for k in keys): raise ValueError(f'Invalid test metrics: {path}')
    return m,ids

def main():
    p=argparse.ArgumentParser(description='USF V4.2: object-space scans, camera zoom, synchronized comparison.')
    for k in ('data','pointcloud','sfm','nerf-orbit','fusion-orbit','out'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--width',type=int,default=1280); p.add_argument('--height',type=int,default=720); p.add_argument('--fps',type=int,default=6)
    p.add_argument('--max-points',type=int,default=250000); p.add_argument('--sfm-cameras',type=int,default=40); p.add_argument('--color-tolerance-mm',type=float,default=100)
    p.add_argument('--control-metrics',type=Path); p.add_argument('--fusion-metrics',type=Path); p.add_argument('--hero-id',default='0035'); p.add_argument('--mp4',action='store_true')
    p.add_argument('--scan-transition-sec',type=float,default=1.0,help='Object-space scan duration in seconds (0 disables; max 1.5)')
    a=p.parse_args()
    if not math.isfinite(a.scan_transition_sec) or not 0<=a.scan_transition_sec<=1.5: p.error('--scan-transition-sec must be between 0 and 1.5')
    if min(a.width,a.height,a.fps,a.max_points,a.sfm_cameras,a.color_tolerance_mm)<=0 or a.width%2 or a.height%2: p.error('Positive sizes and even width/height required')
    if a.width<640 or a.height<360 or a.width/a.height<1.5: p.error('Use a landscape canvas of at least 640x360')
    nr=orbit(a.nerf_orbit); ur=orbit(a.fusion_orbit)
    if len(nr)!=len(ur): raise ValueError('Orbit frame counts differ')
    for n,u in zip(nr,ur):
        if n['id']!=u['id'] or any(not np.allclose(n[k],u[k],atol=1e-5,rtol=0) for k in ('R_camera_to_world','center_world_m')): raise ValueError('Orbit trajectories differ')
    ctrlpath=a.control_metrics or a.fusion_orbit.parent/'rgb_control/test/metrics.json'; fuspath=a.fusion_metrics or a.fusion_orbit.parent/'assisted_strong/test/metrics.json'
    ctrl,ci=metric(ctrlpath); fus,fi=metric(fuspath)
    if set(ci)!=set(fi) or set(ci)!=set(read(a.data/'splits.json')['test']): raise ValueError('Test IDs do not match dataset split')
    improvement=100*(1-fus['target_range_rmse_mm']/ctrl['target_range_rmse_mm'])
    xyz,_=cloud(a.pointcloud/'merged_target.ply'); m,mc=cloud(a.sfm/'sparse.ply'); rng=np.random.default_rng(2026)
    if len(xyz)>a.max_points: xyz=xyz[rng.choice(len(xyz),a.max_points,replace=False)]
    pc=np.tile(np.array([63,205,235],np.uint8),(len(xyz),1)); mc=mc if mc is not None else np.tile(np.array([255,190,78],np.uint8),(len(m),1)); mc=np.uint8(.55*mc+.45*np.array([255,190,78]))
    intr=read(a.data/'observations/intrinsics.json'); meta=read(a.data/'metadata.json'); center=np.asarray(meta['target_center_m']); scene=sfm_scene(a.sfm,intr,a.sfm_cameras)
    gt=read(a.data/'ground_truth/camera_poses.json'); gtids=[r['id'] for r in gt]; centers=np.array([r['center_world_m'] for r in gt]); dirs=centers-center; dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
    if a.hero_id not in gtids: raise ValueError('Hero ID not in RGB capture poses')
    hero_gt=gtids.index(a.hero_id); odirs=np.array([r['center_world_m'] for r in nr])-center; odirs/=np.linalg.norm(odirs,axis=1,keepdims=True); hero_idx=int(np.argmax(odirs@dirs[hero_gt]))
    cams=scene[0]; cids=list(cams); cdirs=np.array([cams[i][:3,3]-center for i in cids]); cdirs/=np.linalg.norm(cdirs,axis=1,keepdims=True)
    a.out.mkdir(parents=True,exist_ok=False); colored,valid,counts=colorize_cloud(xyz,a.fusion_orbit,ur,intr,a.color_tolerance_mm/1000); save_colored_ply(a.out/'colored_lidar.ply',xyz,colored); np.save(a.out/'color_observation_counts.npy',counts); coverage=float(valid.mean()); print(f'Colored LiDAR: {valid.sum()}/{len(xyz)} ({coverage:.1%})',flush=True)
    frames=a.out/'frames'; frames.mkdir()
    durations=[4,6,4,3,3,6]
    names=['01 / LIDAR GEOMETRY','02 / CAMERA POSE + MULTI-VIEW','03 / NEURAL RADIANCE FIELD','04 / NEURAL-COLORED LIDAR','05 / GEOMETRY-GUIDED FIELD','06 / FINAL COMPARISON']
    subs=['Registered LiDAR / XYZ',f'Known camera poses / {scene[2]} cameras / {scene[3]} feature tracks','Known-pose, mask-assisted Hash Grid NeRF',f'Neural RGB on LiDAR XYZ / {coverage:.1%} colored; cyan = unmatched','RGB + LiDAR / continuous neural rendering','Held-out test / same-step RGB control vs. U2']
    total=sum(durations)*a.fps; fidx=0; cache={}; thumbs={}
    axis=int(np.argmax(np.ptp(xyz,axis=0)[:2])); lo=float(min(xyz[:,axis].min(),m[:,axis].min())); hi=float(max(xyz[:,axis].max(),m[:,axis].max()))
    s=min(a.width/1280,a.height/720); margin=round(36*s); small=font(round(16*s)); title=font(round(26*s)); tiny=font(round(13*s)); big=font(round(30*s)); mid=font(round(20*s))
    def get_capture(i):
        if i not in thumbs:
            im=capture(a.data,i); im.thumbnail((500,500)); thumbs[i]=im
        return thumbs[i]
    def view(idx):
        if idx not in cache:
            i=nr[idx]['id']; n,nz,no=load_frame(a.nerf_orbit,i); u,uz,uo=load_frame(a.fusion_orbit,i)
            if n.shape!=u.shape: raise ValueError('Orbit resolutions differ')
            h,w=n.shape[:2]; K=np.asarray(intr['K'],float).copy(); K[0]*=w/intr['width']; K[1]*=h/intr['height']
            cache[idx]=(n,nz,no,u,uz,uo,K)
            if len(cache)>2: cache.pop(next(iter(cache)))
        return cache[idx]
    for stage,seconds in enumerate(durations):
        for j in range(seconds*a.fps):
            t=j/a.fps; elapsed=fidx/a.fps
            idx=(hero_idx+round(elapsed/8*len(nr)))%len(nr)
            r=nr[idx]; R=np.asarray(r['R_camera_to_world']); C=np.asarray(r['center_world_m'])
            n,nz,no,u,uz,uo,K=view(idx); h,w=n.shape[:2]; radius=max(1,round(w/800))
            canvas=Image.new('RGB',(a.width,a.height)); d=ImageDraw.Draw(canvas)
            size=min(round(a.height*.82),round(a.width*.78)); rect=((a.width-size)//2,(a.height-size)//2,size,size)
            def rep(k,coords=False):
                if k in (0,1,3):
                    X,col=(m,mc) if k==1 else (xyz,pc if k==0 else colored)
                    return splat(X,col,R,C,K,w,h,max(radius,round(w/450)) if k==1 else radius,axis if coords else None)
                img,z,op=(n,nz,no) if k==2 else (u,uz,uo)
                return (img,range_coords(z,op,R,C,K,axis)) if coords else img
            if stage==5:
                # 3 synchronized views; data occupies the fourth cell. Same object scale within each cell.
                gap=round(12*s); top=round(a.height*.14); bottom=a.height-round(60*s); cw=(a.width-2*margin-gap)//2; ch=(bottom-top-gap)//2
                panels=[(0,'P / LIDAR',rep(0)),(1,'N / NEURAL FIELD',n),(2,'U / RGB-COLORED LIDAR',rep(3))]
                for k,label,img in panels:
                    x=margin+(k%2)*(cw+gap); y=top+(k//2)*(ch+gap)
                    d.rectangle((x,y,x+cw,y+ch),outline=(37,65,75),fill=(5,10,14)); paste_fit(canvas,Image.fromarray(img),(x+4,y+round(23*s),cw-8,ch-round(28*s))); d.text((x+round(10*s),y+round(6*s)),label,font=small,fill=(130,210,224))
                x=margin+cw+gap; y=top+ch+gap; d.rectangle((x,y,x+cw,y+ch),outline=(37,65,75),fill=(7,14,19)); x+=round(12*s); y+=round(8*s); bw=cw-round(24*s)
                line=round((ch-16*s)/9); d.text((x,y),'HELD-OUT TEST / RANGE RMSE',font=small,fill=(130,210,224)); y+=line
                for label,val,col in [('RGB control',ctrl['target_range_rmse_mm'],(100,120,130)),('RGB + LiDAR',fus['target_range_rmse_mm'],(63,205,235))]:
                    d.text((x,y),f'{label}: {val:.2f} mm',font=small,fill=(230,240,245)); y+=line; d.rectangle((x,y,x+round(bw*val/max(ctrl['target_range_rmse_mm'],fus['target_range_rmse_mm'])),y+max(2,round(line*.25))),fill=col); y+=round(line*.55)
                d.text((x,y),f'{improvement:.1f}% lower error' if improvement>=0 else f'{-improvement:.1f}% higher error',font=mid,fill=(63,205,235)); y+=line
                d.text((x,y),f'Target PSNR: {ctrl["target_psnr_db"]:.2f} -> {fus["target_psnr_db"]:.2f} dB',font=small,fill=(195,210,218)); y+=line
                d.text((x,y),f'SSIM: {ctrl["ssim"]:.4f} -> {fus["ssim"]:.4f} / {len(ci)} test views',font=small,fill=(195,210,218)); y+=line
                d.text((x,y),f'{len(gt)} RGB / {meta.get("lidar_count","?")} LiDAR / {scene[3]} tracks',font=small,fill=(195,210,218)); y+=line
                if 'target_range_coverage' in ctrl and 'target_range_coverage' in fus:
                    d.text((x,y),f'Range coverage: {ctrl["target_range_coverage"]:.2%} -> {fus["target_range_coverage"]:.2%}',font=tiny,fill=(195,210,218))
            elif stage==1 and 1.5<t<5.0:
                zoom=float(smooth(min((t-1.5)/.85,(5.0-t)/.85,1)))
                az=np.arctan2(odirs[idx,1],odirs[idx,0]); picks=[]
                for offset in (-1.1,0,1.1):
                    v=np.array([np.cos(az+offset),np.sin(az+offset),.35]); v/=np.linalg.norm(v)
                    order=np.argsort(-(cdirs@v)); pick=next((cids[k] for k in order if cids[k] not in picks),None)
                    if pick is not None: picks.append(pick)
                overview,anchors=sfm_overview(m,mc,R,C,K,w,h,center,scene,picks,True,zoom=zoom)
                # Continuous camera pullback AND continuous screen layout shift, reverse on return.
                dest=(margin,round(a.height*.17),round(a.width*.70),round(a.height*.70)); mainrect=tuple(round((1-zoom)*x+zoom*y) for x,y in zip(rect,dest)); ox,oy,ow,oh=paste_fit(canvas,Image.fromarray(overview),mainrect)
                if zoom>.45:
                    alpha=float(smooth((zoom-.45)/.55)); overlay=canvas.copy(); od=ImageDraw.Draw(overlay); tw=round(a.height*.185); tx=round(a.width*.79); top=round(a.height*.15)
                    for k,i in enumerate(picks):
                        ty=top+k*round(a.height*.235); q=anchors.get(i)
                        if q is not None:
                            px=ox+q[0]*ow/w; py=oy+q[1]*oh/h; od.line([(px,py),(tx-12*s,ty+tw/2),(tx,ty+tw/2)],fill=(165,124,62),width=max(1,round(s)))
                        paste_fit(overlay,get_capture(i),(tx,ty,tw,tw)); od.rectangle((tx-1,ty-1,tx+tw,ty+tw),outline=(210,163,81)); od.text((tx,ty+tw+2),f'CAPTURE {i}',font=tiny,fill=(230,194,125))
                    canvas=Image.blend(canvas,overlay,alpha)
            else:
                if stage>0 and a.scan_transition_sec>0 and t<a.scan_transition_sec:
                    img=object_scan(rep(stage-1,True),rep(stage,True),float(smooth((j+1)/max(2,round(a.scan_transition_sec*a.fps)))),lo,hi)
                else: img=rep(stage)
                paste_fit(canvas,Image.fromarray(img),rect)
            d=ImageDraw.Draw(canvas); d.text((margin,margin),'USF / UNIFIED SPATIAL FIELD',font=small,fill=(112,205,220)); d.text((margin,margin+round(25*s)),names[stage],font=title,fill=(235,242,247)); d.text((margin,a.height-margin-round(20*s)),subs[stage],font=small,fill=(170,185,194)); d.text((margin,a.height-margin),f'{elapsed:05.1f}s  /  CONTROLLED VIRTUAL SCENE',font=tiny,fill=(110,145,157)); d.rectangle((margin,a.height-8,a.width-margin,a.height-5),fill=(35,45,50)); d.rectangle((margin,a.height-8,margin+int((a.width-2*margin)*(fidx+1)/total),a.height-5),fill=(63,205,235)); canvas.save(frames/f'{fidx:06d}.png'); fidx+=1
        print(f'Stage {stage+1}/6 complete',flush=True)
    (a.out/'manifest.json').write_text(json.dumps(dict(version='V4.2',fps=a.fps,frames=fidx,duration_seconds=sum(durations),stages=list(zip(names,durations)),orbit_views=len(nr),hero_orbit_index=hero_idx,colored_lidar_coverage=coverage,color_tolerance_mm=a.color_tolerance_mm,scan_transition_sec=a.scan_transition_sec,scan_world_axis=['X','Y','Z'][axis],control_metrics=str(ctrlpath),fusion_metrics=str(fuspath),test_views=len(ci),range_improvement_percent=improvement,control=ctrl,fusion=fus,note='Object-local scan uses projected point coordinates and predicted ray ranges, approximate surface positions. Known-pose triangulation and GT-assisted masks/poses. U2 RGB+LiDAR, not trimodal. Camera callouts are schematic without occlusion. No training.'),indent=2),encoding='utf-8')
    if a.mp4:
        ff=shutil.which('ffmpeg')
        if not ff:
            try:
                import imageio_ffmpeg
                ff=imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError: print('FFmpeg unavailable; PNG sequence preserved'); return
        subprocess.run([ff,'-y','-framerate',str(a.fps),'-i',str(frames/'%06d.png'),'-c:v','libx264','-pix_fmt','yuv420p','-crf','18',str(a.out/'showcase.mp4')],check=True)
if __name__=='__main__': main()
