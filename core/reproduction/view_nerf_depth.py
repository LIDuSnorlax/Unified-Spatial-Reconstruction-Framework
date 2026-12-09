"""Inspect N1 validation outputs without retraining. GT mask used only for evaluation."""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from common import args_base, read, pose, ply, save


def main():
    p=args_base(argparse.ArgumentParser()); p.add_argument('--mode',choices=['gt','target'],default='gt'); p.add_argument('--opacity',type=float,default=.5); p.add_argument('--show',action='store_true'); a=p.parse_args()
    src=a.out/'track_n'/a.mode; dst=src/'depth_inspection'; dst.mkdir(exist_ok=True)
    intr=read(a.data/'observations/intrinsics.json'); poses={r['id']:pose(r) for r in read(a.data/'ground_truth/camera_poses.json')}; points=[]; colors=[]; rows=[]
    for f in sorted(src.glob('*_range.npy')):
        i=f.name.removesuffix('_range.npy'); d=np.load(f); h,w=d.shape; op=np.load(src/f'{i}_opacity.npy'); g0=np.load(a.data/'ground_truth/range'/f'{i}.npy'); m0=np.load(a.data/'ground_truth/target_masks'/f'{i}.npy'); yy=np.minimum((np.arange(h)+.5)*g0.shape[0]/h,g0.shape[0]-1).astype(int); xx=np.minimum((np.arange(w)+.5)*g0.shape[1]/w,g0.shape[1]-1).astype(int); g=g0[np.ix_(yy,xx)]; m=m0[np.ix_(yy,xx)].astype(bool)&np.isfinite(g); v=m&np.isfinite(d)&(op>a.opacity); err=(d-g)*1000
        rgb=np.asarray(Image.open(src/f'{i}_rgb.png').convert('RGB')); ref=np.asarray(Image.open(a.data/'observations/rgb'/f'{i}.png').convert('RGB').resize((w,h),Image.Resampling.LANCZOS)); lo,hi=np.percentile(g[m],[1,99]); hi=max(hi,lo+1e-6); lim=max(10,np.percentile(np.abs(err[v]),95)) if v.any() else 10
        fig,ax=plt.subplots(2,3,figsize=(13,8),layout='constrained'); ax=ax.ravel(); ax[0].imshow(ref); ax[0].set_title('Reference RGB'); ax[1].imshow(rgb); ax[1].set_title('NeRF RGB'); im=ax[2].imshow(np.where(m,g,np.nan),vmin=lo,vmax=hi,cmap='viridis'); ax[2].set_title('GT target range (m)'); fig.colorbar(im,ax=ax[2]); im=ax[3].imshow(np.where(v,d,np.nan),vmin=lo,vmax=hi,cmap='viridis'); ax[3].set_title('Predicted range (same scale)'); fig.colorbar(im,ax=ax[3]); im=ax[4].imshow(np.where(v,err,np.nan),vmin=-lim,vmax=lim,cmap='coolwarm'); ax[4].set_title('Signed error (mm; clipped at P95)'); fig.colorbar(im,ax=ax[4]); im=ax[5].imshow(op,vmin=0,vmax=1,cmap='gray'); ax[5].set_title('Opacity (whole image)'); fig.colorbar(im,ax=ax[5]);
        for z in ax:z.axis('off')
        row=dict(id=i,coverage=float(v.sum()/max(1,m.sum())),rmse_mm=float(np.sqrt(np.mean(err[v]**2))) if v.any() else None,mae_mm=float(np.mean(np.abs(err[v]))) if v.any() else None,bias_mm=float(np.mean(err[v])) if v.any() else None); rows.append(row); fig.suptitle(f'{i} | {row}'); fig.savefig(dst/f'{i}_comparison.png',dpi=130); plt.close(fig)
        K=np.array(intr['K'],float); K[0]*=w/intr['width']; K[1]*=h/intr['height']; y,x=np.nonzero(v); rays=np.stack([(x+.5-K[0,2])/K[0,0],(y+.5-K[1,2])/K[1,1],np.ones(len(x))],1); rays/=np.linalg.norm(rays,axis=1,keepdims=True); T=poses[i]; points.append((rays*d[y,x,None])@T[:3,:3].T+T[:3,3]); colors.append(rgb[y,x]); print(row)
    if not rows: raise SystemExit('No *_range.npy found. Check evaluation output directory.')
    cloud=np.concatenate(points); ply(dst/'nerf_target_gtmask.ply',cloud,np.concatenate(colors)); save(dst/'depth_metrics.json',rows); print('Saved',dst)
    if a.show and len(cloud):
        import open3d as o
        o.visualization.draw_geometries([o.io.read_point_cloud(str(dst/'nerf_target_gtmask.ply'))])
if __name__=='__main__':main()
