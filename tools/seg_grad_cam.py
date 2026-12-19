"""Reproduce the region-attribution and patch-deletion analysis on one validation image."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evaluate import DATA, save

LAYER=1
BLOCK=32
RANDOM_RUNS=12
TOP_BLOCKS=5


def windows(image, cfg):
    H,W=image.shape[-2:]
    h,w=cfg.crop_size
    sy,sx=cfg.stride
    for i in range(max(H-h+sy-1,0)//sy+1):
        y1=min(i*sy+h,H)
        for j in range(max(W-w+sx-1,0)//sx+1):
            x1=min(j*sx+w,W)
            yield max(y1-h,0),y1,max(x1-w,0),x1


def weighted_cam(feature,grad):
    alpha=grad.mean(dim=(-1,-2),keepdim=True)
    return (alpha*feature).sum(1,keepdim=True).relu()


def stitch(features,grads,coords,img,shape,align):
    out=img.new_zeros((1,1,*img.shape[-2:]))
    coverage=torch.zeros_like(out)
    for a,g,(y0,y1,x0,x1) in zip(features,grads,coords):
        heat=weighted_cam(a.detach(),g)
        s=np.isfinite(float(heat.max()))
        assert s and heat.min()>=0
        heat=F.interpolate(heat,size=(y1-y0,x1-x0),mode='bilinear',align_corners=align)
        out[:,:,y0:y1,x0:x1]+=heat
        coverage[:,:,y0:y1,x0:x1]+=1
    assert coverage.min()>0
    return F.interpolate(out/coverage,size=shape,mode='bilinear',align_corners=align)[0,0].cpu().numpy()


def forward_with_cam(model,img,meta,probes):
    features=[]

    def hook(_,args,out):
        observed=out.detach().requires_grad_(True)
        assert observed.ndim==4
        features.append(observed)
        return observed

    module=model.neck.fpn_convs[LAYER]
    handle=module.register_forward_hook(hook)
    try:
        z=model.slide_inference(img,meta,rescale=True)
    finally:
        handle.remove()
    coords=list(windows(img,model.test_cfg))
    assert len(features)==len(coords)
    cams={}
    zz=z[0].detach()
    pred=zz.softmax(0).argmax(0).to(torch.uint8).cpu().numpy()
    feature_shape=list(features[0].shape)
    for i,(key,c,roi) in enumerate(probes):
        mark=torch.from_numpy(roi).to(z.device)
        scalar=z[0,c,mark].mean()
        grads=torch.autograd.grad(scalar,features,retain_graph=i+1<len(probes))
        hm=stitch(features,grads,coords,img,roi.shape,model.align_corners)
        assert np.isfinite(hm).all()
        cams[key]=dict(heatmap=hm,roi=roi,target=c,logit=float(scalar.detach()),
                       class_minus_background=float((zz[c]-zz[0])[mark].mean()),
                       target_top_fraction=float((pred[roi]==c).mean()),
                       feature_grid=feature_shape,tiles=len(coords))
    return pred,cams


def occlusion_masks(heat,roi,shape):
    h,w=shape
    resized=cv2.resize(heat,(w,h),interpolation=cv2.INTER_LINEAR)
    region=cv2.resize(roi.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)
    ring=cv2.dilate(region,np.ones((2*BLOCK+1,2*BLOCK+1),np.uint8))
    tiles=[]
    for y in range(0,h-BLOCK+1,BLOCK):
        for x in range(0,w-BLOCK+1,BLOCK):
            s=np.s_[y:y+BLOCK,x:x+BLOCK]
            group=0 if region[s].any() else 1 if ring[s].any() else 2
            tiles.append((y,x,group,float(resized[s].mean())))
    hot=sorted(range(len(tiles)),key=lambda i:tiles[i][3],reverse=True)[:TOP_BLOCKS]
    assert len(hot)==TOP_BLOCKS
    rng=np.random.RandomState(504)
    control=[]
    for _ in range(RANDOM_RUNS):
        choice=[]
        for g in range(3):
            candidates=[i for i,t in enumerate(tiles) if t[2]==g]
            k=sum(tiles[i][2]==g for i in hot)
            if k:choice.extend(rng.choice(candidates,k,replace=False).tolist())
        assert len(choice)==TOP_BLOCKS and len(set(choice))==TOP_BLOCKS
        control.append(choice)
    return tiles,hot,control


def deletion(model,img,meta,cam):
    if not (cam['heatmap']>0).any():
        return {'state':'all_zero_cam'}
    tiles,hot,controls=occlusion_masks(cam['heatmap'],cam['roi'],img.shape[-2:])
    roi=torch.as_tensor(cam['roi'],device=img.device)

    @torch.no_grad()
    def drop(indices):
        masked=img.clone()
        for i in indices:
            y,x,_,_=tiles[i]
            masked[:,:,y:y+BLOCK,x:x+BLOCK]=0
        pred=model.slide_inference(masked,meta,rescale=True)
        return cam['logit']-float(pred[0,cam['target'],roi].mean())

    d_hot=drop(hot)
    ds=np.asarray([drop(x) for x in controls])
    return dict(state='complete',hot_drop=d_hot,random_mean=float(ds.mean()),
                random_median=float(np.median(ds)),random_drops=ds.tolist(),
                hot_percentile_with_ties=float(((ds<d_hot).sum()+.5*(ds==d_hot).sum())/len(ds)),
                patch_positions=[list(tiles[i][:3]) for i in hot],
                image_perturbed_fraction=float(TOP_BLOCKS*BLOCK**2/np.prod(img.shape[-2:])))


def main():
    from mmcv import Config
    from mmcv.runner import load_state_dict
    from mmseg.datasets import build_dataset, build_dataloader
    from mmseg.models import build_segmentor
    import weakclip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('image_id')
    parser.add_argument('category', type=int, choices=range(1, 16))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.val.test_mode = True
    ds = build_dataset(cfg.data.val)
    ds.img_infos = [r for r in ds.img_infos if Path(r['filename']).stem == args.image_id]
    if len(ds.img_infos) != 1:
        parser.error('Select an image ID from val.txt, without the extension')
    cfg.model.class_names = list(ds.CLASSES)
    model = build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg'))
    state = torch.load(args.checkpoint, map_location='cpu')['state_dict']
    for key in ['tse._attr_features', 'tse._attr_flag']:
        state.pop(key, None)
    load_state_dict(model, state, strict=True)
    model.requires_grad_(False).cuda().eval()
    loader = build_dataloader(ds, samples_per_gpu=1, workers_per_gpu=0, dist=False,
                              shuffle=False, persistent_workers=False)
    batch = next(iter(loader))
    image = batch['img'][0].cuda()
    meta = batch['img_metas'][0].data[0]
    gt = np.asarray(Image.open(DATA/'SegmentationClass'/(args.image_id + '.png')))
    c = args.category
    if not (gt == c).any():
        parser.error('Requested class is absent from this reference mask')
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gt == c).astype(np.uint8), connectivity=8)
    roi = labels == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    pred, cams = forward_with_cam(model, image, meta, [('target', c, roi)])
    cam = cams['target']
    heat = cam['heatmap']
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output/'response.npz', roi=roi, heat=heat, pred=pred)
    save(args.output/'metrics.json', dict(
        category=c, image=args.image_id, roi_recall=cam['target_top_fraction'],
        mass=float(heat[gt == c].sum()/max(heat.sum(), 1e-16)),
        test=deletion(model, image, meta, cam)))


if __name__ == '__main__':
    main()
