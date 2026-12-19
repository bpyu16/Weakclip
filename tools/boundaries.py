"""Native-resolution per-class boundary counts at two tolerances."""
import cv2
import numpy as np

RADII=[2,4]
KERNELS={r:((np.ogrid[-r:r+1,-r:r+1][0]**2+np.ogrid[-r:r+1,-r:r+1][1]**2)<=r*r).astype(np.uint8) for r in RADII}


def inner_boundary(mask, radius):
    padded = np.pad(mask.astype(np.uint8), 1, mode='constant')
    eroded = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=int(radius),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)[1:-1, 1:-1]
    return mask & ~eroded.astype(bool)


def tolerance_kernel(radius):
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    return (x*x+y*y <= radius*radius).astype(np.uint8)


def edge_map(labels,valid):
    kernel=np.ones((3,3),np.uint8)
    lo=cv2.erode(labels,kernel);hi=cv2.dilate(labels,kernel)
    edge=(labels!=lo)|(labels!=hi)
    edge[[0,-1],:]=True;edge[:,[0,-1]]=True
    return edge&valid


def image_counts(gt,predictions):
    valid=gt<16
    safe=valid.copy()
    if not valid.all():safe=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8),iterations=4).astype(bool)
    labels=[gt]+predictions
    edges=[edge_map(m,safe) for m in labels]
    coords=[]
    for m,edge in zip(labels,edges):
        ys,xs=np.nonzero(edge)
        values=m[ys,xs]
        coords.append([(ys[values==c],xs[values==c]) for c in range(16)])
    counts=np.zeros((len(predictions),2,16,4),np.int64)
    for c in range(16):
        gy,gx=coords[0][c]
        for stage in range(len(predictions)):
            py,px=coords[stage+1][c]
            counts[stage,:,c,0]=len(py);counts[stage,:,c,1]=len(gy)
            if not len(gy) or not len(py):continue
            y0=max(0,int(min(gy.min(),py.min()))-4);y1=min(gt.shape[0],int(max(gy.max(),py.max()))+5)
            x0=max(0,int(min(gx.min(),px.min()))-4);x1=min(gt.shape[1],int(max(gx.max(),px.max()))+5)
            g=np.zeros((y1-y0,x1-x0),np.uint8);p=np.zeros_like(g)
            g[gy-y0,gx-x0]=1;p[py-y0,px-x0]=1
            for j,radius in enumerate(RADII):
                gd=cv2.dilate(g,KERNELS[radius]);pd=cv2.dilate(p,KERNELS[radius])
                counts[stage,j,c,2]=np.count_nonzero(gd[py-y0,px-x0])
                counts[stage,j,c,3]=np.count_nonzero(pd[gy-y0,gx-x0])
    return counts


def self_test():
    # Compare cropped/vectorized counting with the existing full-image evaluator.
    rng=np.random.RandomState(504)
    cases=[rng.randint(0,4,(23,29)).astype(np.uint8),np.zeros((23,29),np.uint8)]
    cases[0][10:13,11:14]=255
    for gt in cases:
        preds=[rng.randint(0,4,gt.shape).astype(np.uint8),np.where(gt<16,gt,0).astype(np.uint8),
               np.zeros_like(gt),np.ones_like(gt)]
        actual=image_counts(gt,preds);expected=np.zeros_like(actual)
        valid=gt<16;safe=valid.copy()
        if not valid.all():safe=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8),iterations=4).astype(bool)
        for c in range(16):
            g=inner_boundary((gt==c)&valid,1)&safe
            for s,pred in enumerate(preds):
                p=inner_boundary((pred==c)&valid,1)&safe
                for j,r in enumerate(RADII):
                    gd=cv2.dilate(g.astype(np.uint8),tolerance_kernel(r)).astype(bool)
                    pd=cv2.dilate(p.astype(np.uint8),tolerance_kernel(r)).astype(bool)
                    expected[s,j,c]=[p.sum(),g.sum(),np.count_nonzero(p&gd),np.count_nonzero(g&pd)]
        assert np.array_equal(actual,expected),'Optimized boundary counts differ from reference'
    print('PASS: exact match with existing full-image boundary definitions, including ignore and empty classes.',flush=True)


def summaries(total, stages):
    result={}
    for s,stage in enumerate(stages):
        result[stage]={}
        for j,r in enumerate(RADII):
            pn,gn,pm,gm=total[s,j].T.astype(float)
            p=np.divide(pm,pn,out=np.zeros(16),where=pn>0)
            recall=np.divide(gm,gn,out=np.zeros(16),where=gn>0)
            f=np.divide(2*p*recall,p+recall,out=np.zeros(16),where=p+recall>0)
            result[stage][str(r)+'px']=dict(per_class_precision=(100*p).tolist(),
                per_class_recall=(100*recall).tolist(),per_class_f1=(100*f).tolist(),
                macro_16=dict(precision=float(p.mean()*100),recall=float(recall.mean()*100),f1=float(f.mean()*100)),
                macro_foreground_15=dict(precision=float(p[1:].mean()*100),recall=float(recall[1:].mean()*100),f1=float(f[1:].mean()*100)))
    return result



if __name__ == '__main__':
    self_test()
