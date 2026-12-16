"""
Make a small fake crack dataset (demo/) to check the scripts work before the real data arrives.
Grey concrete-like texture, uneven light, stains, and 1-2 dark cracks per image, at three
resolutions (x4 = 0.25, x8 = 0.5, x16 = 1.0 mm/px). Writes demo/splits/val.csv and test.csv
in the same format as Toba's split lists.

    python scripts/make_demo_data.py
    python scripts/baseline.py tune --split demo/splits/val.csv --max-images 20
"""
import cv2, numpy as np, csv
from pathlib import Path
rng=np.random.default_rng(0)
def sample():
    base=rng.normal(150,18,(512,512)).astype(np.float32)
    base=cv2.GaussianBlur(base,(0,0),1.2)+rng.normal(0,10,(512,512))
    base+=np.linspace(-30,30,512)[None,:]*rng.uniform(-1,1)   # uneven light
    m=np.zeros((512,512),np.uint8)
    for _ in range(rng.integers(1,3)):
        x,y=rng.uniform(50,460,2); a=rng.uniform(0,np.pi)
        pts=[]
        for t in range(160):
            a+=rng.normal(0,0.15); x+=2.5*np.cos(a); y+=2.5*np.sin(a)
            if not(0<x<511 and 0<y<511): break
            pts.append((int(x),int(y)))
        w=int(rng.integers(2,5))
        cv2.polylines(m,[np.array(pts)],False,1,w)
    img=base.copy(); img[m>0]-=rng.uniform(45,70)
    for _ in range(4):  # stains
        cv2.circle(img,tuple(rng.integers(0,512,2).tolist()),int(rng.integers(8,25)),float(rng.uniform(110,135)),-1)
    return np.clip(img,0,255).astype(np.uint8),m
splits={'train':[], 'val':[], 'test':[]}
for split,n in (('val',20),('test',15)):
    for i in range(n):
        img,m=sample()
        for z,f,g in (('x4',1,0.25),('x8',2,0.5),('x16',4,1.0)):
            d=Path('demo')/'data'/z; d.mkdir(parents=True,exist_ok=True)
            im=cv2.resize(img,(512//f,512//f),interpolation=cv2.INTER_AREA)
            mm=(cv2.resize(m.astype(np.float32),(512//f,512//f),interpolation=cv2.INTER_AREA)>0.3).astype(np.uint8)
            cv2.imwrite(str(d/f'{split}_{i}.png'),im); cv2.imwrite(str(d/f'{split}_{i}_mask.png'),mm*255)
            splits[split].append([str(d/f'{split}_{i}.png'),str(d/f'{split}_{i}_mask.png'),z,g])
Path('demo/splits').mkdir(parents=True,exist_ok=True)
for s,rows in splits.items():
    if rows:
        with open(f'demo/splits/{s}.csv','w',newline='') as f:
            w=csv.writer(f); w.writerow(['image','mask','zoom','gsd_mm']); w.writerows(rows)
