import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("analysis/color_quantization")
hist = np.zeros(256**3, dtype=np.int64)
examples = []
files = sorted(Path("laps").glob("lap_*.npz"))
frames_count = 0
for file in files:
    with np.load(file) as data:
        frames = data["frames"]
        frames_count += len(frames)
        rgb = frames.transpose(0,2,3,1).reshape(-1,3).astype(np.int32)
        packed = rgb[:,0]*65536 + rgb[:,1]*256 + rgb[:,2]
        values, counts = np.unique(packed, return_counts=True)
        hist[values] += counts
        for i in np.linspace(0,len(frames)-1,3,dtype=int):
            examples.append((file.name, int(i), frames[i].transpose(1,2,0).copy()))
values = np.flatnonzero(hist)
weights = hist[values].astype(np.float64)
colors = np.stack([values//65536, (values//256)%256, values%256], axis=1).astype(np.float64)
print("files frames unique",len(files),frames_count,len(colors),flush=True)

def assign(points, centers):
    distance = ((points[:,None,:]-centers[None,:,:])**2).sum(2)
    labels = distance.argmin(1)
    return labels, distance[np.arange(len(points)), labels]

def fit(k,seed):
    rng = np.random.default_rng(seed)
    centers = [colors[rng.choice(len(colors),p=weights/weights.sum())]]
    for _ in range(k-1):
        _, dist = assign(colors,np.array(centers))
        prob = weights*dist
        centers.append(colors[rng.choice(len(colors),p=prob/prob.sum())])
    centers = np.array(centers)
    for iteration in range(100):
        labels, _ = assign(colors,centers)
        mass = np.bincount(labels,weights=weights,minlength=k)
        updated = np.stack([np.bincount(labels,weights=weights*colors[:,c],minlength=k)/np.maximum(mass,1) for c in range(3)],axis=1)
        if np.max(np.abs(updated-centers)) < 0.01:
            centers = updated
            break
        centers = updated
    labels, dist = assign(colors,centers)
    return float(np.sum(weights*dist)/weights.sum()/3), centers, labels

results={}
for k in (6,7,8):
    candidates = [fit(k,seed) for seed in range(3)]
    mse,centers,labels=min(candidates,key=lambda x:x[0])
    order=np.argsort(centers.mean(1))
    centers=np.rint(centers[order]).clip(0,255).astype(np.uint8)
    labels,dist=assign(colors,centers.astype(float))
    mse=float(np.sum(weights*dist)/weights.sum()/3)
    results[k]=dict(rgb=centers.tolist(),mse=mse,rmse=mse**0.5,psnr=float(10*np.log10(255**2/mse)),share=(np.bincount(labels,weights=weights,minlength=k)/weights.sum()).tolist())
    print(k,results[k],flush=True)

# Show varied frames, including dark and bright images and turns.
chosen=[examples[i] for i in np.linspace(0,len(examples)-1,10,dtype=int)]
fig,axes=plt.subplots(len(chosen),4,figsize=(10,2.1*len(chosen)))
for row,(name,index,img) in enumerate(chosen):
    for col,k in enumerate((None,6,7,8)):
        display=img
        if k:
            palette=np.array(results[k]["rgb"])
            labels,_=assign(img.reshape(-1,3).astype(float),palette.astype(float))
            display=palette[labels].reshape(img.shape)
        axes[row,col].imshow(display,interpolation="nearest")
        axes[row,col].set_xticks([])
        axes[row,col].set_yticks([])
        if row==0: axes[row,col].set_title("Original" if k is None else f"K = {k}")
        if col==0: axes[row,col].set_ylabel(f"{name.split('_')[1]} / {index}",fontsize=9)
fig.tight_layout()
fig.savefig(out/"comparison.png",dpi=130)
plt.close(fig)
fig,axes=plt.subplots(3,1,figsize=(9,3.6))
for ax,k in zip(axes,(6,7,8)):
    palette=np.array(results[k]["rgb"],dtype=np.uint8)
    ax.imshow(palette[None,:,:],aspect="auto")
    ax.set_yticks([])
    ax.set_xticks(range(k),["#%02x%02x%02x"%tuple(c) for c in palette],fontsize=8)
    ax.set_ylabel(f"K={k}")
fig.tight_layout()
fig.savefig(out/"palettes.png",dpi=150)
(out/"results.json").write_text(json.dumps(dict(files=len(files),frames=frames_count,pixels=int(weights.sum()),unique_colors=len(colors),scope="laps/lap_*.npz, including stops and excluded laps",results=results),indent=2))
