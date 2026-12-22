"""Unsupervised clustering of the course image archive."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import csv, json, sys, zipfile
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.decomposition import PCA

root=Path(__file__).resolve().parents[1]
out=root/'results/task1'
fig=root/'report/figures'
for path in (out,fig):
    path.mkdir(parents=True,exist_ok=True)

def save(name,head,rows):
    with (out/name).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(head)
        w.writerows(rows)

def features(im):
    # Hellinger transform on normalized histogram counts
    a=np.asarray(im,dtype=float)/255
    color=np.histogramdd(a.reshape(-1,3),bins=8,range=[(0,1)]*3)[0]
    gray=np.asarray(im.convert('L'),dtype=float)/255
    dy,dx=np.gradient(gray)
    mag=np.hypot(dx,dy)
    angle=np.arctan2(dy,dx)%np.pi
    texture=np.histogram2d(angle.ravel(),mag.ravel(),
        bins=[np.linspace(0,np.pi,10),[0,.01,.03,.06,.12,.24,np.inf]])[0]
    grid=np.asarray(im.resize((8,8),Image.Resampling.BOX),dtype=float)/255
    return [np.sqrt(h.ravel()/gray.size) for h in (color,texture)]+[grid.ravel()/np.sqrt(192)]

start=perf_counter()
with zipfile.ZipFile(sys.argv[1]) as archive:
    paths=sorted(p for p in archive.namelist() if p.startswith('Cluster/dataset/') and p.endswith('.png'))
    names=[Path(p).name for p in paths]
    assert len(set(names))==len(names)==600
    images=[]
    for path in paths:
        with archive.open(path) as f, Image.open(f) as im:
            images.append(im.convert('RGB').resize((128,128),Image.Resampling.LANCZOS))
color,texture,grid=map(np.array,zip(*(features(im) for im in images)))
X=np.column_stack([color,texture,grid])
print('preprocessing seconds',perf_counter()-start,flush=True)
runs=[]
for method,data in [('RGB',color),('Gradient',texture),('Grid',grid),('Fusion',X),('Ward',X)]:
    for seed in (range(10) if method!='Ward' else [-1]):
        model=(KMeans(n_clusters=6,n_init=10,random_state=seed,algorithm='lloyd')
               if seed>=0 else AgglomerativeClustering(n_clusters=6,linkage='ward'))
        start=perf_counter()
        pred=model.fit_predict(data)
        elapsed=perf_counter()-start
        runs.append((method,seed,pred,elapsed,silhouette_score(data,pred)))
main=next(p for m,i,p,_,_ in runs if m=='Fusion' and i==0)
coords=PCA(2,svd_solver='full').fit_transform(X)
save('assignments.csv',['filename']+[f'{m}_{i}' for m,i,*_ in runs],zip(names,*(r[2] for r in runs)))

# Open labels only when all partitions and projections are frozen.
with zipfile.ZipFile(sys.argv[1]) as archive:
    labels=json.loads(archive.read('Cluster/cluster_labels.json'))
classes,y=np.unique([labels[n] for n in names],return_inverse=True)
assert len(classes)==6 and np.all(np.bincount(y)==100)
rows=[]
for method,seed,pred,elapsed,sil in runs:
    mat=np.bincount(6*y+pred,minlength=36).reshape(6,6)
    a,b=linear_sum_assignment(-mat)
    rows.append([method,seed,mat[a,b].sum()/600,normalized_mutual_info_score(y,pred),
                 adjusted_rand_score(y,pred),sil,elapsed])
    if method=='Fusion' and seed==0:
        table=mat
        mapping=classes[np.argsort(b)]
save('metrics.csv','method seed ACC NMI ARI silhouette seconds'.split(),rows)
save('clusters.csv',['filename','cluster','matched_class','true_class'],zip(names,main,mapping[main],classes[y]))
save('cross.csv',['class']+list(range(6)),[[c,*row] for c,row in zip(classes,table)]+[['total',*table.sum(0)]])
print(classes,table,mapping,sep='\n')
for m in dict.fromkeys(r[0] for r in rows):
    v=np.array([r[2:] for r in rows if r[0]==m])
    print(m,v.mean(0).round(5),v.std(0).round(5),v[:,0].min(),v[:,0].max())

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':12,'text.color':'#173349','axes.edgecolor':'#b0bdc5'})
f,axes=plt.subplots(2,6,figsize=(13,4.6),layout='constrained')
for j,c in enumerate(classes):
    for i,index in enumerate(np.flatnonzero(y==j)[:2]):
        ax=axes[i,j]
        ax.imshow(images[index])
        ax.axis('off')
        if not i: ax.set_title(c)
f.savefig(fig/'task1_examples.png',dpi=160)
plt.close(f)
f,(left,right)=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for j,col in enumerate(['#2368af','#cf5529','#009678','#85469a','#ae8100','#354555']):
    left.scatter(*coords[main==j].T,s=16,alpha=.72,color=col,label=f'C{j}')
left.legend(ncol=3,fontsize=9)
left.set(xlabel='PC1',ylabel='PC2',title='PCA projection of fused features')
right.imshow(table,cmap='Blues',vmin=0,vmax=100)
right.set(xticks=range(6),xticklabels=[f'C{i}' for i in range(6)],yticks=range(6),yticklabels=classes,
          xlabel='Cluster',ylabel='True class',title='Image counts by class and cluster')
for (i,j),value in np.ndenumerate(table):
    right.text(j,i,str(value),ha='center',va='center',color='white' if value>55 else '#18364b')
f.savefig(fig/'task1_results.png',dpi=180)
