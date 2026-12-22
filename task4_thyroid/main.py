"""Run from the repository root with the path to thyroid.zip."""
import csv
import sys
import zipfile
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / 'results/task4'
fig = root / 'report/figures'
for folder in (out, fig):
    folder.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(sys.argv[1]) as z:
    def read(split):
        with z.open('thyroid/' + split + '-set.csv') as f:
            return np.loadtxt(f, delimiter=',', skiprows=1)
    train, test = read('train'), read('test')
assert train.shape == (1839,6) and test.shape == (1933,7)
assert np.isfinite(train).all() and np.isfinite(test).all()
cal, fit = np.split(np.random.default_rng(2026).permutation(train), [368])
mu, sd = fit.mean(0), fit.std(0)
X = (fit-mu)/sd
Q = (np.vstack((cal,test[:,:6]))-mu)/sd
k = 20

def neighbors(points, exclude_self=False):
    # Stable sorting resolves equal distances by training row order.
    d = np.sqrt(np.maximum(0, (points**2).sum(1)[:,None] +
                           (X**2).sum(1) - 2*(points @ X.T)))
    if exclude_self:
        np.fill_diagonal(d,np.inf)
    idx = np.argsort(d,axis=1,kind='stable')[:,:k]
    return idx, np.take_along_axis(d,idx,axis=1)

base, dist = neighbors(X,True)
idx, d = neighbors(Q)
def density(ids, distances):
    reach = np.maximum(dist[ids,-1],distances)
    return 1/(reach.mean(1)+1e-10)

lof = density(base,dist)[idx].mean(1)/density(idx,d)
inv = np.linalg.pinv(np.cov(X.T))
scores = {'KNN': d.mean(1), 'LOF': lof,
          'Mahalanobis': np.sqrt(((Q @ inv)*Q).sum(1))}
runs = []
for name, all_scores in scores.items():
    c,s = np.split(all_scores,[len(cal)])
    for q in (.95,.975,.99):
        threshold = np.quantile(c,q,method='higher')
        runs.append((name,q,threshold,s,(s>threshold).astype(int)))

# Only the evaluation stage uses labels. Group ties before integrating.
y = test[:,6].astype(int)
assert np.array_equal(y,test[:,6]) and set(y)=={0,1}
def ranking(s):
    order = np.argsort(-s)
    ends = np.r_[np.diff(s[order])!=0,True]
    tp = y[order].cumsum()[ends]
    fp = (1-y[order]).cumsum()[ends]
    p = np.r_[1,tp/(tp+fp)]
    r = np.r_[0,tp/y.sum()]
    auc = np.trapezoid(r,np.r_[0,fp/(1-y).sum()])
    return r,p,auc,np.diff(r)@p[1:]

rows, curves, columns = [],{}, {'row_id':np.arange(1,len(y)+1),'label':y}
for name,q,t,s,h in runs:
    r,p,auc,ap = ranking(s)
    tn,fp,fn,tp = np.bincount(2*y+h,minlength=4)
    rows.append([name,q,t,auc,ap,tp/max(tp+fp,1),tp/(tp+fn),
                 2*tp/(2*tp+fp+fn),tn,fp,fn,tp,(h == y).mean()])
    if q==.95:
        curves[name]=(r,p,s,t,[[tn,fp],[fn,tp]])
        columns[name+'_score']=s
        columns[name+'_pred']=h

def save(name,header,data):
    with (out/name).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(data)
save('metrics.csv','model quantile threshold AUROC AP precision recall F1 TN FP FN TP Accuracy'.split(),rows)
save('predictions.csv',columns,zip(*columns.values()))
for row in rows:
    print(row[0],*(round(float(x),4) for x in row[1:]))

from PIL import Image, ImageDraw, ImageFont
im = Image.new('RGB',(1800,650),'white')
draw = ImageDraw.Draw(im)
ink,blue,red,green = '#19324A','#236BB4','#BF4927','#00806B'
def label(x,y,text,size=26,color=ink,anchor='mm'):
    draw.text((x,y),str(text),font=ImageFont.load_default(size=size),fill=color,anchor=anchor)

label(300,45,'Precision vs recall',34)
label(910,45,'KNN score distribution',34)
label(1500,45,'KNN confusion matrix',34)
for x in (90,700):
    for i in range(5):
        v=i/4
        draw.line((x,510-v*380,x+430,510-v*380),'#DCE4EB',2)
        label(x-12,510-v*380,format(v if x==90 else v*100,'.2f' if x==90 else '.0f')+('' if x==90 else '%'),21,anchor='rm')
        label(x+430*v,537,format(v if x==90 else v*4,'.2f' if x==90 else '.0f'),21)
    draw.line((x,130,x,510,x+430,510),ink,2)
for i,((name,(r,p,*_)),color) in enumerate(zip(curves.items(),[blue,red,green])):
    draw.line(list(zip(90+430*r,510-380*p)),color,4)
    label([126,246,420][i],94,name,24,color)
label(305,592,'Recall')
_,_,s,t,cm = curves['KNN']
for j,color in enumerate((blue,red)):
    u=s[y==j]
    counts,_=np.histogram(np.minimum(np.log1p(u),4),np.linspace(0,4,21))
    for i,v in enumerate(counts/len(u)):
        x=700+i*21.5+j*10
        if v: draw.rectangle((x,510-380*v,x+9,509.99),color)
    label(810+j*205,94,['Normal','Disease'][j],24,color)
x=700+430*np.log1p(t)/4
draw.line((x,130,x,510),ink,3)
label(x+10,161,'95th percentile',21,anchor='lm')
label(915,592,'log(1 + score)')
label(1550,100,'Predicted class')
for i in range(2):
    label(1460+i*180,155,i)
    label(1310,270+i*155,'True '+str(i))
    for j in range(2):
        x,y0=1460+j*180,270+i*155
        draw.rectangle((x-87,y0-74,x+87,y0+74),green if i==j else '#FBE4DA')
        label(x,y0,cm[i][j],46,'white' if i==j else ink)
label(1520,592,'0 = normal     1 = disease',24)
im.save(fig/'task4.png')
