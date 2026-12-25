import csv,collections,datetime,glob,os,sys,math,random
import numpy as np
D=datetime.date
def weeks(state):
    rows=[r for r in csv.reader(open(f'kcc_{state}.csv')) if 2013<=int(r[1][:4])<=2025]
    tab=collections.defaultdict(lambda:[0,0])
    for _,d,dist,bl,_q in rows:
        y,m,dd=map(int,d.split('-')); w=D(y,m,dd).isocalendar()
        t=tab[(dist,w[0],w[1])]; t[0]+=1; t[1]+=int(bl)
    return tab
def nights(f):
    """date -> (mean night temp, mean night humidity). Night = 20:00-06:00, counted on the morning date."""
    by=collections.defaultdict(list)
    for r in csv.DictReader(open(f)):
        h=int(r['HR']); t,rh=float(r['T2M']),float(r['RH2M'])
        if t<-900 or rh<-900: continue
        if h>=20 or h<=6:
            d=D(int(r['YEAR']),int(r['MO']),int(r['DY']))
            by[d+datetime.timedelta(days=1) if h>=20 else d].append((t,rh))
    return {d:(sum(a for a,_ in v)/len(v),sum(b for _,b in v)/len(v)) for d,v in by.items() if len(v)>=8}
def feats(state,dists):
    N={}
    for dist in dists:
        n={}
        for f in glob.glob('pw/'+f'{state}_{dist}'.replace(' ','-')+'_*.csv'): n.update(nights(f))
        N[dist]=n
    out=[]
    for (dist,y,w),(tot,bl) in weeks(state).items():
        if dist not in N or not N[dist]: continue
        try: mon=D.fromisocalendar(y,w,1)
        except ValueError: continue
        days=[mon-datetime.timedelta(days=k) for k in range(1,15)]
        v=[N[dist].get(d) for d in days]
        if sum(x is None for x in v)>2: continue
        ok=[x is not None and 20<=x[0]<=26 and x[1]>=90 for x in v]
        run=max((len(list(g)) for k,g in __import__('itertools').groupby(ok) if k),default=0)
        out.append(dict(dist=dist,y=y,w=w,tot=tot,bl=bl,good=sum(ok),run7=int(run>=7)))
    return out
def fit(rows,cols,iters=300):
    """Poisson counts with offset log(tot), plain gradient steps."""
    X=np.array([[1.0]+[r[c] for c in cols] for r in rows]); yv=np.array([r['bl'] for r in rows],float)
    off=np.log([r['tot'] for r in rows]); b=np.zeros(X.shape[1]); b[0]=math.log(max(yv.sum(),1)/sum(r['tot'] for r in rows))
    for _ in range(iters):
        mu=np.exp(np.clip(X@b+off,-20,20)); g=X.T@(yv-mu)-0.01*b; H=X.T@(X*mu[:,None])+0.01*np.eye(X.shape[1])
        b=b+np.linalg.solve(H+1e-6*np.eye(len(b)),g)
    return b
def pred(rows,cols,b): 
    X=np.array([[1.0]+[r[c] for c in cols] for r in rows]); return np.exp(np.clip(X@b,-20,20))
def auc(y,s):
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    for v in set(s):
        m=s==v; r[m]=r[m].mean()
    p,n=y.sum(),len(y)-y.sum()
    return float((r[y==1].sum()-p*(p+1)/2)/(p*n)) if p and n else float('nan')
def run(states):
    R={}
    for st in states:
        dists=sorted({os.path.basename(f).split('_')[1] for f in glob.glob(f'pw/{st}_*.csv')})
        rows=[r for r in feats(st,dists) if r['tot']>=1]
        for r in rows: r['season']=0  # filled below
        R[st]=rows
        print(st,'district-weeks',len(rows),'calls',sum(r['tot'] for r in rows),'blast',sum(r['bl'] for r in rows))
    base,wx,Y,TOT,BL=[],[],[],[],[]
    for st,rows in R.items():
        rate={d:sum(r['bl'] for r in rows if r['dist']==d)/max(1,sum(r['tot'] for r in rows if r['dist']==d)) for d in {r['dist'] for r in rows}}
        for y in sorted({r['y'] for r in rows}):
            tr=[r for r in rows if r['y']!=y]; te=[r for r in rows if r['y']==y]
            if len(tr)<200 or not te: continue
            for r in tr+te:
                a=2*math.pi*r['w']/52.18
                r.update(d1=r['dist'] and math.log(max(rate[r['dist']],1e-4)),s1=math.sin(a),c1=math.cos(a),s2=math.sin(2*a),c2=math.cos(2*a),s3=math.sin(3*a),c3=math.cos(3*a))
            S=['d1','s1','c1','s2','c2','s3','c3']
            b0=fit(tr,S); b1=fit(tr,S+['good','run7'])
            base+=list(pred(te,S,b0)); wx+=list(pred(te,S+['good','run7'],b1))
            thr={d:2*rate[d] for d in rate}
            Y+=[int(r['tot']>=10 and r['bl']/r['tot']>=thr[r['dist']]) for r in te]
            TOT+=[r['tot'] for r in te]; BL+=[r['bl'] for r in te]
    Y=np.array(Y);base=np.array(base);wx=np.array(wx);TOT=np.array(TOT,float);BL=np.array(BL,float)
    ll=lambda p: float((BL*np.log(np.maximum(p*TOT,1e-9))-p*TOT).sum()/len(BL))
    a0,a1=auc(Y,base),auc(Y,wx)
    print(f'left-out weeks {len(Y)} high weeks {int(Y.sum())}')
    print(f'AUC seasonal {a0:.4f}  with weather {a1:.4f}  gain {a1-a0:+.4f}')
    print(f'Poisson score seasonal {ll(base):.5f}  with weather {ll(wx):.5f}  gain {ll(wx)-ll(base):+.5f}')
    random.seed(0); n=len(Y); gains=[]
    for _ in range(400):
        idx=np.array([random.randrange(n) for _ in range(n)])
        gains.append(auc(Y[idx],wx[idx])-auc(Y[idx],base[idx]))
    lo,hi=np.percentile(gains,[2.5,97.5]); print(f'95% range of the AUC gain {lo:+.4f} to {hi:+.4f}')
    print('VERDICT:','PASS' if a1-a0>=0.02 and lo>0 and ll(wx)>ll(base) else 'FAIL')
run(sys.argv[1:])
