import sys,time,random,math,json,numpy as np;sys.path.insert(0,'/Users/bokkadhanaraju/Documents/Nexora/Nexora/backend');sys.dont_write_bytecode=True
from concurrent.futures import ThreadPoolExecutor as P
from datetime import date
import rasterio; from rasterio.windows import from_bounds
from app.services import geospatial_trials as T, geospatial_service as G
g=G.geospatial_service; D=date.fromisoformat
R={'tekkali':(84.23,18.60,8),'guntur':(80.60,16.20,4),'nalgonda':(79.55,17.05,4),'thanjavur':(79.20,10.85,4)}
name,mode=sys.argv[1:3]; lon,lat,n=R[name]; t0=time.time(); random.seed(5)
sq=lambda x,y,h:[(x-h/111320/math.cos(math.radians(y)),y-h/111320),(x+h/111320/math.cos(math.radians(y)),y-h/111320),(x+h/111320/math.cos(math.radians(y)),y+h/111320),(x-h/111320/math.cos(math.radians(y)),y+h/111320)]
KW=g._json('https://planetarycomputer.microsoft.com/api/sas/v1/token/esa-worldcover')['token']
f=g._json(G.PLANETARY,{'collections':['esa-worldcover'],'intersects':{'type':'Point','coordinates':[lon,lat]},'limit':200})['features'][0]
F=[]
with rasterio.open(f['assets']['map']['href']+'?'+KW) as d:
    for _ in range(300):
        x,y=lon+random.uniform(-.06,.06),lat+random.uniform(-.06,.06)
        if (d.read(1,window=from_bounds(x-.00045,y-.00045,x+.00045,y+.00045,d.transform))==40).mean()>=.95: F.append((x,y))
        if len(F)==n: break
def radar(i):
    ring=sq(*F[i],45); h=T.radar_history(ring,date(2026,6,1),date(2026,12,24)); return i,h,T.planting_guess(h),g.field_health(boundary=ring)['readings']
def weak(i):
    gr=T.clear_grids(sq(*F[i],45),3,g,date(2026,10,31),75)
    if len(gr)<3: return i,None
    C,A,B=gr[0],gr[1],gr[2]; meds=[float(np.median(z['ndvi'][z['clear']])) for z in gr]
    if min(meds[1:])<T.MIN_FIELD_NDVI: return i,'not green'
    w=np.zeros_like(A['clear'])
    for q in T._groups(T.weak_mask([A,B])):
        if len(q)>=T.MIN_SPOT_PIXELS:
            for r,c in q: w[r,c]=1
    low=C['ndvi']<meds[0]-T.WEAK_DROP; ok=C['clear']
    return i,dict(days=[z['day'] for z in gr],flag=int((w&ok).sum()),flag_low=int((w&ok&low).sum()),other=int((ok&~w).sum()),other_low=int((ok&~w&low).sum()))
with P(3) as p: out=list(p.map(radar if mode=='radar' else weak,range(n)))
json.dump(out,open(f'tr2_{mode}_{name}.json','w'))
for o in out:
    if mode=='weak': print(name,o)
    else:
        i,h,q,o2=o; near=[(r['vh'],r['vv'],z['ndvi']) for r in h for z in o2 if abs((D(r['date'])-D(z['date'])).days)<=3]
        mon=lambda L:len({z['date'] for z in L if '2026-07'<=z['date'][:7]<='2026-09'})
        print(name,i,'Jul-Sep radar',mon(h),'optical',mon(o2),'| guess',q,'| VH',[r['vh'] for r in h][::3],'| near pairs',len(near))
print(name,mode,round(time.time()-t0),'s')
