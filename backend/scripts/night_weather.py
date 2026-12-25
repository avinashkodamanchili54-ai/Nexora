import csv,collections,json,urllib.request,urllib.parse,sys,os,time
from concurrent.futures import ThreadPoolExecutor as T
G=lambda u,t=60: urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'curl/8'}),timeout=t).read().decode()
FULL={'odisha':'Odisha','telangana':'Telangana','andhra':'Andhra Pradesh','tamilnadu':'Tamil Nadu'}
ALT={'SONEPUR':'Subarnapur','BALASORE':'Baleshwar','KALAHANDI':'Bhawanipatna','WEST GODAVARI':'Eluru','EAST GODAVARI':'Kakinada','KRISHNA':'Machilipatnam','SPSR NELLORE':'Nellore','NELLORE':'Nellore','RANGAREDDY':'Shamshabad','WARANGAL RURAL':'Warangal','PRAKASAM':'Ongole','THIRUVARUR':'Tiruvarur','TIRUVANNAMALAI':'Tiruvannamalai','JAGITIAL':'Jagtial'}
P=json.load(open('places.json')) if os.path.exists('places.json') else {}
jobs=[]
for s in sys.argv[1:]:
    c=collections.Counter(r[2] for r in csv.reader(open(f'kcc_{s}.csv')) if r[1][:4]<'2026')
    k=0
    for d,n in c.most_common(20):
        if k==8: break
        key=f'{s}|{d}'
        if key not in P:
            q=ALT.get(d,d.title()); hit=[z for z in json.loads(G('https://geocoding-api.open-meteo.com/v1/search?'+urllib.parse.urlencode({'name':q,'count':20,'countryCode':'IN'}))).get('results',[]) if z.get('admin1')==FULL[s]]
            if not hit: print('no place',key); continue
            z=max(hit,key=lambda z:z.get('population',0)); P[key]=[z['latitude'],z['longitude'],z['name'],z.get('admin2')]
        k+=1; jobs.append(key); print(key,n,P[key])
json.dump(P,open('places.json','w'))
def one(a):
    key,y=a; f='pw/'+key.replace('|','_').replace(' ','-')+f'_{y}.csv'
    if os.path.exists(f): return
    la,lo=P[key][:2]
    for i in range(4):
        try:
            t=G(f'https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=T2M,RH2M&community=AG&longitude={lo:.2f}&latitude={la:.2f}&start={y}0101&end={y}1231&format=CSV&time-standard=LST',120)
            assert 'YEAR,MO' in t; open(f,'w').write(t[t.index('YEAR,MO'):]); return
        except Exception as e: time.sleep(5*(i+1)); er=e
    return (a,str(er)[:80])
t=time.time()
with T(4) as p: bad=[b for b in p.map(one,[(k,y) for k in jobs for y in range(2013,2026)]) if b]
print('weather files',len(os.listdir('pw')),'failed',bad[:5],len(bad),round(time.time()-t),'s')
