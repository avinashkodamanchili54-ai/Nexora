import sys,json,csv,io,urllib.request,urllib.parse,time,re,collections,os;sys.dont_write_bytecode=True
from concurrent.futures import ThreadPoolExecutor as T
sys.path.insert(0,'/Users/bokkadhanaraju/Documents/Nexora/Nexora/backend/scripts')
import kcc_etl_and_rag as k
def get(p):
    q={'api-key':k.DEFAULT_API_KEY,**p}
    for i in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(k.KCC_RESOURCE_URL+'?'+urllib.parse.urlencode(q),headers={'User-Agent':'curl/8'}),timeout=90).read().decode('utf-8','replace')
        except Exception as e: err=e; time.sleep(4*(i+1))
    raise err
F=lambda s:{'filters[StateName]':s,'filters[Crop]':'Paddy (Dhan)','filters[QueryType]':'Plant Protection'}
BL=re.compile(r'blast|అగ్గి\s*తెగులు|குலை\s*நோய்|agg?i\s*teg',re.I)
if __name__=='__main__':
    if sys.argv[1]=='count':
        for s in ('ANDHRA PRADESH','TELANGANA','ODISHA','TAMILNADU'):
            print(s,json.loads(get({**F(s),'format':'json','limit':1}))['total'])
        t=time.time(); r=list(csv.DictReader(io.StringIO(get({**F('ODISHA'),'format':'csv','limit':5000,'offset':0})))); print('page',len(r),round(time.time()-t,1),'s')
        print(collections.Counter(x['QueryType'].strip() for x in r).most_common(4)); print(collections.Counter(x['QueryText'].strip().lower()[:45] for x in r).most_common(25)); print('blast',sum(bool(BL.search(x['QueryText'])) for x in r))
    else:
        s=sys.argv[1]; tot=json.loads(get({**F(s),'format':'json','limit':1}))['total']; P=int(sys.argv[2]); out='kcc_'+s.split()[0].lower()+'.csv'; bad=[]
        def page(o):
            try: return [(x['KCCCallID'],x['CreatedOn'][:10],x['DistrictName'].strip().upper(),int(bool(BL.search(x['QueryText']))),x['QueryType'].strip()) for x in csv.DictReader(io.StringIO(get({**F(s),'format':'csv','limit':P,'offset':o})))]
            except Exception as e: bad.append((o,type(e).__name__)); return []
        n=0
        with open(out,'w',newline='') as f, T(3) as p:
            w=csv.writer(f)
            for r in p.map(page,range(0,tot,P)): w.writerows(r); n+=len(r)
        print(s,'expected',tot,'got',n,'failed pages',bad)
