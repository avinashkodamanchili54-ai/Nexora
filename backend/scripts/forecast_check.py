import json,urllib.request,collections
G=lambda u: json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'curl/8'}),timeout=50))
P={'Guntur':(16.3,80.4),'Karnal':(29.7,77.0),'Bardhaman':(23.2,87.9),'Nagpur':(21.1,79.1)}
S,E='2026-06-01','2026-10-31'
def daily(t,v,f):
    d=collections.defaultdict(list)
    for a,b in zip(t,v):
        if b is not None: d[a[:10]].append(b)
    return {k:f(x) for k,x in d.items() if len(x)==24}
for n,(la,lo) in P.items():
    try:
        q=f'latitude={la}&longitude={lo}&start_date={S}&end_date={E}&timezone=Asia/Kolkata'
        v=[f'{x}_previous_day{k}' for x in('precipitation','temperature_2m') for k in(1,3,5)]
        h=G('https://previous-runs-api.open-meteo.com/v1/forecast?'+q+'&hourly='+','.join(v))['hourly']
        w=G(f'https://power.larc.nasa.gov/api/temporal/daily/point?parameters=PRECTOTCORR,T2M_MAX&community=AG&longitude={lo}&latitude={la}&start={S.replace("-","")}&end={E.replace("-","")}&format=JSON')['properties']['parameter']
        rain={f'{k[:4]}-{k[4:6]}-{k[6:]}':x for k,x in w['PRECTOTCORR'].items() if x>-900}; tm={f'{k[:4]}-{k[4:6]}-{k[6:]}':x for k,x in w['T2M_MAX'].items() if x>-900}
        for k in (1,3,5):
            f=daily(h['time'],h[f'precipitation_previous_day{k}'],sum); t=daily(h['time'],h[f'temperature_2m_previous_day{k}'],max)
            D=[d for d in f if d in rain]; hit=sum(f[d]>=10 and rain[d]>=10 for d in D); fa=sum(f[d]>=10>rain[d] for d in D); ms=sum(f[d]<10<=rain[d] for d in D)
            T=[abs(t[d]-tm[d]) for d in t if d in tm]
            print(n,f'{k}d ahead: days {len(D)}, >=10mm days caught {hit}/{hit+ms}, alerts right {hit}/{hit+fa}, max temp off by {sum(T)/max(1,len(T)):.1f}C')
    except Exception as e: print(n,'ERR',type(e).__name__,str(e)[:150])
r=G('https://api.open-meteo.com/v1/forecast?latitude=16.3&longitude=80.4&daily=et0_fao_evapotranspiration,precipitation_sum&hourly=soil_moisture_9_to_27cm&forecast_days=3&timezone=Asia/Kolkata'); print(r['daily'],r['hourly']['soil_moisture_9_to_27cm'][:3])
