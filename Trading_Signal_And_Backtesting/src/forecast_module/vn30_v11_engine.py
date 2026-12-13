"""VN30 historical holdout research engine. Adapted causal V8/V9 components; no old weights."""
from pathlib import Path
import os, re, json, math, random, time, hashlib, copy, itertools, warnings, gc, shutil
import numpy as np, pandas as pd, torch, joblib, optuna
from torch import nn
from torch.nn import functional as NF
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from IPython.display import display
from urllib.parse import urlsplit
from datetime import datetime, timezone
import importlib.metadata as md
TZ='Asia/Ho_Chi_Minh'
EPOCH_UNIT='auto'
HORIZONS={'H05':1,'H30':6,'H60':12}
SESSIONS=[('09:15','11:30'),('13:00','14:30')]
MAX_UNEXPECTED_HISTORY_GAP_MIN=60
MAX_HISTORY_MISSING_BARS=10
PUBLISHED_LAG_MIN=2
PRICE_AUDIT=[]
SEED=2026
RF_FOLDS=3; RF_REPEATS=2; RF_BLOCK_BARS=12
MIN_FEATURE_COVERAGE=.05; MAX_RHO=.92
RF_MAX_TRAIN_ROWS=20000; RF_MAX_PERM_ROWS=1200
PROFILES={'compact':(6,8,1),'standard':(8,12,1),'expanded':(9,14,2)}
BASE_PARAMS={'lookback':48,'hidden_dim':64,'layers':2,'dropout':.1,'lr':.001,'weight_decay':1e-5,'batch_size':128,'spot_weight':.35,'direction_weight':0.}
CAPITAL=100_000_000.; MULTIPLIER=100_000.; TICK=.1
HNX_FEE=2700.; CLEAR_FEE=2550.; BROKER_FEE=2000.; FEE_VAT=.10
PIT_RATE=.001; VSDC_IM=.17; BROKER_MARGIN=.20; SLIPPAGE_TICKS=1
CONTRACT_CAP=1; MARGIN_ALLOCATION=.65; MONTHLY_COLLATERAL_FEE=100_000.
MAX_DD_PCT=20.; BALANCE_MIN_PCT=25.; BALANCE_MAX_PCT=40.; BALANCE_MAX_GAP_PP=15.
MIN_TRADES={'H05':(20,20,20),'H30':(12,12,12),'H60':(8,8,8)}
TAUS=np.array([5.,15.,30.,60.,120.]); NS_MIN=60_000_000_000
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def key(c): return re.sub('[^a-z0-9]','',str(c).lower())

def epoch_unit(x):
    if EPOCH_UNIT!='auto': return EPOCH_UNIT
    x=abs(float(x))
    return 'ns' if x>=1e17 else 'us' if x>=1e14 else 'ms' if x>=1e11 else 's'

def parse_time(v):
    try:
        if pd.isna(v): return pd.NaT
        if isinstance(v,(int,float,np.integer,np.floating)) or re.fullmatch(r'\d{10,19}(?:\.0+)?',str(v).strip()):
            x=int(v) if isinstance(v,(int,np.integer)) or str(v).strip().isdigit() else int(float(v))
            t=pd.to_datetime(x,unit=epoch_unit(x),utc=True)
        else:
            s=str(v).strip()
            if re.match(r'^\d{4}-\d{2}-\d{2}',s): t=pd.Timestamp(s)
            elif re.match(r'^\d{1,2}[/.-]\d{1,2}[/.-]\d{4}',s): t=pd.to_datetime(s,dayfirst=True,errors='raise')
            else: return pd.NaT
        return t.tz_convert(TZ).tz_localize(None) if t.tzinfo else t
    except Exception: return pd.NaT

def parse_series(s):
    s=pd.Series(s); text=s.astype('string').str.strip(); ok=text.notna()
    if not ok.any(): return pd.Series(pd.NaT,index=s.index,dtype='datetime64[ns]')
    if text[ok].str.match(r'^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$').all():
        try:
            z=pd.to_datetime(text,format='mixed',errors='coerce').astype('datetime64[ns]')
            if z[ok].notna().any(): return z
        except (TypeError,ValueError): pass
    if text[ok].str.fullmatch(r'\d{10,19}(?:\.0+)?').all():
        vals=pd.to_numeric(text,errors='coerce'); unit=epoch_unit(vals[ok].median())
        if EPOCH_UNIT!='auto' or vals[ok].map(epoch_unit).nunique()==1:
            return pd.to_datetime(vals,unit=unit,utc=True,errors='coerce').dt.tz_convert(TZ).dt.tz_localize(None).astype('datetime64[ns]')
    return s.map(parse_time).astype('datetime64[ns]')

def write_csv(df,p):
    tmp=Path(str(p)+'.tmp'); df.to_csv(tmp,index=False,encoding='utf-8-sig'); os.replace(tmp,p)

def load_ohlcv(paths,kind,convention):
    if convention not in ('bar_start','bar_close'): raise ValueError('Invalid bar convention')
    out=[]
    for p in paths:
        df=pd.read_csv(p,low_memory=False,encoding='utf-8-sig'); cols={key(c):c for c in df.columns}
        def choose(names,required=True):
            c=next((cols[key(n)] for n in names if key(n) in cols),None)
            if c is None and required: raise KeyError(f'{p}: missing {names}; actual={list(df)}')
            return c
        tc=choose(['timestamp','datetime','FDate','Date','bar_time','time']); ts=df[tc]
        if key(tc)=='date' and 'time' in cols and ts.astype(str).str.fullmatch(r'\d{4}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4}').all(): ts=ts.astype(str)+' '+df[cols['time']].astype(str)
        stamp=parse_series(ts)
        d=pd.DataFrame({'Bar_Start':stamp-pd.Timedelta(minutes=5) if convention=='bar_close' else stamp,'Source_Timestamp':stamp,'Source_File':str(p),'Source_Row':np.arange(len(df))})
        for n in ['Open','High','Low','Close','Volume']:
            aliases=[n,f'F1M_{n}',f'VN30F1M_{n}',f'VN30_{n}',f'Spot_{n}',f'{n}_price']+(['vol','total_volume'] if n=='Volume' else [])
            c=choose(aliases,required=n in ['Open','Close']); d[n]=pd.to_numeric(df[c],errors='coerce') if c else np.nan
        contract=choose(['contract','contract_code','F1M_Contract','symbol','ticker'],required=False)
        if kind=='futures': d['Contract']=df[contract].astype('string').str.strip().replace('',pd.NA) if contract else pd.Series(pd.NA,index=d.index,dtype='string')
        def audit(mask,action):
            if np.any(mask):
                a=d.loc[mask].copy(); a['kind']=kind; a['action']=action; PRICE_AUDIT.append(a)
        # No interpolation, no timestamp rounding, no invented entry/exit prices.
        badtime=stamp.isna()|d.Bar_Start.dt.second.ne(0)|d.Bar_Start.dt.microsecond.ne(0)|d.Bar_Start.dt.nanosecond.ne(0)|d.Bar_Start.dt.minute.mod(5).ne(0)
        badprice=~np.isfinite(d[['Open','Close']]).all(axis=1)|d[['Open','Close']].le(0).any(axis=1)
        drop=badtime|badprice; audit(drop,'quarantine_invalid_time_or_open_close'); d=d.loc[~drop].copy()
        if kind=='spot':
            # Observed DNSE ATC pattern: O=H=L, 14:45 label, C differs. Only reconstruct minimum bounds, never close or volume.
            h,l,o,c=(d[x] for x in ['High','Low','Open','Close'])
            geom=(h<np.maximum(o,c))|(l>np.minimum(o,c))|(h<l)
            atc=geom&d.Source_Timestamp.dt.hour.eq(14)&d.Source_Timestamp.dt.minute.eq(45)&np.isclose(h,o,rtol=0,atol=1e-8)&np.isclose(l,o,rtol=0,atol=1e-8)
            # Tiny floating/rounding inconsistencies only (0.01 index point).
            tiny=geom&np.isfinite(h)&np.isfinite(l)&(h>0)&(l>0)&(np.maximum(o,c)-h<=.01000001)&(l-np.minimum(o,c)<=.01000001)&(l-h<=.01000001)
            fix=atc|tiny; audit(fix,'normalize_atc_or_rounding_bounds')
            if fix.any():
                oc=d.loc[fix,['Open','High','Low','Close']].copy(); d.loc[fix,'High']=oc.max(axis=1); d.loc[fix,'Low']=oc.min(axis=1)
            invalid_bounds=(~np.isfinite(d.High))|(~np.isfinite(d.Low))|(d.High<=0)|(d.Low<=0)|(d.High<d[['Open','Close','Low']].max(axis=1))|(d.Low>d[['Open','Close','High']].min(axis=1))
            audit(invalid_bounds,'mask_unreliable_high_low_keep_open_close'); d.loc[invalid_bounds,['High','Low']]=np.nan
            invalid_vol=(~np.isfinite(d.Volume))|(d.Volume<0); audit(invalid_vol,'mask_invalid_volume'); d.loc[invalid_vol,'Volume']=np.nan
            print(f'{p.name}: ATC/rounding normalized={int(fix.sum())}, H/L masked={int(invalid_bounds.sum())}, volume masked={int(invalid_vol.sum())}')
        out.append(d); print(kind,p.name,'retained',len(d),'quarantined',int(drop.sum()),d.Bar_Start.min(),d.Bar_Start.max())
    if not out: raise ValueError(f'{kind}: no input file')
    d=pd.concat(out,ignore_index=True).sort_values(['Bar_Start','Source_File','Source_Row'],kind='stable')
    val_cols=['Open','Close','High','Low','Volume'] if kind=='spot' else ['Open','Close','Contract']
    dup=d[d.Bar_Start.duplicated(False)]
    if not dup.empty:
        # Same timestamp with mutually inconsistent values: exclude that timestamp only, not the whole dataset.
        conflicting=dup.groupby('Bar_Start')[val_cols].nunique(dropna=True).gt(1).any(axis=1)
        conflict=d.Bar_Start.isin(conflicting[conflicting].index)
        if conflict.any():
            a=d.loc[conflict].copy(); a['kind']=kind; a['action']='quarantine_conflicting_price_overlap'; PRICE_AUDIT.append(a); d=d.loc[~conflict].copy()
        # Compatible duplicates: choose a complete original row, no blending of separate price versions.
        d['_completeness']=d[val_cols].notna().sum(axis=1)
        d=d.sort_values(['Bar_Start','_completeness','Source_File','Source_Row'],kind='stable')
        d=d.drop_duplicates('Bar_Start',keep='last').drop(columns='_completeness')
        print(kind,'conflicting timestamps quarantined:',int(conflicting.sum()),'duplicate input rows:',len(dup))
    if d.empty: raise ValueError(f'{kind}: no usable price bars')
    return d.sort_values('Bar_Start').reset_index(drop=True)
def build_all_samples(spot,fut,lookback):
    n=len(spot); ts=spot.Bar_Start.to_numpy(dtype='datetime64[ns]'); days=spot.TradeDate.to_numpy(dtype='datetime64[ns]'); close=spot.Close.to_numpy(float)
    mins=(spot.Bar_Start.dt.hour*60+spot.Bar_Start.dt.minute).to_numpy()
    gap=np.diff(ts)/np.timedelta64(1,'m'); same=days[1:]==days[:-1]
    if n<lookback+max(HORIZONS.values()): raise ValueError('Not enough price rows for lookback and horizons')
    if (gap<=0).any(): raise ValueError('Spot timestamps must be sorted and unique')
    srcmin=(spot.Source_Timestamp.dt.hour*60+spot.Source_Timestamp.dt.minute).to_numpy() if "Source_Timestamp" in spot else mins
    prev,next_=srcmin[:-1],srcmin[1:]
    ato=same&(((prev==540)&(next_==555)&(gap==15))|((prev==545)&(next_==560)&(gap==15)))
    lunch=same&np.isin(prev,[685,690])&np.isin(next_,[780,785])&np.isin(gap,[90,95,100])
    atc=same&np.isin(prev,[865,870])&(next_==885)&np.isin(gap,[15,20])
    scheduled=(~same)|ato|lunch|atc|(gap==5)
    # Historical sequence = 200 observed bars. Allow small documented data gaps, not synthetic candles.
    unexpected=~scheduled
    missing=np.where(unexpected,np.maximum(0,gap//5-1),0).astype(np.int64)
    severe=unexpected&(gap>MAX_UNEXPECTED_HISTORY_GAP_MIN)
    missprefix=np.r_[0,np.cumsum(np.r_[0,missing],dtype=np.int64)]
    bad=np.r_[0,np.cumsum(np.r_[False,severe],dtype=np.int64)]
    gap_audit=pd.DataFrame({'Previous_Time':pd.to_datetime(ts[:-1]),'Next_Time':pd.to_datetime(ts[1:]),'Gap_Minutes':gap,'estimated_missing_bars':missing,'severe':severe})
    write_csv(gap_audit.loc[unexpected],ROOT_OUT/'unexpected_history_gaps.csv')
    print('History gaps: ATO',int(ato.sum()),'Lunch',int(lunch.sum()),'ATC',int(atc.sum()),'unexpected',int(unexpected.sum()),'severe',int(severe.sum()))
    # Require every intermediate target bar to be present and 5m contiguous.
    strictbad=np.r_[0,np.cumsum(np.r_[False,gap!=5])]
    pos=pd.DatetimeIndex(fut.Bar_Start).get_indexer(pd.DatetimeIndex(spot.Bar_Start))
    fc=fut.Contract.fillna('__UNKNOWN__').astype(str).to_numpy(); fchange=np.r_[0,np.cumsum(np.r_[False,fc[1:]!=fc[:-1]])]
    fop=fut.Open.to_numpy(float); fcl=fut.Close.to_numpy(float)
    out={}; sample_audit=[]
    def mm(x): return int(x[:2])*60+int(x[3:])
    for h,steps in HORIZONS.items():
        a=np.arange(lookback-1,n-steps,dtype=int); t=a+steps; s=a-lookback+1; e=a+1
        hist=((bad[a+1]-bad[s+1])==0)&((missprefix[a+1]-missprefix[s+1])<=MAX_HISTORY_MISSING_BARS)
        target=(days[a]==days[t])&((ts[t]-ts[a])/np.timedelta64(1,'m')==steps*5)&((strictbad[t+1]-strictbad[a+1])==0)
        initial=len(a)
        session=np.zeros(len(a),bool)
        for st,en in SESSIONS: session|=(mins[e]>=mm(st))&(mins[e]+steps*5<=mm(en))
        valid=hist&target&session
        rec=dict(horizon=h,initial=initial,history_ok=int(hist.sum()),target_session_ok=int(valid.sum()))
        a=a[valid]; t=a+steps; e=a+1
        pe,px=pos[e],pos[t]
        ok=(pe>=0)&(px>=0)&(px-pe==steps-1)
        a,t,e,pe,px=(x[ok] for x in (a,t,e,pe,px))
        rec['futures_aligned']=len(a)
        # Consecutive Futures bars span same elapsed time, with no contract switch.
        ok=(fchange[px+1]-fchange[pe+1])==0
        a,t,e,pe,px=(x[ok] for x in (a,t,e,pe,px))
        m=pd.DataFrame({'Anchor_Index':a,'Anchor_Date':pd.to_datetime(ts[a]),'Decision_Time':pd.to_datetime(ts[e]),'Target_Date':pd.to_datetime(ts[t])+pd.Timedelta(minutes=5),'Anchor_Close':close[a],'Target_Close':close[t],'F1M_Entry_Open':fop[pe],'F1M_Exit_Close':fcl[px],'Contract':fc[pe]})
        ref_pos=pos[a]
        ref=np.where(ref_pos>=0,fcl[np.maximum(ref_pos,0)],np.nan)
        m['F1M_Ref_Close']=ref
        # No contract switch from completed reference to actual entry if codes exist.
        good=(ref_pos>=0)&np.isfinite(ref)&(ref>0)&(fc[np.maximum(ref_pos,0)]==fc[pe])
        m=m.loc[good].reset_index(drop=True); a=a[good]
        m['Actual_Spot_Log_Return']=np.log(m.Target_Close/m.Anchor_Close)
        m['Actual_F1M_Log_Return']=np.log(m.F1M_Exit_Close/m.F1M_Entry_Open)
        if m.empty: raise ValueError(f'{h}: no aligned windows; inspect session and timestamps')
        assert (m.Target_Date-m.Decision_Time==pd.Timedelta(minutes=steps*5)).all()
        assert m.Decision_Time.equals(spot.Decision_Time.iloc[a].reset_index(drop=True))
        out[h]=m.reset_index(drop=True); rec['final_samples']=len(m); sample_audit.append(rec)
    write_csv(pd.DataFrame(sample_audit),ROOT_OUT/'sample_filtering_audit.csv'); display(pd.DataFrame(sample_audit))
    return out
EPS=1e-12

OLD_FEATURES=['RET_1','OPEN_GAP','BODY_PCT','RANGE_PCT','CLOSE_LOCATION','LOG_VOLUME','VOL_CHANGE','TOD_SIN','TOD_COS','DOW_SIN','DOW_COS','MKT_MOM_20D','MKT_VOL_20D','MKT_MA20_GAP','MKT_DD_60D','BB_pctB_20','Volume_Z_20','ROC_6','sentiment_surprise']

def safe_div(a,b): return a/b.replace(0,np.nan) if isinstance(b,pd.Series) else a/np.where(b==0,np.nan,b)

def build_market_features(p):
    f=pd.DataFrame(index=p.index); meta={}
    def add(n,x,g,formula,source='reconstructed candidate'):
        f[n]=x; meta[n]={'feature':n,'group':g,'formula':formula,'reference':source,'old_candidate':n in OLD_FEATURES}
    o,h,l,c,v=[p[k].astype(float) for k in ['Open','High','Low','Close','Volume']]; logc=np.log(c); r=logc.diff(); lv=np.log1p(v)
    tech='technical'; ctx='context'
    add('RET_1',r,tech,'log(C_t/C_t-1)')
    add('OPEN_GAP',np.log(o/c.shift()),tech,'log(O_t/C_t-1)')
    add('BODY_PCT',safe_div(c-o,o),tech,'(C-O)/O')
    add('RANGE_PCT',safe_div(h-l,o),tech,'(H-L)/O')
    add('CLOSE_LOCATION',safe_div(c-l,h-l),tech,'(C-L)/(H-L)')
    add('LOG_VOLUME',lv,tech,'log(1+V)')
    add('VOL_CHANGE',lv.diff(),tech,'log(1+V_t)-log(1+V_t-1)')
    tm=p.Decision_Time.dt.hour*60+p.Decision_Time.dt.minute; dow=p.Decision_Time.dt.dayofweek
    add('TOD_SIN',np.sin(2*np.pi*tm/1440),ctx,'sin(2π clock minutes/1440)')
    add('TOD_COS',np.cos(2*np.pi*tm/1440),ctx,'cos(2π clock minutes/1440)')
    add('DOW_SIN',np.sin(2*np.pi*dow/5),ctx,'sin(2π weekday/5)')
    add('DOW_COS',np.cos(2*np.pi*dow/5),ctx,'cos(2π weekday/5)')
    daily=p.groupby('TradeDate',sort=True).Close.last(); dc=np.log(daily); d_ret=dc.diff()
    daily_feat={'MKT_MOM_20D':dc.diff(20),'MKT_VOL_20D':d_ret.rolling(20).std(ddof=0),'MKT_MA20_GAP':daily/daily.rolling(20).mean()-1,'MKT_DD_60D':daily/daily.rolling(60).max()-1}
    forms={'MKT_MOM_20D':'log(Dclose/Dclose[-20]), shifted 1 day','MKT_VOL_20D':'std of daily log returns over 20d, shifted 1 day','MKT_MA20_GAP':'daily C/MA20-1, shifted 1 day','MKT_DD_60D':'daily C/rolling max60-1, shifted 1 day'}
    for name,x in daily_feat.items(): add(name,p.TradeDate.map(x.shift(1)),ctx,forms[name])
    prev=p.TradeDate.map(daily.shift(1))
    # 09:15–09:45 completed first 30 min, only available at/after its close.
    first=p[(p.Bar_Start.dt.hour*60+p.Bar_Start.dt.minute).eq(9*60+40)].groupby('TradeDate').Close.last()
    first_return=np.log(p.TradeDate.map(first)/prev).where(tm>=9*60+45)
    # Mask if any of the six first-30m bars missing.
    first_mask=(p.Bar_Start.dt.hour*60+p.Bar_Start.dt.minute).between(9*60+15,9*60+40)
    count=p[first_mask].groupby('TradeDate').size()
    add('MKT_OPEN30',first_return.where(p.TradeDate.map(count).eq(6)),ctx,'log(first 30m close/previous day close), visible >=09:45','Gao et al. (2018), adapted')
    add('MKT_INTRADAY_RET',np.log(c/prev),ctx,'log(current C/prior day close)','Gao et al. (2018), adapted')
    for n in [3,6,12,24]:
        add(f'ROC_{n}',c/c.shift(n)-1,tech,f'C/C[-{n}]-1','Gu et al. (2020); momentum family')
        add(f'RV_{n}',r.rolling(n).std(ddof=0),tech,f'std(log returns,{n} bars)','volatility family')
    for n in [10,20,60]:
        ma=c.rolling(n).mean(); sd=c.rolling(n).std(ddof=0)
        add(f'MA_GAP_{n}',c/ma-1,tech,f'C/SMA{n}-1','Brock et al. (1992), adapted')
        add(f'BB_pctB_{n}',safe_div(c-(ma-2*sd),4*sd),tech,f'(C-(SMA{n}-2σ))/(4σ)','Bollinger %B candidate')
        add(f'BB_WIDTH_{n}',safe_div(4*sd,ma),tech,f'4σ/SMA{n}','volatility family')
        hi=h.shift(1).rolling(n).max(); lo=l.shift(1).rolling(n).min()
        add(f'CHANNEL_{n}',safe_div(c-lo,hi-lo),tech,f'(C-prior min L{n})/(prior max H{n}-prior min L{n})','Brock et al. (1992), adapted')
        add(f'Volume_Z_{n}',safe_div(v-v.rolling(n).mean(),v.rolling(n).std(ddof=0)),tech,f'(V-mean(V,{n}))/std(V,{n})','liquidity/activity proxy')
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    add('ATR_PCT_14',tr.rolling(14).mean()/c,tech,'mean(true range,14)/C')
    gk=(.5*np.log(h/l)**2-(2*np.log(2)-1)*np.log(c/o)**2).clip(lower=0)
    for n in [12,24]: add(f'GK_VOL_{n}',np.sqrt(gk.rolling(n).mean()),tech,f'sqrt(mean(GK OHLC variance,{n}))','Garman & Klass (1980), adapted')
    diff=c.diff(); gain=diff.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); loss=(-diff.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    add('RSI_14',100*safe_div(gain,gain+loss),tech,'100*Wilder gain/(gain+loss)')
    macd=c.ewm(span=12,adjust=False,min_periods=12).mean()-c.ewm(span=26,adjust=False,min_periods=26).mean()
    add('MACD_PCT',macd/c,tech,'(EMA12-EMA26)/C')
    add('MACD_HIST_PCT',(macd-macd.ewm(span=9,adjust=False,min_periods=9).mean())/c,tech,'MACD histogram/C')
    vol_ratio=safe_div(v,v.shift(1).rolling(20).median())
    add('REL_VOLUME_20',vol_ratio,tech,'V/median(previous 20 V)','Gu et al. (2020), activity proxy')
    add('IMPACT_PROXY_20',safe_div(r.abs(),vol_ratio).rolling(20).mean(),tech,'mean(|return|/relative volume,20); not true Amihud','Amihud (2002), inspired proxy only')
    slot=p.Bar_Start.dt.hour*60+p.Bar_Start.dt.minute
    slot_mu=lv.groupby(slot).transform(lambda s:s.shift().rolling(20,min_periods=10).mean())
    slot_sd=lv.groupby(slot).transform(lambda s:s.shift().rolling(20,min_periods=10).std(ddof=0))
    add('SLOT_VOLUME_Z',safe_div(lv-slot_mu,slot_sd),tech,'same time slot log-volume z vs prior 20 observations','intraday seasonality proxy')
    return f.replace([np.inf,-np.inf],np.nan),meta

def add_extended_features(p, q, f, spec):
    def add(name, x, group, formula, ref):
        f[name] = pd.Series(x,index=p.index).replace([np.inf,-np.inf],np.nan)
        spec[name] = dict(feature=name,group=group,formula=formula,reference=ref,old_candidate=name in OLD_FEATURES)
    c,o,h,l,v=(p[k].astype(float) for k in ['Close','Open','High','Low','Volume'])
    r=np.log(c).diff(); logc=np.log(c)
    momref='Gu, Kelly & Xiu (2020), RFS; intraday adaptation'
    volref='Garman & Klass (1980), Journal of Business; OHLC volatility family'
    trendref='Brock, Lakonishok & LeBaron (1992), Journal of Finance; intraday adaptation'
    add('ROC_2',logc.diff(2),'technical','log(C/C[-2])',momref)
    add('ROC_ACCEL_3',logc.diff(3).diff(3),'technical','change of 3-bar log momentum',momref)
    add('REVERSAL_Z_12',safe_div(r,r.shift(1).rolling(12).std(ddof=0)),'technical','last log return / past 12-bar volatility',momref)
    add('PARKINSON_VOL_12',np.sqrt((np.log(h/l)**2).rolling(12).mean()/(4*np.log(2))),'technical','sqrt(mean(log(H/L)^2)/(4 log(2)))','Parkinson (1980), Journal of Business; intraday adaptation')
    add('RV_RATIO_6_48',safe_div(r.rolling(6).std(ddof=0),r.rolling(48).std(ddof=0)),'technical','6/48-bar realized-volatility ratio',volref)
    add('EFFICIENCY_12',safe_div(logc.diff(12).abs(),r.abs().rolling(12).sum()),'technical','absolute 12-bar net move / sum absolute returns',trendref)
    add('WICK_IMBALANCE',safe_div((np.minimum(o,c)-l)-(h-np.maximum(o,c)),h-l),'technical','(lower wick - upper wick)/(H-L); candle proxy',momref)
    add('SIGNED_VOLUME_12',safe_div((np.sign(r)*v).rolling(12).sum(),v.rolling(12).sum()),'technical','sum(sign(close return)*volume)/sum(volume); not order flow',momref)
    add('VOLUME_PRICE_CORR_24',r.rolling(24).corr(np.log1p(v).diff()),'technical','rolling correlation of returns and log-volume change',momref)
    add('RS_VOL_12',np.sqrt((np.log(h/c)*np.log(h/o)+np.log(l/c)*np.log(l/o)).clip(lower=0).rolling(12).mean()),'technical','Rogers-Satchell OHLC volatility','Rogers & Satchell (1991), Annals of Applied Probability; adapted')
    # Futures features available at the SAME completed bar timestamp as Spot, not the next execution bar.
    # Exact matching only. Roll-sensitive differencing uses observed same-day contiguous bars and same contract.
    qq=q.set_index('Bar_Start').reindex(pd.DatetimeIndex(p.Bar_Start)).reset_index(drop=True)
    fc=qq.Close.where(qq.Close>0); fo=qq.Open.where(qq.Open>0); fh=qq.High.where(qq.High>0); fl=qq.Low.where(qq.Low>0); fv=qq.Volume.where(qq.Volume>=0)
    good=(fh>=pd.concat([fo,fc,fl],axis=1).max(axis=1))&(fl<=pd.concat([fo,fc,fh],axis=1).min(axis=1)); fh=fh.where(good); fl=fl.where(good)
    con=qq.Contract.fillna('__UNKNOWN__').astype(str); continuity=p.Bar_Start.diff().eq(pd.Timedelta(minutes=5)) & con.eq(con.shift()) & fc.notna() & fc.shift().notna()
    segment=(~continuity).cumsum()
    fr=np.log(fc).groupby(segment).diff(); basis=np.log(fc/c)
    add('FUT_RET_1',fr,'technical','log(Fclose/Fclose[-1]), same contiguous contract segment',momref)
    add('FUT_ROC_3',np.log(fc).groupby(segment).diff(3),'technical','log(Fclose/Fclose[-3]), same segment',momref)
    add('FUT_OC_RET',np.log(fc/fo),'technical','log(completed Futures C/O)',momref)
    add('FUT_CLOSE_LOCATION',safe_div(fc-fl,fh-fl),'technical','(Fclose-Flow)/(Fhigh-Flow), valid bounds only',momref)
    add('FUT_REL_VOLUME_20',safe_div(fv,fv.shift(1).rolling(20).median()),'technical','Fvolume / median of preceding 20 observations',momref)
    add('FUT_RV_12',fr.rolling(12,min_periods=6).std(ddof=0),'technical','12-bar completed Futures return volatility',volref)
    add('BASIS_PCT',basis,'context','log(completed Futures C / Spot C)','Futures-Spot relative pricing; proposed candidate')
    add('BASIS_CHANGE',basis.groupby(segment).diff(),'technical','change in log basis within contiguous segment','Futures-Spot relative pricing; proposed candidate')
    add('BASIS_Z_20',safe_div(basis-basis.rolling(20).mean(),basis.rolling(20).std(ddof=0)),'context','20 observed-bar log-basis z-score; front-month proxy','Futures-Spot relative pricing; proposed candidate')
    add('SPOT_FUT_RETURN_GAP',fr-r,'technical','completed same-bar Futures minus Spot return','Futures-Spot relative pricing; proposed candidate')
    # Mark source boundary uncertainties in reports rather than create synthetic prices.
    print('Completed futures history aligned:',int(fc.notna().sum()),'/',len(fc))
    return f,spec

VN_REF='Truong (2023), Journal of Economics-Law and Banking, doi:10.59276/TCKHDT.2023.05.2537'

ICHI_REF='Che-Ngoc et al. (2023), Computational Economics, doi:10.1007/s10614-022-10319-6'

VN_LSTM_REF='Phuoc et al. (2024), HSS Communications, doi:10.1057/s41599-024-02807-x'

def add_classical_indicators(p,f,spec):
    h,l,c,v=(p[x].astype(float) for x in ['High','Low','Close','Volume'])
    def add(n,x,formula,ref):
        f[n]=x.replace([np.inf,-np.inf],np.nan)
        spec[n]=dict(feature=n,group='technical',formula=formula,reference=ref,old_candidate=False)
    mid=lambda n:(h.rolling(n).max()+l.rolling(n).min())/2
    tenkan,kijun=mid(9),mid(26)
    span_a=(tenkan+kijun)/2; span_b=mid(52)
    # Cloud displayed at t was computed 26 OBSERVED bars earlier. No future shift.
    ca,cb=span_a.shift(26),span_b.shift(26)
    add('ICHI_TK_SPREAD',(tenkan-kijun)/c,'(Tenkan9-Kijun26)/C',ICHI_REF)
    add('ICHI_KIJUN_GAP',c/kijun-1,'C/Kijun26-1',ICHI_REF)
    add('ICHI_CLOUD_GAP',c/((ca+cb)/2)-1,'C / mean(SpanA[t-26],SpanB[t-26]) - 1',ICHI_REF)
    add('ICHI_CLOUD_WIDTH',(ca-cb)/c,'(SpanA[t-26]-SpanB[t-26])/C',ICHI_REF)
    lo=l.rolling(14).min(); hi=h.rolling(14).max()
    k=100*safe_div(c-lo,hi-lo)
    add('STOCH_K_14',k,'100*(C-LL14)/(HH14-LL14)',VN_REF)
    add('STOCH_D_3',k.rolling(3).mean(),'SMA3(StochK14)',VN_REF)
    up=h.diff(); dn=-l.diff(); plus=up.where((up>dn)&(up>0),0).where(up.notna()&dn.notna()); minus=dn.where((dn>up)&(dn>0),0).where(up.notna()&dn.notna())
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    pdi=100*safe_div(plus.ewm(alpha=1/14,adjust=False,min_periods=14).mean(),atr)
    mdi=100*safe_div(minus.ewm(alpha=1/14,adjust=False,min_periods=14).mean(),atr)
    dx=100*safe_div((pdi-mdi).abs(),pdi+mdi)
    add('ADX_14',dx.ewm(alpha=1/14,adjust=False,min_periods=14).mean(),'Wilder EWM14 of DX14',VN_REF)
    add('DI_SPREAD_14',(pdi-mdi)/100,'(+DI14 - -DI14)/100',VN_REF)
    add('OBV_FLOW_20',safe_div((np.sign(c.diff())*v).rolling(20).sum(),v.rolling(20).sum()),'20-bar signed OBV change / total volume',VN_LSTM_REF+'; OBV-style extension')
    add('EMA_GAP_20',c/c.ewm(span=20,adjust=False,min_periods=20).mean()-1,'C/EMA20-1',VN_LSTM_REF)
    return f,spec
def aggregate_sentiment(news, decision_times, availability='available_at_model_compatible'):
    req={availability,'finta_sentiment_score','published_at'}
    if not req.issubset(news): raise KeyError(req-set(news))
    a=news.dropna(subset=[availability,'finta_sentiment_score']).copy().sort_values(availability)
    times=pd.to_datetime(a[availability]).to_numpy(dtype='datetime64[ns]').astype('int64')
    pub=pd.to_datetime(a.published_at).to_numpy(dtype='datetime64[ns]')
    score=a.finta_sentiment_score.to_numpy(float)
    unc=pd.to_numeric(a.get('finta_p_uncertainty',pd.Series(np.nan,index=a.index)),errors='coerce').to_numpy(float)
    valid=np.isfinite(score); times,pub,score,unc=times[valid],pub[valid],score[valid],unc[valid]
    dt=pd.DatetimeIndex(pd.to_datetime(decision_times)).sort_values().unique()
    if dt.hasnans or dt.tz is not None: raise ValueError('Decision_Time must be valid timezone-naive VN local time.')
    ns=dt.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    i0=np.searchsorted(times,ns-480*NS_MIN,side='left'); i1=np.searchsorted(times,ns-240*NS_MIN,side='left'); i2=np.searchsorted(times,ns,side='left')
    n=len(dt); out=np.full((n,5),np.nan); latest_pub=np.full(n,np.datetime64('NaT'),dtype='datetime64[ns]'); latest_av=latest_pub.copy()
    def direction(l,r,ref):
        if l==r: return (np.nan,np.nan,np.nan)
        age=(ref-times[l:r])/NS_MIN
        w=np.exp(-age[:,None]/TAUS).mean(axis=1)
        s=score[l:r]; u=unc[l:r]; ok=np.isfinite(u)
        return (float(np.dot(w,s)/w.sum()),float(np.dot(w,np.abs(s))/w.sum()),float(np.dot(w[ok],u[ok])/w[ok].sum()) if ok.any() else np.nan)
    for k,t in enumerate(ns):
        c,amp,u=direction(i1[k],i2[k],t); p,_,_=direction(i0[k],i1[k],t-240*NS_MIN)
        out[k]=[c,p,c-p,amp,u]
        if i2[k]>i0[k]:
            latest_pub[k]=pub[i0[k]:i2[k]].max(); latest_av[k]=np.datetime64(int(times[i2[k]-1]),'ns')
    result=pd.DataFrame(out,columns=['sentiment_direction_current_4h','sentiment_direction_previous_4h','sentiment_surprise','sentiment_intensity_4h','sentiment_uncertainty_4h'])
    result.insert(0,'Decision_Time',dt)
    result['sentiment_news_count_4h']=i2-i1; result['news_count_current_4h']=i2-i1; result['news_count_previous_4h']=i1-i0
    result['sentiment_count_surprise']=np.log1p(i2-i1)-np.log1p(i1-i0)
    result['latest_news_published_at']=latest_pub; result['latest_news_available_at']=latest_av
    valid=result.latest_news_available_at.notna()
    assert (result.loc[valid,'latest_news_available_at']<result.loc[valid,'Decision_Time']).all()
    return result

def test_sentiment():
    t=pd.Timestamp('2026-06-01 12:00'); tt=[t-pd.Timedelta(hours=8),t-pd.Timedelta(hours=4),t]
    a=pd.DataFrame({'published_at':tt,'available_at_model_compatible':tt,'finta_sentiment_score':[-.2,.6,1.]})
    z=aggregate_sentiment(a,[t]).iloc[0]
    assert np.isclose(z.sentiment_surprise,.8) and z.news_count_current_4h==1 and z.news_count_previous_4h==1
    assert z.latest_news_available_at==tt[1]
    assert np.isnan(aggregate_sentiment(a.iloc[[1]],[t]).iloc[0].sentiment_surprise)
    # Compare against direct arithmetic with differing ages, not just single items.
    ds=[t-pd.Timedelta(minutes=m) for m in (5,50,100,250,320,460,0)]
    a=pd.DataFrame({'published_at':ds,'available_at_model_compatible':ds,'finta_sentiment_score':[.3,-.1,.8,.4,.2,-.7,1.]})
    w=lambda x:np.exp(-np.array(x)[:,None]/TAUS).mean(1)
    expected=np.average([.3,-.1,.8],weights=w([5,50,100]))-np.average([.4,.2,-.7],weights=w([10,80,220]))
    assert np.isclose(aggregate_sentiment(a,[t]).sentiment_surprise.iloc[0],expected,atol=1e-12)

def canon_url(v):
    if pd.isna(v) or not str(v).strip(): return ''
    v=str(v).strip()
    if v.startswith('//'): v='https:'+v
    if '://' not in v: v='https://'+v
    try:
        u=urlsplit(v); host=(u.hostname or '').lower(); path=u.path.rstrip('/')
        if not host or not path: return ''
        if host in ('cafef.vn','www.cafef.vn','m.cafef.vn'):
            m=re.search(r'-(\d{15,19})\.chn$',path,re.I)
            return 'cafef-story:'+m.group(1) if m else 'url:cafef.vn'+path
        return 'url:'+host+path+('?' +u.query if u.query else '')
    except ValueError: return ''

def weighted_direction(news_frame, decisions, hours, tau):
    a=news_frame.sort_values('available_at_model_compatible')
    times=a.available_at_model_compatible.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    scores=a.finta_sentiment_score.to_numpy(float)
    ts=pd.DatetimeIndex(decisions).to_numpy(dtype='datetime64[ns]').astype(np.int64)
    lo=np.searchsorted(times,ts-int(hours*60*NS_MIN),side='left')
    hi=np.searchsorted(times,ts,side='left'); result=np.full(len(ts),np.nan)
    for j in np.flatnonzero(hi>lo):
        age=(ts[j]-times[lo[j]:hi[j]])/NS_MIN
        w=np.exp(-age/tau); result[j]=np.average(scores[lo[j]:hi[j]],weights=w)
    return result
def feature_selection(h,meta,split,out):
    m=meta.iloc[split['Train']].reset_index(drop=True)
    x=F.iloc[m.Anchor_Index.to_numpy(int)].reset_index(drop=True)
    y=m[['Actual_Spot_Log_Return','Actual_F1M_Log_Return']].to_numpy(float)*1e4
    cov=x.notna().mean(); distinct=x.nunique(dropna=True); count=x.notna().sum()
    cols=[c for c in F if distinct[c]>1 and (cov[c]>=MIN_FEATURE_COVERAGE or (c in SENT_NAMES and count[c]>=20))]
    groups={g:[c for c in cols if FEATURE_SPEC[c]['group']==g] for g in ['context','technical','sentiment']}
    if len(groups['context'])<6: raise ValueError(f'{h}: fewer than 6 usable context features. Inspect OHLCV and feature_candidates.csv.')
    if not set(SCORE_SENTIMENT)&set(cols): raise ValueError(f'{h}: no varying observed FiNTA score feature in Train. Check News Master and timestamp; cannot satisfy mandatory sentiment without inventing data.')
    xx=x[cols].to_numpy(float); days=pd.DatetimeIndex(m.Decision_Time.dt.normalize().unique()).sort_values()
    chunks=np.array_split(days,RF_FOLDS+1)
    if any(len(c)<3 for c in chunks): raise ValueError(f'{h}: not enough days for temporal folds')
    imp_rows=[]; rng=np.random.default_rng(SEED+HORIZONS[h]); w=np.array([.35,.65])
    for fold in range(1,RF_FOLDS+1):
        lo=pd.Timestamp(chunks[fold][0]); hi=pd.Timestamp(chunks[fold][-1])+pd.Timedelta(days=1)
        tr=np.flatnonzero(m.Target_Date<lo); va=np.flatnonzero((m.Decision_Time>=lo)&(m.Target_Date<hi))
        if len(tr)<20 or len(va)<10: raise ValueError(f'{h}: RF fold {fold} insufficient')
        assert m.Target_Date.iloc[tr].max()<m.Decision_Time.iloc[va].min()
        if RF_MAX_TRAIN_ROWS and len(tr)>RF_MAX_TRAIN_ROWS:
            # evenly-spaced training rows, no samples from later folds
            tr=tr[np.linspace(0,len(tr)-1,RF_MAX_TRAIN_ROWS,dtype=int)]
        im=SimpleImputer(strategy='median',keep_empty_features=True).fit(xx[tr])
        if RF_MAX_PERM_ROWS and len(va)>RF_MAX_PERM_ROWS:
            blocks=[va[i:i+RF_BLOCK_BARS] for i in range(0,len(va),RF_BLOCK_BARS)]
            take=np.unique(np.linspace(0,len(blocks)-1,max(1,RF_MAX_PERM_ROWS//RF_BLOCK_BARS),dtype=int))
            va=np.concatenate([blocks[i] for i in take])
        train=im.transform(xx[tr]); val=im.transform(xx[va]); ys=y[tr]; yy=y[va]
        scale=np.maximum(ys.std(0),1e-6)
        rf=RandomForestRegressor(n_estimators=RF_TREES,max_depth=9,min_samples_leaf=16,max_features=.75,n_jobs=min(4,os.cpu_count() or 1),random_state=SEED+fold)
        rf.fit(train,ys/scale)
        def metric(v): return float(np.mean(np.abs(yy-rf.predict(v)*scale),axis=0)@w)
        base=metric(val); blocks=[np.arange(i,min(i+RF_BLOCK_BARS,len(val))) for i in range(0,len(val),RF_BLOCK_BARS)]
        perms=[np.concatenate([blocks[i] for i in rng.permutation(len(blocks))]) for _ in range(RF_REPEATS)]
        for j,c in enumerate(cols):
            v=val.copy(); gains=[]
            for perm in perms:
                v[:,j]=val[perm,j]; gains.append(metric(v)-base)
            imp_rows.append(dict(fold=fold,feature=c,delta_mae_bps=float(np.mean(gains)),base_mae_bps=base,train_rows=len(tr),permutation_rows=len(va)))
        print(h,'RF fold',fold,'baseline weighted MAE bps',round(base,4))
    long=pd.DataFrame(imp_rows); write_csv(long,out/'rf_fold_importance.csv')
    rank=long.groupby('feature').delta_mae_bps.agg(median_gain='median',mean_gain='mean',positive_folds=lambda z:int((z>0).sum())).reset_index()
    rank['group']=rank.feature.map(lambda c:FEATURE_SPEC[c]['group']); rank['coverage']=rank.feature.map(cov)
    rank['stable']=(rank.median_gain>0)&(rank.positive_folds>=math.ceil(2*RF_FOLDS/3))
    rank=rank.sort_values(['stable','median_gain','mean_gain','feature'],ascending=[False,False,False,True]).reset_index(drop=True)
    write_csv(rank,out/'rf_stability_rank.csv'); display(rank.head(12))
    corr=x[cols].corr(method='spearman',min_periods=20).abs(); stable=dict(zip(rank.feature,rank.stable))
    order=rank.feature.tolist()
    def best_of(names):
        z=[c for c in order if c in names]
        if not z: raise ValueError(f'{h}: required indicator family absent: {names}')
        return z[0]
    profiles={}; decisions=[]
    for name,(nc,nt,ns) in PROFILES.items():
        chosen=[]; why={}
        def add(c,reason):
            if c not in chosen: chosen.append(c); why[c]=reason
        def n_group(g): return sum(FEATURE_SPEC[c]['group']==g for c in chosen)
        def redundant(c):
            return any(pd.notna(corr.loc[c,k]) and corr.loc[c,k]>=MAX_RHO for k in chosen)
        # Must retain RSI, one MACD and one Ichimoku feature in every profile.
        for fam,names in [('RSI',['RSI_14']),('MACD',['MACD_PCT','MACD_HIST_PCT']),('Ichimoku',[c for c in cols if c.startswith('ICHI_')])]:
            c=best_of(names); add(c,f'core {fam}; '+('stable positive' if stable[c] else 'required even though RF not stable positive'))
        c=best_of(SCORE_SENTIMENT); add(c,'mandatory observed FiNTA feature; '+('stable positive' if stable[c] else 'best available Train rank, NOT proven useful'))
        # Context exact target quota 6/8/9, technical cap, sentiment cap.
        # Fill context first with stable nonredundant features; quota fallback is explicit.
        for c in order:
            if FEATURE_SPEC[c]['group']=='context' and n_group('context')<nc and stable[c] and not redundant(c): add(c,'stable RF context')
        for c in order:
            if FEATURE_SPEC[c]['group']=='context' and n_group('context')<nc and c not in chosen and not redundant(c): add(c,'context quota fallback; check importance')
        for c in order:
            if FEATURE_SPEC[c]['group']=='context' and n_group('context')<nc and c not in chosen: add(c,'context quota fallback; correlated or unstable')
        if not 6<=n_group('context')<=9: raise ValueError(f'{h}: context quota impossible')
        for c in order:
            g=FEATURE_SPEC[c]['group']; cap={'technical':nt,'sentiment':ns}.get(g,0)
            if g in ('technical','sentiment') and stable[c] and n_group(g)<cap and c not in chosen and not redundant(c): add(c,'stable positive RF; redundancy filtered')
        ff=[c for c in F.columns if c in chosen]
        assert any(c in SCORE_SENTIMENT for c in ff) and 'RSI_14' in ff and any(c.startswith('ICHI_') for c in ff) and any(c.startswith('MACD_') for c in ff)
        profiles[name]=ff
        for j,c in enumerate(ff): decisions.append(dict(profile=name,order=j+1,**FEATURE_SPEC[c],selection_reason=why[c],rf_stable=bool(stable[c]),rf_median_gain=float(rank.set_index('feature').loc[c,'median_gain'])))
        print(h,name,'context',n_group('context'),'technical',n_group('technical'),'sentiment',n_group('sentiment'),ff)
    write_csv(pd.DataFrame(decisions),out/'feature_profiles.csv')
    # Collapsed profiles do not waste separate configurations.
    unique={}; seen=set()
    for k,v in profiles.items():
        if tuple(v) not in seen: unique[k]=v; seen.add(tuple(v))
    return unique,rank,pd.DataFrame(decisions)

import torch
from torch import nn
class BiLSTM(nn.Module):
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4):
        super().__init__()
        self.rnn=nn.LSTM(n_features,hidden_dim,num_layers=layers,dropout=dropout if layers>1 else 0.,batch_first=True,bidirectional=True)
        self.norm=nn.LayerNorm(2*hidden_dim)
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(2*hidden_dim,hidden_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,output_dim))
    def forward(self,x):
        _,(h,_)=self.rnn(x)
        return self.head(self.norm(torch.cat((h[-2],h[-1]),dim=-1)))

class Transformer(nn.Module):
    # Temporal-token Transformer encoder, not iTransformer or TFT. All tokens are historical.
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4):
        super().__init__()
        self.emb=nn.Linear(n_features,hidden_dim)
        self.pos=nn.Parameter(torch.randn(1,lookback,hidden_dim)*.02)
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,hidden_dim*2,dropout,batch_first=True,norm_first=True,activation='gelu')
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(hidden_dim)
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(2*hidden_dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,output_dim))
    def forward(self,x):
        z=self.norm(self.encoder(self.emb(x)+self.pos[:,:x.shape[1]]))
        return self.head(torch.cat((z[:,-1],z.mean(1)),dim=-1))

class PatchTST(nn.Module):
    # PatchTST-inspired shared channel-independent encoder; joint readout across features.
    # Not an exact replication of the official long-term benchmark architecture.
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4):
        super().__init__(); self.patch=patch; self.stride=stride
        self.npatch=1+(lookback-patch)//stride
        if self.npatch<1: raise ValueError('Patch must fit lookback')
        self.embed=nn.Linear(patch,hidden_dim); self.pos=nn.Parameter(torch.randn(1,self.npatch,hidden_dim)*.02)
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,hidden_dim*2,dropout,batch_first=True,norm_first=True,activation='gelu')
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False); self.norm=nn.LayerNorm(hidden_dim)
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(n_features*hidden_dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,output_dim))
    def forward(self,x):
        b,l,f=x.shape; keep=self.patch+(self.npatch-1)*self.stride
        p=x[:,-keep:,:].transpose(1,2).unfold(-1,self.patch,self.stride).contiguous().reshape(b*f,self.npatch,self.patch)
        z=self.norm(self.encoder(self.embed(p)+self.pos))
        return self.head(z[:,-1,:].reshape(b,-1))
# Four default families + two optional families. BiLSTM is byte-for-byte V8 architecture.
class ConvGRU(nn.Module):
    """Custom causal dilated convolution + GRU + gated temporal pooling, not a published replication."""
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4,kernel=3):
        super().__init__(); self.embed=nn.Linear(n_features,hidden_dim); self.blocks=nn.ModuleList()
        for i in range(layers):
            d=2**i; self.blocks.append(nn.Sequential(nn.Conv1d(hidden_dim,hidden_dim,kernel,dilation=d,padding=d*(kernel-1)),nn.GELU(),nn.Dropout(dropout)))
        self.gru=nn.GRU(hidden_dim,hidden_dim,batch_first=True); self.att=nn.Linear(hidden_dim,1)
        self.head=nn.Sequential(nn.LayerNorm(hidden_dim*2),nn.Linear(hidden_dim*2,hidden_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,output_dim))
    def forward(self,x):
        z=self.embed(x).transpose(1,2); n=z.shape[-1]
        for block in self.blocks: z=z+block(z)[...,:n]
        q,_=self.gru(z.transpose(1,2)); a=torch.softmax(self.att(q),dim=1)
        return self.head(torch.cat([q[:,-1],(q*a).sum(1)],dim=-1))

class iTransformer(nn.Module):
    """iTransformer-inspired: feature tokens, attention across variates, joint readout."""
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4,kernel=3):
        super().__init__(); self.embed=nn.Linear(lookback,hidden_dim); self.var=nn.Parameter(torch.randn(1,n_features,hidden_dim)*.02)
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,hidden_dim*2,dropout,batch_first=True,norm_first=True,activation='gelu')
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(n_features*hidden_dim),nn.Linear(n_features*hidden_dim,hidden_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,output_dim))
    def forward(self,x): return self.head(self.encoder(self.embed(x.transpose(1,2))+self.var).flatten(1))

class TiDE(nn.Module):
    """TiDE-inspired residual dense encoder with linear skip; no future covariates."""
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4,kernel=3):
        super().__init__(); self.temporal=nn.Linear(lookback,hidden_dim); self.inp=nn.Linear(n_features*hidden_dim,hidden_dim)
        self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden_dim),nn.Linear(hidden_dim,hidden_dim*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim*2,hidden_dim)) for _ in range(layers)])
        self.head=nn.Sequential(nn.LayerNorm(hidden_dim),nn.Linear(hidden_dim,output_dim)); self.skip=nn.Linear(n_features*lookback,output_dim)
    def forward(self,x):
        z=self.inp(self.temporal(x.transpose(1,2)).flatten(1))
        for block in self.blocks: z=z+block(z)
        return self.head(z)+self.skip(x.flatten(1))

CLASSES={c.__name__:c for c in (BiLSTM,ConvGRU,iTransformer,TiDE,Transformer,PatchTST)}

FEE_PER_SIDE=(HNX_FEE+CLEAR_FEE+BROKER_FEE)*(1+FEE_VAT)

COST_CONFIG=dict(capital=CAPITAL,multiplier=MULTIPLIER,tick=TICK,hnx_fee=HNX_FEE,clearing_fee=CLEAR_FEE,broker_fee=BROKER_FEE,fee_vat=FEE_VAT,pit_rate=PIT_RATE,vsdc_im=VSDC_IM,broker_margin=BROKER_MARGIN,slippage_ticks=SLIPPAGE_TICKS,contract_cap=CONTRACT_CAP,margin_allocation=MARGIN_ALLOCATION,monthly_collateral_fee=MONTHLY_COLLATERAL_FEE)

FLAT_POLICY=dict(name='HOLD_only',kind='flat',family='hold')

def policies(dcal):
    out=[]
    # All quantiles estimated from Cal slots only. Strict threshold; ties can change ratios.
    for score,values in [('spot',dcal.ss),('f1m',dcal.fs)]:
        for l,u in [(1/3,2/3),(.10,.90),(.15,.85),(.20,.80),(.25,.75),(.10,.80),(.20,.90)]:
            a,b=map(float,np.quantile(values,[l,u]));
            if not a<b: continue
            base=dict(kind='quantile',score=score,low=a,high=b,quantile_low=l,quantile_high=u)
            out.append(dict(name=f'quantile_{score}_{l:.3f}_{u:.3f}',family='quantile',**base))
            if (l,u) in [(1/3,2/3),(.1,.9),(.2,.8),(.25,.75)]:
                out.append(dict(name=f'hybrid_{score}_{l:.3f}_{u:.3f}',family='hybrid',hybrid=True,kb=0.,ks=0.,bb=0.,bs=0.,**base))
        for sell,hold,buy in [(1/3,1/3,1/3),(.25,.40,.35),(.30,.35,.35),(.35,.30,.35),(.35,.40,.25),(.30,.30,.40),(.40,.30,.30)]:
            l,u=sell,sell+hold; a,b=map(float,np.quantile(values,[l,u]))
            if a<b: out.append(dict(name=f'balanced_{score}_{sell:.3f}_{hold:.3f}_{buy:.3f}',kind='quantile',family='balanced',score=score,low=a,high=b,quantile_low=l,quantile_high=u,target_sell=sell,target_hold=hold,target_buy=buy))
    for k,b in itertools.product([0.,.1,.25,.5,1.],[0.,.5,1.]):
        out.append(dict(name=f'cost_sym_{k:g}_{b:g}',kind='cost',family='cost_aware',kb=k,ks=k,bb=b,bs=b))
    for kb,ks in [(0,.25),(.25,0),(0,.5),(.5,0),(.1,.5),(.5,.1),(.25,1),(1,.25)]:
        out.append(dict(name=f'cost_asym_{kb:g}_{ks:g}',kind='cost',family='cost_aware',kb=kb,ks=ks,bb=0.,bs=0.))
    return out

def balanced_ok(m):
    v=[m['raw_'+c+'_pct'] for c in ['buy','hold','sell']]
    return min(v)>=BALANCE_MIN_PCT-1e-8 and max(v)<=BALANCE_MAX_PCT+1e-8 and max(v)-min(v)<=BALANCE_MAX_GAP_PP+1e-8

def approved_split(m,pol,min_trades):
    return bool(m['net_pnl_vnd']>0 and m['trades']>=min_trades and m['max_dd_pct']>=-MAX_DD_PCT and (pol['family']!='balanced' or balanced_ok(m)))

def pnl_rate(m): return m['net_pnl_vnd']/max(1,m['days'])

def risk_sharpe(m): return m['daily_sharpe'] if np.isfinite(m['daily_sharpe']) else -1e9

def select_key(r):
    # Stable daily profit across the two distinct slices, then average, Sharpe, DD.
    a,b=r['tune'],r['select']; ra,rb=pnl_rate(a),pnl_rate(b)
    return (bool(r['validation_pass']),min(ra,rb)+.25*(ra+rb)/2,rb,risk_sharpe(b),b['max_dd_pct'])
def jsonable(x):
    if isinstance(x,dict): return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [jsonable(v) for v in x]
    if isinstance(x,np.generic): return jsonable(x.item())
    if isinstance(x,float) and not math.isfinite(x): return None
    if isinstance(x,(Path,pd.Timestamp)): return str(x)
    return x

def save_json(x,p):
    p=Path(p); tmp=Path(str(p)+'.tmp'); tmp.write_text(json.dumps(jsonable(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); os.replace(tmp,p)

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def atomic_joblib(x,p):
    p=Path(p); tmp=Path(str(p)+'.tmp'); joblib.dump(x,tmp,compress=3); os.replace(tmp,p)

def cpu_tree(x):
    if torch.is_tensor(x): return x.detach().cpu().clone()
    if isinstance(x,dict): return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list): return [cpu_tree(v) for v in x]
    if isinstance(x,tuple): return tuple(cpu_tree(v) for v in x)
    return copy.deepcopy(x)

def make_forecast_df(m,pred):
    pred=np.asarray(pred,dtype=np.float64) # preserve exact thresholds through round-trip CSV
    p=m.reset_index(drop=True).copy(); p['Predicted_Spot_Log_Return']=pred[:,0]; p['Direct_F1M_Log_Return']=pred[:,1]
    p['Predicted_Spot_Close']=p.Anchor_Close*np.exp(p.Predicted_Spot_Log_Return)
    p['Predicted_F1M_Log_Return']=p.Direct_F1M_Log_Return; p['Predicted_F1M_Exit_Close']=p.F1M_Entry_Open*np.exp(p.Predicted_F1M_Log_Return)
    return p

def apply_route(p,route,coef):
    z=p.copy()
    if route=='spot_linear': z['Predicted_F1M_Log_Return']=coef['intercept']+coef['slope']*z.Predicted_Spot_Log_Return
    elif route=='direct': z['Predicted_F1M_Log_Return']=z.Direct_F1M_Log_Return
    else: raise ValueError('Invalid prediction route')
    z['Predicted_F1M_Exit_Close']=z.F1M_Entry_Open*np.exp(z.Predicted_F1M_Log_Return)
    return z
# New compact architectures. These are transparent joint-return adaptations, not official benchmark reproductions.
class MixerBlock(nn.Module):
    def __init__(self, length, features, hidden, dropout):
        super().__init__()
        self.tnorm=nn.LayerNorm(features); self.fnorm=nn.LayerNorm(features)
        self.time=nn.Sequential(nn.Linear(length,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,length))
        self.feature=nn.Sequential(nn.Linear(features,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,features))
    def forward(self,x):
        x=x+self.time(self.tnorm(x).transpose(1,2)).transpose(1,2)
        return x+self.feature(self.fnorm(x))

class TSMixer(nn.Module):
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,**kw):
        super().__init__(); self.blocks=nn.Sequential(*[MixerBlock(lookback,n_features,hidden_dim,dropout) for _ in range(layers)])
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(lookback*n_features,output_dim))
    def forward(self,x): return self.head(self.blocks(x))

class DLinear(nn.Module):
    def __init__(self,n_features,hidden_dim=64,layers=1,dropout=.1,lookback=48,output_dim=2,kernel=5,**kw):
        super().__init__(); self.kernel=kernel if kernel%2 else kernel+1
        self.trend=nn.Linear(lookback*n_features,output_dim); self.seasonal=nn.Linear(lookback*n_features,output_dim)
    def forward(self,x):
        z=x.transpose(1,2); pad=self.kernel//2
        trend=NF.avg_pool1d(NF.pad(z,(pad,pad),mode='replicate'),self.kernel,stride=1).transpose(1,2)
        return self.trend(trend.flatten(1))+self.seasonal((x-trend).flatten(1))

class CausalTCN(nn.Module):
    """Lightweight modern depthwise temporal convolution + pointwise feature mixing."""
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,kernel=5,**kw):
        super().__init__(); self.embed=nn.Linear(n_features,hidden_dim); self.blocks=nn.ModuleList(); self.pads=[]
        for i in range(layers):
            d=2**i; self.pads.append(d*(kernel-1)); self.blocks.append(nn.Sequential(nn.Conv1d(hidden_dim,hidden_dim,kernel,dilation=d,groups=hidden_dim),nn.GELU(),nn.Conv1d(hidden_dim,hidden_dim*2,1),nn.GELU(),nn.Dropout(dropout),nn.Conv1d(hidden_dim*2,hidden_dim,1)))
        self.head=nn.Sequential(nn.LayerNorm(2*hidden_dim),nn.Linear(2*hidden_dim,output_dim))
    def forward(self,x):
        z=self.embed(x).transpose(1,2)
        for block,pad in zip(self.blocks,self.pads): z=z+block(NF.pad(z,(pad,0)))
        return self.head(torch.cat([z[:,:,-1],z.mean(-1)],dim=1))
CLASSES.update({c.__name__:c for c in (TSMixer,DLinear,CausalTCN)})
# Exact, explicit inputs. Development files must NOT contain any post-development bars/news.
DEV_END=pd.Timestamp('2026-09-01')
KNOWN_DEV_SHA256=['82dbc5a304107a47e6d2f5dcf8bc0a37b7e252c5be578c2d082c96a95ccb863f','e521660ceda7ecc6057510afd538dceb5d759b93d8c10b3162908ad54adf4933','400e4c4fb2fb2d20458080561de547a226b6be2ff5c85b562e1d3ea6df335a10']
BOUNDS={'Train':('2023-01-03','2026-01-01'),'Val_ES':('2026-01-01','2026-03-01'),'Val_Cal':('2026-03-01','2026-05-01'),'Val_Tune':('2026-05-01','2026-07-01'),'Val_Select':('2026-07-01','2026-09-01')}
DEFAULT_BUDGET={'BiLSTM':8,'ConvGRU':5,'PatchTST':7,'iTransformer':7,'TiDE':4,'TSMixer':7,'DLinear':4,'CausalTCN':6}
FAST_BUDGET={k:2 for k in DEFAULT_BUDGET}
LOOKBACK_CHOICES=[24,36,48,60,72,96]
LOOKBACK=max(LOOKBACK_CHOICES)
RF_TREES=48
MAX_EPOCHS=8; PATIENCE=3
SENT_NAMES=['sentiment_surprise','sentiment_direction_current_4h','sentiment_direction_previous_4h','sentiment_intensity_4h','sentiment_uncertainty_4h','sentiment_news_count_4h','sentiment_count_surprise','sentiment_direction_1h','sentiment_direction_2h','sentiment_direction_6h','sentiment_direction_8h','sentiment_macro_4h','sentiment_stock_4h']
SCORE_SENTIMENT=[c for c in SENT_NAMES if 'direction' in c or c in ('sentiment_surprise','sentiment_macro_4h','sentiment_stock_4h')]

def local_now(): return pd.Timestamp.now(tz=TZ).tz_localize(None)
def utc_now(): return datetime.now(timezone.utc).isoformat()
def sha(p): return sha256_file(p)
def hashes(paths): return {str(Path(p).resolve()):sha(p) for p in paths}
def assert_hashes(hh):
    for p,v in hh.items():
        if not Path(p).is_file() or sha(p)!=v: raise RuntimeError(f'File changed or missing: {p}')
def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if DEVICE.type=='cuda': torch.cuda.manual_seed_all(seed)
    else: torch.set_num_threads(min(4,os.cpu_count() or 1))
    # Not a claim of bitwise identical GPU retraining. The checkpoint itself is frozen.
    if DEVICE.type=='cuda': torch.backends.cudnn.benchmark=False

def load_articles(path, start, end, mode):
    # Preserve article-level FiNTA score rather than fit a new NLP model to future documents.
    # Development: historical availability proxy. Forward: actual contemporaneous availability required.
    keep={'master_article_key','article_id','url','title','field','published_at','finta_sentiment_score','finta_p_uncertainty','finta_revision','available_at_model_compatible','available_at_live_safe','scraped_at','finta_scored_at'}
    a=pd.read_csv(path,usecols=lambda c:c in keep,low_memory=False,encoding='utf-8-sig')
    if not {'published_at','finta_sentiment_score'}.issubset(a): raise ValueError('Missing article-level columns')
    a['published_at']=parse_series(a.published_at)
    if a.published_at.isna().any(): print('News invalid publication times:',int(a.published_at.isna().sum()))
    # No reading a combined future+development file in phase A; reject rather than silently trim.
    if (a.published_at.dropna()>=end).any() or (start is not None and (a.published_at.dropna()<start).any()):
        raise ValueError('News contains publications outside the declared file interval; use physically separate files.')
    a['finta_sentiment_score']=pd.to_numeric(a.finta_sentiment_score,errors='coerce')
    field=a.get('field',pd.Series('',index=a.index)).fillna('').astype(str).str.lower().str.strip()
    a=a.loc[a.published_at.notna()&a.finta_sentiment_score.between(-1,1)&~field.isin(['other','irrelevant','unrelated'])].copy()
    if a.empty: raise ValueError('No valid FiNTA articles')
    a['finta_p_uncertainty']=pd.to_numeric(a.get('finta_p_uncertainty',pd.Series(np.nan,index=a.index)),errors='coerce').where(lambda x:x.between(0,1))
    a['finta_revision']=a.get('finta_revision',pd.Series('',index=a.index)).fillna('').astype(str).str.strip()
    minimum=a.published_at+pd.Timedelta(minutes=PUBLISHED_LAG_MIN)
    stored=parse_series(a.get('available_at_model_compatible',pd.Series(pd.NaT,index=a.index)))
    a['available_at_model_compatible']=pd.concat([minimum,stored],axis=1).max(axis=1)
    if mode=='forward':
        # A score computed retrospectively is NOT a score available at decision time.
        required=['scraped_at','finta_scored_at']
        if not all(c in a for c in required): raise ValueError('Forward news needs scraped_at AND finta_scored_at, logged when actually collected/scored.')
        scrape,score=(parse_series(a[c]) for c in required)
        if scrape.isna().any() or score.isna().any() or (scrape<a.published_at).any() or (score<scrape).any(): raise ValueError('Invalid actual forward availability timestamps')
        safe=parse_series(a.get('available_at_live_safe',pd.Series(pd.NaT,index=a.index)))
        a['available_at_model_compatible']=pd.concat([a.available_at_model_compatible,scrape,score,safe],axis=1).max(axis=1)
    url=a.get('url',pd.Series('',index=a.index)).map(canon_url)
    master=a.get('master_article_key',pd.Series('',index=a.index)).fillna('').astype(str)
    title=a.get('title',pd.Series('',index=a.index)).fillna('').astype(str).str.lower().str.replace(r'\s+',' ',regex=True).str.strip()
    fallback='title:'+a.published_at.astype(str)+'|'+title
    a['identity']=url.where(url.ne(''),master.where(master.ne(''),fallback))
    # First observed version only. Do not use later duplicate rows to alter an earlier observation.
    a=a.sort_values('available_at_model_compatible',kind='stable').drop_duplicates('identity',keep='first')
    return a

def feature_frame(spot,fut,news,out=None):
    f,spec=build_market_features(spot); f,spec=add_extended_features(spot,fut,f,spec); f,spec=add_classical_indicators(spot,f,spec)
    # Extra old context/technical candidates, strictly trailing.
    c=spot.Close; basis=f['BASIS_PCT']; f['BASIS_Z_60']=safe_div(basis-basis.rolling(60).mean(),basis.rolling(60).std(ddof=0)); spec['BASIS_Z_60']=dict(feature='BASIS_Z_60',group='context',formula='(log(F/C)-mean60)/std60',reference='V9',old_candidate=False)
    dec=spot.Decision_Time
    sent=aggregate_sentiment(news,dec)
    assert sent.Decision_Time.equals(dec.reset_index(drop=True))
    for name in SENT_NAMES[:7]:
        f[name]=sent[name].to_numpy(); spec[name]=dict(feature=name,group='sentiment',formula='V8/V9 4h weighted FiNTA, tau mixture 5/15/30/60/120 min; current/prior windows; counts observed only',reference='V8/V9',old_candidate=name in OLD_FEATURES)
    # Counts are observed-archive counts, not proof that all articles were collected.
    for name,hour,tau in [('sentiment_direction_1h',1,30),('sentiment_direction_2h',2,60),('sentiment_direction_6h',6,120),('sentiment_direction_8h',8,120),('sentiment_macro_4h',4,60),('sentiment_stock_4h',4,60)]:
        a=news
        if name in ('sentiment_macro_4h','sentiment_stock_4h'):
            field=name.split('_')[1]; a=news.loc[news.get('field',pd.Series('',index=news.index)).fillna('').astype(str).str.lower().str.strip().eq(field)]
        f[name]=weighted_direction(a,dec,hour,tau); spec[name]=dict(feature=name,group='sentiment',formula=f'weighted mean FiNTA score over {hour}h, exp(-age_minutes/{tau}); availability < decision',reference='V8/V9',old_candidate=False)
    f=f.replace([np.inf,-np.inf],np.nan)
    if out is not None:
        write_csv(pd.DataFrame(spec.values()),out/'feature_candidates.csv'); write_csv(pd.concat([dec.reset_index(drop=True),f[SENT_NAMES]],axis=1),out/'sentiment_input_5m.csv')
    return f,spec

def read_prices(paths,start,end,bar_convention):
    global PRICE_AUDIT
    PRICE_AUDIT=[]; spot=load_ohlcv([Path(paths[0])],'spot',bar_convention); fut=load_ohlcv([Path(paths[1])],'futures',bar_convention)
    for df in [spot,fut]:
        if (df.Bar_Start>=end).any() or (start is not None and (df.Bar_Start<start).any()): raise ValueError('Price file contains timestamps outside declared interval; use separate CSVs.')
    spot['Decision_Time']=spot.Bar_Start+pd.Timedelta(minutes=5); spot['TradeDate']=spot.Bar_Start.dt.normalize()
    return spot,fut

def dataset(paths,phase,out,bar_convention='bar_start'):
    global ROOT_OUT
    if phase!='develop': raise ValueError('Historical holdout uses the separate frozen evaluation function')
    ROOT_OUT=out
    spot,fut=read_prices(paths,None,DEV_END,bar_convention)
    news=load_articles(paths[2],None,DEV_END,'historical')
    news=news[news.available_at_model_compatible<DEV_END].copy()
    if PRICE_AUDIT: write_csv(pd.concat(PRICE_AUDIT,ignore_index=True),out/'price_audit.csv')
    f,spec=feature_frame(spot,fut,news,out); metas=build_all_samples(spot,fut,LOOKBACK)
    return spot,fut,news,f,spec,metas

def splits_for(meta,bounds):
    splits={k:np.flatnonzero((meta.Decision_Time>=pd.Timestamp(a))&(meta.Target_Date<pd.Timestamp(b))) for k,(a,b) in bounds.items()}
    for k,ix in splits.items():
        if len(ix)<50: raise ValueError(f'{k}: only {len(ix)} eligible samples')
    for a,b in zip(splits,list(splits)[1:]): assert meta.Target_Date.iloc[splits[a]].max()<meta.Decision_Time.iloc[splits[b]].min()
    return splits
# Causal policy: signal at completed candle close, future open only used for execution.
class TradeData:
    def __init__(self,p,schedule='fixed',horizon=None):
        p=p.sort_values('Decision_Time',kind='stable').reset_index(drop=True)
        if horizon is None: horizon=int((p.Target_Date.iloc[0]-p.Decision_Time.iloc[0]).total_seconds()/60)
        if schedule=='fixed':
            mins=p.Decision_Time.dt.hour*60+p.Decision_Time.dt.minute
            mask=np.zeros(len(p),bool)
            for st,en in SESSIONS:
                a=int(st[:2])*60+int(st[3:]); b=int(en[:2])*60+int(en[3:]); mask|=((mins>=a)&(mins+horizon<=b)&((mins-a)%horizon==0)).to_numpy()
            p=p.loc[mask].reset_index(drop=True)
        if p.empty: raise ValueError('No valid strategy slots')
        self.p=p; self.schedule=schedule; self.op=p.F1M_Ref_Close.to_numpy(float); self.entry=p.F1M_Entry_Open.to_numpy(float); self.cl=p.F1M_Exit_Close.to_numpy(float)
        self.fs=p.Predicted_F1M_Log_Return.to_numpy(float); self.ss=p.Predicted_Spot_Log_Return.to_numpy(float)
        self.move=self.op*np.expm1(self.fs); self.cost=(2*FEE_PER_SIDE+PIT_RATE*VSDC_IM*self.op*MULTIPLIER)/MULTIPLIER+2*SLIPPAGE_TICKS*TICK
        self.dt=p.Decision_Time.to_numpy(dtype='datetime64[ns]'); self.end=p.Target_Date.to_numpy(dtype='datetime64[ns]')
        self.month=p.Decision_Time.dt.strftime('%Y-%m').to_numpy(); self.day,days=pd.factorize(p.Decision_Time.dt.normalize()); self.ndays=len(days)
        if not np.isfinite(np.c_[self.op,self.entry,self.cl,self.fs,self.ss]).all(): raise ValueError('Invalid execution arrays')

def signal_rule(d,pol,resid):
    hi=d.cost+(pol.get('kb',0.)*resid+pol.get('bb',0.))*d.op/1e4; lo=d.cost+(pol.get('ks',0.)*resid+pol.get('bs',0.))*d.op/1e4
    if pol['kind']=='flat': sig=np.zeros(len(d.op),dtype=np.int8)
    elif pol['kind']=='cost': sig=np.where(d.move>hi,1,np.where(d.move< -lo,-1,0))
    elif pol['kind']=='agreement': sig=np.where((d.move>hi)&(d.ss>0),1,np.where((d.move< -lo)&(d.ss<0),-1,0))
    elif pol['kind']=='quantile':
        score=d.ss if pol['score']=='spot' else d.fs; sig=np.where(score>pol['high'],1,np.where(score<pol['low'],-1,0))
        if pol.get('hybrid',False): sig=np.where(((sig==1)&(d.move>hi))|((sig==-1)&(d.move< -lo)),sig,0)
    else: raise ValueError('Unknown policy')
    return sig.astype(np.int8),hi,lo

def backtest(d,pol,resid,slip_ticks=None,detail=False):
    raw,hi,lo=signal_rule(d,pol,resid); n=len(raw); slip=TICK*(SLIPPAGE_TICKS if slip_ticks is None else slip_ticks)
    pos=np.zeros(n,dtype=np.int8); gross=np.zeros(n); fees=np.zeros(n); tax=np.zeros(n); slipfee=np.zeros(n); monthly=np.zeros(n)
    ep=np.full(n,np.nan); xp=ep.copy(); cap=CAPITAL; seen=set(); free=np.datetime64('1678-01-01','ns'); rejected=0; blocked=0
    for i in np.flatnonzero(raw):
        if d.dt[i]<free: blocked+=1; continue
        side=int(raw[i]); entry=d.entry[i]; exit_=d.cl[i]; month=d.month[i]
        reserve=2*FEE_PER_SIDE+PIT_RATE*VSDC_IM*(entry+slip)*MULTIPLIER+2*slip*MULTIPLIER
        if cap<=0 or cap*MARGIN_ALLOCATION-(0. if month in seen else MONTHLY_COLLATERAL_FEE)<(entry+slip)*MULTIPLIER*BROKER_MARGIN+reserve: rejected+=1; continue
        free=d.end[i]; pos[i]=side; ep[i]=entry+side*slip; xp[i]=exit_-side*slip
        gross[i]=side*(exit_-entry)*MULTIPLIER; fees[i]=2*FEE_PER_SIDE; tax[i]=PIT_RATE*VSDC_IM*(ep[i]+xp[i])/2*MULTIPLIER; slipfee[i]=2*slip*MULTIPLIER
        if month not in seen: monthly[i]=MONTHLY_COLLATERAL_FEE; seen.add(month)
        cap+=gross[i]-fees[i]-tax[i]-slipfee[i]-monthly[i]
    cost=fees+tax+slipfee+monthly; net=gross-cost; equity=CAPITAL+np.cumsum(net)
    peak=np.maximum.accumulate(np.r_[CAPITAL,equity])[1:]; dd=100*(equity/peak-1); active=pos!=0; pn=net[active]
    daily=np.bincount(d.day,weights=net,minlength=d.ndays); previous=CAPITAL+np.r_[0.,np.cumsum(daily)[:-1]]
    dret=np.divide(daily,previous,out=np.full_like(daily,np.nan),where=previous>0); good=dret[np.isfinite(dret)]; sd=good.std(ddof=1) if len(good)>1 else 0.
    sharpe=float(good.mean()/sd*np.sqrt(252)) if sd>0 else 0.; gain=pn[pn>0].sum(); loss=-pn[pn<0].sum()
    met=dict(net_pnl_vnd=float(net.sum()),return_pct=float(net.sum()/CAPITAL*100),daily_sharpe=sharpe,max_dd_pct=float(dd.min()),max_dd_vnd=float((peak-equity).max()),trades=int(active.sum()),opportunities=n,days=d.ndays,win_rate=float((pn>0).mean()) if len(pn) else np.nan,profit_factor=float(gain/loss) if loss>0 else (np.inf if gain>0 else np.nan),gross_pnl=float(gross.sum()),total_cost_vnd=float(cost.sum()),fees=float(fees.sum()),tax=float(tax.sum()),slippage=float(slipfee.sum()),collateral=float(monthly.sum()),final_equity=float(equity[-1]),margin_rejected=rejected,overlap_blocked=blocked,avg_net_trade=float(pn.mean()) if len(pn) else np.nan)
    for name,side in [('buy',1),('hold',0),('sell',-1)]:
        met[name]=int((pos==side).sum()); met[name+'_pct']=float(100*(pos==side).mean()); met['raw_'+name]=int((raw==side).sum()); met['raw_'+name+'_pct']=float(100*(raw==side).mean())
    if not detail: return met
    z=d.p.copy(); z['RawSignal']=raw; z['Position']=pos; z['Contracts']=active.astype(int); z['Signal']=pd.Series(pos).map({1:'BUY',0:'HOLD',-1:'SELL'})
    for k,v in dict(EntryFill=ep,ExitFill=xp,ExpectedPoints=d.move,HurdleBuyPoints=hi,HurdleSellPoints=lo,GrossPnL=gross,ServiceFees=fees,PIT=tax,SlippageCost=slipfee,CollateralFee=monthly,TotalCost=cost,NetPnL=net,Equity=equity,DrawdownPct=dd).items(): z[k]=v
    return met,z

def forecast_metrics(p):
    out={}
    for market,act,pred,actual_price,pred_price,ref in [('spot','Actual_Spot_Log_Return','Predicted_Spot_Log_Return','Target_Close','Predicted_Spot_Close','Anchor_Close'),('futures','Actual_F1M_Log_Return','Predicted_F1M_Log_Return','F1M_Exit_Close','Predicted_F1M_Exit_Close','F1M_Entry_Open')]:
        a,b=p[act].to_numpy(),p[pred].to_numpy(); ap,bp=p[actual_price].to_numpy(),p[pred_price].to_numpy(); zero=p[ref].to_numpy(); mae=float(np.mean(np.abs(a-b)))
        out[market]=dict(n=len(a),mae_return_bps=mae*1e4,rmse_return_bps=float(np.sqrt(np.mean((a-b)**2))*1e4),r2_return=float(r2_score(a,b)),direction_accuracy=float((np.sign(a)==np.sign(b)).mean()),mae_price=float(np.abs(ap-bp).mean()),rmse_price=float(np.sqrt(np.mean((ap-bp)**2))),zero_return_mae_price=float(np.abs(ap-zero).mean()),mape_price_pct=float(np.mean(np.abs((ap-bp)/ap))*100),r2_price=float(r2_score(ap,bp)))
    proxy=p.F1M_Ref_Close.to_numpy()*np.exp(p.Predicted_F1M_Log_Return.to_numpy())
    out['futures']['mae_close_proxy_at_decision']=float(np.abs(p.F1M_Exit_Close.to_numpy()-proxy).mean())
    out['futures']['price_metric_note']='mae_price/rmse_price use actual entry conditional reconstruction; close_proxy uses completed reference price only'
    return out

def strict_pass(m,pol,h,stage):
    n=MIN_TRADES[h][{'Val_Tune':0,'Val_Select':1,'Test':2}[stage]]
    return approved_split(m,pol,n) and m['daily_sharpe']>0
# Train-only imputer/scaler and target scaler; only historical rows for every lookback.
class Prepared:
    def __init__(self,meta,splits,features,profiles):
        self.meta=meta; self.splits=splits; self.profiles=profiles; anc=meta.Anchor_Index.to_numpy(np.int64); tr=splits['Train']
        delta=np.zeros(len(features)+1,dtype=np.int64); np.add.at(delta,anc[tr]-LOOKBACK+1,1); np.add.at(delta,anc[tr]+1,-1)
        rows=np.flatnonzero(np.cumsum(delta[:-1])>0)
        y=meta[['Actual_Spot_Log_Return','Actual_F1M_Log_Return']].to_numpy(float); self.ys=StandardScaler().fit(y[tr]); self.Y=torch.zeros((len(y),2),device=DEVICE); self.Y[torch.as_tensor(tr,device=DEVICE)]=torch.as_tensor(self.ys.transform(y[tr]).astype('float32'),device=DEVICE)
        self.anc=torch.as_tensor(anc,device=DEVICE); self.tr=torch.as_tensor(tr,device=DEVICE); self.prep={}
        for key,ff in profiles.items():
            x=features[ff].to_numpy(float); im=SimpleImputer(strategy='median',keep_empty_features=True).fit(x[rows]); sc=StandardScaler().fit(im.transform(x[rows])); z=sc.transform(im.transform(x)).astype('float32')
            if not np.isfinite(z).all(): raise ValueError('Nonfinite input')
            self.prep[key]=(ff,im,sc,torch.as_tensor(z,device=DEVICE))
        y_es=y[splits['Val_ES']]; self.base=np.maximum(np.mean(np.abs(y_es),axis=0),1e-8)
    def windows(self,x,ids,lb): return x[self.anc[ids,None]-torch.arange(lb-1,-1,-1,device=DEVICE)[None,:]]
    @torch.inference_mode()
    def predict(self,model,cfg,split):
        model.eval(); x=self.prep[cfg['profile']][3]; ix=torch.as_tensor(self.splits[split],device=DEVICE); out=[]
        for i in ix.split(128): out.append(model(self.windows(x,i,cfg['lookback'])).float().cpu())
        return self.ys.inverse_transform(torch.cat(out).numpy())
    def score(self,p):
        y=self.meta.iloc[self.splits['Val_ES']][['Actual_Spot_Log_Return','Actual_F1M_Log_Return']].to_numpy(); return float((np.mean(np.abs(y-p),axis=0)/self.base)@np.array([.35,.65]))

def config_from_params(family,p):
    lb=int(p['lookback']); hidden=int(p.get('hidden_dim',32)); patch=int(p.get('patch',8)); heads=int(p.get('heads',4)); layers=int(p.get('layers',1)); dropout=float(p.get('dropout',.1))
    mc=dict(hidden_dim=hidden,layers=layers,dropout=dropout,lookback=lb,output_dim=2,heads=heads,patch=min(lb,patch),stride=max(1,min(lb,patch)//2))
    if family in ('ConvGRU','DLinear','CausalTCN'): mc['kernel']=int(p.get('kernel',5))
    return dict(model=family,profile=p['profile'],lookback=lb,model_config=mc,lr=float(p['lr']),weight_decay=float(p['weight_decay']),batch_size=int(p['batch_size']),spot_weight=float(p['spot_weight']),direction_weight=float(p['direction_weight']))

def suggest(trial,family,profiles):
    p={k:trial.suggest_categorical(k,v) for k,v in {'lookback':LOOKBACK_CHOICES,'batch_size':[128,256],'profile':list(profiles),'spot_weight':[.25,.35,.5],'direction_weight':[0.,.05,.1,.15]}.items()}
    p['lr']=trial.suggest_float('lr',5e-5,2e-3,log=True); p['weight_decay']=trial.suggest_float('weight_decay',1e-6,5e-4,log=True)
    if family!='DLinear':
        for k,v in {'hidden_dim':[32,48,64,96],'layers':[1,2],'dropout':[.05,.1,.15,.2,.3]}.items(): p[k]=trial.suggest_categorical(k,v)
    if family in ('PatchTST','iTransformer','Transformer'): p['heads']=trial.suggest_categorical('heads',[4,8])
    if family=='PatchTST': p['patch']=trial.suggest_categorical('patch',[8,16])
    if family in ('DLinear','ConvGRU','CausalTCN'): p['kernel']=trial.suggest_categorical('kernel',[3,5,7])
    return config_from_params(family,p)

def train_one(prep,cfg,trial,seed,epochs,patience,out,h):
    seed_all(seed); ff,im,sc,x=prep.prep[cfg['profile']]; model=CLASSES[cfg['model']](len(ff),**cfg['model_config']).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']); amp=DEVICE.type=='cuda'
    try: gs=torch.amp.GradScaler('cuda',enabled=amp)
    except (AttributeError,TypeError): gs=torch.cuda.amp.GradScaler(enabled=amp)
    w=cfg['spot_weight']; dw=cfg['direction_weight']; shift=float(prep.ys.mean_[1]/prep.ys.scale_[1]); loss_fn=nn.HuberLoss(delta=1.,reduction='none')
    best=None; value=np.inf; stale=0; epbest=0; hist=[]
    try:
        for ep in range(1,epochs+1):
            model.train(); losses=[]
            for ix in prep.tr[torch.randperm(len(prep.tr),device=DEVICE)].split(cfg['batch_size']):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=amp):
                    yh=model(prep.windows(x,ix,cfg['lookback'])); y=prep.Y[ix]; l=loss_fn(yh,y).mean(0); loss=w*l[0]+(1-w)*l[1]
                    if dw: loss=loss+dw*NF.binary_cross_entropy_with_logits(2*(yh[:,1].float()+shift),(y[:,1]+shift>0).float())
                if not torch.isfinite(loss): raise FloatingPointError('Training loss nonfinite')
                gs.scale(loss).backward(); gs.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.); gs.step(opt); gs.update(); losses.append(loss.detach())
            val=prep.score(prep.predict(model,cfg,'Val_ES')); hist.append(dict(epoch=ep,objective=val,train_loss=float(torch.stack(losses).mean().cpu())))
            if not np.isfinite(val): raise FloatingPointError('Nonfinite objective')
            if val<value-1e-9: value=val; best=cpu_tree(model.state_dict()); epbest=ep; stale=0
            else: stale+=1
            trial.report(val,ep)
            if trial.should_prune(): raise optuna.TrialPruned()
            if ep>=3 and stale>=patience: break
        b=dict(version='V11_historical_holdout',horizon=h,horizon_minutes=HORIZONS[h]*5,model_family=cfg['model'],model_config=cfg['model_config'],feature_names=ff,n_features=len(ff),lookback=cfg['lookback'],config=cfg,state_dict=best,imputer=im,input_scaler=sc,target_scaler=prep.ys,best_epoch=epbest,objective=value,seed=seed)
        path=out/'bundles'/f'{cfg["model"]}_{trial.number:03d}.joblib'; atomic_joblib(b,path); trial.set_user_attr('bundle',str(path.name)); trial.set_user_attr('best_epoch',epbest)
        return value
    finally:
        write_csv(pd.DataFrame(hist),out/'epochs'/f'{cfg["model"]}_{trial.number:03d}.csv'); del model,opt; gc.collect()
        if DEVICE.type=='cuda': torch.cuda.empty_cache()

def predict_bundle(b,features,meta):
    """No fit or partial_fit. The exact training feature order and scaler are reused."""
    ff=b['feature_names']; raw=features[ff].to_numpy(float); z=b['input_scaler'].transform(b['imputer'].transform(raw)).astype('float32'); x=torch.as_tensor(z,device=DEVICE)
    anc=torch.as_tensor(meta.Anchor_Index.to_numpy(np.int64),device=DEVICE); lb=b['lookback']; off=torch.arange(lb-1,-1,-1,device=DEVICE); model=CLASSES[b['model_family']](len(ff),**b['model_config']).to(DEVICE); model.load_state_dict(b['state_dict']); model.eval(); pp=[]
    with torch.inference_mode():
        for ix in anc.split(128): pp.append(model(x[ix[:,None]-off[None,:]]).float().cpu())
    pred=b['target_scaler'].inverse_transform(torch.cat(pp).numpy()); del model,x
    if not np.isfinite(pred).all(): raise FloatingPointError('Nonfinite prediction')
    return make_forecast_df(meta,pred)

def strategy_grid(dcal):
    grid=policies(dcal)
    for score,values in [('spot',dcal.ss),('f1m',dcal.fs)]:
        for l,u in [(.05,.95),(.05,.85),(.15,.95)]:
            a,b=map(float,np.quantile(values,[l,u]))
            if a<b: grid.append(dict(name=f'quantile_{score}_{l:.3f}_{u:.3f}',family='quantile',kind='quantile',score=score,low=a,high=b,quantile_low=l,quantile_high=u))
    grid.extend(dict(name=f'agreement_{k:g}_{b:g}',family='agreement',kind='agreement',kb=k,ks=k,bb=b,bs=b) for k,b in itertools.product([0.,.25,.5],[0.,.5,1.]))
    return grid

def choose_policy(h,records,features,meta,splits,out):
    # Select at most one policy per family for every candidate/route/schedule using Tune ONLY.
    # Evaluate that shortlist on Select, never Holdout. No winner switches after historical evaluation.
    all_tune=[]; shortlist=[]; cache={}; keysets={}
    for rec in records:
        tid=rec['id']; b=joblib.load(out/'bundles'/rec['bundle']); pred={s:predict_bundle(b,features,meta.iloc[splits[s]]) for s in ['Val_Cal','Val_Tune']}; cache[tid]=pred
        write_csv(pred['Val_Cal'],out/'predictions'/f'{tid}_Val_Cal.csv')
        cal=pred['Val_Cal']; lr=LinearRegression().fit(cal[['Predicted_Spot_Log_Return']],cal.Actual_F1M_Log_Return)
        routes={'direct':{},'spot_linear':{'intercept':float(lr.intercept_),'slope':float(lr.coef_[0])}}
        for route,coef in routes.items():
            for schedule in ['fixed','adaptive']:
                dc=TradeData(apply_route(cal,route,coef),schedule); dt=TradeData(apply_route(pred['Val_Tune'],route,coef),schedule)
                resid=float(np.std(dc.p.Actual_F1M_Log_Return-dc.p.Predicted_F1M_Log_Return,ddof=1)*1e4)
                if not np.isfinite(resid): raise ValueError('Invalid calibration residual')
                byfam={}
                for pol in strategy_grid(dc):
                    m=backtest(dt,pol,resid); passed=strict_pass(m,pol,h,'Val_Tune'); row=dict(id=tid,architecture=b['model_family'],route=route,coef=coef,schedule=schedule,policy=pol,resid=resid,tune=m,tune_pass=bool(passed))
                    all_tune.append(dict(id=tid,route=route,schedule=schedule,policy=pol['name'],family=pol['family'],passed=passed,**m))
                    score=(passed,pnl_rate(m),risk_sharpe(m),m['max_dd_pct'],pol['name'])
                    if pol['family'] not in byfam or score>byfam[pol['family']][0]: byfam[pol['family']]=(score,row)
                for _,r in byfam.values(): shortlist.append(r)
    write_csv(pd.DataFrame(all_tune),out/'strategy_tune_grid.csv')
    # Freeze the Tune shortlist on disk before any Select predictions are calculated.
    save_json(shortlist,out/'tune_shortlist_before_select.json')
    for rec in records:
        tid=rec['id']; b=joblib.load(out/'bundles'/rec['bundle']); cache[tid]['Val_Select']=predict_bundle(b,features,meta.iloc[splits['Val_Select']])
    for r in shortlist:
        ds=TradeData(apply_route(cache[r['id']]['Val_Select'],r['route'],r['coef']),r['schedule']); m=backtest(ds,r['policy'],r['resid']); r['select']=m; r['validation_pass']=bool(r['tune_pass'] and strict_pass(m,r['policy'],h,'Val_Select'))
    save_json(shortlist,out/'validation_shortlist.json'); write_csv(pd.DataFrame([dict(id=r['id'],architecture=r['architecture'],route=r['route'],schedule=r['schedule'],policy=r['policy']['name'],passed=r['validation_pass'],tune_pnl=r['tune']['net_pnl_vnd'],select_pnl=r['select']['net_pnl_vnd'],tune_sharpe=r['tune']['daily_sharpe'],select_sharpe=r['select']['daily_sharpe'],tune_trades=r['tune']['trades'],select_trades=r['select']['trades'],select_dd=r['select']['max_dd_pct']) for r in shortlist]),out/'validation_candidates.csv')
    good=[r for r in shortlist if r['validation_pass']]
    # Select score only determines final rank after Tune gate. Tie breaks predetermined.
    rank=lambda r:(pnl_rate(r['select']),risk_sharpe(r['select']),r['select']['max_dd_pct'],pnl_rate(r['tune']),r['id'],r['policy']['name'],r['route'],r['schedule'])
    winner=max(good,key=rank) if good else None
    if winner is None:
        save_json({'status':'NO_PASS_VAL','horizon':h,'trade_enabled':False,'reason':'No candidate meets both validation gates; do not choose using Test'},out/'locked_selection.json'); return None
    rec=next(r for r in records if r['id']==winner['id']); src=out/'bundles'/rec['bundle']; shutil.copy2(src,out/'winner_bundle.joblib'); b=joblib.load(src)
    lock=dict(status='PASS_VAL',horizon=h,trade_enabled=True,winner=winner,bundle='winner_bundle.joblib',bundle_sha256=sha(out/'winner_bundle.joblib'),feature_names=b['feature_names'],lookback=b['lookback'],model_config=b['model_config'],best_epoch=b['best_epoch'],cost_config=COST_CONFIG)
    for s in ['Val_Tune','Val_Select']:
        p=apply_route(cache[rec['id']][s],winner['route'],winner['coef']); m,z=backtest(TradeData(p,winner['schedule']),winner['policy'],winner['resid'],detail=True); write_csv(z,out/f'winner_{s}_trades.csv'); write_csv(pd.DataFrame([dict(market=k,**v) for k,v in forecast_metrics(p).items()]),out/f'winner_{s}_forecast_metrics.csv')
    save_json(lock,out/'locked_selection.json'); return lock
# === Reproducible development / historical holdout freeze and evaluation ===
def environment():
    return {k:md.version(k) for k in ['numpy','pandas','scikit-learn','torch','joblib','optuna']}

def engine_digest(): return sha(Path(__file__))

def preregistration(budget_name,confirm_dev_unadjusted=False,bar_convention='bar_start'):
    if budget_name not in ('balanced','fast'): raise ValueError('Choose balanced or fast before training')
    if bar_convention not in ('bar_start','bar_close'): raise ValueError('Invalid bar convention')
    return dict(version=VERSION,historical_data_previously_seen=True,dev_end_exclusive=str(DEV_END),holdout_start=str(HOLDOUT_START),holdout_end_exclusive=str(HOLDOUT_END),bounds=BOUNDS,horizons=HORIZONS,budget=DEFAULT_BUDGET if budget_name=='balanced' else FAST_BUDGET,max_epochs=MAX_EPOCHS if budget_name=='balanced' else 5,patience=PATIENCE,lookback_choices=LOOKBACK_CHOICES,seed=SEED,rf_folds=RF_FOLDS,rf_trees=RF_TREES if budget_name=='balanced' else 24,rf_permutation_repeats=RF_REPEATS,profiles=PROFILES,v8_prior=BASE_PARAMS,cost_config=COST_CONFIG,min_trades=MIN_TRADES,max_dd_pct=MAX_DD_PCT,gate='PnL>0; daily Sharpe>0; minimum trades; max closed-trade DD <=20%; balanced distribution if applicable',ranking='Val_Tune: best policy per family; Val_Select: highest daily net profit among both-val pass, then Sharpe, DD, Tune daily pnl and deterministic IDs',min_holdout_days=MIN_HOLDOUT_DAYS,bar_convention=bar_convention,dev_unadjusted_confirmed=bool(confirm_dev_unadjusted),engine_sha256=engine_digest(),environment=environment(),sentiment_availability='historical publication+2min or later stored model-compatible timestamp; actual contemporaneous scoring not proven',signal_price='last completed futures close',execution='next bar open with assumed slippage; close at horizon; no overnight or overlap; one contract; historical simulation',historical_test_rule='one frozen winner per horizon; no Test selection or refit; HOLD if no validation-qualified winner',search_space=dict(hidden_dim=[32,48,64,96],layers=[1,2],dropout=[.05,.1,.15,.2,.3],lr=[5e-5,2e-3],weight_decay=[1e-6,5e-4],batch_size=[128,256],spot_weight=[.25,.35,.5],direction_weight=[0,.05,.1,.15],heads=[4,8],patch=[8,16],kernel=[3,5,7]))

def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def exclusive_json(p,x):
    with Path(p).open('x',encoding='utf-8') as f: json.dump(jsonable(x),f,indent=2,ensure_ascii=False,allow_nan=False)

def normalized_hash(x): return hashlib.sha256(json.dumps(jsonable(x),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def run_studies(h,prep,out,reg):
    records=[]; budget=reg['budget']; epochs=reg['max_epochs']
    for family,n in budget.items():
        print(f'{h} {family}: up to {n} Optuna trials x {epochs} epochs',flush=True)
        # Local SQLite checkpoint. Never open a study from previous V8/V9.
        storage='sqlite:///'+str((out/'optuna.sqlite3').resolve())
        study=optuna.create_study(study_name=f'{h}_{family}',storage=storage,load_if_exists=True,direction='minimize',sampler=optuna.samplers.TPESampler(seed=SEED+HORIZONS[h],n_startup_trials=3),pruner=optuna.pruners.MedianPruner(n_startup_trials=2,n_warmup_steps=2))
        # Resume single-worker runs after interruption; abandoned trials count against budget.
        for t in study.get_trials(deepcopy=False,states=(optuna.trial.TrialState.RUNNING,)):
            study.tell(t.number,state=optuna.trial.TrialState.FAIL)
        if len(study.trials)==0 and family=='BiLSTM':
            prior={**BASE_PARAMS,'profile':'standard' if 'standard' in prep.profiles else next(iter(prep.profiles))}
            study.enqueue_trial(prior)
        finished=len([t for t in study.trials if t.state!=optuna.trial.TrialState.WAITING]); remaining=max(0,n-finished)
        def obj(t):
            cfg=suggest(t,family,prep.profiles)
            try: return train_one(prep,cfg,t,SEED+1000*HORIZONS[h]+t.number,epochs,reg['patience'],out,h)
            except torch.cuda.OutOfMemoryError as e:
                gc.collect(); torch.cuda.empty_cache(); t.set_user_attr('error','CUDA OOM'); raise optuna.TrialPruned() from e
        if remaining: study.optimize(obj,n_trials=remaining,gc_after_trial=True,catch=(FloatingPointError,))
        write_csv(study.trials_dataframe(),out/f'{family}_optuna_trials.csv')
        complete=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE and (out/'bundles'/t.user_attrs.get('bundle','missing')).is_file()]
        # Up to TWO finalists for BiLSTM/PatchTST; one for other families.
        complete=sorted(complete,key=lambda t:(t.value,t.number))[:2 if family in ('BiLSTM','PatchTST') else 1]
        for t in complete:
            records.append(dict(id=f'{family}_{t.number:03d}',family=family,bundle=t.user_attrs['bundle'],objective=float(t.value),params=t.params,best_epoch=t.user_attrs['best_epoch']))
        print(f'{h} {family} complete={len([t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE])}; finalists={len(complete)}',flush=True)
    if not records: raise RuntimeError(f'{h}: no trained model; inspect Optuna trials before any holdout lock')
    write_csv(pd.DataFrame([dict(**{k:v for k,v in r.items() if k!='params'},params=json.dumps(r['params'])) for r in records]),out/'model_candidates.csv')
    return records

def develop(run_dir,snapshot_dir,budget_name='balanced',confirm_dev_unadjusted=False,bar_convention='bar_start'):
    global F,FEATURE_SPEC,RF_TREES
    run=Path(run_dir).expanduser().resolve(); run.mkdir(parents=True,exist_ok=True)
    # No fresh run can modify a frozen folder. Frozen reports are read-only.
    if (run/'frozen_manifest.json').exists() or (run/'test_started.json').exists(): raise RuntimeError('This run is frozen. Do not retrain or retune it.')
    root,pub,partition,dev_paths,ih=development_inputs(snapshot_dir,bar_convention)
    reg=preregistration(budget_name,confirm_dev_unadjusted,bar_convention); RF_TREES=reg['rf_trees']
    signature=normalized_hash({'reg':reg,'inputs':ih,'partition_sha256':sha(pub)})
    prereg={'signature':signature,'registration':reg,'development_paths':[str(p.resolve()) for p in dev_paths],'development_sha256':ih,'snapshot_dir':str(root),'partition_manifest_sha256':sha(pub),'sealed_manifest_sha256':partition['sealed_manifest_sha256']}
    pre=run/'development_manifest.json'
    if pre.exists():
        if read_json(pre)!=jsonable(prereg): raise RuntimeError('Cannot resume: code/config/environment/input changed. Use a new run ID BEFORE freeze.')
    else: exclusive_json(pre,prereg)
    # Prevent two simultaneous workers from altering the same run.
    busy=run/'development.running'
    try: exclusive_json(busy,{'started_utc':utc_now(),'pid':os.getpid()})
    except FileExistsError: raise RuntimeError('Another development process or interrupted run. Remove development.running ONLY after confirming no worker is running.')
    try:
        seed_all(); spot,fut,news,F,FEATURE_SPEC,metas=dataset(dev_paths,'develop',run,bar_convention=bar_convention)
        dev_news_info={'observed_revisions':sorted(set(news.finta_revision.dropna().astype(str))),'coverage_verified':False,'article_count':len(news)}; save_json(dev_news_info,run/'development_news_audit.json')
        samples=[]; locks={}; summary=[]
        for h,meta in metas.items():
            out=run/h; out.mkdir(exist_ok=True)
            for d in ['bundles','epochs','predictions']: (out/d).mkdir(exist_ok=True)
            splits=splits_for(meta,BOUNDS)
            for k,ix in splits.items(): samples.append(dict(horizon=h,split=k,samples=len(ix),first_decision=str(meta.Decision_Time.iloc[ix].min()),last_target=str(meta.Target_Date.iloc[ix].max())))
            lf=out/'locked_selection.json'
            # A completed horizon lock is not retuned during resume.
            if lf.exists():
                lock=read_json(lf)
                if lock['status']=='PASS_VAL' and sha(out/lock['bundle'])!=lock['bundle_sha256']: raise RuntimeError('Locked bundle changed')
            else:
                profiles,rank,manifest=feature_selection(h,meta,splits,out)
                prep=Prepared(meta,splits,F,profiles); records=run_studies(h,prep,out,reg); del prep; gc.collect()
                if DEVICE.type=='cuda': torch.cuda.empty_cache()
                result=choose_policy(h,records,F,meta,splits,out); lock=read_json(lf)
            audit_names=['rf_stability_rank.csv','rf_fold_importance.csv','feature_profiles.csv','model_candidates.csv','strategy_tune_grid.csv','tune_shortlist_before_select.json','validation_shortlist.json','validation_candidates.csv']
            locks[h]={'lock_sha256':sha(lf),'status':lock['status'],'bundle_sha256':lock.get('bundle_sha256'),'audit_sha256':{n:sha(out/n) for n in audit_names}}
            w=lock.get('winner',{}); summary.append(dict(horizon=h,status=lock['status'],model=w.get('architecture'),strategy=w.get('policy',{}).get('name'),route=w.get('route'),schedule=w.get('schedule'),val_tune_pnl=w.get('tune',{}).get('net_pnl_vnd'),val_select_pnl=w.get('select',{}).get('net_pnl_vnd'),val_select_sharpe=w.get('select',{}).get('daily_sharpe'),val_select_trades=w.get('select',{}).get('trades')))
        write_csv(pd.DataFrame(samples),run/'sample_ranges.csv'); write_csv(pd.DataFrame(summary),run/'validation_winners.csv')
        assert_hashes(ih)
        # All three locked before historical holdout evaluation. Store the exact engine used for inference.
        shutil.copy2(__file__,run/'vn30_v11_engine.py')
        (run/'environment.txt').write_text('\n'.join(f'{k}=={v}' for k,v in reg['environment'].items())+'\n',encoding='utf-8')
        lock_now=local_now(); start=HOLDOUT_START; end=HOLDOUT_END
        frozen=dict(version=VERSION,signature=signature,locked_utc=utc_now(),locked_vietnam=str(lock_now),test_start=str(start),test_end_exclusive=str(end),registration_sha256=sha(pre),development_sha256=ih,engine_sha256=engine_digest(),locks=locks,partition_manifest_sha256=sha(pub),sealed_manifest_sha256=partition['sealed_manifest_sha256'],news_revisions=dev_news_info['observed_revisions'],validation_winners_sha256=sha(run/'validation_winners.csv'),historical_data_previously_seen=True,note='V11 development only used mechanically separated pre-Sep data. Historical holdout was previously observed in older project versions; not a globally unseen independent Test.')
        exclusive_json(run/'frozen_manifest.json',frozen); digest=sha(run/'frozen_manifest.json'); (run/'FREEZE_SHA256.txt').write_text(digest+'\n',encoding='utf-8')
        display(pd.DataFrame(summary)); print('FROZEN:',run,'\nSHA256:',digest,'\nHistorical holdout:',start,'to',end,'(exclusive). Record manifest/digest before evaluating; do not change locked artifacts.')
        return frozen
    finally:
        if busy.exists(): busy.unlink()

def verify_freeze(run,expected_digest):
    run=Path(run); p=run/'frozen_manifest.json'
    if not p.exists(): raise RuntimeError('No frozen manifest; complete DEVELOP first')
    if not expected_digest or expected_digest.strip().lower()!=sha(p): raise RuntimeError('Provide the independently recorded freeze SHA256; manifest mismatch')
    m=read_json(p); pre=read_json(run/'development_manifest.json'); reg=pre['registration']
    if sha(run/'development_manifest.json')!=m['registration_sha256'] or engine_digest()!=m['engine_sha256'] or sha(run/'vn30_v11_engine.py')!=m['engine_sha256']: raise RuntimeError('Frozen engine or preregistration changed')
    if pre['signature']!=m['signature'] or sha(run/'validation_winners.csv')!=m['validation_winners_sha256']: raise RuntimeError('Frozen validation manifest changed')
    if reg['environment']!=environment(): raise RuntimeError('Environment differs from locked run; recreate environment.txt before evaluation')
    if set(m['locks'])!=set(HORIZONS): raise RuntimeError('Not all horizons frozen')
    st=pd.Timestamp(m['test_start']); en=pd.Timestamp(m['test_end_exclusive'])
    if m['version']!=VERSION or st!=HOLDOUT_START or en!=HOLDOUT_END or reg['holdout_start']!=str(st) or reg['holdout_end_exclusive']!=str(en): raise RuntimeError('Invalid registered historical interval')
    pub=Path(pre['snapshot_dir'])/'development'/'manifest.json'
    if sha(pub)!=m['partition_manifest_sha256'] or sha(pub)!=pre['partition_manifest_sha256'] or m['sealed_manifest_sha256']!=pre['sealed_manifest_sha256']: raise RuntimeError('Partition manifest changed')
    for h,z in m['locks'].items():
        lp=run/h/'locked_selection.json'
        if sha(lp)!=z['lock_sha256']: raise RuntimeError(f'{h}: lock changed')
        l=read_json(lp)
        for n,digest in z['audit_sha256'].items():
            if sha(run/h/n)!=digest: raise RuntimeError(f'{h}: validation audit changed: {n}')
        if l['status']=='PASS_VAL' and (sha(run/h/l['bundle'])!=z['bundle_sha256'] or l['bundle_sha256']!=z['bundle_sha256']): raise RuntimeError(f'{h}: checkpoint changed')
    assert_hashes(m['development_sha256']); return m,pre


# === V11: mechanically separate historical snapshot; develop from physically separate CSVs ===
HOLDOUT_START=pd.Timestamp('2026-09-01')
HOLDOUT_END=pd.Timestamp('2026-12-06')
SNAP_NAMES=('spot.csv','futures.csv','news.csv')
MIN_HOLDOUT_DAYS=45
VERSION='V11_historical_holdout'

def split_timestamp(chunk,kind,bar_convention):
    if kind=='news':
        if 'published_at' not in chunk: raise KeyError('Missing published_at')
        return parse_series(chunk.published_at.replace('',pd.NA))
    cols={key(c):c for c in chunk.columns}
    tc=next((cols[key(n)] for n in ['timestamp','datetime','FDate','Date','bar_time','time'] if key(n) in cols),None)
    if tc is None: raise KeyError(f'{kind}: missing timestamp')
    ts=chunk[tc].replace('',pd.NA)
    non=ts.dropna().astype(str)
    if key(tc)=='date' and 'time' in cols and len(non) and non.str.fullmatch(r'\d{4}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4}').all():
        ts=ts.astype('string')+' '+chunk[cols['time']].astype('string')
    t=parse_series(ts)
    if bar_convention=='bar_close': t=t-pd.Timedelta(minutes=5)
    return t

def prepare_snapshot(source_paths,snapshot_dir,bar_convention='bar_start'):
    """Mechanical date partition only. No RF, features, return/PnL, model or strategy evaluation.
    Ideally run by a data custodian; historical files were already used in earlier research.
    """
    root=Path(snapshot_dir).expanduser().resolve(); pub=root/'development'/'manifest.json'
    if pub.is_file():
        m=read_json(pub)
        if m['version']!=VERSION or m['bar_convention']!=bar_convention or m['holdout_start']!=str(HOLDOUT_START) or m['holdout_end_exclusive']!=str(HOLDOUT_END): raise RuntimeError('Snapshot configuration mismatch; use a new snapshot folder')
        print('Existing partition found. No holdout CSV read.'); return m
    if root.exists(): raise RuntimeError('Incomplete snapshot folder. Do not overwrite; use a new snapshot ID after inspecting the interruption.')
    if bar_convention not in ('bar_start','bar_close'): raise ValueError('Invalid bar convention')
    src=[Path(p).expanduser().resolve() for p in source_paths]
    if len(src)!=3 or len(set(src))!=3 or not all(p.is_file() for p in src): raise ValueError('Exactly three distinct source files required: Spot, Futures, News')
    source_hashes=[sha(p) for p in src]
    if source_hashes!=KNOWN_DEV_SHA256: raise RuntimeError('Source snapshot does not match the three verified V10 historical CSVs. Check file paths, order, and exact versions.')
    (root/'development').mkdir(parents=True,exist_ok=False); (root/'sealed_holdout').mkdir(exist_ok=False)
    dev_hashes={}; test_hashes={}; dev_rows={}; test_rows={}; invalid_rows={}
    for kind,name,p in zip(('spot','futures','news'),SNAP_NAMES,src):
        dp=root/'development'/name; hp=root/'sealed_holdout'/name
        n_dev=n_hold=n_invalid=0; header=True
        for chunk in pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig',chunksize=20000):
            times=split_timestamp(chunk,kind,bar_convention); valid=times.notna()
            if (times[valid]>=HOLDOUT_END).any(): raise ValueError(f'{kind}: records at/after snapshot end; wrong timestamp convention or wrong snapshot')
            dv=valid&(times<HOLDOUT_START); hv=valid&(times>=HOLDOUT_START)&(times<HOLDOUT_END)
            n_dev+=int(dv.sum()); n_hold+=int(hv.sum()); n_invalid+=int((~valid).sum())
            # Keep the original column strings, including prices and article fields. No preprocessing.
            chunk.loc[dv].to_csv(dp,mode='w' if header else 'a',header=header,index=False,encoding='utf-8')
            chunk.loc[hv].to_csv(hp,mode='w' if header else 'a',header=header,index=False,encoding='utf-8')
            header=False
        if n_dev==0 or n_hold==0: raise ValueError(f'{kind}: one partition empty. Check source and timestamps.')
        dev_rows[name]=n_dev; test_rows[name]=n_hold; invalid_rows[name]=n_invalid
        dev_hashes[name]=sha(dp); test_hashes[name]=sha(hp)
        print(kind,'partitioned; development rows:',n_dev,'; holdout values not analyzed')
    if [sha(p) for p in src]!=source_hashes: raise RuntimeError('Source changed during partition')
    sealed=dict(version=VERSION,holdout_start=str(HOLDOUT_START),holdout_end_exclusive=str(HOLDOUT_END),source_sha256=source_hashes,files_sha256=test_hashes,rows=test_rows)
    seal=root/'sealed_holdout'/'manifest.json'; exclusive_json(seal,sealed)
    manifest=dict(version=VERSION,prepared_utc=utc_now(),historical_data_previously_seen=True,holdout_start=str(HOLDOUT_START),holdout_end_exclusive=str(HOLDOUT_END),bar_convention=bar_convention,source_sha256=source_hashes,files_sha256=dev_hashes,development_rows=dev_rows,invalid_timestamp_rows_excluded=invalid_rows,sealed_manifest_sha256=sha(seal),note='Only mechanical date separation. Holdout was seen in earlier project versions; never claim globally unseen Test.')
    exclusive_json(pub,manifest); print('Prepared:',root,'\nDevelopment and holdout are physically separated. Keep sealed_holdout away from model development.'); return manifest

def development_inputs(snapshot_dir,bar_convention):
    root=Path(snapshot_dir).expanduser().resolve(); p=root/'development'/'manifest.json'; m=read_json(p)
    if m['version']!=VERSION or m['source_sha256']!=KNOWN_DEV_SHA256 or m['bar_convention']!=bar_convention or m['holdout_start']!=str(HOLDOUT_START) or m['holdout_end_exclusive']!=str(HOLDOUT_END): raise RuntimeError('Development partition provenance or bounds mismatch')
    paths=[root/'development'/n for n in SNAP_NAMES]; hh=hashes(paths)
    if {p.name:hh[str(p.resolve())] for p in paths}!=m['files_sha256']: raise RuntimeError('Development CSV changed')
    return root,p,m,paths,hh

def historical_test(run_dir,expected_digest,snapshot_dir=None):
    """One locked winner per horizon. No training, feature selection, calibration or Test reranking."""
    run=Path(run_dir).expanduser().resolve(); frozen,pre=verify_freeze(run,expected_digest); reg=pre['registration']
    start=pd.Timestamp(frozen['test_start']); end=pd.Timestamp(frozen['test_end_exclusive'])
    if (run/'test_completed.json').exists():
        marker=read_json(run/'test_completed.json'); result=run/'historical_qualification.csv'
        if marker['qualification_sha256']!=sha(result): raise RuntimeError('Completed report changed')
        print('Historical holdout already completed; reading report only.'); return pd.read_csv(result)
    if (run/'test_started.json').exists(): raise RuntimeError('Holdout already opened or interrupted. Do not delete marker or retry after inspecting results. Ask reviewer to audit.')
    root=Path(pre['snapshot_dir']).resolve()
    if snapshot_dir is not None and Path(snapshot_dir).expanduser().resolve()!=root: raise ValueError('Snapshot differs from frozen development partition')
    # Freeze is verified BEFORE reading/hashing ANY holdout files in the model pipeline.
    exclusive_json(run/'test_started.json',dict(started_utc=utc_now(),freeze_sha256=expected_digest,holdout_start=str(start),holdout_end_exclusive=str(end),historical_data_previously_seen=True))
    od=run/'historical_audit'; od.mkdir(exist_ok=False)
    seal=root/'sealed_holdout'/'manifest.json'
    if sha(seal)!=frozen['sealed_manifest_sha256']: raise RuntimeError('Sealed manifest changed')
    sm=read_json(seal)
    if sm['version']!=VERSION or sm['holdout_start']!=str(start) or sm['holdout_end_exclusive']!=str(end) or sm['source_sha256']!=KNOWN_DEV_SHA256: raise RuntimeError('Sealed partition mismatch')
    hp=[root/'sealed_holdout'/n for n in SNAP_NAMES]; hh=hashes(hp)
    if {p.name:hh[str(p.resolve())] for p in hp}!=sm['files_sha256']: raise RuntimeError('Holdout bytes changed')
    save_json(hh,od/'holdout_input_sha256.json')
    # Build trailing features using historical context. Never fit on combined data.
    global ROOT_OUT
    ROOT_OUT=od
    ds,df=read_prices(pre['development_paths'],None,start,reg['bar_convention']); aud1=list(PRICE_AUDIT)
    dn=load_articles(pre['development_paths'][2],None,start,'historical')
    sp,fu=read_prices(hp,start,end,reg['bar_convention']); aud2=list(PRICE_AUDIT)
    nnw=load_articles(hp[2],start,end,'historical')
    if aud1 or aud2: write_csv(pd.concat(aud1+aud2,ignore_index=True),od/'price_audit.csv')
    spot=pd.concat([ds,sp],ignore_index=True); fut=pd.concat([df,fu],ignore_index=True)
    news=pd.concat([dn,nnw],ignore_index=True).sort_values('available_at_model_compatible',kind='stable').drop_duplicates('identity',keep='first')
    for p in (spot,fut):
        assert p.Bar_Start.is_monotonic_increasing and p.Bar_Start.is_unique
    f,spec=feature_frame(spot,fut,news,od); metas=build_all_samples(spot,fut,LOOKBACK)
    common=pd.DatetimeIndex(sp.Bar_Start.dt.normalize().unique()).intersection(pd.DatetimeIndex(fu.Bar_Start.dt.normalize().unique())).sort_values()
    if len(common)<MIN_HOLDOUT_DAYS or common.min()>start+pd.Timedelta(days=7) or common.max()<end-pd.Timedelta(days=7): raise ValueError('Incomplete historical holdout or fewer than 45 common sessions')
    codes=fu.Contract.dropna().astype(str); contract_verified=bool(len(codes)==len(fu) and len(set(codes))>=2 and not codes.str.upper().isin(['VN30F1M','F1M','__UNKNOWN__']).any())
    save_json(dict(historical_data_previously_seen=True,common_sessions=len(common),first_session=str(common.min()),last_session=str(common.max()),contract_codes_present=contract_verified,unadjusted_prices_user_confirmed=reg['dev_unadjusted_confirmed'],news='Retrospective publication availability proxy, not verified contemporaneous scoring',exchange_calendar_verified=False,note='All results are historical simulation, not certified independent or live-executable.'),od/'data_verification.json')
    summaries=[]; bt=[]; forecast=[]; stress=[]; signal_summary=[]; long_short=[]; ranges=[]; monthly=[]
    for h,meta in metas.items():
        lock=read_json(run/h/'locked_selection.json'); sub=meta.loc[(meta.Decision_Time>=start)&(meta.Target_Date<end)].reset_index(drop=True)
        sample_days=int(sub.Decision_Time.dt.normalize().nunique())
        if len(sub)<50 or sample_days<MIN_HOLDOUT_DAYS: raise ValueError(f'{h}: inadequate historical holdout samples')
        ranges.append(dict(horizon=h,split='Historical_Test',samples=len(sub),days=sample_days,first_decision=str(sub.Decision_Time.min()),last_target=str(sub.Target_Date.max())))
        if lock['status']!='PASS_VAL':
            summaries.append(dict(horizon=h,model='HOLD',strategy='HOLD_only',validation='NO_PASS_VAL',historical_status='NOT_TESTED_NO_VAL_PASS',test_pnl=0.,test_trades=0,independent_unseen_test=False)); continue
        b=joblib.load(run/h/lock['bundle']); w=lock['winner']; p=apply_route(predict_bundle(b,f,sub),w['route'],w['coef']); p['Predicted_F1M_Close_At_Decision_Proxy']=p.F1M_Ref_Close*np.exp(p.Predicted_F1M_Log_Return)
        d=TradeData(p,w['schedule']); mm,ledger=backtest(d,w['policy'],w['resid'],detail=True); hdir=od/h; hdir.mkdir(exist_ok=False)
        ledger['RawSignalName']=ledger.RawSignal.map({1:'BUY',0:'HOLD',-1:'SELL'})
        ledger['ActualFuturesDirection']=np.sign(ledger.Actual_F1M_Log_Return).astype(int)
        ledger['SignalDirectionCorrect']=np.where(ledger.RawSignal.ne(0),ledger.RawSignal.eq(ledger.ActualFuturesDirection),np.nan)
        write_csv(p,hdir/'test_predictions.csv'); write_csv(ledger,hdir/'test_signals_and_trades.csv'); write_csv(ledger.loc[ledger.Contracts>0],hdir/'executed_trades_only.csv')
        month=ledger.assign(month=ledger.Decision_Time.dt.strftime('%Y-%m')).groupby('month').agg(net_pnl_vnd=('NetPnL','sum'),gross_pnl_vnd=('GrossPnL','sum'),cost_vnd=('TotalCost','sum'),trades=('Contracts','sum')).reset_index(); month.insert(0,'horizon',h); monthly.extend(month.to_dict('records')); write_csv(month,hdir/'monthly_pnl.csv')
        for side,name in [(1,'BUY'),(-1,'SELL')]:
            z=ledger.loc[ledger.Position==side]; pnl=z.NetPnL; gain=pnl[pnl>0].sum(); loss=-pnl[pnl<0].sum()
            long_short.append(dict(horizon=h,side=name,trades=len(z),net_pnl_vnd=float(pnl.sum()),win_rate=float((pnl>0).mean()) if len(z) else np.nan,profit_factor=float(gain/loss) if loss>0 else np.nan))
        for side,name in [(1,'BUY'),(0,'HOLD'),(-1,'SELL')]:
            raw=ledger.RawSignal==side; ex=ledger.Position==side
            signal_summary.append(dict(horizon=h,signal=name,raw_count=int(raw.sum()),executed_count=int(ex.sum()),raw_share_pct=100*raw.mean(),executed_share_pct=100*ex.mean(),raw_direction_accuracy=float(ledger.loc[raw,'SignalDirectionCorrect'].mean()) if side and raw.any() else np.nan,executed_net_pnl=float(ledger.loc[ex,'NetPnL'].sum())))
        bm=backtest(d,FLAT_POLICY,0.); bt.extend([dict(horizon=h,model=w['architecture'],strategy=w['policy']['name'],**mm),dict(horizon=h,model='HOLD',strategy='HOLD_only',**bm)])
        for market,z in forecast_metrics(p).items(): forecast.append(dict(horizon=h,market=market,**z))
        for slip in [0,1,2,3]: stress.append(dict(horizon=h,slippage_ticks_per_side=slip,**backtest(d,w['policy'],w['resid'],slip_ticks=slip)))
        qualifies=strict_pass(mm,w['policy'],h,'Test')
        status='PASS_HISTORICAL' if qualifies else 'FAIL_HISTORICAL'
        summaries.append(dict(horizon=h,model=w['architecture'],strategy=w['policy']['name'],route=w['route'],schedule=w['schedule'],validation='PASS_VAL',val_tune_pnl=w['tune']['net_pnl_vnd'],val_select_pnl=w['select']['net_pnl_vnd'],historical_status=status,positive_after_cost=bool(mm['net_pnl_vnd']>0),test_pnl=mm['net_pnl_vnd'],test_return_pct=mm['return_pct'],test_sharpe=mm['daily_sharpe'],test_dd_pct=mm['max_dd_pct'],test_trades=mm['trades'],test_win_rate=mm['win_rate'],test_profit_factor=mm['profit_factor'],buy=mm['buy'],hold=mm['hold'],sell=mm['sell'],eligible_days=sample_days,independent_unseen_test=False,execution_data_verified=False))
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(2,1,figsize=(12,6),sharex=True); ax[0].plot(ledger.Target_Date,ledger.Equity/1e6); ax[0].set_ylabel('Equity (million VND)'); ax[0].set_title(f'{h} Historical holdout: {w["architecture"]} (previously observed period)'); ax[1].plot(ledger.Target_Date,ledger.DrawdownPct); ax[1].set_ylabel('Closed-trade drawdown (%)'); fig.tight_layout(); fig.savefig(hdir/'equity_drawdown.png',dpi=140); plt.close(fig)
    assert_hashes(hh); verify_freeze(run,expected_digest)
    for name,rows in [('historical_qualification',summaries),('historical_backtest_metrics',bt),('historical_forecast_metrics',forecast),('historical_slippage_sensitivity',stress),('historical_signal_summary',signal_summary),('historical_long_short',long_short),('historical_sample_ranges',ranges),('historical_monthly_pnl',monthly)]:
        write_csv(pd.DataFrame(rows),run/f'{name}.csv')
    exclusive_json(run/'test_completed.json',dict(completed_utc=utc_now(),freeze_sha256=expected_digest,holdout_sha256=hh,qualification_sha256=sha(run/'historical_qualification.csv'),historical_data_previously_seen=True))
    result=pd.DataFrame(summaries); display(result); print('Historical evaluation completed. No model or strategy was re-ranked, retrained, or substituted on the holdout. This is NOT a globally unseen Test.'); return result
# === For web inference: use the locked bundle, exact feature functions, latest completed data ===
def infer_latest(bundle,lock,feature_df,reference_futures_close,anchor_spot_close):
    """Returns raw decision (not executable order); caller enforces session, position and margin."""
    if lock['status']!='PASS_VAL': return {'signal':'HOLD','reason':'No validation-qualified strategy'}
    ff=bundle['feature_names']; lb=bundle['lookback']; x=feature_df[ff].tail(lb).to_numpy(float)
    if len(x)!=lb: raise ValueError('Not enough completed bars')
    z=bundle['input_scaler'].transform(bundle['imputer'].transform(x)).astype('float32'); model=CLASSES[bundle['model_family']](len(ff),**bundle['model_config']).to(DEVICE); model.load_state_dict(bundle['state_dict']); model.eval()
    with torch.inference_mode(): pred=bundle['target_scaler'].inverse_transform(model(torch.as_tensor(z[None],device=DEVICE)).float().cpu().numpy())[0]
    w=lock['winner']; sp,fu=map(float,pred); fu=w['coef']['intercept']+w['coef']['slope']*sp if w['route']=='spot_linear' else fu
    from types import SimpleNamespace
    op=np.asarray([float(reference_futures_close)]); cost=(2*FEE_PER_SIDE+PIT_RATE*VSDC_IM*op*MULTIPLIER)/MULTIPLIER+2*SLIPPAGE_TICKS*TICK
    d=SimpleNamespace(op=op,move=op*np.expm1(fu),cost=cost,fs=np.array([fu]),ss=np.array([sp])); sig,hi,lo=signal_rule(d,w['policy'],w['resid'])
    return dict(signal={1:'BUY',0:'HOLD',-1:'SELL'}[int(sig[0])],spot_log_return=sp,futures_log_return=fu,spot_forecast=anchor_spot_close*np.exp(sp),futures_close_proxy=op[0]*np.exp(fu),expected_points=float(d.move[0]),buy_hurdle=float(hi[0]),sell_hurdle=float(lo[0]),horizon_minutes=bundle['horizon_minutes'],warning='Raw signal only. No live execution guarantee; use actual new scored news, completed bars, locked schedule, risk/position checks.')

def smoke_test():
    """Synthetic tests only. Never opens user CSV, creates a research run, or reports research metrics."""
    import tempfile
    global F, FEATURE_SPEC, RF_TREES, ROOT_OUT, DEVICE
    old_device=DEVICE; DEVICE=torch.device('cpu'); seed_all(13); old_trees=RF_TREES; RF_TREES=3
    old_threads=torch.get_num_threads(); torch.set_num_threads(2)
    try:
        # Model forward / backward on one synthetic batch, all 8 default architectures.
        for name in DEFAULT_BUDGET:
            params={'profile':'standard','lookback':24,'hidden_dim':32,'layers':1,'dropout':.1,'lr':.001,'weight_decay':1e-5,'batch_size':128,'spot_weight':.35,'direction_weight':0.}
            cfg=config_from_params(name,params); net=CLASSES[name](17,**cfg['model_config']); z=net(torch.randn(4,24,17)); assert z.shape==(4,2) and torch.isfinite(z).all(); z.square().mean().backward()
        test_sentiment()
        with tempfile.TemporaryDirectory() as td:
            ROOT_OUT=Path(td); rng=np.random.default_rng(42); days=pd.bdate_range('2025-01-01',periods=90)
            stamps=pd.DatetimeIndex([d+pd.Timedelta(minutes=m) for d in days for m in list(range(555,690,5))+list(range(780,870,5))]); n=len(stamps)
            def make_price(base,noise,contract=False):
                c=base+np.cumsum(rng.normal(0,noise,n)); o=c+rng.normal(0,.2,n); hi=np.maximum(c,o)+.5; lo=np.minimum(c,o)-.5
                p=pd.DataFrame(dict(Bar_Start=stamps,Source_Timestamp=stamps,Open=o,High=hi,Low=lo,Close=c,Volume=rng.integers(100,1000,n)))
                if contract: p['Contract']='SYNTHETIC'
                else: p['Decision_Time']=p.Bar_Start+pd.Timedelta(minutes=5); p['TradeDate']=p.Bar_Start.dt.normalize()
                return p
            sp,fu=make_price(1300,.6),make_price(1302,.7,True)
            nt=pd.date_range(days[0],days[-1]+pd.Timedelta(hours=16),freq='60min'); nw=pd.DataFrame(dict(published_at=nt-pd.Timedelta(minutes=2),available_at_model_compatible=nt,finta_sentiment_score=rng.uniform(-1,1,len(nt)),finta_p_uncertainty=rng.uniform(0,1,len(nt)),field=np.where(np.arange(len(nt))%2,'macro','stock')))
            F,FEATURE_SPEC=feature_frame(sp,fu,nw); metas=build_all_samples(sp,fu,LOOKBACK)
            # Prefix invariance: future bars and news cannot change features at a past time.
            cutoff=2000; pf,_=feature_frame(sp.iloc[:cutoff].copy(),fu.iloc[:cutoff].copy(),nw[nw.available_at_model_compatible<sp.Decision_Time.iloc[cutoff-1]].copy()); np.testing.assert_allclose(F.iloc[:cutoff].to_numpy(float),pf.to_numpy(float),rtol=1e-6,atol=1e-8,equal_nan=True)
            bounds={'Train':(days[0],days[50]),'Val_ES':(days[50],days[60]),'Val_Cal':(days[60],days[70]),'Val_Tune':(days[70],days[80]),'Val_Select':(days[80],days[-1]+pd.Timedelta(days=1))}
            for h,meta in metas.items():
                ix=splits_for(meta,bounds); assert (meta.Target_Date-meta.Decision_Time==pd.Timedelta(minutes=5*HORIZONS[h])).all()
                assert meta.Target_Date.iloc[ix['Train']].max()<meta.Decision_Time.iloc[ix['Val_ES']].min()
            meta=metas['H05']; splits=splits_for(meta,bounds); out=ROOT_OUT/'h'; out.mkdir(); (out/'bundles').mkdir(); (out/'epochs').mkdir(); (out/'predictions').mkdir()
            profiles,rank,man=feature_selection('H05',meta,splits,out)
            prep=Prepared(meta,splits,F,profiles)
            # Check a real training step, Optuna, scaler serialization and inference on synthetic history only.
            study=optuna.create_study(direction='minimize',sampler=optuna.samplers.RandomSampler(seed=42),pruner=optuna.pruners.NopPruner())
            def obj(t): return train_one(prep,suggest(t,'DLinear',profiles),t,42,1,1,out,'H05')
            study.optimize(obj,n_trials=1); assert study.best_trial.state==optuna.trial.TrialState.COMPLETE
            bundle=joblib.load(out/'bundles'/study.best_trial.user_attrs['bundle']); p=predict_bundle(bundle,F,meta.iloc[splits['Val_Cal']]); d=TradeData(p,'adaptive'); pol=dict(name='smoke',family='cost_aware',kind='cost',kb=0.,ks=0.,bb=0.,bs=0.)
            p['F1M_Exit_Close']*=1.01; p['F1M_Entry_Open']*=1.02; altered=TradeData(p,'adaptive'); assert np.array_equal(signal_rule(d,pol,0)[0],signal_rule(altered,pol,0)[0])
            mm,z=backtest(d,pol,0,detail=True); assert np.isclose(z.NetPnL.sum(),z.GrossPnL.sum()-z.TotalCost.sum()); active=z[z.Contracts>0]; assert (active.Decision_Time.iloc[1:].to_numpy()>=active.Target_Date.iloc[:-1].to_numpy()).all(); assert backtest(d,FLAT_POLICY,0)['net_pnl_vnd']==0
            rec=dict(id='DLinear_000',family='DLinear',bundle=study.best_trial.user_attrs['bundle'],objective=study.best_value,params=study.best_trial.params,best_epoch=1)
            choose_policy('H05',[rec],F,meta,splits,out); assert (out/'locked_selection.json').exists()
        print('PASS: eight architectures, causal feature prefix, three horizons, purged splits, RF, Optuna, scaler/bundle, entry/exit-independent signal, fee reconciliation and policy locking. Synthetic only.')
    finally:
        DEVICE=old_device; RF_TREES=old_trees; torch.set_num_threads(old_threads)
