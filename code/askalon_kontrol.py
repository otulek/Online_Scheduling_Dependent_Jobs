#!/usr/bin/env python3
"""ASKALON (Workflow Trace Archive, Parquet) izinin model uyumluluk kontrolu.
Kullanim: python askalon_kontrol.py tasks.parquet task-states.parquet workflows.parquet
Hesaplar: boyutlar, kenarlar, kenar yonu ile zaman tutarliligi, gonderim=baslangic,
gorev zamanlari ile is akisi gonderim zamani arasindaki Spearman, sure ve tahmin alanlari."""
import sys, warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
T=pd.read_parquet(sys.argv[1]); S=pd.read_parquet(sys.argv[2]); W=pd.read_parquet(sys.argv[3])
print(f"is akisi {len(W):,}, gorev {len(T):,}, kullanici {T.user_id.nunique()}, site {T.submission_site.nunique()}")
ws=pd.to_datetime(W.ts_submit,unit='ms'); print("is akisi gonderim araligi:",ws.min(),"-",ws.max(),f"({(ws.max()-ws.min()).days} gun)")
print("gorev sayisi/is akisi: medyan",int(W.task_count.median()),"en buyuk",W.task_count.max(),"tek gorevli",int((W.task_count==1).sum()))
X=T[['id','workflow_id','ts_submit','runtime','wait_time','parents']].merge(S[['task_id','ts_start','ts_end']],left_on='id',right_on='task_id')
print("gonderim = baslangic:",f"%{100*(X.ts_submit==X.ts_start).mean():.1f}","| wait_time != 0:",f"%{100*(X.wait_time!=0).mean():.1f}")
print("runtime alani 0 olan gorev:",int((X.runtime==0).sum()),"| ts_end = ts_start olan:",int((X.ts_end==X.ts_start).sum()))
for c in ['memory_requested','disk_space_requested','resource_used','energy_consumption']:
    print(f"{c}: tekil degerler {sorted(T[c].unique())[:3]}")
print("tahmin/walltime alani:",[c for c in T.columns if any(k in c.lower() for k in ('wall','estim','request_time','limit'))] or "yok")
# kenarlar: parents listesi -> (ebeveyn, cocuk)
idx=X.set_index('id')
E=[(p,c) for c,ps in zip(X.id,X.parents) for p in ps]
E=pd.DataFrame(E,columns=['p','c']); ok=E.p.isin(idx.index)&E.c.isin(idx.index)
print(f"kenar {len(E):,}, gorev kumesi disina isaret eden {int((~ok).sum())}")
E=E[ok]
ayni=(idx.loc[E.p,'workflow_id'].to_numpy()==idx.loc[E.c,'workflow_id'].to_numpy()).mean()
ps,pe=idx.loc[E.p,'ts_start'].to_numpy(),idx.loc[E.p,'ts_end'].to_numpy()
cs,ce=idx.loc[E.c,'ts_start'].to_numpy(),idx.loc[E.c,'ts_end'].to_numpy()
print(f"ayni is akisi icinde: %{100*ayni:.1f}")
print(f"kayitli yonle ebeveyn, cocuk bittikten sonra basliyor (ps >= ce): %{100*np.mean(ps>=ce):.1f}")
print(f"kayitli yonle tutarli (cs >= pe): %{100*np.mean(cs>=pe):.1f}")
print(f"cakisan: %{100*np.mean((ps<ce)&(cs<pe)):.1f}")
g=X.groupby('workflow_id').agg(ilk=('ts_start','min'),orta=('ts_start','median'),son=('ts_end','max')).join(W.set_index('id').ts_submit)
for c,ad in [('ilk','ilk gorev baslangici'),('orta','medyan gorev baslangici'),('son','son gorev bitisi')]:
    print(f"Spearman({ad}, is akisi gonderimi), {len(g):,} is akisi = {spearmanr(g[c],g.ts_submit).correlation:.3f}")
print(f"Spearman(gorev baslangici, is akisi gonderimi), gorev duzeyi = {spearmanr(X.ts_start,X.workflow_id.map(W.set_index('id').ts_submit)).correlation:.3f}")
ev=np.r_[np.c_[X.ts_start,np.ones(len(X))],np.c_[X.ts_end,-np.ones(len(X))]]
ev=ev[np.lexsort((ev[:,1],ev[:,0]))]
print("kayitli zamanlarla ayni anda calisan en fazla gorev:",int(np.cumsum(ev[:,1]).max()))
d=(X.ts_end-X.ts_start); print("gorev suresi medyan",d.median(),"en buyuk",d.max(),"(birim belirsiz)")
