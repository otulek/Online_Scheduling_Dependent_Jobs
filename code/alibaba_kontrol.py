#!/usr/bin/env python3
"""Alibaba cluster-trace-v2018 orneklem kontrolu (instance_ozet.py ciktilari uzerinde).
Kullanim: python alibaba_kontrol.py ornek_instance.csv ornek_task.csv
Orneklem: instance_ozet.py, job_name hash'ine gore binde 1 is secer; secilen islerin butun
task ve instance satirlari alinir. Kenarlar task adlarindan cikarilir: M3_1_2 -> 1->3, 2->3;
'task_...' adlari bagimsiz gorevdir. Ayni is icinde bulunmayan ebeveynler atilir."""
import sys, re, numpy as np, pandas as pd
I=pd.read_csv(sys.argv[1]); T=pd.read_csv(sys.argv[2])
print(f"is {T.job_name.nunique():,}, task {len(T):,}, instance {len(I):,}")
pat=re.compile(r'^[A-Za-z]+(\d+)((?:_\d+)*)$')
def coz(n):
    n=str(n)
    if n.startswith('task_'): return None
    m=pat.match(n); return (int(m.group(1)),[int(x) for x in m.group(2).split('_') if x]) if m else None
T['p']=T.task_name.map(coz)
print(f"DAG adli task payi %{100*T.p.notna().mean():.1f}")
E_=[]
for j,g in T[T.p.notna()].groupby('job_name'):
    ad={v[0]:t for v,t in zip(g.p,g.task_name)}
    E_+=[(j,ad[q],t) for v,t in zip(g.p,g.task_name) for q in v[1] if q in ad]
E_=pd.DataFrame(E_,columns=['job','par','ch']); print(f"kenar {len(E_):,} ({E_.job.nunique():,} is)")
# gorev duzeyi (batch_task zamanlari, ikisi de Terminated ve zamanlar > 0)
Tt=T.set_index(['job_name','task_name'])
a=Tt.loc[list(zip(E_.job,E_.par))]; b=Tt.loc[list(zip(E_.job,E_.ch))]
A=a[['start_time','end_time','status']].to_numpy(); B=b[['start_time','status']].to_numpy()
ok=(A[:,0]>0)&(A[:,1]>0)&(B[:,0]>0)&(A[:,2]=='Terminated')&(B[:,1]=='Terminated')
pe,ps,cs=A[ok,1].astype(float),A[ok,0].astype(float),B[ok,0].astype(float)
print(f"gorev duzeyi, {ok.sum():,} kenar: cocuk ebeveyn bitmeden basliyor %{100*np.mean(cs<pe):.1f} (medyan {np.median((pe-cs)[cs<pe]):.0f} sn once); cocuk ebeveynden sonra basliyor %{100*np.mean(cs>=ps):.1f}")
# instance duzeyi (baslangic ve bitisi > 0 olan instance'lar)
V=I[(I.start_time>0)&(I.end_time>0)].groupby(['job_name','task_name']).agg(ilk_bas=('start_time','min'),ilk_bit=('end_time','min'),son_bit=('end_time','max'))
k=[(j,p) in V.index and (j,c) in V.index for j,p,c in E_.itertuples(index=False)]
F=E_[k]; P=V.loc[list(zip(F.job,F.par))]; C=V.loc[list(zip(F.job,F.ch))]
x=C.ilk_bas.to_numpy()<P.son_bit.to_numpy(); y=C.ilk_bas.to_numpy()<P.ilk_bit.to_numpy()
print(f"instance duzeyi, {len(F):,} kenar: cocugun ilk instance'i ebeveynin son instance'i bitmeden basliyor %{100*x.mean():.1f}; bunlarin %{100*y[x].mean():.1f}'inde ebeveynin hicbir instance'i bitmemis")
