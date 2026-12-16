#!/usr/bin/env python3
"""
Alibaba cluster-trace-v2018 batch_instance dosyasinin ozetini cikarir.

"""
import argparse, os, sys, time
from collections import Counter
import numpy as np
import pandas as pd

INST = ["instance_name", "task_name", "job_name", "task_type", "status",
        "start_time", "end_time", "machine_id", "seq_no", "total_seq_no",
        "cpu_avg", "cpu_max", "mem_avg", "mem_max"]
TASK = ["task_name", "instance_num", "job_name", "task_type", "status",
        "start_time", "end_time", "plan_cpu", "plan_mem"]
# Sure histogrami icin kutu sinirlari (saniye): 0, 1, 2, 5, 10, ... ~1e7
KUTU = np.r_[-np.inf, 0, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600,
             7200, 21600, 43200, 86400, 259200, 691200, np.inf]


def secili(job, oran):
    h = pd.util.hash_pandas_object(job, index=False).to_numpy()
    return (h % np.uint64(oran)) == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("--task", help="batch_task.csv (orneklenen islerin task satirlari icin)")
    ap.add_argument("--out", default="instance_ozet")
    ap.add_argument("--oran", type=int, default=1000, help="1/oran is orneklenir")
    ap.add_argument("--max-satir", type=int, default=0, help="0 = hepsi")
    ap.add_argument("--parca", type=int, default=2_000_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with open(a.instance, "r", encoding="utf-8", errors="replace") as f, \
         open(os.path.join(a.out, "ilk_satirlar.csv"), "w", encoding="utf-8") as g:
        for _, satir in zip(range(50), f):
            g.write(satir)

    n = 0; bos_zaman = 0; negatif = 0
    durum, tip = Counter(), Counter()
    makine, yeniden = set(), Counter()
    tmin, tmax = np.inf, -np.inf
    hist = np.zeros(len(KUTU) - 1, dtype=np.int64)
    ornek_yol = os.path.join(a.out, "ornek_instance.csv")
    ornek_is = set(); ilk = True; t0 = time.time()

    okuyucu = pd.read_csv(a.instance, header=None, names=INST, chunksize=a.parca,
                          dtype={"task_type": str, "status": str, "machine_id": str},
                          on_bad_lines="skip")
    for p in okuyucu:
        if a.max_satir and n >= a.max_satir:
            break
        n += len(p)
        durum.update(p.status.fillna("NA").value_counts().to_dict())
        tip.update(p.task_type.fillna("NA").value_counts().to_dict())
        makine.update(p.machine_id.dropna().unique())
        yeniden.update(p.total_seq_no.fillna(-1).astype(int).clip(upper=10).value_counts().to_dict())

        st, en = p.start_time, p.end_time
        gecerli = st.notna() & en.notna() & (st > 0) & (en > 0)
        bos_zaman += int((~gecerli).sum())
        if gecerli.any():
            tmin = min(tmin, st[gecerli].min()); tmax = max(tmax, en[gecerli].max())
            sure = (en - st)[gecerli & (p.status == "Terminated")]
            negatif += int((sure < 0).sum())
            hist += np.histogram(sure, bins=KUTU)[0]

        s = p[secili(p.job_name.fillna(""), a.oran)]
        if len(s):
            s.to_csv(ornek_yol, mode="w" if ilk else "a", header=ilk, index=False)
            ilk = False; ornek_is.update(s.job_name.unique())
        print(f"\r{n:,} satir, {time.time()-t0:,.0f} sn", end="", flush=True)
    print()

    with open(os.path.join(a.out, "ozet.txt"), "w", encoding="utf-8") as g:
        w = lambda *x: print(*x, file=g)
        w(f"Okunan satir: {n:,}" + (" (--max-satir ile sinirli)" if a.max_satir else ""))
        w(f"Makine sayisi: {len(makine):,}")
        w(f"Zaman araligi (gecerli satirlar): {tmin:,.0f} - {tmax:,.0f}  "
          f"(saniye kabul edilirse {(tmax-tmin)/86400:.2f} gun)")
        w(f"Baslangic ya da bitis zamani eksik/0 olan satir: {bos_zaman:,}")
        w(f"Terminated olup suresi negatif olan satir: {negatif:,}")
        w("\nDurum:");  [w(f"  {k}: {v:,}") for k, v in durum.most_common()]
        w("\nTask tipi:"); [w(f"  {k}: {v:,}") for k, v in tip.most_common()]
        w("\ntotal_seq_no (10 = 10 ve ustu):")
        [w(f"  {k}: {v:,}") for k, v in sorted(yeniden.items())]
        w("\nTerminated instance sure dagilimi (sn):")
        top = hist.sum()
        for lo, hi, c in zip(KUTU[:-1], KUTU[1:], hist):
            w(f"  [{lo:>9.0f}, {hi:>9.0f}) {c:>14,}  %{100*c/max(top,1):5.2f}")
        w(f"\nOrneklenen is: {len(ornek_is):,} (binde {1000/a.oran:g})")

    if a.task and ornek_is:
        parcalar = []
        for p in pd.read_csv(a.task, header=None, names=TASK, chunksize=a.parca,
                             dtype={"task_type": str, "status": str}):
            parcalar.append(p[p.job_name.isin(ornek_is)])
        pd.concat(parcalar).to_csv(os.path.join(a.out, "ornek_task.csv"), index=False)

    print(open(os.path.join(a.out, "ozet.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
