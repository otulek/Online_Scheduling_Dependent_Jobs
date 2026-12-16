#!/usr/bin/env python3

import argparse, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_analiz import oku_dag, havuz_smax, ayar_oku  # noqa: E402
from yontem_karsilastir import gorevler  # noqa: E402

TOL = 1e-6


def is_akisi_hiz(I, D, smax):
    d = D[D.boyut >= 2].merge(I[["job", "submit", "end", "runtime", "hiz"]], on="job", how="left")
    d = d.sort_values(["is_akisi", "dugum"])
    sonuc = []
    for w, g in d.groupby("is_akisi", sort=False):
        Llb, Lh, onc, sl = {}, {}, {}, {}
        for dn, p, s, eb in zip(g.dugum.tolist(), g.runtime.tolist(), g.hiz.tolist(), g.eb.tolist()):
            ps = [int(x) for x in eb.split()]
            if any(q not in Llb for q in ps):
                sys.exit(f"is akisi {w}: ebeveyn numarasi cocuktan kucuk degil.")
            b = max(ps, key=lambda q: (Llb[q], -q)) if ps else None
            Llb[dn] = p / smax + (Llb[b] if b is not None else 0.0)
            Lh[dn] = p / s + (max(Lh[q] for q in ps) if ps else 0.0)
            onc[dn] = b
            sl[dn] = (p, s)
        son = max(Llb, key=lambda k: (Llb[k], -k))
        lb, yol = Llb[son], []
        while son is not None:
            yol.append(son); son = onc[son]
        hp = sum(sl[k][0] / sl[k][1] for k in yol) - lb
        yt = sum(sl[k][0] for k in yol)
        yv = sum(sl[k][0] for k in yol if sl[k][1] < smax)
        F = g.end.max() - g.submit.min()
        sonuc.append((w, F, lb, max(Lh.values()), hp, yv / yt if yt > 0 else 0.0))
    return pd.DataFrame(sonuc, columns=["is_akisi", "F", "LB", "LB_hiz", "hiz_P", "yavas_pay"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kume", action="append", required=True, help="klasor1,klasor2,...,dag")
    ap.add_argument("--yontemler", default="ky,agirlik,greedy,lpt")
    ap.add_argument("--out", default="hiz_payi")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in ("rapor.txt", "olcutler.csv"):
        if os.path.exists(os.path.join(a.out, f)):
            os.remove(os.path.join(a.out, f))
    yontemler = a.yontemler.split(",")
    satir = []
    for k in a.kume:
        *klasorler, dag = k.split(",")
        tohum = json.load(open(os.path.join(dag, "dugumler_meta.json")))["tohum"]
        kenar = json.load(open(os.path.join(klasorler[0], "ayarlar.json")))["kenar"]
        ndays = int(json.load(open(os.path.join(klasorler[0], "ayarlar.json"))).get("ndays", 1))
        G = {}
        for kl in klasorler:                     # ayni yontem birden fazla klasorde varsa sonraki
            Gk = {x: v for x, v in gorevler(kl).items() if x[2] in yontemler}
            ys = {x[2] for x in Gk}
            G = {x: v for x, v in G.items() if x[2] not in ys}
            G.update(Gk)
        for (gun, rho, y), (r, yolu) in sorted(G.items()):
            if r.get("dag_tohum") != tohum:
                sys.exit(f"{yolu}: DAG tohumu {r.get('dag_tohum')}, --dag {tohum}.")
            I = pd.read_csv(yolu)
            D = oku_dag(dag, gun, ndays, kenar)
            smax = havuz_smax(ayar_oku(r["_klasor"]), gun, rho, r, I, yolu)
            W = is_akisi_hiz(I, D, smax)
            uz = W.F - W.LB
            hz = W.LB_hiz - W.LB
            bk = W.F - W.LB_hiz
            if not np.isclose(uz.mean(), r["ort_alt_sinira_uzaklik_cok"]):
                sys.exit(f"{yolu}: F - LB ortalamasi simulator ozetiyle ayni degil (s_max {smax}).")
            if (bk < -TOL * np.maximum(1, W.F)).any() or (W.hiz_P > hz + TOL * np.maximum(1, W.F)).any() \
                    or (hz < -TOL * np.maximum(1, W.F)).any():
                sys.exit(f"{yolu}: ayristirma denetimi tutmadi.")
            q = W.F >= np.percentile(W.F, 95)
            top = max(uz.sum(), 1e-9); topq = max(uz[q].sum(), 1e-9)
            satir.append({"dag_tohum": tohum, "gun": gun, "rho": rho, "yontem": y, "is_akisi": len(W),
                          "uzaklik_ort": uz.mean(), "hizP_ort": W.hiz_P.mean(), "hizyol_ort": hz.mean(),
                          "bekleme_ort": bk.mean(), "pay_hizP": W.hiz_P.sum() / top, "pay_hizyol": hz.sum() / top,
                          "pay_hizyol_kuyruk": hz[q].sum() / topq, "pay_hizP_kuyruk": W.hiz_P[q].sum() / topq,
                          "yavas_pay": W.yavas_pay.mean(), "yavas_pay_kuyruk": W.yavas_pay[q].mean()})
    M = pd.DataFrame(satir)
    M.to_csv(os.path.join(a.out, "olcutler.csv"), index=False)
    L = []; w = L.append
    w(f"DAG tohumlari: {sorted(int(x) for x in M.dag_tohum.unique())}; kosu: {len(M)}; denetimler gecti.")
    w("Kosu basina hesaplanip (tohum x pencere) kosulari arasinda medyan [en kucuk, en buyuk]. Sureler sn.")
    w("pay_* = sum parca / sum (F - LB); kuyruk = F >= kosudaki P95 olan is akislari.")
    for rho in sorted(M.rho.unique()):
        w(f"\n== rho {rho} ==")
        w(f"  {'yontem':<9}{'F-LB ort':>10}{'hiz_P ort':>11}{'LBhiz-LB':>10}{'bekleme':>10}{'pay hiz_P':>11}"
          f"{'pay hizyol':>12}{'kuyruk: hiz_P':>15}{'hizyol':>9}{'yavas pay':>11}{'kuyruk':>8}")
        for y in yontemler:
            g = M[(M.rho == rho) & (M.yontem == y)]
            if g.empty:
                continue
            w(f"  {y:<9}{g.uzaklik_ort.median():>10,.0f}{g.hizP_ort.median():>11,.0f}{g.hizyol_ort.median():>10,.0f}"
              f"{g.bekleme_ort.median():>10,.0f}{g.pay_hizP.median():>10.1%}{g.pay_hizyol.median():>12.1%}"
              f"{g.pay_hizP_kuyruk.median():>14.1%}{g.pay_hizyol_kuyruk.median():>9.1%}"
              f"{g.yavas_pay.median():>11.1%}{g.yavas_pay_kuyruk.median():>8.1%}")
        g = M[M.rho == rho]
        w(f"  pay hizyol, butun yontemler: kosular arasi [{g.pay_hizyol.min():.1%}, {g.pay_hizyol.max():.1%}]")
    metin = "\n".join(L)
    open(os.path.join(a.out, "rapor.txt"), "w", encoding="utf-8").write(metin + "\n")
    print(metin)


if __name__ == "__main__":
    main()
