#!/usr/bin/env python3

import argparse, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_analiz import oku_dag, senaryo_olcut, kuyruk, alt_sinir, havuz_smax, ayar_oku  # noqa: E402
from yontem_karsilastir import gorevler  # noqa: E402

OLC = [("ia_med", "ia medyan"), ("ia_p95", "ia P95"), ("ia_ort", "ia ort"), ("is_ort", "is ort"),
       ("is_med", "is medyan"), ("is_p95", "is P95")]


def topla(klasorler, yontemler, kenar, tohum, beklenen):
    G = {}
    for k in klasorler:
        a = json.load(open(os.path.join(k, "ayarlar.json")))
        Gk = {x: v for x, v in gorevler(k).items() if x[2] in yontemler}
        if Gk and a.get("kenar") != kenar:
            sys.exit(f"{k}: kenar {a.get('kenar')}; beklenen {kenar}.")
        ys = {x[2] for x in Gk}
        G = {x: v for x, v in G.items() if x[2] not in ys}
        G.update(Gk)
    for x, (r, _) in G.items():
        if r.get("dag_tohum") != tohum:
            sys.exit(f"{x}: DAG tohumu {r.get('dag_tohum')}, --dag {tohum}.")
    for y in yontemler:
        n = sum(1 for x in G if x[2] == y)
        if beklenen and n != beklenen:
            sys.exit(f"k = {kenar}: {y} icin {n} gorev; beklenen {beklenen}.")
    return G


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k075", required=True, help="k = 0,75 S2 klasorleri (virgulle; sonraki oncelikli)")
    ap.add_argument("--k100", required=True, help="k = 1,00 S2 klasorleri")
    ap.add_argument("--dag", required=True)
    ap.add_argument("--yeni", default="ky")
    ap.add_argument("--referans", default="lpt,agirlik")
    ap.add_argument("--beklenen-gorev", type=int, default=0)
    ap.add_argument("--out", default="k100_analiz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in ("rapor.txt", "olcutler.csv", "yapi.csv"):
        if os.path.exists(os.path.join(a.out, f)):
            os.remove(os.path.join(a.out, f))
    refs = a.referans.split(",")
    yontemler = [a.yeni] + refs
    tohum = json.load(open(os.path.join(a.dag, "dugumler_meta.json")))["tohum"]
    ndays = int(json.load(open(os.path.join(a.k100.split(",")[0], "ayarlar.json"))).get("ndays", 1))
    G = {"075": topla(a.k075.split(","), yontemler, "075", tohum, a.beklenen_gorev),
         "100": topla(a.k100.split(","), yontemler, "100", tohum, a.beklenen_gorev)}
    gr = sorted({(g, r) for g, r, _ in G["100"]})
    if gr != sorted({(g, r) for g, r, _ in G["075"]}):
        sys.exit("iki k'de (gun, rho) kumeleri farkli.")
    satir, yapi = [], {}
    for g, rho in gr:
        D = {k: oku_dag(a.dag, g, ndays, k) for k in ("075", "100")}
        c = ["job", "is_akisi", "dugum", "boyut"]
        if not D["075"][c].reset_index(drop=True).equals(D["100"][c].reset_index(drop=True)):
            sys.exit(f"gun {g}: iki k'de dugum / is akisi / esleme ayni degil.")
        for e7, e1 in zip(D["075"].eb, D["100"].eb):
            if not set(e7.split()) <= set(e1.split()):
                sys.exit(f"gun {g}: 0,75 kenarlari 1,00'in alt kumesi degil.")
        I = {(k, y): pd.read_csv(G[k][(g, rho, y)][1]) for k in ("075", "100") for y in yontemler}
        ref = I[("075", yontemler[0])][["job", "submit", "runtime", "soft"]].sort_values("job").reset_index(drop=True)
        for key, x in I.items():
            if not ref.equals(x[["job", "submit", "runtime", "soft"]].sort_values("job").reset_index(drop=True)):
                sys.exit(f"gun {g} rho {rho}: {key} girdileri ayni degil.")
        sm = {havuz_smax(ayar_oku(G[kk][(g, rho, y)][0]["_klasor"]), g, rho, G[kk][(g, rho, y)][0], x, f"{y} k {kk}")
              for (kk, y), x in I.items()}
        if len(sm) != 1:
            sys.exit(f"gun {g} rho {rho}: VM havuzlari farkli.")
        smax = sm.pop()
        if g not in yapi:
            ref_I = I[("075", yontemler[0])]
            cok = D["075"].boyut >= 2
            lb = {k: alt_sinir(ref_I, D[k][D[k].boyut >= 2], smax, True) for k in ("075", "100")}
            ne = {k: int(sum(len(e.split()) for e in D[k].eb)) for k in ("075", "100")}
            yapi[g] = {"gun": g, "kenar_075": ne["075"], "kenar_100": ne["100"], "is_akisi_cok": int(len(lb["075"])),
                       **{f"lb_{s}_{k}": f(lb[k]) for k in ("075", "100") for s, f in
                          (("ort", np.mean), ("p95", lambda x: np.percentile(x, 95)), ("max", np.max))},
                       "lb_degisen_pay": float((lb["100"].reindex(lb["075"].index) > lb["075"] * (1 + 1e-9)).mean()),
                       "lb_artis_ort_sn": float((lb["100"].reindex(lb["075"].index) - lb["075"]).mean())}
        t0 = np.floor(min(x.submit.min() for x in I.values()) / 86400) * 86400
        t1, tson = t0 + ndays * 86400, max(x.start.max() for x in I.values())
        for (k, y), x in I.items():
            o, J, _ = senaryo_olcut(x, D[k], smax, True)
            rj = G[k][(g, rho, y)][0]
            if not (np.isclose(o["is_ort"], rj["ort_akis"]) and np.isclose(o["ia_ort"], rj["ort_is_akisi_akis_cok"])):
                sys.exit(f"gun {g} rho {rho} {y} k {k}: ortalamalar simulator ozetiyle ayni degil.")
            kg = kuyruk(J, t0, t1); ko = kuyruk(J, t0, tson)
            satir.append({"gun": g, "rho": rho, "yontem": y, "k": k, **o, "kuyruk_n_gelis": kg[0],
                          "kuyruk_max": ko[1], "kuyruk_alan_sa": ko[2]})
    M = pd.DataFrame(satir)
    M.to_csv(os.path.join(a.out, "olcutler.csv"), index=False)
    Y = pd.DataFrame(list(yapi.values()))
    Y.to_csv(os.path.join(a.out, "yapi.csv"), index=False)
    L = []; w = L.append
    w(f"DAG tohumu {tohum}; {len(gr)} (gun, rho) x {len(yontemler)} yontem x 2 k; denetimler gecti "
      f"(dugumler/esleme ayni, 0,75 kenarlari 1,00'in alt kumesi, girdiler ayni).")
    w("\n== 1. Yapi (cok dugumlu is akislari; LB gercek surelerle, en hizli VM; sn) ==")
    w(f"  {'gun':>5}{'is akisi':>10}{'kenar 075':>11}{'kenar 100':>11}{'LB ort 075':>12}{'100':>10}{'LB P95 075':>12}"
      f"{'100':>10}{'LB max 075':>12}{'100':>10}{'LB degisen':>12}")
    for r in Y.itertuples():
        w(f"  {r.gun:>5}{r.is_akisi_cok:>10,}{r.kenar_075:>11,}{r.kenar_100:>11,}{r.lb_ort_075:>12,.0f}{r.lb_ort_100:>10,.0f}"
          f"{r.lb_p95_075:>12,.0f}{r.lb_p95_100:>10,.0f}{r.lb_max_075:>12,.0f}{r.lb_max_100:>10,.0f}"
          f"{r.lb_degisen_pay:>11.1%}")
    w("\n== 2. Hazir kuyruk ve bekleme, k = 0,75 -> 1,00 (pencereler arasinda medyan; kuyruk ayni araliklarda) ==")
    w(f"  {'rho':<5}{'yontem':<9}{'kuyruk ort (gelis)':>22}{'kuyruk alani (is x sa)':>26}{'en buyuk':>16}"
      f"{'oncul ort (sn)':>20}{'kuyruk bekleme (sn)':>22}")
    for (rho, y), g in M.groupby(["rho", "yontem"]):
        A, B = g[g.k == "075"], g[g.k == "100"]
        w(f"  {rho:<5}{y:<9}{f'{A.kuyruk_n_gelis.median():,.1f} -> {B.kuyruk_n_gelis.median():,.1f}':>22}"
          f"{f'{A.kuyruk_alan_sa.median():,.0f} -> {B.kuyruk_alan_sa.median():,.0f}':>26}"
          f"{f'{A.kuyruk_max.median():,.0f} -> {B.kuyruk_max.median():,.0f}':>16}"
          f"{f'{A.oncul_ort.median():,.0f} -> {B.oncul_ort.median():,.0f}':>20}"
          f"{f'{A.kuyruk_ort.median():,.0f} -> {B.kuyruk_ort.median():,.0f}':>22}")
    X = M.set_index(["gun", "rho", "yontem", "k"])
    gunler = sorted(M.gun.unique())
    w(f"\n== 3. Eslestirilmis fark {a.yeni} - ref (%), iki k yan yana (+ = {a.yeni} daha kotu) ==")
    for ref in refs:
        w(f"-- {a.yeni} - {ref}: pencereler arasi medyan [iyi pencere /6]; isareti iki k'de ayni kalan pencere")
        w(f"  {'rho':<5}{'olcut':<11}{'k = 0,75':>18}{'k = 1,00':>18}{'ayni isaret':>14}")
        for rho in sorted(M.rho.unique()):
            for c, ad in OLC:
                d = {k: [100 * (X.loc[(g, rho, a.yeni, k), c] - X.loc[(g, rho, ref, k), c]) / X.loc[(g, rho, ref, k), c]
                         for g in gunler] for k in ("075", "100")}
                if not all(np.isfinite(v) for k in d for v in d[k]):
                    sys.exit(f"{ref} {rho} {c}: yuzde fark tanimsiz (referans 0).")
                ayni = sum(np.sign(x) == np.sign(z) for x, z in zip(d["075"], d["100"]))
                h = [f"{np.median(d[k]):+.1f}% [{sum(x < 0 for x in d[k])}]" for k in ("075", "100")]
                w(f"  {rho:<5}{ad:<11}{h[0]:>18}{h[1]:>18}{f'{ayni}/{len(gunler)}':>14}")
    w("\n== 4. Yontem basina k = 1,00 - 0,75 degisimi (%; pencereler arasi medyan [en kucuk, en buyuk]) ==")
    w(f"  {'rho':<5}{'yontem':<9}" + "".join(f"{ad:>22}" for _, ad in OLC))
    for rho in sorted(M.rho.unique()):
        for y in yontemler:
            h = []
            for c, _ in OLC:
                v = [100 * (X.loc[(g, rho, y, "100"), c] - X.loc[(g, rho, y, "075"), c]) / X.loc[(g, rho, y, "075"), c]
                     for g in gunler]
                h.append(f"{np.median(v):+.1f} [{min(v):+.1f},{max(v):+.1f}]")
            w(f"  {rho:<5}{y:<9}" + "".join(f"{x:>22}" for x in h))
    metin = "\n".join(L)
    open(os.path.join(a.out, "rapor.txt"), "w", encoding="utf-8").write(metin + "\n")
    print(metin)


if __name__ == "__main__":
    main()
