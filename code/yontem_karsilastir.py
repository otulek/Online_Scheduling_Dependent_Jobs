#!/usr/bin/env python3

import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_analiz import oku_dag, senaryo_olcut, havuz_smax, ayar_oku  # noqa: E402

OLC = [("ia_med", "ia medyan"), ("ia_p95", "ia P95"), ("ia_ort", "ia ort"), ("is_ort", "is ort"),
       ("is_med", "is medyan"), ("is_p95", "is P95")]
SANIYE = [("uzaklik_med", "uzaklik med"), ("uzaklik_ort", "uzaklik ort")]   # referans 0 olabilir: fark saniye


def gorevler(d):
    G = {}
    for p in glob.glob(os.path.join(d, "gorevler", "*.json")):
        r = json.load(open(p))
        isl = os.path.join(d, "isler", os.path.basename(p)[:-5] + ".csv.gz")
        if r["tohum"] == 0 and os.path.exists(isl):
            r["_klasor"] = d
            G[(r["gun"], r["rho"], r["yontem"])] = (r, isl)
    return G


def kume_oku(klasorler, dag, yontemler, beklenen):
    """klasorler: S2 cikti klasorleri; ayni yontem birden fazlasinda varsa SONRAKI klasordeki kullanilir."""
    ad = "[" + " + ".join(klasorler) + "]"
    tohum = json.load(open(os.path.join(dag, "dugumler_meta.json")))["tohum"]
    A = [json.load(open(os.path.join(k, "ayarlar.json"))) for k in klasorler]
    a0 = A[0]
    ndays = int(a0.get("ndays", 1))
    if any(int(x.get("ndays", 1)) != ndays or x.get("kenar") != a0.get("kenar") for x in A) \
            or a0.get("kenar") in (None, "yok"):
        sys.exit(f"{ad}: klasorler ayni S2 ayariyla (ndays, kenar) kosulmamis.")
    G = {}
    for k in klasorler:
        Gk = {x: v for x, v in gorevler(k).items() if x[2] in yontemler}
        ys = {x[2] for x in Gk}
        G = {x: v for x, v in G.items() if x[2] not in ys}
        G.update(Gk)
    for k, (r, _) in G.items():
        if r.get("dag_tohum") != tohum:
            sys.exit(f"{ad}: {k} DAG tohumu {r.get('dag_tohum')}, --dag klasoru {tohum}.")
    gr = sorted({(g, r) for g, r, _ in G})
    for y in yontemler:
        n = sum((g, r, y) in G for g, r in gr)
        if n != len(gr) or (beklenen and n != beklenen):
            sys.exit(f"{ad}: {y} icin {n} gorev; beklenen {beklenen or len(gr)}.")
    satir = []
    for g, rho in gr:
        D = oku_dag(dag, g, ndays, a0["kenar"])
        I = {y: pd.read_csv(G[(g, rho, y)][1]) for y in yontemler}
        ref = I[yontemler[0]][["job", "submit", "runtime", "soft"]].sort_values("job").reset_index(drop=True)
        for y in yontemler[1:]:
            x = I[y][["job", "submit", "runtime", "soft"]].sort_values("job").reset_index(drop=True)
            if not ref.equals(x):
                sys.exit(f"{ad}: gun {g} rho {rho}: {y} girdileri {yontemler[0]} ile ayni degil.")
        if set(D.job) != set(ref.job):
            sys.exit(f"{ad}: gun {g}: DAG ve is tablosu is kumeleri farkli.")
        sm = {havuz_smax(ayar_oku(G[(g, rho, y)][0]["_klasor"]), g, rho, G[(g, rho, y)][0], I[y], y) for y in yontemler}
        if len(sm) != 1:
            sys.exit(f"{ad}: gun {g} rho {rho}: yontemlerin VM havuzlari farkli.")
        smax = sm.pop()
        for y in yontemler:
            o, _, _ = senaryo_olcut(I[y], D, smax, True)
            s = G[(g, rho, y)][0]
            if not (np.isclose(o["is_ort"], s["ort_akis"]) and np.isclose(o["ia_ort"], s["ort_is_akisi_akis_cok"])
                    and np.isclose(o["uzaklik_ort"], s["ort_alt_sinira_uzaklik_cok"])):
                sys.exit(f"{ad}: gun {g} rho {rho} {y}: hesaplanan ortalamalar simulator ozetiyle ayni degil.")
            satir.append({"dag_tohum": tohum, "gun": g, "rho": rho, "yontem": y, **o})
    return tohum, pd.DataFrame(satir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kume", action="append", required=True,
                    help="klasor1,klasor2,...,dag (her DAG tohumu icin bir tane; son eleman DAG klasoru)")
    ap.add_argument("--yeni-yontem", default="ky")
    ap.add_argument("--referans", default="agirlik,greedy,lpt")
    ap.add_argument("--beklenen-gorev", type=int, default=0, help="yontem basina gorev sayisi (pilot: 18)")
    ap.add_argument("--out", default="ky_analiz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in ("rapor.txt", "olcutler.csv"):
        if os.path.exists(os.path.join(a.out, f)):
            os.remove(os.path.join(a.out, f))
    refs = a.referans.split(",")
    yontemler = [a.yeni_yontem] + refs
    M, tohumlar = [], []
    for k in a.kume:
        parca = k.split(",")
        if len(parca) < 2:
            sys.exit(f"--kume klasor,...,dag biciminde olmali: {k}")
        t, X = kume_oku(parca[:-1], parca[-1], yontemler, a.beklenen_gorev)
        if t in tohumlar:
            sys.exit(f"DAG tohumu {t} iki kez verildi.")
        tohumlar.append(t); M.append(X)
    M = pd.concat(M, ignore_index=True)
    kumeler = {t: set(map(tuple, M[M.dag_tohum == t][["gun", "rho"]].drop_duplicates().to_numpy().tolist()))
               for t in tohumlar}
    if len({frozenset(v) for v in kumeler.values()}) != 1:
        sys.exit("DAG tohumlari arasinda (gun, rho) kumeleri farkli.")
    M.to_csv(os.path.join(a.out, "olcutler.csv"), index=False)
    tohumlar = sorted(tohumlar)
    L = []; w = L.append
    w(f"Yeni yontem: {a.yeni_yontem}; referanslar: {refs}; DAG tohumlari: {tohumlar}; "
      f"tohum basina {len(kumeler[tohumlar[0]])} (gun, rho) x {len(yontemler)} yontem; denetimler gecti.")
    w("Fark = (yeni - referans) / referans, her kosuda; sonra pencereler arasinda medyan. + = yeni yontem daha kotu.")
    w("Uzaklik satirlari saniye farki (referans uzakligi 0 olabilir). 'iyi pencere' esitlikleri saymaz.")

    def fark(t, ref):
        X = M[M.dag_tohum == t].set_index(["gun", "rho", "yontem"])
        A = X.xs(a.yeni_yontem, level="yontem"); B = X.xs(ref, level="yontem").reindex(A.index)
        c = [x for x, _ in OLC]
        F = 100 * (A[c] - B[c]) / B[c]
        if not np.isfinite(F.to_numpy(float)).all():
            sys.exit(f"DAG tohumu {t}, {ref}: yuzde fark tanimsiz (referans degeri 0): "
                     f"{F.index[~np.isfinite(F.to_numpy(float)).all(axis=1)].tolist()[:5]}")
        for x, _ in SANIYE:
            F[x] = A[x] - B[x]
        return F.reset_index()

    rhos = sorted(M.rho.unique())
    for ref in refs:
        Fs = {t: fark(t, ref) for t in tohumlar}
        w(f"\n== {a.yeni_yontem} - {ref} (%; tohum basina pencereler arasi medyan; [tohumlar arasi en kucuk, en buyuk]) ==")
        w(f"  {'rho':<5}{'olcut':<13}" + "".join(f"{'t' + str(t):>9}" for t in tohumlar) + f"{'aralik':>20}"
          + f"{'iyi pencere (t basina)':>26}")
        for rho in rhos:
            for c, adc in OLC:
                v = [float(np.median(Fs[t][Fs[t].rho == rho][c])) for t in tohumlar]
                iyi = [int((Fs[t][Fs[t].rho == rho][c] < 0).sum()) for t in tohumlar]
                n = int((Fs[tohumlar[0]].rho == rho).sum())
                w(f"  {rho:<5}{adc:<13}" + "".join(f"{x:>+8.1f}%" for x in v)
                  + f"{f'[{min(v):+.1f}, {max(v):+.1f}]':>20}" + f"{'/'.join(map(str, iyi)) + f' (/{n})':>26}")
            for c, adc in SANIYE:
                v = [float(np.median(Fs[t][Fs[t].rho == rho][c])) for t in tohumlar]
                iyi = [int((Fs[t][Fs[t].rho == rho][c] < 0).sum()) for t in tohumlar]
                w(f"  {rho:<5}{adc + ' (sn)':<13}" + "".join(f"{x:>+9,.0f}" for x in v)
                  + f"{f'[{min(v):+,.0f}, {max(v):+,.0f}]':>20}" + f"{'/'.join(map(str, iyi)) + f' (/{n})':>26}")
        w(f"  Pencere bazinda, {a.yeni_yontem}'nin {ref}'den iyi oldugu tohum sayisi (/{len(tohumlar)}), ana olcutler:")
        gunler = sorted(M.gun.unique())
        w(f"    {'rho':<5}{'olcut':<13}" + "".join(f"{g:>8}" for g in gunler))
        for rho in rhos:
            for c, adc in OLC[:2]:
                h = []
                for g in gunler:
                    v = [float(Fs[t][(Fs[t].rho == rho) & (Fs[t].gun == g)][c].iloc[0]) for t in tohumlar]
                    h.append(f"{sum(x < 0 for x in v)}/{len(v)}")
                w(f"    {rho:<5}{adc:<13}" + "".join(f"{x:>8}" for x in h))

    w(f"\n== Duzeyler (tohum 0..; pencereler arasi medyan, sn) ==")
    w(f"  {'rho':<5}{'yontem':<9}{'ia med':>10}{'ia P95':>11}{'is ort':>10}{'is med':>9}{'kuyruk ort':>12}"
      f"{'oncul ort':>11}")
    for rho in rhos:
        for y in yontemler:
            g = M[(M.rho == rho) & (M.yontem == y)]
            w(f"  {rho:<5}{y:<9}{g.ia_med.median():>10,.0f}{g.ia_p95.median():>11,.0f}{g.is_ort.median():>10,.0f}"
              f"{g.is_med.median():>9,.0f}{g.kuyruk_ort.median():>12,.0f}{g.oncul_ort.median():>11,.0f}")
    metin = "\n".join(L)
    open(os.path.join(a.out, "rapor.txt"), "w", encoding="utf-8").write(metin + "\n")
    print(metin)


if __name__ == "__main__":
    main()
