#!/usr/bin/env python3
"""
Son test analizi (Dondurma belgesi, surum 1, 2 Aralik 2026). Kural koşulardan ONCE sabitlenmistir.

Kullanim:
  python son_test_analiz.py --s0 son_s0 --s2 son_s2_t0,dag_test_t0 --s2 son_s2_t1,dag_test_t1 ... --s2 son_s2_t4,dag_test_t4
         --beklenen-pencere 12 --beklenen-tohum 5 --out son_test_analiz

Girdiler: S0 bir kez kosulur (kenarsiz; FCFS, ECT, agirlik, kesin plan). S2 her DAG tohumu icin ayri kosulur (ayni dort
yontem + KY + LPT). Her --s2 = "S2 klasoru[,ek klasor...],DAG klasoru" (son eleman DAG klasoru).
S0'in is akisi olcutleri, ayni S0 is sonuclarindan her DAG tohumunun is akisi uyeliklerine gore yeniden hesaplanir.

Olcutler (belge 4): is basina akis (butun isler) ve cok dugumlu is akislarinin akis suresi; her biri ortalama, medyan,
P95. Alt sinir s_max = tanimli VM havuzunun en yuksek hizi. Uzaklik (F - LB) saniye farki olarak.

Ozetleme (belge 4, "Ozetleme ve degerlendirme birimi"):
  1. Her kosuda (pencere, rho, DAG tohumu, yontem) olcut.
  2. Eslestirilmis fark ayni pencere-rho-DAG tohumu icinde: (A - B) / B * 100.
  3. Her pencere-rho icin bes tohumun farklarinin MEDYANI; temel birim 12 test penceresi.
  4. Her rho icin: 12 pencerenin medyani, en kucuk, en buyuk, farkin < 0 oldugu pencere sayisi (/12), esitlik.
     Ikincil: DAG tohumlari arasi aralik (her tohumda pencereler arasi medyan), isareti bes tohumda korunan pencere.
  5. |medyan| <= 0,5 puan: yon iddiasi kurulmaz ("yon yok"); |medyan| > 0,5: yonlu. (Tek sinir, iki yerde ayni.)
Siniflama (yalniz DAG bilgisinin katkisi, ana olcutler is akisi medyani ve P95, rho 1,2 ve 2,0; belge 4):
  ikisi de < -0,5: "KY lehine"; ikisi de > +0,5: "KY aleyhine"; biri < -0,5 ve digeri > +0,5: "odunlesim";
  digerleri: "belirsiz (en az biri yon yok)". Birincil karsilastirma KY - LPT; ikincil KY - agirlik, KY - ECT.
Denetimler (durur): S0 ve her S2'de gorev kumesi, dondurulmus pencere listesi x rho listesi x yontemler ile TAM
ayni (eksik ya da fazla gorev yok); her (pencere, rho) icin butun koşularda VM havuzu (hiz basina VM sayisi) ayni ve
kayitlarla ayni; klasorlerin VM sinifi ayarlari ayni; S2 DAG tohumu = DAG klasoru; S0 ve S2 girdileri
ayni (is kumesi, gelis, gercek sure, tahmin); VM havuzu kayitla ayni; hesaplanan ortalamalar simulator ozetleriyle ayni
(S0'da is basina; S2'de is basina ve is akisi); sonlu degerler; tam (pencere, rho, tohum) kumesi.
Cikti: <out>/rapor.txt; <out>/olcutler.csv (kosu duzeyi olcutler); <out>/farklar_kosu.csv (kosu duzeyi farklar,
pencere-rho-DAG tohumu); <out>/farklar.csv (pencere-rho duzeyi, tohumlar arasi medyan; gun sutunlu);
<out>/fark_ozet.csv (rho duzeyi ozet, rapordaki tablolar).
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_analiz import oku_dag, senaryo_olcut, havuz_smax, havuz, ayar_oku  # noqa: E402

ORTAK = ["fcfs", "greedy", "agirlik", "exact"]
S2_YONTEM = ORTAK + ["ky", "lpt"]
OLC = [("is_ort", "is ort"), ("is_med", "is medyan"), ("is_p95", "is P95"),
       ("ia_ort", "ia ort"), ("ia_med", "ia medyan"), ("ia_p95", "ia P95")]
ESIK = 0.5
AD = {"fcfs": "FCFS", "greedy": "ECT", "agirlik": "agirlik", "exact": "kesin", "ky": "KY", "lpt": "LPT"}


def gorevler(klasorler, yontemler):
    G = {}
    for k in klasorler:
        for p in glob.glob(os.path.join(k, "gorevler", "*.json")):
            r = json.load(open(p))
            isl = os.path.join(k, "isler", os.path.basename(p)[:-5] + ".csv.gz")
            if r["tohum"] == 0 and r["yontem"] in yontemler and os.path.exists(isl):
                r["_klasor"] = k
                G[(r["gun"], r["rho"], r["yontem"])] = (r, isl)
    return G


def tam_kume(G, gunler, rhos, yontemler, ad):
    """Gorev kumesi, dondurulmus pencere listesi x rho listesi x yontemler ile TAM ayni olmali."""
    beklenen = {(g, r, y) for g in gunler for r in rhos for y in yontemler}
    var = set(G)
    if var != beklenen:
        eksik, fazla = sorted(beklenen - var), sorted(var - beklenen)
        sys.exit(f"{ad}: eksik ya da beklenmeyen kosu var. Eksik ({len(eksik)}): {eksik[:5]}; "
                 f"beklenmeyen ({len(fazla)}): {fazla[:5]}.")
    return sorted({(g, r) for g in gunler for r in rhos})


def ozet(F, c, gunler):
    """F: pencere duzeyi (tohumlar arasi medyan) farklar; dondur: medyan, min, max, iyi, esit."""
    x = F[c].to_numpy(float)
    return float(np.median(x)), float(x.min()), float(x.max()), int((x < 0).sum()), int((x == 0).sum()), len(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s0", required=True)
    ap.add_argument("--s2", action="append", required=True, help="S2 klasoru[,ek...],DAG klasoru (tohum basina)")
    ap.add_argument("--pencereler", required=True, help="dondurulmus test penceresi listesi (orn. test_pencereleri.txt)")
    ap.add_argument("--rho", default="0.8,1.2,2.0", help="dondurulmus yuk duzeyleri")
    ap.add_argument("--beklenen-tohum", type=int, default=0)
    ap.add_argument("--out", default="son_test_analiz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in ("rapor.txt", "olcutler.csv", "farklar.csv", "farklar_kosu.csv", "fark_ozet.csv"):
        if os.path.exists(os.path.join(a.out, f)):
            os.remove(os.path.join(a.out, f))
    gunler_d = sorted({int(x) for x in open(a.pencereler).read().replace("\n", ",").replace(" ", "").split(",") if x})
    rhos_d = sorted(float(x) for x in a.rho.split(","))
    if not gunler_d:
        sys.exit(f"{a.pencereler}: pencere listesi bos.")
    ay0 = ayar_oku(a.s0)
    if ay0.get("kenar") not in (None, "yok"):
        sys.exit(f"{a.s0}: S0 kenarsiz kosulmali (kenar {ay0.get('kenar')}).")
    ndays = int(ay0.get("ndays", 1))
    G0 = gorevler([a.s0], ORTAK)
    gr = tam_kume(G0, gunler_d, rhos_d, ORTAK, "S0")
    kumeler = []
    for k in a.s2:
        *kl, dag = k.split(",")
        if not kl:
            sys.exit(f"--s2 klasor,...,dag biciminde olmali: {k}")
        tohum = json.load(open(os.path.join(dag, "dugumler_meta.json")))["tohum"]
        for x in kl:
            ax = ayar_oku(x)
            if ax.get("kenar") != "075" or int(ax.get("ndays", 1)) != ndays:
                sys.exit(f"{x}: S2 k = 0,75 ve ndays = {ndays} ile kosulmali (kenar {ax.get('kenar')}).")
            if ax.get("classes") != ay0.get("classes"):
                sys.exit(f"{x}: VM sinifi ayari S0'dan farkli ({ax.get('classes')} / {ay0.get('classes')}).")
        G2 = gorevler(kl, S2_YONTEM)
        for x, (r, _) in G2.items():
            if r.get("dag_tohum") != tohum:
                sys.exit(f"{x}: DAG tohumu {r.get('dag_tohum')}, DAG klasoru {tohum}.")
        tam_kume(G2, gunler_d, rhos_d, S2_YONTEM, f"S2 tohum {tohum}")
        kumeler.append((tohum, G2, dag))
    tohumlar = sorted(t for t, _, _ in kumeler)
    if len(set(tohumlar)) != len(tohumlar):
        sys.exit("ayni DAG tohumu iki kez verildi.")
    if a.beklenen_tohum and tohumlar != list(range(a.beklenen_tohum)):
        sys.exit(f"DAG tohumlari {tohumlar}; beklenen 0..{a.beklenen_tohum - 1}.")

    satir = []
    I0c = {}
    for tohum, G2, dag in kumeler:
        for g, rho in gr:
            D = oku_dag(dag, g, ndays, "075")
            if (g, rho) not in I0c:
                I0c[(g, rho)] = {y: pd.read_csv(G0[(g, rho, y)][1]) for y in ORTAK}
            I0 = I0c[(g, rho)]
            I2 = {y: pd.read_csv(G2[(g, rho, y)][1]) for y in S2_YONTEM}
            ref = I0["greedy"][["job", "submit", "runtime", "soft"]].sort_values("job").reset_index(drop=True)
            if set(D.job) != set(ref.job):
                sys.exit(f"gun {g}: DAG tohumu {tohum} is kumesi pencereyle ayni degil.")
            for sen, II in (("S0", I0), ("S2", I2)):
                for y, x in II.items():
                    if not ref.equals(x[["job", "submit", "runtime", "soft"]].sort_values("job").reset_index(drop=True)):
                        sys.exit(f"gun {g} rho {rho} tohum {tohum}: {sen} {y} girdileri ayni degil.")
            sm = {havuz_smax(ayar_oku(G0[(g, rho, y)][0]["_klasor"]), g, rho, G0[(g, rho, y)][0], I0[y], f"S0 {y}")
                  for y in ORTAK}
            sm |= {havuz_smax(ayar_oku(G2[(g, rho, y)][0]["_klasor"]), g, rho, G2[(g, rho, y)][0], I2[y], f"S2 {y}")
                   for y in S2_YONTEM}
            if len(sm) != 1:
                sys.exit(f"gun {g} rho {rho}: VM havuzlari farkli.")
            smax = sm.pop()
            imza = set()                                         # hiz basina VM sayisi, butun kosularda
            for G, II in ((G0, I0), (G2, I2)):
                for y in II:
                    sp, _ = havuz(ayar_oku(G[(g, rho, y)][0]["_klasor"]), g, rho)
                    u, c = np.unique(sp, return_counts=True)
                    imza.add(tuple(zip(u.tolist(), c.tolist())))
            if len(imza) != 1:
                sys.exit(f"gun {g} rho {rho} tohum {tohum}: VM havuzlari (hiz basina VM sayisi) farkli: {imza}.")
            for sen, II, G, kenarli in (("S0", I0, G0, False), ("S2", I2, G2, True)):
                for y, x in II.items():
                    o, _, _ = senaryo_olcut(x, D, smax, kenarli)
                    t0 = np.floor(x.submit.min() / 86400) * 86400
                    o["son_bitis_gun"] = float((x.end.max() - t0) / 86400)   # ilk gelisin gun basindan
                    rj = G[(g, rho, y)][0]
                    ok = np.isclose(o["is_ort"], rj["ort_akis"])
                    if sen == "S2":
                        ok = ok and np.isclose(o["ia_ort"], rj["ort_is_akisi_akis_cok"]) \
                            and np.isclose(o["uzaklik_ort"], rj["ort_alt_sinira_uzaklik_cok"])
                    if not ok:
                        sys.exit(f"gun {g} rho {rho} tohum {tohum} {sen} {y}: ortalamalar simulator ozetiyle ayni degil.")
                    satir.append({"gun": g, "rho": rho, "dag_tohum": tohum, "senaryo": sen, "yontem": y, **o})
    M = pd.DataFrame(satir)
    if not np.isfinite(M[[c for c, _ in OLC] + ["uzaklik_ort", "uzaklik_med", "son_bitis_gun"]].to_numpy(float)).all():
        sys.exit("sonlu olmayan olcut degeri.")
    M.to_csv(os.path.join(a.out, "olcutler.csv"), index=False)
    X = M.set_index(["gun", "rho", "dag_tohum", "senaryo", "yontem"]).sort_index()
    gunler = sorted(M.gun.unique()); rhos = sorted(M.rho.unique())

    def fark(A, B):
        """A, B: (senaryo, yontem). Dondur: kosu duzeyi farklar (gun, rho, tohum) ve pencere duzeyi medyan."""
        a_ = X.xs(A, level=("senaryo", "yontem")); b_ = X.xs(B, level=("senaryo", "yontem")).reindex(a_.index)
        cols = [c for c, _ in OLC]
        F = 100 * (a_[cols] - b_[cols]) / b_[cols]
        if not np.isfinite(F.to_numpy(float)).all():
            sys.exit(f"{A} - {B}: yuzde fark tanimsiz (referans 0).")
        F["uzaklik_med_sn"] = a_["uzaklik_med"] - b_["uzaklik_med"]
        F = F.reset_index()
        P = F.groupby(["gun", "rho"]).median(numeric_only=True).drop(columns="dag_tohum").reset_index()
        return F, P

    L = []; w = L.append; fark_satir = []; ara_P, ara_F = [], []
    w(f"Son test: {len(gunler)} pencere {[int(g) for g in gunler]} (dondurulmus liste {a.pencereler}); rho "
      f"{[float(r) for r in rhos]}; DAG tohumlari {tohumlar}; simulasyon tohumu 0; k = 0,75.")
    w("Denetimler gecti (gorev kumeleri dondurulmus liste ile tam ayni, DAG tohumlari, S0-S2 girdileri, VM havuzu (hiz "
      "basina VM sayisi), simulator ozetleri, sonlu degerler).")
    w("Fark = (A - B) / B, ayni pencere-rho-DAG tohumu icinde; her pencere-rho icin tohumlar arasi medyan; sonra 12 "
      "pencere uzerinden ozet (rapordaki /N = pencere sayisi). 'iyi' = farkin < 0 oldugu pencere sayisi. |medyan| <= 0,5 "
      "puan: yon iddiasi yok.")

    def tablo(baslik, A, B, etiket, ana=False):
        F, P = fark(A, B)
        ara_P.append(P.assign(karsilastirma=etiket)); ara_F.append(F.assign(karsilastirma=etiket))
        w(f"\n-- {baslik}")
        w(f"  {'rho':<5}{'olcut':<11}{'medyan':>9}{'[en kucuk, en buyuk]':>24}{f'iyi /{len(gunler)}':>9}{'esit':>6}"
          f"{'DAG tohumu araligi':>22}{'isaret korunan':>16}{'':>3}")
        for rho in rhos:
            Pr = P[P.rho == rho]
            for c, ad in OLC:
                m, lo, hi, iyi, es, n = ozet(Pr, c, gunler)
                tm = [float(np.median(F[(F.rho == rho) & (F.dag_tohum == t)][c])) for t in tohumlar]
                kor = 0
                for g in gunler:
                    v = F[(F.rho == rho) & (F.gun == g)][c].to_numpy(float)
                    if len(v) != len(tohumlar):
                        sys.exit(f"{etiket} gun {g} rho {rho}: {len(v)} tohum; beklenen {len(tohumlar)}.")
                    kor += bool((v < 0).all() or (v > 0).all() or (v == 0).all())
                yon = "  yon yok" if abs(m) <= ESIK else ""
                w(f"  {rho:<5}{ad:<11}{m:>+8.1f}%{f'[{lo:+.1f}, {hi:+.1f}]':>24}{f'{iyi}/{n}':>9}{es:>6}"
                  f"{f'[{min(tm):+.1f}, {max(tm):+.1f}]':>22}{f'{kor}/{n}':>16}{yon}")
                fark_satir.append({"karsilastirma": etiket, "rho": rho, "olcut": c, "medyan": m, "en_kucuk": lo,
                                   "en_buyuk": hi, "iyi": iyi, "esit": es, "pencere": n, "tohum_min": min(tm),
                                   "tohum_max": max(tm), "isaret_korunan": kor})
            u = Pr["uzaklik_med_sn"].to_numpy(float)
            w(f"  {rho:<5}{'uzaklik med':<11}{np.median(u):>+8,.0f} sn (iyi {int((u < 0).sum())}/{len(u)})")
        if ana:
            w(f"  Siniflama (ana olcutler is akisi medyani ve P95; esik {ESIK} puan):")
            for rho in rhos:
                Pr = P[P.rho == rho]
                mm, mp = float(np.median(Pr.ia_med)), float(np.median(Pr.ia_p95))
                if mm < -ESIK and mp < -ESIK:
                    s = "KY lehine"
                elif mm > ESIK and mp > ESIK:
                    s = "KY aleyhine"
                elif (mm < -ESIK and mp > ESIK) or (mm > ESIK and mp < -ESIK):
                    s = "odunlesim"
                else:
                    s = "belirsiz (en az biri yon yok)"
                not_ = "" if rho in (1.2, 2.0) else "  (tamamlayici)"
                w(f"    rho {rho}: ia medyan {mm:+.1f}%, ia P95 {mp:+.1f}% -> {s}{not_}")

    w("\n== A. Bagimliligin etkisi: S2 - S0 (ortak yontemler; + = S2 daha kotu) ==")
    for y in ORTAK:
        tablo(f"S2 - S0, {AD[y]}", ("S2", y), ("S0", y), f"S2-S0 {y}")
    w("\n== B. DAG bilgisinin katkisi (S2 icinde; + = KY daha kotu) ==")
    w("Ana olcutler: rho 1,2 ve 2,0'da is akisi medyani ve P95'i; rho 0,8 tamamlayici. Ikincil: is basina ortalama ve "
      "P95, is akisi ortalamasi.")
    tablo("BIRINCIL: KY - LPT", ("S2", "ky"), ("S2", "lpt"), "KY-LPT", ana=True)
    tablo("Ikincil: KY - agirlik kurali", ("S2", "ky"), ("S2", "agirlik"), "KY-agirlik", ana=True)
    tablo("Ikincil: KY - ECT", ("S2", "ky"), ("S2", "greedy"), "KY-ECT", ana=True)

    w("\n== C. Betimleyici: son bitis (gun; S2; pencereler arasi medyan, [DAG tohumlari arasi en kucuk, en buyuk]) ==")
    for rho in rhos:
        h = []
        for y in S2_YONTEM:
            v = [float(np.median(X.xs((rho, t, "S2", y), level=("rho", "dag_tohum", "senaryo", "yontem")).son_bitis_gun))
                 for t in tohumlar]
            h.append(f"{AD[y]} {np.median(v):.1f} [{min(v):.1f}, {max(v):.1f}]")
        s0 = float(np.median(X.xs((rho, tohumlar[0], "S0", "greedy"),
                                   level=("rho", "dag_tohum", "senaryo", "yontem")).son_bitis_gun))
        w(f"  rho {rho}: S0 ECT {s0:.1f}; " + "; ".join(h))
    pd.DataFrame(fark_satir).to_csv(os.path.join(a.out, "fark_ozet.csv"), index=False)
    pd.concat(ara_P, ignore_index=True).to_csv(os.path.join(a.out, "farklar.csv"), index=False)
    pd.concat(ara_F, ignore_index=True).to_csv(os.path.join(a.out, "farklar_kosu.csv"), index=False)
    metin = "\n".join(L)
    open(os.path.join(a.out, "rapor.txt"), "w", encoding="utf-8").write(metin + "\n")
    print(metin)


if __name__ == "__main__":
    main()
