#!/usr/bin/env python3
import argparse, os, sys
import numpy as np
import pandas as pd

IDX = ["gun", "rho", "yontem"]
ANA = [("is_ort", "is ort"), ("is_med", "is med"), ("is_p95", "is P95"),
       ("ia_ort", "ia ort"), ("ia_med", "ia med"), ("ia_p95", "ia P95")]


KONTROL = [c for c, _ in ANA] + ["uzaklik_ort", "uzaklik_med", "x_is_ort", "x_is_med", "x_ia_ort", "x_ia_med",
                                  "x_ia_p95", "lb_max", "ia_max", "son_bitis_gun"]


def oku(d, beklenen):
    """Zorunlu denetimler; herhangi biri tutmazsa durur (ortak kumeye sessizce daraltilmaz)."""
    p = os.path.join(d, "olcutler.csv")
    if not os.path.isfile(p):
        sys.exit(f"Bulunamadi: {p}")
    M = pd.read_csv(p)
    if "dag_tohum" not in M or M.dag_tohum.nunique() != 1:
        sys.exit(f"{p}: dag_tohum sutunu yok ya da tek degil (pilot_analiz.py'nin guncel surumuyle yeniden uretin).")
    if set(M.senaryo) != {"S0", "S2"}:
        sys.exit(f"{p}: senaryo degerleri {sorted(set(M.senaryo))}; yalniz S0 ve S2 beklenir.")
    if M.duplicated(IDX + ["senaryo"]).any():
        sys.exit(f"{p}: (gun, rho, yontem, senaryo) benzersiz degil: "
                 f"{M[M.duplicated(IDX + ['senaryo'], keep=False)][IDX + ['senaryo']].to_numpy().tolist()[:5]}")
    n = M.groupby(IDX).senaryo.nunique()
    if (n != 2).any():
        sys.exit(f"{p}: tam S0-S2 cifti olmayan gorev: {[tuple(x) for x in n[n != 2].index.tolist()][:5]}")
    eksik = [c for c in KONTROL if c not in M]
    if eksik:
        sys.exit(f"{p}: sutun yok: {eksik}")
    kotu = M[~np.isfinite(M[KONTROL].to_numpy(float)).all(axis=1)]
    if len(kotu):
        sys.exit(f"{p}: sonlu olmayan deger: {kotu[IDX + ['senaryo']].to_numpy().tolist()[:5]}")
    if beklenen and len(n) != beklenen:
        sys.exit(f"{p}: {len(n)} cift / {len(M)} satir; beklenen {beklenen} cift / {2 * beklenen} satir.")
    return int(M.dag_tohum.iloc[0]), M


def fark(M, ad):
    A = M[M.senaryo == "S0"].set_index(IDX).drop(columns=["senaryo", "dag_tohum"]).sort_index()
    B = M[M.senaryo == "S2"].set_index(IDX).drop(columns=["senaryo", "dag_tohum"]).sort_index()
    if not A.index.equals(B.index):
        sys.exit(f"{ad}: S0 ve S2 gorevleri eslesmiyor.")
    F = 100 * (B - A) / A
    kotu = ~np.isfinite(F[KONTROL].drop(columns=["lb_max", "ia_max", "son_bitis_gun"]).to_numpy(float)).all(axis=1)
    if kotu.any():
        sys.exit(f"{ad}: yuzde fark tanimsiz (S0 degeri 0 ya da sonlu degil): {F.index[kotu].tolist()[:5]}")
    return F.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("klasorler", nargs="+")
    ap.add_argument("--out", default="tohum_ozet.txt")
    ap.add_argument("--beklenen-gorev", type=int, default=0,
                    help="her tohumda beklenen S0-S2 cifti sayisi (pilot icin 72); 0 = denetleme")
    a = ap.parse_args()
    T, ad = {}, {}
    for d in a.klasorler:
        t, M = oku(d, a.beklenen_gorev)
        if t in T:
            sys.exit(f"DAG tohumu {t} iki kez verildi ({ad[t]} ve {d}).")
        T[t], ad[t] = M, d
    tohumlar = sorted(T)
    gorev = {t: set(map(tuple, M[IDX].drop_duplicates().to_numpy().tolist())) for t, M in T.items()}
    ilk = gorev[tohumlar[0]]
    for t in tohumlar[1:]:
        if gorev[t] != ilk:
            sys.exit(f"Gorev kumeleri farkli: {ad[tohumlar[0]]} ile {ad[t]} (yalniz birinde: "
                     f"{sorted(ilk ^ gorev[t])[:5]}).")
    L = []; w = L.append
    w(f"DAG tohumlari: {tohumlar}; her tohumda {len(ilk)} S0-S2 cifti ({2 * len(ilk)} satir); denetimler gecti.")
    F = {t: fark(M, ad[t]) for t, M in T.items()}

    def med(t, rho, y, c):
        g = F[t][(F[t].rho == rho) & (F[t].yontem == y)]
        return float(np.median(g[c]))

    rhos = sorted(F[tohumlar[0]].rho.unique())
    yontemler = sorted(F[tohumlar[0]].yontem.unique())

    w("\n== 1. S2 - S0 (%; pencereler arasinda medyan), agirlik kurali, tohum basina ==")
    w(f"  {'rho':<5}{'olcut':<9}" + "".join(f"{'t' + str(t):>9}" for t in tohumlar) + f"{'en kucuk':>10}{'en buyuk':>10}")
    for rho in rhos:
        for c, ad in ANA:
            v = [med(t, rho, "agirlik", c) for t in tohumlar]
            w(f"  {rho:<5}{ad:<9}" + "".join(f"{x:>+8.1f}%" for x in v) + f"{min(v):>+9.1f}%{max(v):>+9.1f}%")

    def isaret(v):
        return "+" if v > 0 else ("-" if v < 0 else "0")

    w("\n== 2a. Pencereler arasi medyan farkin tohumlar boyunca isaret kararliligi ==")
    w("  Bu yalniz medyanin kararliligidir; ayni pencerelerin her tohumda iyilestigini gostermez (bkz. 2b).")
    for y in yontemler:
        for rho in rhos:
            ters = []
            for c, ad_ in ANA:
                v = np.array([med(t, rho, y, c) for t in tohumlar])
                if len({isaret(x) for x in v}) > 1:
                    ters.append(f"{ad_} [{v.min():+.1f}, {v.max():+.1f}]")
            w(f"  {y:<9}rho {rho:<5}" + ("hepsi kararli" if not ters else "DEGISEN: " + "; ".join(ters)))

    nt = len(tohumlar)
    w(f"\n== 2b. Pencere bazinda: S2'nin S0'dan iyi oldugu tohum sayisi (fark < 0; /{nt}) ==")
    w("  Tablo agirlik kurali icin; '=' farkin sifir oldugu tohum sayisi (varsa).")
    gunler = sorted(F[tohumlar[0]].gun.unique())
    w(f"  {'rho':<5}{'olcut':<9}" + "".join(f"{g:>9}" for g in gunler))
    for rho in rhos:
        for c, ad_ in ANA:
            hucre = []
            for g in gunler:
                v = [float(F[t][(F[t].gun == g) & (F[t].rho == rho) & (F[t].yontem == "agirlik")][c].iloc[0])
                     for t in tohumlar]
                iyi, sifir = sum(x < 0 for x in v), sum(x == 0 for x in v)
                hucre.append(f"{iyi}/{nt}" + (f"={sifir}" if sifir else ""))
            w(f"  {rho:<5}{ad_:<9}" + "".join(f"{h:>9}" for h in hucre))
    w(f"  Butun yontemler: (pencere x yontem) hucrelerinden kacinda S2 her tohumda iyi ({nt}/{nt}), hicbirinde iyi "
      f"degil (0/{nt}), karisik")
    for rho in rhos:
        for c, ad_ in ANA:
            say = {"hep": 0, "hic": 0, "karisik": 0}
            for (g, y), _ in F[tohumlar[0]][F[tohumlar[0]].rho == rho].groupby(["gun", "yontem"]):
                iyi = sum(float(F[t][(F[t].gun == g) & (F[t].rho == rho) & (F[t].yontem == y)][c].iloc[0]) < 0
                          for t in tohumlar)
                say["hep" if iyi == nt else ("hic" if iyi == 0 else "karisik")] += 1
            top = sum(say.values())
            w(f"    rho {rho:<5}{ad_:<9} hep iyi {say['hep']:>3}/{top}   hic iyi degil {say['hic']:>3}/{top}   "
              f"karisik {say['karisik']:>3}/{top}")

    w("\n== 3. Sayimlar, tohum basina (pencere x yontem) ==")
    w(f"  {'rho':<5}{'olcut':<44}" + "".join(f"{'t' + str(t):>8}" for t in tohumlar))
    for rho in rhos:
        for ad, f in (("S2 is ortalamada daha iyi", lambda g: g.is_ort < 0),
                      ("is: ortalama iyilesir, P95 kotulesir", lambda g: (g.is_ort < 0) & (g.is_p95 > 0)),
                      ("ia: ortalama iyilesir, P95 kotulesir", lambda g: (g.ia_ort < 0) & (g.ia_p95 > 0)),
                      ("uzaklik ortalamasi kuculur", lambda g: g.uzaklik_ort < 0),
                      ("uzaklik medyani kuculur", lambda g: g.uzaklik_med < 0)):
            v = []
            for t in tohumlar:
                g = F[t][F[t].rho == rho]
                v.append(f"{int(f(g).sum())}/{len(g)}")
            w(f"  {rho:<5}{ad:<44}" + "".join(f"{x:>8}" for x in v))
    w("  S2'nin is ortalamada daha iyi oldugu pencereler (agirlik):")
    for rho in rhos:
        w(f"    rho {rho}: " + "; ".join(
            f"t{t} {sorted(F[t][(F[t].rho == rho) & (F[t].yontem == 'agirlik') & (F[t].is_ort < 0)].gun.tolist())}"
            for t in tohumlar))

    w("\n== 4. Uzun zincirler (S2, agirlik kurali) ==")
    w(f"  {'rho':<5}{'tohum':<7}{'LB en buyuk (sa)':>18}{'LB en buyuk, medyan (sa)':>26}{'en uzun F_w (sa)':>18}"
      f"{'son bitis en buyuk (gun)':>26}{'son bitis medyan':>18}")
    for rho in rhos:
        for t in tohumlar:
            g = T[t][(T[t].rho == rho) & (T[t].yontem == "agirlik") & (T[t].senaryo == "S2")]
            w(f"  {rho:<5}{'t' + str(t):<7}{g.lb_max.max() / 3600:>18,.1f}{g.lb_max.median() / 3600:>26,.1f}"
              f"{g.ia_max.max() / 3600:>18,.1f}{g.son_bitis_gun.max():>26.1f}{g.son_bitis_gun.median():>18.1f}")
        g0 = T[tohumlar[0]]
        g0 = g0[(g0.rho == rho) & (g0.yontem == "agirlik") & (g0.senaryo == "S0")]
        w(f"  {rho:<5}{'S0':<7}{'':>18}{'':>26}{'':>18}{g0.son_bitis_gun.max():>26.1f}{g0.son_bitis_gun.median():>18.1f}")
    w("  En buyuk LB'nin goruldugu pencere (agirlik):")
    for rho in rhos:
        parca = []
        for t in tohumlar:
            g = T[t][(T[t].rho == rho) & (T[t].yontem == "agirlik") & (T[t].senaryo == "S2")]
            r = g.loc[g.lb_max.idxmax()]
            parca.append(f"t{t} gun {int(r.gun)}")
        w(f"    rho {rho}: " + "; ".join(parca))

    if "x_is_ort" in F[tohumlar[0]]:
        w("\n== 5. Ek betimleme: S2'de LB'si en buyuk %1 is akisi cikarilinca, agirlik kurali (tumu -> cikarilmis) ==")
        w("  Bu, o isler hic gelmeseydi olusacak sonuc DEGILDIR; payda da degistigi icin katki ayristirmasi da degildir.")
        for rho in rhos:
            for c, ad in (("is_ort", "is ort"), ("is_med", "is med"), ("ia_ort", "ia ort"), ("ia_med", "ia med"),
                          ("ia_p95", "ia P95")):
                w(f"  {rho:<5}{ad:<8}" + "  ".join(
                    f"t{t} {med(t, rho, 'agirlik', c):+.1f}->{med(t, rho, 'agirlik', 'x_' + c):+.1f}" for t in tohumlar))

    metin = "\n".join(L)
    open(a.out, "w", encoding="utf-8").write(metin + "\n")
    print(metin)


if __name__ == "__main__":
    main()
