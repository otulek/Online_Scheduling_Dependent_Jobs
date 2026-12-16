#!/usr/bin/env python3

import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_analiz import oku_dag, senaryo_olcut, havuz_smax  # noqa: E402

OLC = [("ia_med", "ia medyan"), ("ia_p95", "ia P95"), ("ia_ort", "ia ort"), ("is_ort", "is ort"),
       ("is_med", "is medyan"), ("is_p95", "is P95")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--klasor", required=True)
    ap.add_argument("--dag", required=True)
    ap.add_argument("--yeni", default="ky")
    ap.add_argument("--referans", default="lpt,agirlik")
    ap.add_argument("--denetim", default="", help="tohum 0'in karsilastirilacagi eski klasorler (virgulle)")
    ap.add_argument("--beklenen-tohum", type=int, default=0)
    ap.add_argument("--out", default="gurultu_analiz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in ("rapor.txt", "olcutler.csv"):
        if os.path.exists(os.path.join(a.out, f)):
            os.remove(os.path.join(a.out, f))
    refs = a.referans.split(",")
    yontemler = [a.yeni] + refs
    ayar = json.load(open(os.path.join(a.klasor, "ayarlar.json")))
    ndays, kenar = int(ayar.get("ndays", 1)), ayar["kenar"]
    tohum_dag = json.load(open(os.path.join(a.dag, "dugumler_meta.json")))["tohum"]
    G = {}
    for p in glob.glob(os.path.join(a.klasor, "gorevler", "*.json")):
        r = json.load(open(p))
        isl = os.path.join(a.klasor, "isler", os.path.basename(p)[:-5] + ".csv.gz")
        if r["yontem"] in yontemler and not r.get("olcum") and os.path.exists(isl):
            if r.get("dag_tohum") != tohum_dag:
                sys.exit(f"{p}: DAG tohumu {r.get('dag_tohum')}, --dag {tohum_dag}.")
            G[(r["gun"], r["rho"], r["yontem"], r["tohum"])] = (r, isl)
    gr = sorted({(g, rho) for g, rho, _, _ in G})
    tohumlar = sorted({s for *_, s in G})
    if a.beklenen_tohum and tohumlar != list(range(a.beklenen_tohum)):
        sys.exit(f"tohumlar {tohumlar}; beklenen 0..{a.beklenen_tohum - 1}.")
    eksik = [(g, rho, y, s) for g, rho in gr for y in yontemler for s in tohumlar if (g, rho, y, s) not in G]
    if eksik:
        sys.exit(f"eksik gorev: {eksik[:5]} (toplam {len(eksik)})")
    # tohum 0 = mevcut kosular
    if a.denetim:
        esit = 0
        for g, rho in gr:
            for y in yontemler:
                ad = f"gun{g}_rho{rho}_{y}_s0.csv.gz"
                eski = [os.path.join(k, "isler", ad) for k in a.denetim.split(",")]
                eski = [x for x in eski if os.path.exists(x)]
                if not eski:
                    sys.exit(f"denetim: {ad} eski klasorlerde yok.")
                if not pd.read_csv(G[(g, rho, y, 0)][1]).equals(pd.read_csv(eski[-1])):
                    sys.exit(f"denetim: {ad} eski kosuyla ayni degil ({eski[-1]}).")
                esit += 1
    satir, sars = [], []
    for g, rho in gr:
        D = oku_dag(a.dag, g, ndays, kenar)
        for s in tohumlar:
            I = {y: pd.read_csv(G[(g, rho, y, s)][1]) for y in yontemler}
            ref = I[yontemler[0]][["job", "submit", "runtime", "soft"]].sort_values("job").reset_index(drop=True)
            for y in yontemler[1:]:
                if not ref.equals(I[y][["job", "submit", "runtime", "soft"]].sort_values("job").reset_index(drop=True)):
                    sys.exit(f"gun {g} rho {rho} tohum {s}: {y} girdileri {yontemler[0]} ile ayni degil.")
            sm = {havuz_smax(ayar, g, rho, G[(g, rho, y, s)][0], I[y], f"{y} tohum {s}") for y in yontemler}
            if len(sm) != 1:
                sys.exit(f"gun {g} rho {rho} tohum {s}: VM havuzlari farkli.")
            smax = sm.pop()
            for y in yontemler:
                o, _, _ = senaryo_olcut(I[y], D, smax, True)
                rj = G[(g, rho, y, s)][0]
                if not (np.isclose(o["is_ort"], rj["ort_akis"]) and np.isclose(o["ia_ort"], rj["ort_is_akisi_akis_cok"])):
                    sys.exit(f"gun {g} rho {rho} {y} tohum {s}: ortalamalar simulator ozetiyle ayni degil.")
                satir.append({"gun": g, "rho": rho, "yontem": y, "tohum": s, **o})
            if s > 0:
                rj = G[(g, rho, yontemler[0], s)][0]
                if "sarsinti_oran_ort" not in rj:
                    sys.exit(f"gun {g} tohum {s}: sarsinti kaydi yok (dogrulama.py guncel surumuyle kosulmali).")
                sars.append({"gun": g, "rho": rho, "tohum": s, **{k: v for k, v in rj.items()
                                                                  if k.startswith(("sarsinti_", "kirpilan_", "ozgun_"))}})
    M = pd.DataFrame(satir)
    M.to_csv(os.path.join(a.out, "olcutler.csv"), index=False)
    S = pd.DataFrame(sars)
    L = []; w = L.append
    w(f"Klasor {a.klasor}; DAG tohumu {tohum_dag}; simulasyon tohumlari {tohumlar}; {len(gr)} (gun, rho); yontemler "
      f"{yontemler}; denetimler gecti" + (f"; tohum 0 eski kosularla birebir ayni ({esit} is tablosu)." if a.denetim else "."))

    w("\n== 0. Sarsinti (gerceklesen sarsilmis / ozgun gercek sure, ozgun suresi >= 1 sn olan islerde; tohum 1.., gorev "
      "basina; (gun, rho, tohum) arasinda en kucuk - en buyuk) ==")
    for c, ad in (("sarsinti_oran_medyan", "oran medyani"), ("sarsinti_oran_ort", "oran ortalamasi"),
                  ("sarsinti_log_ort", "log oran ortalamasi"), ("sarsinti_log_sd", "log oran sd"),
                  ("sarsinti_oran_p01", "oran P1"), ("sarsinti_oran_p99", "oran P99"),
                  ("kirpilan_ust_pay", "ust sinira kirpilan is payi"),
                  ("kirpilan_ust_is_suresi_pay", "kirpilan islerin is suresi payi"),
                  ("kirpilan_alt_pay", "alt sinira (1 sn) kirpilan is payi"),
                  ("ozgun_1sn_alti_pay", "ozgun suresi 1 sn alti (orana katilmaz)")):
        w(f"  {ad:<34}{S[c].min():>10.5f} - {S[c].max():.5f}")

    X = M.set_index(["gun", "rho", "yontem", "tohum"])
    ileri = [s for s in tohumlar if s > 0]

    w("\n== 1. Yontemin kendi duyarliligi: (tohum s - tohum 0) / tohum 0, % ==")
    w("  Her (pencere, rho) icin tohumlar 1.. arasindaki en kucuk ve en buyuk degisim; tabloda pencereler arasi medyan"
      " ve en buyuk |degisim|.")
    w(f"  {'rho':<5}{'yontem':<9}" + "".join(f"{ad:>22}" for _, ad in OLC))
    for rho in sorted(M.rho.unique()):
        for y in yontemler:
            h = []
            for c, _ in OLC:
                lo, hi, mx = [], [], []
                for g in sorted(M.gun.unique()):
                    b = X.loc[(g, rho, y, 0), c]
                    d = [100 * (X.loc[(g, rho, y, s), c] - b) / b for s in ileri]
                    lo.append(min(d)); hi.append(max(d)); mx.append(max(abs(x) for x in d))
                h.append(f"[{np.median(lo):+.1f},{np.median(hi):+.1f}] {max(mx):.1f}")
            w(f"  {rho:<5}{y:<9}" + "".join(f"{x:>22}" for x in h))

    w(f"\n== 2. Eslestirilmis fark {a.yeni} - ref (%; her tohumda ayri; + = {a.yeni} daha kotu) ==")
    for ref in refs:
        w(f"-- {a.yeni} - {ref}: pencereler arasi medyan, tohum basina; [tohumlar arasi en kucuk, en buyuk]")
        w(f"  {'rho':<5}{'olcut':<11}" + "".join(f"{'s' + str(s):>8}" for s in tohumlar) + f"{'aralik':>18}"
          + f"{'pencere ici yayilim (med)':>28}{'isaret korunan pencere':>25}")
        for rho in sorted(M.rho.unique()):
            for c, ad in OLC:
                med, yay, kor = [], [], 0
                gunler = sorted(M.gun.unique())
                D_ = {s: [] for s in tohumlar}
                for g in gunler:
                    d = [100 * (X.loc[(g, rho, a.yeni, s), c] - X.loc[(g, rho, ref, s), c]) / X.loc[(g, rho, ref, s), c]
                         for s in tohumlar]
                    for s, x in zip(tohumlar, d):
                        D_[s].append(x)
                    yay.append(max(d) - min(d))
                    kor += (all(x < 0 for x in d) or all(x > 0 for x in d) or all(x == 0 for x in d))
                med = [float(np.median(D_[s])) for s in tohumlar]
                w(f"  {rho:<5}{ad:<11}" + "".join(f"{x:>+7.1f}%" for x in med) + f"{f'[{min(med):+.1f}, {max(med):+.1f}]':>18}"
                  + f"{np.median(yay):>27.2f}%" + f"{f'{kor}/{len(gunler)}':>25}")
        w("  'pencere ici yayilim' = ayni pencerede tohumlar arasi d_s'nin en buyuk - en kucuk farki (puan); "
          "'isaret korunan' = d_s'nin butun tohumlarda ayni isaretli oldugu pencere sayisi.")
    metin = "\n".join(L)
    open(os.path.join(a.out, "rapor.txt"), "w", encoding="utf-8").write(metin + "\n")
    print(metin)


if __name__ == "__main__":
    main()
