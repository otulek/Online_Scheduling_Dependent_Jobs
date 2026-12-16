#!/usr/bin/env python3
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd


_HAVUZ, _AYAR = {}, {}


def ayar_oku(klasor):
    if klasor not in _AYAR:
        _AYAR[klasor] = json.load(open(os.path.join(klasor, "ayarlar.json")))
    return _AYAR[klasor]


def havuz(ayar, gun, rho):
    """Tanimli VM havuzunun hiz vektoru; dogrulama.py run_task ile AYNI kural (sarsilmamis izden):
    Lw = sum runtime / (ndays gun), m = max(1, round(Lw / rho / sum s*w)), sinif basina max(1, round(m*w)) VM.
    Her sinifta en az bir VM oldugu icin havuzun en yuksek hizi en hizli sinifin hizidir."""
    import dogrulama as dg
    nd = int(ayar.get("ndays", 1))
    kok = ayar.get("pencere_kok") or ayar["out"]
    key = (kok, gun, nd, float(rho), ayar["classes"])
    if key not in _HAVUZ:
        J = pd.read_csv(dg.window_path(kok, gun, nd))
        classes = dg.parse_classes(ayar["classes"])
        Lw = J.runtime.sum() / (nd * dg.DAY)
        m = max(1, round(Lw / rho / sum(s * w for s, w in classes)))
        _HAVUZ[key] = (dg.build_vms(classes, m)[0], float(Lw))
    return _HAVUZ[key]


def havuz_smax(ayar, gun, rho, kayit, I, ad=""):
    """Alt sinir icin s_max = tanimli havuzun en yuksek hizi. Denetimler (durur): kayittaki VM sayisi ve nominal
    yuk havuzla ayni; is tablosundaki hizlar havuzun hizlari; kullanilan en yuksek hiz <= havuz en yuksegi."""
    sp, Lw = havuz(ayar, gun, rho)
    if int(kayit["vm"]) != len(sp) or not np.isclose(kayit["nominal_rho"], Lw / sp.sum()):
        sys.exit(f"{ad} gun {gun} rho {rho}: VM havuzu kayitla uyusmuyor (kayit {kayit['vm']} VM, havuz {len(sp)}).")
    h = set(np.unique(I.hiz.to_numpy(float)).tolist())
    if not h <= set(np.unique(sp).tolist()):
        sys.exit(f"{ad} gun {gun} rho {rho}: is tablosunda havuzda olmayan hiz var: {sorted(h)}.")
    return float(sp.max())


def oku_dag(dag_dir, gun, ndays, kenar):
    """Pencerenin butun gunleri; is akisi kimligi (gun, is_akisi) ciftinden tek tamsayiya cevrilir."""
    D = pd.concat([pd.read_csv(os.path.join(dag_dir, f"dugumler_{g:03d}.csv.gz"),
                               dtype={"ebeveyn_075": str, "ebeveyn_100": str}, keep_default_na=False)
                   for g in range(gun, gun + ndays)], ignore_index=True)
    D["is_akisi"] = D.groupby(["gun", "is_akisi"]).ngroup()
    return D[["job", "is_akisi", "dugum", "boyut", f"ebeveyn_{kenar}"]].rename(columns={f"ebeveyn_{kenar}": "eb"})


def alt_sinir(I, D, smax, kenarli):
    """Is akisi -> LB (sn). Dugum sirasiyla DP; ebeveyn numarasi cocuktan kucuk olmali."""
    d = D.merge(I[["job", "runtime"]], on="job", how="left").sort_values(["is_akisi", "dugum"])
    L = {}
    for w, dn, run, eb in zip(d.is_akisi, d.dugum, d.runtime / smax, d.eb):
        ps = [int(x) for x in eb.split()] if kenarli else []
        if any((w, p) not in L for p in ps):
            sys.exit(f"Ebeveyn numarasi cocuktan kucuk degil (is akisi {w}, dugum {dn}); DP sirasi gecersiz.")
        L[(w, dn)] = run + (max(L[(w, p)] for p in ps) if ps else 0.0)
    return pd.Series(L).groupby(level=0).max()


def ozet(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"ort": np.nan, "med": np.nan, "p95": np.nan}
    return {"ort": float(x.mean()), "med": float(np.median(x)), "p95": float(np.percentile(x, 95))}


def kuyruk(I, a, b):
    """[a, b] araliginda hazir kuyruk: (zaman agirlikli ortalama, en buyuk, alan is x saat)."""
    h, s = I.hazir.to_numpy(float), I.start.to_numpy(float)
    alan = float(np.clip(np.minimum(s, b) - np.maximum(h, a), 0, None).sum())
    t = np.r_[h, s]; d = np.r_[np.ones(len(h)), -np.ones(len(s))]
    o = np.lexsort((d, t)); t, d = t[o], d[o]
    n = np.cumsum(d)
    ic = (t >= a) & (t <= b)
    bas = n[t < a][-1] if (t < a).any() else 0.0
    enb = float(max(bas, n[ic].max() if ic.any() else 0.0))
    return alan / max(b - a, 1.0), enb, alan / 3600


def olc(I, W, on):
    """Is ve is akisi olcutleri; on: sutun adi on eki."""
    o = {}
    cok = I.boyut >= 2
    for ad, x in (("is", I.akis), ("is_cok", I.akis[cok]), ("ia", W.F), ("lb", W.LB), ("uzaklik", W.D),
                  ("oran", W.oran.dropna())):
        for k, v in ozet(x).items():
            o[f"{on}{ad}_{k}"] = v
    return o


def senaryo_olcut(I, D, smax, kenarli):
    I = I.drop(columns=[c for c in ("is_akisi", "boyut") if c in I]).merge(D[["job", "is_akisi", "boyut"]],
                                                                          on="job", how="left")
    if "hazir" not in I:
        I["hazir"] = I["submit"]
    cok = I.boyut >= 2
    W = I[cok].groupby("is_akisi").agg(r=("submit", "min"), C=("end", "max"), n=("boyut", "first"))
    W["F"] = W.C - W.r
    W["LB"] = alt_sinir(I, D[D.boyut >= 2], smax, kenarli).reindex(W.index)
    W["D"] = W.F - W.LB
    W["oran"] = (W.F / W.LB).where(W.LB > 0)
    o = olc(I, W, "")
    o.update({"lb_sifir": int((W.LB <= 0).sum()), "lb_max": float(W.LB.max()), "ia_max": float(W.F.max()),
              "oncul_ort": float((I.hazir - I.submit).mean()), "kuyruk_ort": float((I.start - I.hazir).mean()),
              "toplam_bekleme_ort": float((I.start - I.submit).mean()),
              "calisma_ort": float((I.end - I.start).mean()), "cok_payi": float(cok.mean()),
              "is_akisi_cok": int(len(W))})
    return o, I, W


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s0", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--dag", required=True)
    ap.add_argument("--pencere-kok", default="", help="varsayilan: --s0")
    ap.add_argument("--kenar", default="075", choices=["075", "100"])
    ap.add_argument("--ayrinti", default="93:0.8,274:2.0", help="gun:rho,... (agirlik kurali)")
    ap.add_argument("--cikar", type=float, default=1.0, help="ek betimleme: cikarilan en buyuk LB yuzdesi")
    ap.add_argument("--out", default="pilot_analiz")
    ap.add_argument("--beklenen-gorev", type=int, default=0, help="beklenen S0-S2 cifti sayisi (pilot icin 72)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for eski in [os.path.join(a.out, "olcutler.csv"), os.path.join(a.out, "analiz_rapor.txt")] + \
            glob.glob(os.path.join(a.out, "is_akislari_*.csv")):   # onceki kosudan kalan sonuc okunmasin
        if os.path.exists(eski):
            os.remove(eski)
    pk = a.pencere_kok or a.s0
    ayar0 = json.load(open(os.path.join(a.s0, "ayarlar.json")))
    ayar2 = json.load(open(os.path.join(a.s2, "ayarlar.json")))
    ndays = int(ayar2.get("ndays", 1))
    if int(ayar0.get("ndays", 1)) != ndays:
        sys.exit("S0 ve S2 pencere uzunluklari (ndays) farkli.")
    if ayar2.get("kenar") not in (None, a.kenar):
        sys.exit(f"S2 kenar {ayar2.get('kenar')} ile kosulmus; --kenar {a.kenar} verildi.")
    dag_tohum = json.load(open(os.path.join(a.dag, "dugumler_meta.json")))["tohum"]
    L = []; w = L.append

    def gorevler(d):
        G = {}
        for p in glob.glob(os.path.join(d, "gorevler", "*.json")):
            r = json.load(open(p))
            if r["tohum"] == 0 and os.path.exists(os.path.join(d, "isler", os.path.basename(p)[:-5] + ".csv.gz")):
                G[(r["gun"], r["rho"], r["yontem"])] = r
        return G
    G0, G2 = gorevler(a.s0), gorevler(a.s2)
    if set(G2) - set(G0):   # S0'da fazladan gorev (orn. yerel arama) olabilir; S2'nin her gorevi S0'da olmali
        sys.exit(f"S2'nin su gorevlerinin S0 karsiligi yok: {sorted(set(G2) - set(G0))[:5]}")
    K = sorted(G2)
    if not K:
        sys.exit("S2'de gorev yok (tohum 0 ve isler/ tablosu olan).")
    if a.beklenen_gorev and len(K) != a.beklenen_gorev:
        sys.exit(f"{len(K)} S0-S2 cifti bulundu; beklenen {a.beklenen_gorev}.")
    if any(G2[k].get("dag_tohum") != dag_tohum for k in K):
        sys.exit(f"S2 gorevleri --dag klasorunun tohumuyla ({dag_tohum}) kosulmamis.")
    s0_ayni_dag = all(G0[k].get("dag_tohum") == dag_tohum for k in K)

    satir, denetim, ayr = [], [], {}
    ayr_istek = {(int(x.split(":")[0]), float(x.split(":")[1])) for x in a.ayrinti.split(",") if x}
    for (gun, rho, y) in K:
        ad = f"gun{gun}_rho{rho}_{y}_s0"
        I0 = pd.read_csv(os.path.join(a.s0, "isler", ad + ".csv.gz"))
        I2 = pd.read_csv(os.path.join(a.s2, "isler", ad + ".csv.gz"))
        D = oku_dag(a.dag, gun, ndays, a.kenar)
        m = I0[["job", "submit", "runtime", "soft"]].merge(I2[["job", "submit", "runtime", "soft"]], on="job",
                                                            suffixes=("0", "2"))
        girdi_ok = bool(len(m) == len(I0) == len(I2) == len(D) and set(D.job) == set(I0.job)
                        and (m.submit0 == m.submit2).all() and (m.runtime0 == m.runtime2).all()
                        and (m.soft0 == m.soft2).all())
        smax = havuz_smax(ayar0, gun, rho, G0[(gun, rho, y)], I0, "S0")
        if havuz_smax(ayar2, gun, rho, G2[(gun, rho, y)], I2, "S2") != smax:
            sys.exit(f"gun {gun} rho {rho}: S0 ve S2 VM havuzlari farkli.")
        o0, J0, W0 = senaryo_olcut(I0, D, smax, False)
        o2, J2, W2 = senaryo_olcut(I2, D, smax, True)
        g0, g2 = G0[(gun, rho, y)], G2[(gun, rho, y)]
        tut = bool(np.isclose(o0["is_ort"], g0["ort_akis"]) and np.isclose(o2["is_ort"], g2["ort_akis"])
                   and np.isclose(o2["ia_ort"], g2["ort_is_akisi_akis_cok"])
                   and np.isclose(o2["uzaklik_ort"], g2["ort_alt_sinira_uzaklik_cok"]))
        if s0_ayni_dag:
            tut = tut and bool(np.isclose(o0["ia_ort"], g0["ort_is_akisi_akis_cok"])
                               and np.isclose(o0["uzaklik_ort"], g0["ort_alt_sinira_uzaklik_cok"]))
        denetim.append((gun, rho, y, girdi_ok, tut))
        # hazir kuyruk: iki senaryoda ayni araliklar
        t0 = np.floor(min(J0.submit.min(), J2.submit.min()) / 86400) * 86400
        t1 = t0 + ndays * 86400
        tson = max(J0.start.max(), J2.start.max())
        for o, J in ((o0, J0), (o2, J2)):
            k1, m1, a1 = kuyruk(J, t0, t1)
            k2, m2, a2 = kuyruk(J, t0, tson)
            o.update({"kuyruk_n_gelis": k1, "kuyruk_max_gelis": m1, "kuyruk_alan_gelis_sa": a1,
                      "kuyruk_n_ortak": k2, "kuyruk_max": m2, "kuyruk_alan_sa": a2,
                      "son_bitis_gun": float((J.end.max() - t0) / 86400), "ortak_aralik_gun": float((tson - t0) / 86400)})
        # ek betimleme: S2 LB'si en buyuk %cikar is akisi, ayni kume iki senaryodan cikarilir
        k = max(1, int(round(a.cikar / 100 * len(W2))))
        X = set(W2.LB.sort_values(ascending=False).index[:k])
        for o, J, Wx in ((o0, J0, W0), (o2, J2, W2)):
            o.update(olc(J[~J.is_akisi.isin(X)], Wx[~Wx.index.isin(X)], "x_"))
            o["x_cikan_is"] = int(J.is_akisi.isin(X).sum()); o["x_cikan_ia"] = k
        for sen, o in (("S0", o0), ("S2", o2)):
            satir.append({"gun": gun, "rho": rho, "yontem": y, "senaryo": sen, "dag_tohum": dag_tohum, **o})
        if (gun, rho) in ayr_istek and y == "agirlik":
            ayr[(gun, rho)] = (J0, J2, W0, W2, o0, o2)

    M = pd.DataFrame(satir)

    w("== 1. Denetimler ==")
    dg = pd.DataFrame(denetim, columns=["gun", "rho", "yontem", "girdi", "tutarli"])
    w(f"gorev: {len(dg)}; girdiler ayni (is kumesi, gelis, gercek sure, tahmin): {int(dg.girdi.sum())}/{len(dg)}; "
      f"ortalamalar simulator ozetleriyle ayni: {int(dg.tutarli.sum())}/{len(dg)}")
    if not s0_ayni_dag:
        w(f"  Not: S0 baska bir DAG tohumuyla kaydedilmis; S0'in is akisi olcutleri DAG tohumu {dag_tohum} "
          f"eslemesine gore yeniden hesaplandi ve S0 icin yalniz is basina ortalama akis karsilastirildi.")
    if not dg.girdi.all() or not dg.tutarli.all():
        w("  SORUNLU: " + ", ".join(f"{g}/{r}/{y}" for g, r, y, gi, tu in denetim if not (gi and tu)))
        print("\n".join(L))
        sys.exit("Denetim basarisiz; analiz durduruldu.")
    M.to_csv(os.path.join(a.out, "olcutler.csv"), index=False)   # yalniz denetimler gectiyse
    w(f"  LB = 0 olan is akisi (orandan disarida): S0 {int(M[M.senaryo == 'S0'].lb_sifir.sum())}, "
      f"S2 {int(M[M.senaryo == 'S2'].lb_sifir.sum())} (butun gorevler toplami)")

    idx = ["gun", "rho", "yontem"]
    A = M[M.senaryo == "S0"].set_index(idx).drop(columns="senaryo")
    A = A.drop(columns="dag_tohum")
    B = M[M.senaryo == "S2"].set_index(idx).drop(columns=["senaryo", "dag_tohum"]).reindex(A.index)
    fark = 100 * (B - A) / A          # her kosuda eslestirilmis yuzde fark
    F = fark.reset_index()

    def tablo(baslik, sutunlar, kaynak=F):
        w(baslik)
        w(f"  {'rho':<5}{'yontem':<9}" + "".join(f"{s:>17}" for s, _ in sutunlar))
        for (rho, y), g in kaynak.groupby(["rho", "yontem"]):
            w(f"  {rho:<5}{y:<9}" + "".join(f"{np.median(g[c]):>+16.1f}%" for _, c in sutunlar))

    w("\n== 2. S2 - S0 (%, her kosuda eslestirilmis fark; pencereler arasinda medyan; + = S2 daha kotu) ==")
    tablo("-- is basina akis", [("ortalama", "is_ort"), ("medyan", "is_med"), ("P95", "is_p95")])
    tablo("-- is basina akis, cok dugumlu is akislarindaki isler", [("ortalama", "is_cok_ort"),
          ("medyan", "is_cok_med"), ("P95", "is_cok_p95")])
    tablo("-- is akisi akis suresi (cok dugumlu)", [("ortalama", "ia_ort"), ("medyan", "ia_med"), ("P95", "ia_p95")])

    w("\n== 3. Ortalama ile P95 ters yonde (pencere x yontem sayisi; tohum 0) ==")
    for ad, o, p in (("is basina akis", "is_ort", "is_p95"), ("is akisi akis suresi", "ia_ort", "ia_p95")):
        for rho, g in F.groupby("rho"):
            a1 = int(((g[o] < 0) & (g[p] > 0)).sum()); a2 = int(((g[o] > 0) & (g[p] < 0)).sum())
            w(f"  {ad:<22} rho {rho:<4}: ortalama iyilesir, P95 kotulesir {a1:>2}/{len(g)} | "
              f"ortalama kotulesir, P95 iyilesir {a2:>2}/{len(g)}")

    w("\n== 4. Alt sinir ve alt sinira uzaklik (cok dugumlu is akislari; pencereler arasinda medyan) ==")
    w("  LB iyimser bir alt sinirdir (en hizli VM, rekabet yok). Uzaklik 'cizelgeleyicinin hatasi' degildir.")
    w("  S0'da LB kenarsizdir (en uzun tek is), S2'de en uzun yoldur: F/LB iki senaryoda farkli sinirlara gore.")
    w("  'uzaklik med' = her pencerenin icindeki medyan; tabloda bunlarin pencereler arasi medyani.")
    w(f"  {'rho':<5}{'yontem':<9}{'LB ort S0':>11}{'LB ort S2':>11}{'uzaklik ort S0':>16}{'S2':>9}"
      f"{'uzaklik med S0':>16}{'S2':>9}{'uzaklik P95 S0':>16}{'S2':>10}{'F/LB med S0':>13}{'S2':>7}")
    for (rho, y), g in M.groupby(["rho", "yontem"]):
        s0, s2 = g[g.senaryo == "S0"], g[g.senaryo == "S2"]
        w(f"  {rho:<5}{y:<9}{s0.lb_ort.median():>11,.0f}{s2.lb_ort.median():>11,.0f}"
          f"{s0.uzaklik_ort.median():>16,.0f}{s2.uzaklik_ort.median():>9,.0f}"
          f"{s0.uzaklik_med.median():>16,.0f}{s2.uzaklik_med.median():>9,.0f}"
          f"{s0.uzaklik_p95.median():>16,.0f}{s2.uzaklik_p95.median():>10,.0f}"
          f"{s0.oran_med.median():>13.2f}{s2.oran_med.median():>7.2f}")
    w("  Uzakligin S2'de kuculdugu kosu sayisi (ortalama / medyan / P95):")
    for rho, g in F.groupby("rho"):
        w(f"    rho {rho}: {int((g.uzaklik_ort < 0).sum())}/{len(g)}, {int((g.uzaklik_med < 0).sum())}/{len(g)}, "
          f"{int((g.uzaklik_p95 < 0).sum())}/{len(g)}")

    w("\n== 5. Bekleme bilesenleri (is basina ortalama, sn; her kosuda hesaplanip pencereler arasinda medyan) ==")
    w(f"  {'rho':<5}{'yontem':<9}{'S0 kuyruk':>11}{'S0 toplam':>11}{'S2 oncul':>11}{'S2 kuyruk':>11}{'S2 toplam':>11}"
      f"{'S0 calisma':>12}{'S2 calisma':>12}")
    for (rho, y), g in M.groupby(["rho", "yontem"]):
        s0, s2 = g[g.senaryo == "S0"], g[g.senaryo == "S2"]
        w(f"  {rho:<5}{y:<9}{s0.kuyruk_ort.median():>11,.0f}{s0.toplam_bekleme_ort.median():>11,.0f}"
          f"{s2.oncul_ort.median():>11,.0f}{s2.kuyruk_ort.median():>11,.0f}{s2.toplam_bekleme_ort.median():>11,.0f}"
          f"{s0.calisma_ort.median():>12,.0f}{s2.calisma_ort.median():>12,.0f}")
    w("  Eslestirilmis degisim S2 - S0 (%; pencereler arasinda medyan [en kucuk, en buyuk]):")
    for (rho, y), g in F.groupby(["rho", "yontem"]):
        w(f"    {rho:<5}{y:<9} toplam bekleme {np.median(g.toplam_bekleme_ort):+7.1f}% "
          f"[{g.toplam_bekleme_ort.min():+.1f}, {g.toplam_bekleme_ort.max():+.1f}]   calisma "
          f"{np.median(g.calisma_ort):+6.1f}% [{g.calisma_ort.min():+.1f}, {g.calisma_ort.max():+.1f}]")

    w("\n== 6. Hazir kuyruk (iki senaryoda ayni araliklar; pencereler arasinda medyan) ==")
    w("  gelis = ilk gelisin gun basindan itibaren gelis penceresi; ortak = ayni baslangictan iki senaryonun son")
    w("  baslamasinin buyugune kadar. ortalama = alan / aralik. Alan: is x saat.")
    w(f"  {'rho':<5}{'yontem':<9}{'ort gelis S0':>13}{'S2':>8}{'ort ortak S0':>14}{'S2':>8}{'en buyuk S0':>13}{'S2':>8}"
      f"{'alan S0':>11}{'S2':>10}")
    for (rho, y), g in M.groupby(["rho", "yontem"]):
        s0, s2 = g[g.senaryo == "S0"], g[g.senaryo == "S2"]
        w(f"  {rho:<5}{y:<9}{s0.kuyruk_n_gelis.median():>13,.1f}{s2.kuyruk_n_gelis.median():>8,.1f}"
          f"{s0.kuyruk_n_ortak.median():>14,.1f}{s2.kuyruk_n_ortak.median():>8,.1f}"
          f"{s0.kuyruk_max.median():>13,.0f}{s2.kuyruk_max.median():>8,.0f}"
          f"{s0.kuyruk_alan_sa.median():>11,.0f}{s2.kuyruk_alan_sa.median():>10,.0f}")

    w("\n== 7. Pencere bazinda ==")
    w("  -- S2'nin is basina ortalama akista daha iyi oldugu pencereler")
    for (rho, y), g in F.groupby(["rho", "yontem"]):
        iyi = sorted(g[g.is_ort < 0].gun.tolist())
        w(f"    rho {rho:<4}{y:<9}{len(iyi)}/{len(g)}: {iyi}")
    w("  -- Yontemlerin ECT'ye gore farki (%; medyan [en kucuk, en buyuk]; ECT'den iyi pencere sayisi)")
    if "greedy" in M.yontem.unique():
        for sen in ("S0", "S2"):
            S = M[M.senaryo == sen].set_index(idx)
            E = S.xs("greedy", level="yontem")
            for y in sorted(set(S.index.get_level_values("yontem")) - {"greedy"}):
                Y = S.xs(y, level="yontem").reindex(E.index)
                for c, ad in (("is_ort", "is basina ort"), ("ia_ort", "is akisi ort"), ("ia_med", "is akisi med")):
                    d = (100 * (Y[c] - E[c]) / E[c]).reset_index()
                    for rho, g in d.groupby("rho"):
                        x = g[c]
                        w(f"    {sen} rho {rho:<4}{y:<9}{ad:<15}{np.median(x):+6.1f}% [{x.min():+.1f}, {x.max():+.1f}]"
                          f" {int((x < 0).sum())}/{len(x)}")

    w(f"\n== 8. Ek betimleme: S2'de LB'si en buyuk %{a.cikar:g} is akisi iki senaryodan cikarilinca ==")
    w("  Bu, o isler hic gelmeseydi olusacak sonuc DEGILDIR (cizelge ayni; yalniz olcumden cikarildi).")
    tablo("-- S2 - S0 (%; pencereler arasinda medyan), cikarilmis", [("is ort", "x_is_ort"), ("is med", "x_is_med"),
          ("is P95", "x_is_p95"), ("ia ort", "x_ia_ort"), ("ia med", "x_ia_med"), ("ia P95", "x_ia_p95")])
    tablo("-- ayni olcutler, tumu (karsilastirma icin)", [("is ort", "is_ort"), ("is med", "is_med"),
          ("is P95", "is_p95"), ("ia ort", "ia_ort"), ("ia med", "ia_med"), ("ia P95", "ia_p95")])
    s2 = M[M.senaryo == "S2"]
    w(f"  cikarilan: is akisi medyan {s2.x_cikan_ia.median():.0f}, is medyan {s2.x_cikan_is.median():.0f} (gorev basina)")

    for (gun, rho), (J0, J2, W0, W2, o0, o2) in sorted(ayr.items()):
        w(f"\n== 9. Ayrinti: gun {gun}, rho {rho}, agirlik kurali ==")
        pen = glob.glob(os.path.join(pk, "pencereler", f"pencere_gun{gun}_{ndays}g.csv"))
        W2.assign(F_S0=W0.F.reindex(W2.index), LB_S0=W0.LB.reindex(W2.index)).to_csv(
            os.path.join(a.out, f"is_akislari_{gun}_{rho}.csv"))
        w(f"  is: {len(J0):,}; cok dugumlu is akisi: {len(W2):,}; son bitis S0 {o0['son_bitis_gun']:.1f} gun, "
          f"S2 {o2['son_bitis_gun']:.1f} gun (ilk gelisin gun basindan)")
        for sen, Wx in (("S0", W0), ("S2", W2)):
            pay = Wx.F.sort_values(ascending=False)
            k = max(1, int(round(0.01 * len(pay))))
            orn = Wx.oran.dropna()
            w(f"  {sen}: F_w medyan {Wx.F.median():,.0f} sn, P95 {np.percentile(Wx.F, 95):,.0f}; en uzun %1 is akisi "
              f"({k}) toplam F_w'nin %{100 * pay.iloc[:k].sum() / pay.sum():.1f}'i; F/LB <= 1,05 olanlar "
              f"%{100 * (orn <= 1.05).mean():.1f}; F/LB medyan {orn.median():.2f}; LB = 0: {int((Wx.LB <= 0).sum())}")
        top = W2.sort_values("LB", ascending=False).head(5)
        w("  LB'si en buyuk 5 is akisi (S2): " + "; ".join(
            f"n={int(r.n)}, LB {r.LB / 3600:,.1f} sa, F {r.F / 3600:,.1f} sa" for r in top.itertuples()))
        if pen:
            U = pd.read_csv(pen[0])[["job", "user", "submit"]]
            X = J0[["job", "akis"]].merge(J2[["job", "akis"]], on="job", suffixes=("0", "2")).merge(U, on="job")
            X = X.merge(J0[["job", "start", "submit"]].rename(columns={"start": "s0", "submit": "r"}), on="job")
            X = X.merge(J2[["job", "start"]].rename(columns={"start": "s2"}), on="job")
            X["grup"] = X.groupby(["user", "submit"]).job.transform("size")
            enyog = X.user.value_counts().index[0]
            X["sinif"] = np.where(X.user == enyog, "en yogun kullanici", "diger kullanicilar")
            w("  Kullaniciya gore is basina ortalama akis ve toplam bekleme (S - r) (sn): S0 -> S2 (fark)")
            for s, g in X.groupby("sinif"):
                b0, b2 = (g.s0 - g.r).mean(), (g.s2 - g.r).mean()
                w(f"    {s:<20} ({len(g):>6,} is): akis {g.akis0.mean():>10,.0f} -> {g.akis2.mean():>10,.0f} "
                  f"({100 * (g.akis2.mean() / g.akis0.mean() - 1):+.1f}%); bekleme {b0:>10,.0f} -> {b2:>10,.0f}")
            X["gbin"] = pd.cut(X.grup, [0, 1, 10, 100, 1000, 10 ** 9], labels=["1", "2-10", "11-100", "101-1000", ">1000"])
            w("  G = 0 grup boyutuna gore is basina ortalama akis (sn): S0 -> S2 (fark)")
            for s, g in X.groupby("gbin", observed=True):
                w(f"    grup {s:<9} ({len(g):>6,} is): {g.akis0.mean():>10,.0f} -> {g.akis2.mean():>10,.0f} "
                  f"({100 * (g.akis2.mean() / g.akis0.mean() - 1):+.1f}%)")
        else:
            w("  (pencere dosyasi bulunamadi; kullanici ve grup dokumu atlandi)")
        w(f"  Hazir kuyruk, gelis penceresi (ortalama / en buyuk / alan is x sa): S0 {o0['kuyruk_n_gelis']:,.1f} / "
          f"{o0['kuyruk_max_gelis']:,.0f} / {o0['kuyruk_alan_gelis_sa']:,.0f}; S2 {o2['kuyruk_n_gelis']:,.1f} / "
          f"{o2['kuyruk_max_gelis']:,.0f} / {o2['kuyruk_alan_gelis_sa']:,.0f}")
        w(f"  Hazir kuyruk, ortak aralik {o0['ortak_aralik_gun']:.1f} gun (ortalama / en buyuk / alan): "
          f"S0 {o0['kuyruk_n_ortak']:,.1f} / {o0['kuyruk_max']:,.0f} / {o0['kuyruk_alan_sa']:,.0f}; "
          f"S2 {o2['kuyruk_n_ortak']:,.1f} / {o2['kuyruk_max']:,.0f} / {o2['kuyruk_alan_sa']:,.0f}")

    metin = "\n".join(L)
    open(os.path.join(a.out, "analiz_rapor.txt"), "w", encoding="utf-8").write(metin + "\n")
    print(metin)


if __name__ == "__main__":
    main()
