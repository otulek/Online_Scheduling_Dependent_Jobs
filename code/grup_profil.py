#!/usr/bin/env python3

import argparse, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import tahmin_uret as tu

GELISTIRME = [51, 93, 119, 211, 274, 295, 331]
TEST = [4, 75, 81, 126, 134, 170, 177, 186, 194, 201, 212, 344]
G_IZGARA = [0, 60, 300, 900, 1800, 3600, 7200]          # ardisik bosluk siniri (sn)
S_IZGARA = [300, 900, 1800, 3600, 7200, 14400, 43200]  # grup suresi siniri (sn)
YUZDE = [10, 25, 50, 75, 90, 99]


def gun_listesi(s):
    if s is None:
        return GELISTIRME
    if s == "test_disi":
        return [d for d in range(1, 364) if d not in TEST]
    if s.startswith("@"):
        with open(s[1:], encoding="utf-8") as f:
            s = ",".join(f.read().replace("\n", ",").split(","))
    return sorted({int(x) for x in s.split(",") if x.strip()})


def q(x, p=YUZDE):
    x = np.asarray(x, float)
    if len(x) == 0:
        return "yok"
    v = np.percentile(x, p)
    b = ",.0f" if np.abs(v).max() >= 100 else ".2f"
    return "  ".join(f"p{a}={y:{b}}" for a, y in zip(p, v))


def grupla(sub, G, S):
    """sub: pencere+kullanici+submit'e gore sirali. Grup kimligi dondurur.
    Yeni grup: pencere ya da kullanici degisirse, bosluk > G ise ya da
    grubun ilk gonderiminden bu yana gecen sure > S ise."""
    n = len(sub)
    gid = np.empty(n, np.int64)
    w, u, t = sub.gun.to_numpy(), sub.user.to_numpy(), sub.submit.to_numpy()
    g = 0; bas = t[0]; gid[0] = 0
    for k in range(1, n):
        if w[k] != w[k-1] or u[k] != u[k-1] or t[k] - t[k-1] > G or t[k] - bas > S:
            g += 1; bas = t[k]
        gid[k] = g
    return gid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("swf")
    ap.add_argument("--tahmin", default=None,
                    help="tahmin_uret.py ciktisi (job, soft_pred); verilmezse 4. bolum atlanir")
    ap.add_argument("--gunler", default=None,
                    help="'@dosya', 51,93,... ya da test_disi (1-363, test gunleri haric); varsayilan gelistirme gunleri")
    ap.add_argument("--out", default="grup_profil")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--permutasyon", type=int, default=200, help="kullanici ici sira karistirma sayisi")
    ap.add_argument("--cift-siniri", type=int, default=1000, help="bolum 5: pencere-kullanici basina en fazla cift")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gunler = gun_listesi(a.gunler)
    if set(gunler) & set(TEST):
        sys.exit(f"Test gunleri listede: {sorted(set(gunler) & set(TEST))}. Esikler test disinda secilmeli.")

    f = tu.load(a.swf)
    f = f[f.filtre].copy()
    f["gun"] = (f.submit // 86400).astype(int)
    f = f[f.gun.isin(gunler)]
    if len(f) == 0:
        sys.exit(f"Secilen gunlerde filtreden gecen is yok: {gunler[:10]}... Gun listesini ve gun tanimini kontrol edin.")
    if f.job.duplicated().any():
        sys.exit(f"Iz tablosunda yinelenen job kimligi var ({int(f.job.duplicated().sum())} satir).")
    # Bolum 1-3 butun filtrelenmis isler uzerinde calisir; tahmin yalnizca bolum 4'te kullanilir.
    f = f.sort_values(["gun", "user", "submit", "job"], kind="stable").reset_index(drop=True)

    R = []
    w = lambda s="": R.append(s)
    w(f"Gunler ({len(gunler)}): {gunler if len(gunler) <= 20 else str(gunler[:10])[:-1] + ', ...]'}")
    w(f"Is: {len(f):,}")

    if a.tahmin:
        T = pd.read_csv(a.tahmin)
        for c in ("job", "soft_pred"):
            if c not in T.columns:
                sys.exit(f"Tahmin dosyasinda '{c}' sutunu yok. Sutunlar: {list(T.columns)}")
        if T.job.duplicated().any():
            sys.exit(f"Tahmin dosyasinda yinelenen job kimligi var ({int(T.job.duplicated().sum())} satir).")
        T = T.set_index("job")
        tah = pd.to_numeric(f.job.map(T.soft_pred), errors="coerce")
        bulunmayan = int(tah.isna().sum())
        gecersiz = int((tah.notna() & ~(np.isfinite(tah) & (tah > 0))).sum())
        tah = tah.where(np.isfinite(tah) & (tah > 0))
        f["tahmin"] = tah
        # Tahmin hatasi: log((gercek+1)/(tahmin+1)); 0 = dogru, >0 eksik tahmin. Gecersiz tahminde NaN.
        f["hata"] = np.log((f.runtime + 1.0) / (f.tahmin + 1.0))
        w(f"Tahmin: gecerli {int(f.hata.notna().sum()):,}, bulunmayan {bulunmayan:,}, "
          f"gecersiz (sonlu ve pozitif degil) {gecersiz:,}. Bunlar yalnizca bolum 4'te disarida kalir.")
    w(f"Pencere basina is: {q(f.groupby('gun').size(), [0, 50, 100])}")

    # 1. Kullanici basina is sayisi ve ardisik bosluklar
    w("\n== 1. Kullanici basina is sayisi ve ardisik bosluklar ==")
    ku = f.groupby(["gun", "user"]).size()
    w(f"Pencere-kullanici cifti: {len(ku):,}; is sayisi: {q(ku, [10, 25, 50, 75, 90, 99, 100])}")
    for k in [1, 2, 5, 10, 50]:
        w(f"  {k:>2}+ isi olan kullanicilarin isleri: %{100 * ku[ku >= k].sum() / len(f):5.1f}")
    ayni = (f.gun == f.gun.shift()) & (f.user == f.user.shift())
    bos = (f.submit - f.submit.shift())[ayni]
    w(f"Ardisik bosluk (sn), ayni pencere ve kullanici: {q(bos)}")
    w(f"  bosluk = 0 (ayni saniyede gonderim): %{100 * (bos == 0).mean():.1f}")
    for G in G_IZGARA[1:]:
        w(f"  bosluk <= {G:>5}: %{100 * (bos <= G).mean():.1f}")

    # 2-3. Izgara: aday grup boyutu, suresi, erkene cekilme
    w("\n== 2-3. Aday gruplar (G: ardisik bosluk siniri, S: grup suresi siniri) ==")
    w("boyut = sinirlarin izin verdigi en uzun dogal grup; uretici bunu daha kucuk DAG'lara bolebilir.")
    satir = []
    for G in G_IZGARA:
        for S in S_IZGARA:
            if S < G:
                continue
            gid = grupla(f, G, S)
            ilk = f.submit.groupby(gid).transform("min").to_numpy()
            erken = f.submit.to_numpy() - ilk
            boy = np.bincount(gid)
            sure = f.submit.groupby(gid).agg(lambda x: x.max() - x.min()).to_numpy()
            satir.append(dict(
                G=G, S=S, grup=len(boy),
                tekil_is_pay=(boy == 1).sum() / len(f),
                is_2p=(boy[boy >= 2]).sum() / len(f), is_5p=(boy[boy >= 5]).sum() / len(f),
                is_10p=(boy[boy >= 10]).sum() / len(f),
                boy_med_2p=float(np.median(boy[boy >= 2])) if (boy >= 2).any() else 0,
                boy_p90_2p=float(np.percentile(boy[boy >= 2], 90)) if (boy >= 2).any() else 0,
                boy_max=int(boy.max()),
                sure_p50_2p=float(np.median(sure[boy >= 2])) if (boy >= 2).any() else 0,
                sure_p90_2p=float(np.percentile(sure[boy >= 2], 90)) if (boy >= 2).any() else 0,
                erken_pay=(erken > 0).mean(),
                erken_p50_pos=float(np.median(erken[erken > 0])) if (erken > 0).any() else 0,
                erken_p90_pos=float(np.percentile(erken[erken > 0], 90)) if (erken > 0).any() else 0,
                erken_max=float(erken.max()),
                # erkene cekilmenin is suresine orani: bekleme degil, isin kendi boyuna gore buyukluk
                erken_runtime_p50=float(np.median(erken[erken > 0] / np.maximum(f.runtime.to_numpy()[erken > 0], 1)))
                if (erken > 0).any() else 0,
            ))
    I = pd.DataFrame(satir)
    I.to_csv(os.path.join(a.out, "izgara.csv"), index=False)
    goster = I[["G", "S", "tekil_is_pay", "is_2p", "is_5p", "is_10p", "boy_med_2p", "boy_p90_2p",
                "boy_max", "sure_p90_2p", "erken_pay", "erken_p50_pos", "erken_p90_pos", "erken_max"]]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        w(goster.to_string(index=False, float_format=lambda v: f"{v:.3f}" if v < 1 else f"{v:,.0f}"))
    w("is_kp: boyutu en az k olan gruplardaki islerin payi. erken_*: (gonderim - grubun ilk gonderimi), "
      "yalnizca erkene cekilen isler uzerinden, sn.")

    # 4. Tahmin hatasi iliskisi
    if not a.tahmin:
        w("\n== 4. Tahmin hatasi iliskisi: --tahmin verilmedigi icin atlandi ==")
        bolum5(f, ayni.to_numpy(), a, w)
        return bitir(R, a.out)
    w("\n== 4. Ardisik islerin tahmin hatasi iliskisi (Spearman, hata = log((p+1)/(p_hat+1))) ==")
    h = f.hata.to_numpy()
    gec = np.isfinite(h)
    w(f"Hata dagilimi (gecerli tahminler): {q(h[gec], [10, 25, 50, 75, 90])}  (0 = dogru tahmin)")
    # Ciftler butun filtrelenmis islerin orijinal sirasinda kurulur; sonra iki ucu da gecerli olanlar secilir.
    # Boylece arada tahmini gecersiz bir is bulunan iki kayit "ardisik" sayilmaz.
    ayni_np = ayni.to_numpy()
    idx = np.where(ayni_np)[0]
    idx = idx[gec[idx] & gec[idx - 1]]
    w(f"Ardisik cift: {int(ayni_np.sum()):,}; iki ucu da gecerli: {len(idx):,}")

    def kor(x, y, ad):
        if len(x) < 30:
            w(f"  {ad}: yetersiz cift ({len(x)})"); return None
        r = spearmanr(x, y).correlation
        w(f"  {ad}: rho = {r:.3f}  (cift: {len(x):,})")
        return r

    r_gozlenen = kor(h[idx - 1], h[idx], "ayni kullanici, ardisik")
    t = f.submit.to_numpy()
    for G in [0, 300, 3600]:
        j = idx[(t[idx] - t[idx - 1]) <= G]
        kor(h[j - 1], h[j], f"ayni kullanici, ardisik, bosluk <= {G} sn")

    rng = np.random.default_rng(a.tohum)
    # Permutasyon tabani: her pencere-kullanici icinde islerin sirasi karistirilir, ardisik korelasyon
    # yeniden hesaplanir. Kullanicilar, cift sayilari ve agirliklar ayni kalir; yalnizca zamansal sira bozulur.
    # Gozlenen - taban farki zamansal siranin katkisidir; kullanicilar arasi duzey farklari iki tarafta da vardir.
    if r_gozlenen is not None:
        blok = np.cumsum(~ayni_np)  # f'deki ardisik (gun, user) bloklari, f'deki sirayla
        jj0 = np.where(ayni_np)[0]
        rs = []
        for _ in range(a.permutasyon):
            sira = np.lexsort((rng.random(len(f)), blok))  # blok sirasi korunur, blok ici karisir
            hp = h[sira]
            jj = jj0
            jj = jj[np.isfinite(hp[jj]) & np.isfinite(hp[jj - 1])]
            if len(jj) >= 30:
                rs.append(spearmanr(hp[jj - 1], hp[jj]).correlation)
        if rs:
            rs = np.array(rs)
            w(f"  taban: kullanici ici sira karistirilmis ({len(rs)} permutasyon): rho medyan = {np.median(rs):.3f}, "
              f"%2,5-%97,5 = [{np.percentile(rs, 2.5):.3f}, {np.percentile(rs, 97.5):.3f}]")
            w(f"  gozlenen - taban medyani = {r_gozlenen - np.median(rs):+.3f}  (zamansal siranin katkisi)")

    # Taban: ayni pencerede rastgele farkli kullanici ciftleri (kullanicilar arasi iliski yok)
    xs, ys = [], []
    for _, g in f[gec].groupby("gun"):
        if g.user.nunique() < 2:
            continue
        n = min(len(g), 20000)
        i1 = rng.integers(0, len(g), n); i2 = rng.integers(0, len(g), n)
        m = g.user.to_numpy()[i1] != g.user.to_numpy()[i2]
        xs.append(g.hata.to_numpy()[i1][m]); ys.append(g.hata.to_numpy()[i2][m])
    if xs:
        kor(np.concatenate(xs), np.concatenate(ys), "taban: ayni pencere, farkli kullanici, rastgele")
    else:
        w("  taban: ayni pencere, farkli kullanici: hicbir pencerede iki farkli kullanici yok")
    w("Notlar:\n"
      "  - Havuzlanmis korelasyonlar kullanicilar arasi sistematik tahmin farklarini da icerir. Zamansal\n"
      "    yakinligin katkisi icin permutasyon tabaniyla karsilastirin.\n"
      "  - Tahmin kullanici gecmisinden uretildigi icin ardisik islerin tahminleri yapi geregi iliskili\n"
      "    olabilir; bu, cizelgeleyicinin gercekte gorecegi iliskidir.")

    bolum5(f, ayni_np, a, w)
    bitir(R, a.out)


def wq(v, agirlik, p):
    """Agirlikli yuzdelik (agirlik: grup boyutu -> is agirlikli dagilim)."""
    v = np.asarray(v, float); agirlik = np.asarray(agirlik, float)
    m = np.isfinite(v)
    v, agirlik = v[m], agirlik[m]
    if len(v) == 0:
        return [np.nan] * len(p)
    o = np.argsort(v); v, agirlik = v[o], agirlik[o]
    c = np.cumsum(agirlik) / agirlik.sum()
    return [v[min(np.searchsorted(c, x / 100.0), len(v) - 1)] for x in p]


def grup_ozet(gid, x):
    """Her grup icin ortalama, std (ddof=0), min, max ve farkli deger sayisi."""
    d = pd.DataFrame({"g": gid, "x": x})
    return d.groupby("g").x.agg(["size", "mean", "std", "min", "max", "nunique"]).assign(
        std=lambda t: d.groupby("g").x.std(ddof=0))


def bolum5(f, ayni_np, a, w):
    """G = 0 gruplarinin (ayni pencere, kullanici, gonderim saniyesi) icerigi ve kullanici yogunlasmasi."""
    w("\n== 5. G = 0 gruplarinin icerigi ve kullanici yogunlasmasi ==")
    rng = np.random.default_rng(a.tohum + 1)
    ayni_sn = ayni_np & (np.diff(f.submit.to_numpy(), prepend=-1) == 0)
    gid = np.cumsum(~ayni_sn)
    boy = np.bincount(gid)[gid]
    k = boy >= 2
    w(f"G = 0 gruplari: {len(np.unique(gid[k])):,} grup (>= 2 is), {int(k.sum()):,} is (%{100 * k.mean():.1f})")
    if not k.any():
        return
    gk = gid[k]
    pen = f.gun.to_numpy()[k]
    blok = np.cumsum(~ayni_np)[k]  # pencere-kullanici
    P = [10, 25, 50, 75, 90]

    def satir(ad, oz, bicim=".2f"):
        gq = np.percentile(oz.dropna(), P) if oz.notna().any() else [np.nan] * len(P)
        iq = wq(oz.to_numpy(), boyut.to_numpy(), P)
        w(f"  {ad:<34} grup: " + " ".join(f"p{x}={v:{bicim}}" for x, v in zip(P, gq)))
        w(f"  {'':<34} is  : " + " ".join(f"p{x}={v:{bicim}}" for x, v in zip(P, iq)))

    def karistir(x, anahtar):
        """x'in degerlerini her anahtar blogu icinde rastgele yer degistirir; konumlar ve bloklar korunur."""
        o = np.lexsort((rng.random(len(x)), anahtar))   # blok blok, blok ici rastgele
        b = np.argsort(anahtar, kind="stable")           # blok blok, orijinal sira
        y = np.empty_like(x)
        y[b] = x[o]
        return y

    w("Grup ici cesitlilik (p: gercek sure, W: walltime_limit). 'grup' her grubu bir sayar; 'is' is agirliklidir.")
    for ad, x in (("p", f.runtime.to_numpy(float)[k]), ("W", f.walltime.to_numpy(float)[k])):
        oz = grup_ozet(gk, x)
        boyut = oz["size"]
        cv = oz["std"] / oz["mean"].where(oz["mean"] > 0)
        satir(f"{ad}: degisim katsayisi", cv)
        satir(f"{ad}: en buyuk / en kucuk", oz["max"] / oz["min"].clip(lower=1))
        esit = oz["nunique"] == 1
        w(f"  {ad}: butun degerleri esit gruplar: %{100 * esit.mean():.1f} (islerin %{100 * boyut[esit].sum() / boyut.sum():.1f}'i)")
        # Tabanlar: ayni boyutlu gruplar, (i) ayni pencerenin rastgele isleri, (ii) ayni kullanicinin ayni penceredeki isleri
        for tad, anahtar in (("taban, ayni pencere rastgele", pen), ("taban, ayni kullanici-pencere", blok)):
            xs = karistir(x, anahtar)
            oz2 = grup_ozet(gk, xs)
            cv2 = oz2["std"] / oz2["mean"].where(oz2["mean"] > 0)
            w(f"    {tad:<31} CV medyan: grup {np.nanmedian(cv2):.2f}, is {wq(cv2.to_numpy(), boyut.to_numpy(), [50])[0]:.2f}; "
              f"esit gruplar %{100 * (oz2['nunique'] == 1).mean():.1f}")
    if "tahmin" in f.columns:
        oz = grup_ozet(gk, f.tahmin.to_numpy(float)[k])
        boyut = oz["size"]
        esit = oz["nunique"] == 1
        w(f"  p_hat: butun tahminleri esit gruplar: %{100 * esit.mean():.1f} (islerin %{100 * boyut[esit].sum() / boyut.sum():.1f}'i)")
        satir("p_hat: farkli tahmin sayisi / boyut", oz["nunique"] / oz["size"])

    # Kullanici yogunlasmasi
    w("Kullanici yogunlasmasi (pencere basina, butun isler):")
    c = f.groupby(["gun", "user"]).size().sort_values(ascending=False)
    pay1 = c.groupby(level=0).apply(lambda s: s.iloc[0] / s.sum())
    pay10 = c.groupby(level=0).apply(lambda s: s.iloc[:10].sum() / s.sum())
    w(f"  en yogun 1 kullanicinin payi : {q(pay1, P)}")
    w(f"  en yogun 10 kullanicinin payi: {q(pay10, P)}")
    toplam = f.groupby("user").size().sort_values(ascending=False)
    w(f"  butun profil gunlerinde en yogun 10 kullanicinin payi: %{100 * toplam.iloc[:10].sum() / toplam.sum():.1f} "
      f"({len(toplam):,} kullanici)")

    if "hata" not in f.columns:
        return
    # Kullanici-pencere basina en fazla K cift: agirligi sinirlanmis korelasyon ve ayni sira-karistirma tabani
    K = a.cift_siniri
    w(f"Hata iliskisi, pencere-kullanici basina en fazla {K:,} ardisik cift (rastgele secilir):")
    h = f.hata.to_numpy()
    blok_t = np.cumsum(~ayni_np)
    jj0 = np.where(ayni_np)[0]
    perm = rng.permutation(len(jj0))
    sira = pd.Series(blok_t[jj0][perm]).groupby(blok_t[jj0][perm]).cumcount().to_numpy()
    sec = np.sort(jj0[perm][sira < K])
    t = f.submit.to_numpy()
    ayni_saniye = (t[sec] - t[sec - 1]) == 0
    alt = (("butun ardisik ciftler", sec), ("ayni saniye (G = 0 icinde)", sec[ayni_saniye]),
           ("farkli saniye", sec[~ayni_saniye]))
    rs = {ad: [] for ad, _ in alt}
    for _ in range(max(1, a.permutasyon // 4)):   # her permutasyon uc alt kumede ortak kullanilir
        hp = h[np.lexsort((rng.random(len(f)), blok_t))]
        for ad, s_ in alt:
            vv = s_[np.isfinite(hp[s_]) & np.isfinite(hp[s_ - 1])]
            if len(vv) >= 30:
                rs[ad].append(spearmanr(hp[vv - 1], hp[vv]).correlation)
    for ad, s_ in alt:
        v = s_[np.isfinite(h[s_]) & np.isfinite(h[s_ - 1])]
        if len(v) < 30 or not rs[ad]:
            w(f"  {ad}: yetersiz cift ({len(v)})"); continue
        r = spearmanr(h[v - 1], h[v]).correlation
        m = float(np.median(rs[ad]))
        w(f"  {ad:<28}: rho = {r:.3f}, sira karistirilmis taban medyani = {m:.3f}, "
          f"fark = {r - m:+.3f}  (cift: {len(v):,}; blok: {len(np.unique(blok_t[v])):,})")
    w("  Not: 'ayni saniye' ciftlerindeki iliski buyuk olcude ayni dizinin (job array) isleri arasindadir;\n"
      "  G = 0 is akislarinda dugumler arasindaki hata iliskisinin dogrudan olcusu budur.")


def bitir(R, out):
    metin = "\n".join(R)
    with open(os.path.join(out, "grup_profil_rapor.txt"), "w", encoding="utf-8") as g:
        g.write(metin + "\n")
    print(metin)


if __name__ == "__main__":
    main()
