#!/usr/bin/env python3
import argparse, json, math, os, sys
from collections import defaultdict
import numpy as np
import pandas as pd

KATSAYILAR = (0.75, 1.00)
AKIS_BOLME, AKIS_YAPI, AKIS_ESLEME = 0, 1, 2
TEST = [4, 75, 81, 126, 134, 170, 177, 186, 194, 201, 212, 344]


# ----------------------------------------------------------------------------- tablolar ve cekim
class Tablolar:
    def __init__(self, yol):
        with open(yol, encoding="utf-8") as f:
            T = json.load(f)
        self.kaynak = T.get("kaynak", {})
        self.task_num = self._h(T["task_num"])
        self.cpl = {int(k): self._h(v) for k, v in T["cpl"].items()}
        self.level = {int(k): self._h(v) for k, v in T["level"].items()}
        self.cpl_ust, self.level_ust = max(self.cpl), max(self.level)

    @staticmethod
    def _h(d):
        """Ozgun uretecte (SciPy 1.3.1 rv_histogram) 'sayim' degerleri YOGUNLUK YUKSEKLIGI olarak kullanilir:
        kutu olasiligi sayim * kutu genisligi ile orantilidir. Esit genislikli kutularda fark yoktur."""
        c = np.asarray(d["sayim"], float); e = np.asarray(d["sinir"], float)
        agirlik = c * np.diff(e)
        return agirlik / agirlik.sum(), e

    @staticmethod
    def ciz(h, rng, n=1):
        """rv_histogram.rvs + ceil ile ayni dagilim: kutu (e_k, e_k+1] secilir, icinden duzgun cekilir, yukari yuvarlanir."""
        p, e = h
        k = rng.choice(len(p), size=n, p=p)
        lo, hi = e[k], e[k + 1]
        v = hi - rng.random(n) * (hi - lo)          # (lo, hi]
        return np.ceil(v).astype(np.int64)


def tamsayi_olasilik(h):
    """Histogramin tamsayi olasiliklari: kutu (lo, hi] icindeki her tamsayi P_k / (hi - lo) alir."""
    p, e = h
    v, pv = [], []
    for k in range(len(p)):
        lo, hi = int(e[k]), int(e[k + 1])
        for x in range(lo + 1, hi + 1):
            v.append(x); pv.append(p[k] / (hi - lo))
    return np.array(v), np.array(pv)


# ----------------------------------------------------------------------------- DAG
def dag_uret(n, T, rng):
    """n dugumlu DAG. Donus: duzey (n,), cpl_cekilen, (LV cekimi, reddedilen cekim, etkilenen dugum),
    {k: ebeveynler listesi}.
    Dugumler duzey sirasindadir (0..n-1); ebeveynin numarasi cocugunkinden kucuktur."""
    if n == 1:
        return np.array([1]), 1, (0, 0, 0), {k: [[]] for k in KATSAYILAR}
    cpl = int(min(T.ciz(T.cpl[min(n, T.cpl_ust)], rng)[0], n))
    ek = n - cpl
    duz = np.empty(0, np.int64); cekim = ret = 0; etkilenen = 0
    if ek:
        h = T.level[min(cpl, T.level_ust)]
        duz = T.ciz(h, rng, ek); cekim = ek
        ilk = duz > cpl
        etkilenen = int(ilk.sum())
        while (duz > cpl).any():                     # UYARLAMA: cpl'yi asan duzey reddedilir, yeniden cekilir
            m = duz > cpl; ret += int(m.sum()); cekim += int(m.sum())
            duz[m] = T.ciz(h, rng, int(m.sum()))
    duzey = np.sort(np.r_[duz, np.arange(1, cpl + 1)])
    katman = defaultdict(list)
    for i, l in enumerate(duzey):
        katman[int(l)].append(i)
    ebeveyn = {k: [[] for _ in range(n)] for k in KATSAYILAR}
    for l in range(1, cpl):
        ust, alt = katman[l], katman[l + 1]
        for u in ust:
            sira = [alt[j] for j in rng.permutation(len(alt))]     # tek karistirma, iki katsayi
            for k in KATSAYILAR:
                r = math.ceil(len(alt) / len(ust) * k)
                for c in sira[:r]:
                    ebeveyn[k][c].append(u)
    return duzey, cpl, (cekim, ret, etkilenen), ebeveyn


def en_uzun_yol(ebeveyn):
    """Dugum sayisi olarak en uzun yol (dugumler topolojik sirada)."""
    L = [1] * len(ebeveyn)
    for i, ps in enumerate(ebeveyn):
        if ps:
            L[i] = 1 + max(L[p] for p in ps)
    return max(L)


# ----------------------------------------------------------------------------- pencere
def pencere_uret(isler, gun, T, tohum):
    """isler: tek pencerenin filtrelenmis isleri (job, user, submit, ...). Donus: dugum tablosu (DataFrame)."""
    ss = lambda akis: np.random.default_rng(np.random.SeedSequence([tohum, int(gun), akis]))
    r_bol, r_yapi, r_esl = ss(AKIS_BOLME), ss(AKIS_YAPI), ss(AKIS_ESLEME)
    d = isler.sort_values(["user", "submit", "job"], kind="stable")
    satir = []; wid = 0; lv = np.zeros(3, np.int64)
    for (_, _), g in d.groupby(["user", "submit"], sort=False):
        jobs = g.job.to_numpy()
        jobs = jobs[r_esl.permutation(len(jobs))]
        i = 0
        while i < len(jobs):
            s = int(T.ciz(T.task_num, r_bol)[0])
            n = min(s, len(jobs) - i)
            duzey, cpl, sayac, eb = dag_uret(n, T, r_yapi)
            lv += sayac
            for j in range(n):
                satir.append((int(jobs[i + j]), wid, j, n, s, len(jobs), cpl, int(duzey[j]),
                              " ".join(map(str, eb[0.75][j])), " ".join(map(str, eb[1.00][j]))))
            wid += 1; i += n
    D = pd.DataFrame(satir, columns=["job", "is_akisi", "dugum", "boyut", "boyut_cekilen", "grup_boyutu", "cpl_cekilen",
                                     "duzey", "ebeveyn_075", "ebeveyn_100"])
    D.insert(0, "gun", int(gun))
    D.attrs["lv"] = tuple(int(x) for x in lv)   # duz tamsayilar (concat attrs karsilastirmasi icin)
    return D


DUGUM_SUTUN = ["gun", "job", "is_akisi", "dugum", "boyut", "boyut_cekilen", "grup_boyutu", "cpl_cekilen", "duzey",
               "ebeveyn_075", "ebeveyn_100"]


def dugum_oku(yol):
    """Yazilan dugum tablosunun okuma sozlesmesi: ebeveyn alanlari bosluk ayrimli metindir; bos alan = kok.
    Varsayilan okuma bos alanlari NaN, tek ebeveynli sutunlari sayi yapar; bu yuzden tur acikca verilir."""
    D = pd.read_csv(yol, dtype={"ebeveyn_075": str, "ebeveyn_100": str}, keep_default_na=False)
    eksik = set(DUGUM_SUTUN) - set(D.columns)
    if eksik:
        raise ValueError(f"{yol}: eksik sutun {sorted(eksik)}")
    return D


def ebeveyn_listesi(x):
    x = "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)
    return [int(v) for v in x.split()]


# ----------------------------------------------------------------------------- yapisal olcutler
def yapi_olcut(D, sutun):
    """Is akisi basina: boyut, kenar, en uzun yol, kok, izole dugum, kenarsiz graf."""
    out = []
    for _, g in D.groupby(["gun", "is_akisi"], sort=False):   # is_akisi numarasi her pencerede 0'dan baslar
        eb = [ebeveyn_listesi(x) for x in g.sort_values("dugum")[sutun]]
        n = len(eb)
        cocuk = np.zeros(n, int)
        for ps in eb:
            for p in ps:
                cocuk[p] += 1
        ebs = np.array([len(ps) for ps in eb])
        out.append((n, int(ebs.sum()), en_uzun_yol(eb), int((ebs == 0).sum()),
                    int(((ebs == 0) & (cocuk == 0)).sum()) if n > 1 else 0, int(ebs.max()) if n else 0,
                    int(cocuk.max()) if n else 0, int(g.cpl_cekilen.iat[0])))
    return pd.DataFrame(out, columns=["n", "kenar", "uzun_yol", "kok", "izole", "maks_giris", "maks_cikis", "cpl"])


def alibaba_olcut(yol):
    """Alibaba ornegi (batch_task, ornek_task.csv): DAG adli gorevlerden is basina ayni olcutler.
    Ornekte bulunmayan bir ebeveyne isaret eden, ayni gorev numarasini birden fazla tasiyan, dongu iceren,
    sayisal olmayan ek tasiyan (or. 'R2_1_Stg8') ya da sonu '_' ile biten (kesilmis olabilecek) adli isler DISLANIR ve sayilari D.attrs['dislanan'] icinde dondurulur (kenarlar sessizce silinmez)."""
    t = pd.read_csv(yol, dtype={"task_name": str, "job_name": str})
    def dag_mi(a):
        h = str(a).split("_")[0]
        return h[:1].isupper() and h[1:].isdigit()
    t = t[t.task_name.map(dag_mi)]
    out = []; dis = {"eksik_ebeveyn": 0, "yinelenen_gorev": 0, "dongu": 0, "sayisal_olmayan_ek": 0, "kesik_ad": 0}
    for j, g in t.groupby("job_name"):
        parca = [a.split("_")[1:] for a in g.task_name]
        if any(p_ and p_[-1] == "" for p_ in parca):          # sonu '_' ile biten ad: liste kesilmis olabilir
            dis["kesik_ad"] += 1; continue
        if any(not x.isdigit() for p_ in parca for x in p_):   # ornegin 'R2_1_Stg8'; anlami belgelenmemis
            dis["sayisal_olmayan_ek"] += 1; continue
        nums = [int(a.split("_")[0][1:]) for a in g.task_name]
        if len(set(nums)) != len(nums):
            dis["yinelenen_gorev"] += 1; continue
        num = {v: k for k, v in enumerate(nums)}
        n = len(num)
        eb = [[] for _ in range(n)]; eksik = False
        for a in g.task_name:
            c = num[int(a.split("_")[0][1:])]
            ps = [int(x) for x in a.split("_")[1:]]
            if any(p not in num for p in ps):
                eksik = True; break
            eb[c] = [num[p] for p in ps]
        if eksik:
            dis["eksik_ebeveyn"] += 1; continue
        derece = [len(p) for p in eb]; cocuk = [[] for _ in range(n)]
        for c, ps in enumerate(eb):
            for p in ps:
                cocuk[p].append(c)
        kuyruk = [i for i in range(n) if derece[i] == 0]; sira = []
        while kuyruk:
            u = kuyruk.pop(); sira.append(u)
            for c in cocuk[u]:
                derece[c] -= 1
                if derece[c] == 0:
                    kuyruk.append(c)
        if len(sira) < n:
            dis["dongu"] += 1; continue
        L = [1] * n
        for u in sira:
            for c in cocuk[u]:
                L[c] = max(L[c], L[u] + 1)
        ebs = np.array([len(p) for p in eb]); cs = np.array([len(c) for c in cocuk])
        out.append((n, int(ebs.sum()), max(L), int((ebs == 0).sum()),
                    int(((ebs == 0) & (cs == 0)).sum()) if n > 1 else 0, int(ebs.max()), int(cs.max()), -1))
    A = pd.DataFrame(out, columns=["n", "kenar", "uzun_yol", "kok", "izole", "maks_giris", "maks_cikis", "cpl"])
    A.attrs["dislanan"] = dis
    A.attrs["toplam"] = int(t.job_name.nunique())
    return A


def ozet_yaz(M, ad, w, cpl_var=True):
    P = [50, 90, 99]
    q = lambda x: " ".join(f"p{p}={v:.0f}" for p, v in zip(P, np.percentile(x, P))) if len(x) else "yok"
    m2 = M[M.n >= 2]
    w(f"  {ad}: is akisi {len(M):,}, dugum {int(M.n.sum()):,}; >= 2 dugumlu {len(m2):,} ({int(m2.n.sum()):,} dugum)")
    if len(m2) == 0:
        return
    w(f"    kenar / dugum (>=2)            : {m2.kenar.sum() / m2.n.sum():.3f}")
    w(f"    en uzun yol (dugum)            : {q(m2.uzun_yol)}")
    if cpl_var:
        k = m2.uzun_yol < m2.cpl
        w(f"    gerceklesen < cekilen cpl      : %{100 * k.mean():.1f} is akisi; ortalama fark {(m2.cpl - m2.uzun_yol)[k].mean() if k.any() else 0:.2f}")
    w(f"    kok dugum payi                 : %{100 * m2.kok.sum() / m2.n.sum():.1f}  (tek kok: %{100 * (m2.kok == 1).mean():.1f} is akisi)")
    w(f"    izole dugum payi               : %{100 * m2.izole.sum() / m2.n.sum():.2f}  (izole dugumu olan is akisi %{100 * (m2.izole > 0).mean():.2f})")
    w(f"    kenarsiz graf                  : %{100 * (m2.kenar == 0).mean():.2f} is akisi ({int(m2.n[m2.kenar == 0].sum()):,} dugum)")
    w(f"    maks. giris / cikis derecesi   : {q(m2.maks_giris)} / {q(m2.maks_cikis)}")


# ----------------------------------------------------------------------------- ana program
def gun_listesi(s):
    if s is not None:
        s = s.strip().strip("'\"")   # cmd tirnaklari programa iletir; PowerShell kaldirir
    if s == "test_disi":
        return [d for d in range(1, 364) if d not in TEST]
    if s.startswith("@"):
        with open(s[1:], encoding="utf-8") as f:
            s = ",".join(f.read().replace("\n", ",").split(","))
    return sorted({int(x) for x in s.split(",") if x.strip()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("swf")
    ap.add_argument("--tablo", required=True)
    ap.add_argument("--gunler", required=True)
    ap.add_argument("--out", default="is_akisi_profil")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--alibaba", default=None, help="ornek_task.csv (karsilastirma)")
    ap.add_argument("--yaz", action="store_true", help="pencere basina dugum tablosu yaz")
    ap.add_argument("--test-izni", action="store_true", help="test gunlerinde uretime izin ver (yalnizca nihai deney)")
    a = ap.parse_args()
    import tahmin_uret as tu
    gunler = gun_listesi(a.gunler)
    if set(gunler) & set(TEST) and not a.test_izni:
        sys.exit(f"Test gunleri listede: {sorted(set(gunler) & set(TEST))}. Nihai deney icin --test-izni kullanin.")
    for ad, yol in (("swf", a.swf), ("--tablo", a.tablo), ("--alibaba", a.alibaba)):
        if yol and not os.path.isfile(yol):            # uzun uretimden ONCE denetle
            sys.exit(f"{ad} dosyasi bulunamadi: {yol}")
    os.makedirs(a.out, exist_ok=True)
    T = Tablolar(a.tablo)
    f = tu.load(a.swf)
    f = f[f.filtre].copy()
    f["gun"] = (f.submit // 86400).astype(int)
    f = f[f.gun.isin(gunler)]
    if len(f) == 0:
        sys.exit("Secilen gunlerde is yok.")
    if not f.job.is_unique:
        sys.exit("Yinelenen job kimligi var.")

    R = []; w = R.append
    w(f"Is akisi uretimi. Tablolar: {T.kaynak.get('depo', '')} @ {T.kaynak.get('commit', '')}; tohum {a.tohum}")
    w(f"Gunler ({len(gunler)}), is {len(f):,}")
    if a.yaz:   # dugum tablolarinin kimligi: dogrulama.py bunu okuyup her goreve kaydeder
        with open(os.path.join(a.out, "dugumler_meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"tohum": a.tohum, "gunler": gunler, "katsayilar": list(KATSAYILAR),
                       "tablo": T.kaynak, "sutunlar": DUGUM_SUTUN,
                       "kurallar": "G=0; grup karistirilir; boyut task_num, min(s, kalan); Algorithm 2; "
                                   "rastgele esleme; akislar SeedSequence([tohum, gun, 0/1/2])"}, fh, indent=1)
    parcalar = []; lv = np.zeros(3, np.int64)
    for gun, g in f.groupby("gun"):
        D = pencere_uret(g[["job", "user", "submit"]], gun, T, a.tohum)
        lv += np.array(D.attrs["lv"]); D.attrs = {}
        if a.yaz:
            D.to_csv(os.path.join(a.out, f"dugumler_{gun:03d}.csv.gz"), index=False)
        parcalar.append(D)
        print(f"\r  gun {gun}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    D = pd.concat(parcalar, ignore_index=True)
    if not (D.job.is_unique and len(D) == len(f) and set(D.job) == set(f.job)):
        sys.exit("HATA: girdi ve cikti is kumeleri ayni degil ya da bir is birden fazla dugume atanmis.")
    alt = all(set(x.split()) <= set(y.split()) for x, y in zip(D.ebeveyn_075, D.ebeveyn_100))
    if not alt:
        sys.exit("HATA: k = 0.75 kenarlari k = 1.00 kenarlarinin alt kumesi degil.")

    # Boyut: hedef (task_num) - gerceklesen
    W = D.drop_duplicates(["gun", "is_akisi"])
    w("\n== Boyut ==")
    p, e = T.task_num
    hedef = {k: float(p[(e[1:] <= k)].sum()) for k in (1, 2, 3, 5, 10, 20)}
    for k in (1, 2, 3, 5, 10, 20):
        w(f"  P(boyut <= {k:>2}): hedef {hedef[k]:.3f}  cekilen {np.mean(W.boyut_cekilen <= k):.3f}  "
          f"gerceklesen {np.mean(W.boyut <= k):.3f}")
    kes = W.boyut < W.boyut_cekilen
    w(f"  grup sonunda kesilen is akisi: %{100 * kes.mean():.1f}")
    w(f"  tek dugumlu is akislarindaki is payi: %{100 * W.boyut[W.boyut == 1].sum() / len(D):.1f}")
    # Is agirlikli karsilastirma: bir isin dustugu is akisinin boyutu (deney icin anlamli olan)
    v, pv = tamsayi_olasilik(T.task_num)
    qv = v * pv / (v * pv).sum()
    w("  Is agirlikli: P(bir isin dustugu is akisinin boyutu <= k)  [hedef: Alibaba gorev agirlikli]")
    for k in (1, 2, 3, 5, 10, 20):
        w(f"    k = {k:>2}: hedef {qv[v <= k].sum():.3f}  gerceklesen {np.mean(D.boyut <= k):.3f}  "
          f"(grup boyutu <= k: {np.mean(D.grup_boyutu <= k):.3f})")
    tek = W[W.boyut == 1]
    k1 = int((tek.grup_boyutu == 1).sum()); k2 = int(((tek.grup_boyutu > 1) & (tek.boyut_cekilen == 1)).sum())
    k3 = int(((tek.grup_boyutu > 1) & (tek.boyut_cekilen > 1)).sum())
    w(f"  Tek dugumlu is akislarinin kaynagi (is sayisi; toplam {len(tek):,}): tek isli grup {k1:,} (%{100 * k1 / len(D):.1f} is), "
      f"boyut 1 cekildi {k2:,} (%{100 * k2 / len(D):.1f}), grup sonunda 1'e kesildi {k3:,} (%{100 * k3 / len(D):.1f})")
    w(f"  LV duzey cekimi: {int(lv[0]):,}; reddedilen duzey cekimi (cpl'yi asan): {int(lv[1]):,} "
      f"(%{100 * lv[1] / max(lv[0], 1):.3f}); etkilenen benzersiz dugum: {int(lv[2]):,}")
    w("  (UYARLAMA: yayimlanmis kod cpl'yi asan duzeyi ele almaz; burada reddedilip yeniden cekilir.)")

    w("\n== Yapi (>= 2 dugumlu is akislari) ==")
    for k, sutun in ((0.75, "ebeveyn_075"), (1.00, "ebeveyn_100")):
        M = yapi_olcut(D, sutun)
        if not (M.uzun_yol == M.cpl).all():
            sys.exit(f"HATA: k = {k}: gerceklesen en uzun yol cekilen cpl'den farkli ({int((M.uzun_yol != M.cpl).sum())} is akisi).")
        ozet_yaz(M, f"uretilen, k = {k:.2f}", w)
    w("  Zorunlu kontroller gecti: is kumeleri esit; 0.75 kenarlari 1.00'in alt kumesi; en uzun yol = cpl.")
    if a.alibaba:
        A = alibaba_olcut(a.alibaba)
        d = A.attrs["dislanan"]
        w(f"  Alibaba ornegi: DAG adli gorevi olan {A.attrs['toplam']:,} is; dislanan: eksik ebeveyn {d['eksik_ebeveyn']:,}, "
          f"yinelenen gorev numarasi {d['yinelenen_gorev']:,}, dongu {d['dongu']:,}, "
          f"sayisal olmayan ek (or. _Stg8) {d['sayisal_olmayan_ek']:,}, sonu '_' ile biten (kesik olabilir) {d['kesik_ad']:,}")
        ozet_yaz(A, "Alibaba ornegi (batch_task, DAG adli gorevler)", w, cpl_var=False)
        # Ureticinin Alibaba'ya uygunlugu: Alibaba ornegindeki boyutlarla uretim (MetaCentrum'dan bagimsiz)
        w("\n== Ureticinin uygunlugu: Alibaba ornegindeki boyutlarla uretim (5 tekrar, ayri tohum) ==")
        rng = np.random.default_rng(np.random.SeedSequence([a.tohum, 999]))
        nler = A.n[A.n >= 2].to_numpy()
        sat = {k: [] for k in KATSAYILAR}
        for _ in range(5):
            for n in nler:
                _, cpl, _, eb = dag_uret(int(n), T, rng)
                for k in KATSAYILAR:
                    e = eb[k]; ch = np.zeros(n, int)
                    for ps in e:
                        for p_ in ps:
                            ch[p_] += 1
                    par = np.array([len(x) for x in e])
                    sat[k].append((n, int(par.sum()), en_uzun_yol(e), int((par == 0).sum()),
                                   int(((par == 0) & (ch == 0)).sum()), int(par.max()), int(ch.max()), cpl))
        sut = ["n", "kenar", "uzun_yol", "kok", "izole", "maks_giris", "maks_cikis", "cpl"]
        for k in KATSAYILAR:
            ozet_yaz(pd.DataFrame(sat[k], columns=sut), f"uretilen (Alibaba boyutlari), k = {k:.2f}", w)
        w("  boyuta gore (Alibaba / uretilen k = 0.75): tek koklu is akisi, izole dugumlu is akisi, ortalama en uzun yol")
        G = pd.DataFrame(sat[0.75], columns=sut)
        for n in (2, 3, 4, 5, 8, 12):
            x, y = A[A.n == n], G[G.n == n]
            if len(x) >= 10:
                w(f"    n = {n:>2} ({len(x):>4} DAG): %{100 * (x.kok == 1).mean():3.0f} / %{100 * (y.kok == 1).mean():3.0f}   "
                  f"%{100 * (x.izole > 0).mean():3.0f} / %{100 * (y.izole > 0).mean():3.0f}   "
                  f"{x.uzun_yol.mean():.2f} / {y.uzun_yol.mean():.2f}")

    metin = "\n".join(R)
    with open(os.path.join(a.out, "is_akisi_rapor.txt"), "w", encoding="utf-8") as fh:
        fh.write(metin + "\n")
    print(metin)


if __name__ == "__main__":
    main()
