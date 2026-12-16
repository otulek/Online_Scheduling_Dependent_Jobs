#!/usr/bin/env python3
"""
Karsilastirilan butun koşularin ayni deney kosullarinda yapildigini acikca denetler (dondurmadan once).

Kullanim:
  python kosu_denetim.py pilot_s0 pilot_s2 pilot_s2_t1 ... ky_s2_t0 ... kc_s2_t0 gurultu_t0 k100_s2_t0
         [--out kosu_denetim.txt]

Denetimler (herhangi biri tutmazsa durur):
  A. Klasor ayarlari ayni: VM siniflari ve paylari (classes), pencere suresi (ndays), gunler ve rho'lar kapsanan
     kume icinde, sarsinti buyuklugu (jitter), tahmin dosyasi, pencere koku, P1 politika surumu, esitlik toleransi,
     bilgi kipi, kesin plan sinirlari (cap, K), yerel arama tur siniri.
  B. Her (gun, rho) icin butun kosularda VM sayisi ve nominal yuk ayni ve dogrulama.py'nin kuralla yeniden
     kurulan havuzla ayni (pilot_analiz.havuz); is tablolarindaki hizlar havuzun hizlari.
  C. Her (gun, rho, simulasyon tohumu) icin butun klasor ve yontemlerde is kumesi, gelis, tahmin ve gercek sure
     ayni (tohum 0'da gercek sure sarsilmamis iz; tohum > 0'da ayni sarsilmis sure).
Rapor: klasor basina kenar, DAG tohumu, yontemler, simulasyon tohumlari, gorev sayisi.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_analiz import havuz  # noqa: E402

ORTAK = ["classes", "ndays", "jitter", "tahmin", "politika", "esitlik_tol", "bilgi", "cap", "K", "ls_tur"]
GIRDI = ["job", "submit", "soft", "runtime"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("klasorler", nargs="+")
    ap.add_argument("--out", default="kosu_denetim.txt")
    a = ap.parse_args()
    L = []; w = L.append
    A, kayit = {}, []
    for k in a.klasorler:
        A[k] = json.load(open(os.path.join(k, "ayarlar.json")))
        for p in glob.glob(os.path.join(k, "gorevler", "*.json")):
            r = json.load(open(p))
            isl = os.path.join(k, "isler", os.path.basename(p)[:-5] + ".csv.gz")
            kayit.append((k, r, isl if os.path.exists(isl) else None))
    # A. ayarlar
    ilk = a.klasorler[0]
    for k in a.klasorler[1:]:
        for c in ORTAK:
            if A[k].get(c) != A[ilk].get(c):
                sys.exit(f"A: {k} '{c}' = {A[k].get(c)!r}; {ilk} = {A[ilk].get(c)!r}.")
        pk = os.path.abspath(A[k].get("pencere_kok") or A[k]["out"])
        pk0 = os.path.abspath(A[ilk].get("pencere_kok") or A[ilk]["out"])
        if not os.path.samefile(os.path.join(pk, "pencereler"), os.path.join(pk0, "pencereler")):
            sys.exit(f"A: {k} pencere koku farkli ({pk} / {pk0}).")
    w("Klasorler:")
    w(f"  {'klasor':<16}{'kenar':>7}{'DAG tohumu':>12}{'yontemler':>46}{'sim. tohumlari':>16}{'gorev':>7}{'is tablosu':>12}")
    for k in a.klasorler:
        K = [(r, i) for kk, r, i in kayit if kk == k]
        w(f"  {k:<16}{str(A[k].get('kenar') or '-'):>7}{str(A[k].get('dag_meta', {}).get('tohum', '-')):>12}"
          f"{','.join(sorted({r['yontem'] for r, _ in K})):>46}{str(sorted({r['tohum'] for r, _ in K})):>16}"
          f"{len(K):>7}{sum(i is not None for _, i in K):>12}")
    w(f"A. Ayarlar ayni ({', '.join(ORTAK)}; pencere koku): {len(a.klasorler)} klasor.")
    # B. VM havuzu
    nb = 0
    gr = sorted({(r["gun"], r["rho"]) for _, r, _ in kayit})
    for g, rho in gr:
        sp, Lw = havuz(A[ilk], g, rho)
        for k, r, isl in kayit:
            if (r["gun"], r["rho"]) != (g, rho):
                continue
            if int(r["vm"]) != len(sp) or not np.isclose(r["nominal_rho"], Lw / sp.sum()):
                sys.exit(f"B: {k} {r['yontem']} gun {g} rho {rho} tohum {r['tohum']}: VM {r['vm']} / havuz {len(sp)}.")
            nb += 1
    w(f"B. VM havuzu: {nb} gorev kaydinda VM sayisi ve nominal yuk, kuralla yeniden kurulan havuzla ayni "
      f"({len(gr)} (gun, rho)).")
    # C. girdiler
    nc, nh = 0, 0
    grup = {}
    for k, r, isl in kayit:
        if isl:
            grup.setdefault((r["gun"], r["rho"], r["tohum"]), []).append((k, r, isl))
    for key, L_ in sorted(grup.items()):
        sp, _ = havuz(A[ilk], key[0], key[1])
        hs = set(np.unique(sp).tolist())
        ref = None
        for k, r, isl in L_:
            I = pd.read_csv(isl)
            if not set(np.unique(I.hiz.to_numpy(float)).tolist()) <= hs:
                sys.exit(f"B: {isl}: havuzda olmayan hiz.")
            nh += 1
            x = I[GIRDI].sort_values("job").reset_index(drop=True)
            if ref is None:
                ref, ref_ad = x, isl
            elif not ref.equals(x):
                sys.exit(f"C: gun {key[0]} rho {key[1]} tohum {key[2]}: {isl} girdileri {ref_ad} ile ayni degil.")
            nc += 1
    w(f"C. Girdiler (is kumesi, gelis, tahmin, gercek sure): {nc} is tablosu, {len(grup)} (gun, rho, tohum) grubunda "
      f"ayni; {nh} is tablosunda hizlar havuzun hizlari.")
    w("Butun denetimler gecti.")
    metin = "\n".join(L)
    open(a.out, "w", encoding="utf-8").write(metin + "\n")
    print(metin)


if __name__ == "__main__":
    main()
