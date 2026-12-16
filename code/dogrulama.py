#!/usr/bin/env python3

import argparse
import heapq
import json
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kurallar  # noqa: E402  agirlik_kurali, yerel_arama

DAY = 86400
TAU = 10.0
LISTE_ECT = {"fcfs", "ky", "lpt"}   # yalniz siralamasi farkli, atamasi ECT olan liste kurallari


def kc_tau(planner):
    """kcNN -> NN / 100; diger yontemler -> None."""
    if planner.startswith("kc") and planner[2:].isdigit():
        return int(planner[2:]) / 100.0
    return None


def greedy_koruma(d, Uo, avail, cls_speed, bounds, rk, adaylar, tau):
    """ECT (greedy ile ayni) + kosullu yavas VM tercihi (rezervasyon yok: hizli VM yigini degismez). d, Uo: azalan U sirasinda tahmini sureler ve U'lar.
    adaylar: [(U_j, R^_j goreli, j)]. Donus: vms, koruma kayitlari [(sira, hizli_vm, C_hizli, C_yavas, j, R^_j)]."""
    heaps = []
    for lo, hi in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        h = list(zip(avail[lo:hi].tolist(), rk[lo:hi].tolist(), range(lo, hi)))
        heapq.heapify(h)
        heaps.append(h)
    sp = cls_speed.tolist()
    kh = int(np.argmax(cls_speed))
    A = sorted(adaylar, key=lambda x: -x[0])
    ptr, pq, kor = 0, [], []
    vms = np.empty(len(d), dtype=np.int64)
    for p, (x, ui) in enumerate(zip(d.tolist(), Uo.tolist())):
        c = [heaps[k][0][0] + x / sp[k] for k in range(len(sp))]
        bk = 0
        for k in range(1, len(sp)):          # greedy ile ayni esitlik: ilk en kucuk
            if c[k] < c[bk]:
                bk = k
        sec = bk
        if bk == kh and len(sp) > 1:
            ks = min((k for k in range(len(sp)) if k != kh), key=lambda k: (c[k], k))
            if c[ks] - c[bk] <= tau * c[bk]:
                while ptr < len(A) and A[ptr][0] > ui:
                    heapq.heappush(pq, (A[ptr][1], A[ptr][2]))
                    ptr += 1
                if pq and pq[0][0] < c[bk]:
                    rj, j = heapq.heappop(pq)
                    kor.append((p, heaps[bk][0][2], c[bk], c[ks], j, rj))
                    sec = ks
        _, r, v = heaps[sec][0]
        heapq.heapreplace(heaps[sec], (c[sec], r, v))
        vms[p] = v
    return vms, kor
COLS = {0: "job", 1: "submit", 3: "runtime", 4: "cores", 8: "walltime", 9: "ram_kb",
        11: "user", 18: "gpus", 19: "soft", 20: "topology"}


# ============================================================================ veri
def window_path(out, day, ndays):
    """out: icinde 'pencereler' klasoru olan kok (varsayilan --out; --pencere-kok ile degisir)."""
    return os.path.join(out, "pencereler", f"pencere_gun{day}_{ndays}g.csv")


def extract_windows(trace, days, ndays, out):
    """Eksik pencereleri izden TEK gecisle cikarir."""
    os.makedirs(os.path.join(out, "pencereler"), exist_ok=True)
    missing = [d for d in days if not os.path.exists(window_path(out, d, ndays))]
    if not missing:
        return
    if not trace:
        sys.exit(f"Su pencereler yok ve --trace verilmedi: {missing}")
    parts = {d: [] for d in missing}
    for k, ch in enumerate(pd.read_csv(trace, sep=r"\s+", comment=";", header=None, usecols=list(COLS),
                                       chunksize=1_000_000, dtype={20: "string"})):
        ch = ch.rename(columns=COLS)
        nodes = pd.to_numeric(ch.pop("topology").str.split("x", n=1).str[0], errors="coerce")
        ch = ch[(ch.cores == 1) & (nodes == 1) & (ch.gpus == 0)].drop(columns=["cores", "gpus"])
        for d in missing:
            sel = ch[(ch.submit >= d * DAY) & (ch.submit < (d + ndays) * DAY)]
            if len(sel):
                parts[d].append(sel)
        print(f"  iz okunuyor: parca {k + 1}", file=sys.stderr)
    for d in missing:
        df = pd.concat(parts[d], ignore_index=True).astype("int64") if parts[d] else pd.DataFrame(columns=list(COLS.values()))
        df.to_csv(window_path(out, d, ndays), index=False)
        print(f"  yazildi: gun {d}, {len(df):,} is", file=sys.stderr)


_TAHMIN = {}


def tahmin_uygula(J, path):
    """J'deki 'soft' sutununu tahmin_uret.py ciktisindaki soft_pred ile degistirir (is numarasina gore).
    Denetimler: dosyada is numaralari tekil; penceredeki her is dosyada var; tahmin sonlu ve > 0;
    walltime_limit > 0; tahmin <= walltime_limit. Degerler oldugu gibi (float) aktarilir; yuvarlama
    yalniz tahmin_uret.py'de yapilir."""
    if not path:
        return J
    if path not in _TAHMIN:
        T = pd.read_csv(path, usecols=["job", "soft_pred"])
        if not T.job.is_unique:
            raise ValueError(f"tahmin dosyasinda tekrarlanan is numarasi var ({path})")
        _TAHMIN[path] = pd.Series(T.soft_pred.to_numpy(np.float64), index=T.job.to_numpy())
    s = _TAHMIN[path].reindex(J.job.to_numpy()).to_numpy()
    if np.isnan(s).any():
        raise ValueError(f"tahmin dosyasinda olmayan {int(np.isnan(s).sum())} is var ({path})")
    w = J.walltime.to_numpy(np.float64)
    bad = ~np.isfinite(s) | (s <= 0) | (w <= 0) | (s > w)
    if bad.any():
        raise ValueError(f"gecersiz tahmin ya da walltime_limit: {int(bad.sum())} is "
                         f"(ornek is no: {J.job.to_numpy()[bad][:5].tolist()})")
    J = J.copy()
    J["soft_kayit"] = J["soft"]
    J["soft"] = s
    return J


DAG_SUTUN = ["gun", "job", "is_akisi", "dugum", "boyut", "ebeveyn_075", "ebeveyn_100"]


def dag_meta(dag_dir):
    p = os.path.join(dag_dir, "dugumler_meta.json")
    if not os.path.isfile(p):
        raise ValueError(f"{p} yok: dugum tablolari is_akisi.py --yaz ile uretilmeli")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def dag_yukle(dag_dir, day, ndays, J, kenar):

    parts = []
    for g in range(day, day + ndays):
        p = os.path.join(dag_dir, f"dugumler_{g:03d}.csv.gz")
        if not os.path.isfile(p):
            raise ValueError(f"DAG dosyasi yok: {p}")
        D = pd.read_csv(p, dtype={"ebeveyn_075": str, "ebeveyn_100": str}, keep_default_na=False)
        eksik = set(DAG_SUTUN) - set(D.columns)
        if eksik:
            raise ValueError(f"{p}: eksik sutun {sorted(eksik)}")
        if (D.gun != g).any():
            raise ValueError(f"{p}: gun sutunu {g} degil")
        parts.append(D)
    D = pd.concat(parts, ignore_index=True)
    if not D.job.is_unique:
        raise ValueError(f"gun {day}: DAG tablosunda yinelenen job ({int(D.job.duplicated().sum())} satir)")
    anahtar = D[["gun", "is_akisi", "dugum"]]
    if anahtar.duplicated().any():
        raise ValueError(f"gun {day}: yinelenen dugum (gun, is_akisi, dugum): {int(anahtar.duplicated().sum())} satir")
    jobs = J.job.to_numpy()
    fazla, eksik_is = set(D.job) - set(jobs.tolist()), set(jobs.tolist()) - set(D.job)
    if fazla or eksik_is:
        raise ValueError(f"gun {day}: pencere ve DAG is kumeleri farkli (yalniz DAG'da {len(fazla)}, "
                         f"yalniz pencerede {len(eksik_is)})")
    n_w = D.groupby(["gun", "is_akisi"]).dugum.transform("size")
    if (n_w != D.boyut).any() or (D.dugum < 0).any() or (D.dugum >= D.boyut).any():
        raise ValueError(f"gun {day}: boyut ya da dugum numarasi tutarsiz")
    satir = pd.Series(np.arange(len(J)), index=jobs)
    D["satir"] = D.job.map(satir).to_numpy()
    wid = D.groupby(["gun", "is_akisi"]).ngroup().to_numpy()
    r = D.satir.to_numpy()
    wf = np.empty(len(J), np.int64); wf[r] = wid
    boyut = np.empty(len(J), np.int64); boyut[r] = D.boyut.to_numpy()
    yerel = {(a, b, c): q for a, b, c, q in zip(D.gun.tolist(), D.is_akisi.tolist(), D.dugum.tolist(), r.tolist())}
    # Iki kenar sutunu da her senaryoda denetlenir: S0 ve S2 ayni dosyalarla eslestirilir.
    ebs = {k: _kenar_oku(D, r, yerel, "ebeveyn_" + k, day, len(J)) for k in ("075", "100")}
    return wf, boyut, (None if kenar == "yok" else ebs[kenar])


def _kenar_oku(D, r, yerel, col, day, n):
    eb = [None] * n
    for gg, w, dn, q, txt in zip(D.gun.tolist(), D.is_akisi.tolist(), D.dugum.tolist(), r.tolist(), D[col].tolist()):
        yer = f"gun {gg}, is akisi {w}, dugum {dn}"
        try:
            ps = [int(x) for x in str(txt).split()]
        except ValueError:
            raise ValueError(f"{yer}: gecersiz ebeveyn alani {txt!r}") from None
        if len(set(ps)) != len(ps):
            raise ValueError(f"{yer}: yinelenen ebeveyn {ps}")
        rows = []
        for p_ in ps:
            if p_ == dn:
                raise ValueError(f"{yer}: dugum kendi ebeveyni")
            k = yerel.get((gg, w, p_))
            if k is None:
                raise ValueError(f"{yer}: ebeveyn {p_} bu is akisinda yok")
            rows.append(k)
        eb[q] = np.array(rows, np.int64)
    if topolojik_sira(eb) is None:
        raise ValueError(f"gun {day}: {col} kenarlarinda dongu var")
    return eb


def topolojik_sira(eb):
    """Kahn; dongu varsa None."""
    n = len(eb)
    kalan = np.array([len(x) for x in eb], np.int64)
    cocuk = [[] for _ in range(n)]
    for c, ps in enumerate(eb):
        for p_ in ps.tolist():
            cocuk[p_].append(c)
    yigin = [i for i in range(n) if kalan[i] == 0]
    sira = []
    while yigin:
        u = yigin.pop()
        sira.append(u)
        for c in cocuk[u]:
            kalan[c] -= 1
            if kalan[c] == 0:
                yigin.append(c)
    return sira if len(sira) == n else None


def parse_classes(spec):
    out = []
    for item in spec.split(","):
        f = item.split(":")
        out.append((float(f[0]), float(f[1])))
    tot = sum(w for _, w in out)
    return [(s, w / tot) for s, w in out]


def build_vms(classes, m):
    counts = [max(1, round(m * w)) for _, w in classes]
    speed = np.concatenate([np.full(c, s) for c, (s, _) in zip(counts, classes)])
    bounds = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return speed, bounds, np.array([s for s, _ in classes])


# ============================================================================ planlama
plan_cost = kurallar.plan_cost  # tek tanim: kurallar.py


def greedy(d, avail, cls_speed, bounds, rk):
    """d sirasindaki isleri tek tek, tahmini en erken bitirecek VM'e atar (ECT)."""
    heaps = []
    for lo, hi in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        h = list(zip(avail[lo:hi].tolist(), rk[lo:hi].tolist(), range(lo, hi)))
        heapq.heapify(h)
        heaps.append(h)
    sp = cls_speed.tolist()
    vms = np.empty(len(d), dtype=np.int64)
    for p, x in enumerate(d.tolist()):
        best, bk = math.inf, 0
        for k in range(len(sp)):
            c = heaps[k][0][0] + x / sp[k]
            if c < best:
                best, bk = c, k
        _, r, v = heaps[bk][0]
        heapq.heapreplace(heaps[bk], (best, r, v))
        vms[p] = v
    return vms


def exact(d, avail, cls_speed, bounds, rk, K):
    """Toplam tamamlanma zamanini en aza indiren kesin plan (atama problemi).
    Maliyet c(i; j, k) = A_j + k d_i / s_j; k = VM'de sondan sira. Aday VM: her siniftan en erken
    bosalan n VM (kesinligi bozmaz). K: VM basina yuva siniri (baglayici olursa bildirilir)."""
    n = len(d)
    cand = np.concatenate([lo + np.lexsort((rk[lo:hi], avail[lo:hi]))[:n]
                           for lo, hi in zip(bounds[:-1].tolist(), bounds[1:].tolist())])
    speed = np.repeat(cls_speed, np.diff(bounds))[cand]
    kk = min(n, K)
    if n > len(cand) * kk:
        # Yuva sayisi bekleyen isten az: atama butun isleri kapsayamaz. K siniri baglayici sayilir;
        # cagiran taraf (ECT, agirlik)'in iyisini kullanir. Bekleyen <= cap = 600 ve K = 12 iken bu
        # ancak toplam VM sayisi 50'den azsa olabilir; test pencerelerinde olusmaz.
        return None, float("inf"), True
    C = (avail[cand][None, :, None]
         + (d[:, None] / speed[None, :])[:, :, None] * np.arange(1, kk + 1)[None, None, :]).reshape(n, -1)
    r, c = linear_sum_assignment(C)
    vms = np.empty(n, dtype=np.int64)
    vms[r] = cand[c // kk]
    hit = kk < n and bool(((c % kk) == kk - 1).any())
    return vms, float(C[r, c].sum()), hit


def plan_hesapla(names, dd, av, speed, cls_speed, bounds, rk, cfg, stats=None):
    """Istenen kurallarin planlarini ayni karar durumu icin hesaplar. av karar anina gore goreli.

    Esitlik politikasi (gelistirme asamasinda sabitlendi):
      yerel  : agirlik planindan baslar; ECT'nin plani ancak kesin_daha_iyi ise ECT'den baslar.
      exact  : kesin cozuldu ve K siniri baglayici degilse kesin plan; K baglayiciysa kesin plan
               ancak (ECT, agirlik)'in iyisinden kesin_daha_iyi ise; cozulmediyse (bekleyen > cap)
               (ECT, agirlik)'in iyisi. "Iyisi" esitlikte agirlik.
    Donus: {"plan": {ad: vm}, "maliyet": {ad: tahmini goreli maliyet}, "ms": {...}, "durum": ..., "ls": {...}}
    """
    need = set(names)
    if "yerel" in need or "exact" in need:
        need |= {"greedy", "agirlik"}
    P, C, MS = {}, {}, {}
    out = {"plan": P, "maliyet": C, "ms": MS, "durum": None, "ls": {}}
    n = len(dd)
    if n <= 1:  # tek iste en erken bitis en iyisidir; butun kurallar ayni
        t1 = time.perf_counter()
        v = greedy(dd, av, cls_speed, bounds, rk)
        for nm in need:
            P[nm], C[nm], MS[nm] = v, plan_cost(v, dd, av, speed), (time.perf_counter() - t1) * 1e3
        out["durum"] = "kesin"
        return out
    t1 = time.perf_counter()
    P["greedy"] = greedy(dd, av, cls_speed, bounds, rk)
    MS["greedy"] = (time.perf_counter() - t1) * 1e3
    C["greedy"] = plan_cost(P["greedy"], dd, av, speed)
    if "agirlik" in need:
        t1 = time.perf_counter()
        P["agirlik"] = kurallar.agirlik_kurali(dd, av, cls_speed, bounds, rk)
        MS["agirlik"] = (time.perf_counter() - t1) * 1e3
        C["agirlik"] = plan_cost(P["agirlik"], dd, av, speed)
        iyi = "greedy" if kurallar.kesin_daha_iyi(C["greedy"], C["agirlik"]) else "agirlik"
    if "yerel" in need:
        vl, lst = kurallar.yerel_arama(dd, av, cls_speed, bounds, rk, P[iyi],
                                       cfg.get("ls_tur", 50), cfg.get("ls_ms", 0.0))
        P["yerel"], MS["yerel"], out["ls"] = vl, MS["agirlik"] + lst["ms"], lst
        C["yerel"] = plan_cost(vl, dd, av, speed)
    if "exact" in need:
        t1 = time.perf_counter()
        if n > cfg["cap"]:
            out["durum"] = "geri"
            P["exact"] = P[iyi]
            if stats is not None:
                stats["geri_dusus"] += 1
        else:
            vx, cx, hit = exact(dd, av, cls_speed, bounds, rk, cfg["K"])
            out["durum"] = "K" if hit else "kesin"
            out["kesin_deger"] = cx
            P["exact"] = vx if (not hit or kurallar.kesin_daha_iyi(cx, C[iyi])) else P[iyi]
            if stats is not None:
                stats["kesin"] += 1
                stats["K_siniri"] += hit
        MS["exact"] = (time.perf_counter() - t1) * 1e3
        C["exact"] = plan_cost(P["exact"], dd, av, speed)
    return out


# ============================================================================ simulasyon
def simulate(J, speed, bounds, cls_speed, planner, seed, cfg, measure=False, hook=None, dag=None):
    """hook(durum): her >=2 bekleyen isli kararda, plan uygulanmadan once cagrilir (analiz icin).
    dag: None ya da dag_yukle() ciktisi (wf, boyut, ebeveyn). ebeveyn None ise isler bagimsizdir (S0) ve
    davranis --dag'siz kosuyla birebir aynidir; is akisi olcutleri yine eklenir."""
    n, m = len(J), len(speed)
    submit = J.submit.to_numpy(float)
    soft = J.soft.to_numpy(float)
    wall = np.maximum(J.walltime.to_numpy(float), soft)
    run = J.runtime.to_numpy(float)
    rank = np.empty(n, dtype=np.int64)
    rank[np.lexsort((np.arange(n), submit, soft))] = np.arange(n)
    rk = np.arange(m)  # VM bag kirma: numara sirasi (esdeger bos VM'ler arasindaki secim sonucu degistirmez)
    gt, gs = np.unique(submit, return_index=True)
    ge = np.append(gs[1:], n)
    busy = np.zeros(m, bool)
    st, cph, cL, cend = np.zeros(m), np.zeros(m), np.zeros(m), np.zeros(m)
    queues = [deque() for _ in range(m)]
    planned, waiting, heap = [], set(), []
    start_t, end_t = np.full(n, np.nan), np.full(n, np.nan)
    on_vm = np.full(n, -1, dtype=np.int64)
    stats = {"karar": 0, "kesin": 0, "geri_dusus": 0, "K_siniri": 0, "plan_sn": 0.0}
    rows = []
    gi = done = 0
    wall0 = time.perf_counter()
    wf, boyut_w, eb = dag if dag is not None else (None, None, None)
    hazir_t = np.full(n, np.nan)
    if eb is not None:
        kalan = np.array([len(x) for x in eb], np.int64)      # tamamlanmamis oncul sayisi
        cocuk = [[] for _ in range(n)]
        for c, ps in enumerate(eb):
            for p_ in ps.tolist():
                cocuk[p_].append(c)
        gelmis = np.zeros(n, bool)
    U = soft.copy()                                            # kritik yol onceligi (ky); kenarsizsa U = p^
    tau = kc_tau(planner)
    if eb is not None and (planner == "ky" or tau is not None):
        for i in reversed(topolojik_sira(eb)):                 # cocuklar ebeveynlerden once
            if cocuk[i]:
                U[i] = soft[i] + max(U[c] for c in cocuk[i])

    kc = tau is not None and eb is not None
    if kc:
        bas_kalan = np.array([len(x) for x in eb], np.int64)  # henuz baslamamis oncul sayisi
        aday = set()                                           # gelmis, hazir degil, butun eksik onculleri calisan
        flag = np.zeros(n, bool)                               # son planda korumayla yavas VM'ye verildi
        korunan_t = np.full(m, np.nan)                         # korunan hizli VM'nin bos kalmaya basladigi an
        kor_bek = [[] for _ in range(m)]                       # bos kalma suresi bekleyen koruma kayitlari
        kayit, kc_say = [], {"baslatma": 0, "bos_sn": 0.0}

    def start(i, v, t):
        if kc:
            if flag[i]:
                kc_say["baslatma"] += 1
            if not np.isnan(korunan_t[v]):
                kc_say["bos_sn"] += t - korunan_t[v]
                for k in kor_bek[v]:
                    kayit[k][-1] = t - kayit[k][0]
                kor_bek[v].clear()
                korunan_t[v] = np.nan
            for c_ in cocuk[i]:
                bas_kalan[c_] -= 1
                if bas_kalan[c_] == 0 and gelmis[c_] and kalan[c_] > 0:
                    aday.add(c_)
        s = speed[v]
        busy[v], st[v], cph[v], cL[v] = True, t, soft[i] / s, wall[i] / s
        p = run[i] / s
        cend[v] = t + p
        start_t[i] = t
        on_vm[i] = v
        waiting.discard(i)
        heapq.heappush(heap, (t + p, 0, v, i))
        if p > cph[v]:
            heapq.heappush(heap, (t + cph[v], 1, v, i))

    while gi < len(gt) or heap:
        t = min(gt[gi] if gi < len(gt) else math.inf, heap[0][0] if heap else math.inf)
        trig, freed = [], []
        while heap and heap[0][0] <= t:
            _, kind, v, i = heapq.heappop(heap)
            if kind == 0:
                busy[v] = False
                end_t[i] = t
                freed.append(v)
                done += 1
                if eb is not None:                             # hazir olma: gelmis VE butun oncul tamam
                    for c in cocuk[i]:
                        kalan[c] -= 1
                        if kalan[c] == 0 and gelmis[c]:
                            waiting.add(c)
                            hazir_t[c] = t
                            if kc:
                                aday.discard(c)
                if "tamamlanma" not in trig:
                    trig.append("tamamlanma")
            elif "asim" not in trig:
                trig.append("asim")
        if gi < len(gt) and gt[gi] == t:
            if eb is None:
                waiting.update(range(gs[gi], ge[gi]))
                hazir_t[gs[gi]:ge[gi]] = t
            else:
                for i in range(gs[gi], ge[gi]):
                    gelmis[i] = True
                    if kalan[i] == 0:
                        waiting.add(i)
                        hazir_t[i] = t
                    elif kc and bas_kalan[i] == 0:
                        aday.add(i)
            gi += 1
            trig.insert(0, "gelis")
        if waiting and trig:
            t0 = time.perf_counter()
            W = np.fromiter(waiting, dtype=np.int64, count=len(waiting))
            el = t - st
            # karar anina gore goreli zamanlar (0 = simdi): tahmini ve gercek bosalma
            av = np.where(busy, np.maximum(np.where(el < cph, st + cph, st + cL), t), t) - t
            avr = np.where(busy, cend, t) - t
            if planner == "fcfs":
                order = np.sort(W)
            elif planner == "ky" or tau is not None:
                order = W[np.lexsort((rank[W], -U[W]))]       # azalan U, esitlikte P1
            elif planner == "lpt":
                order = W[np.lexsort((rank[W], -soft[W]))]    # azalan p^, esitlikte P1
            else:
                order = W[np.argsort(rank[W])]
            dd = soft[order]
            nw = len(order)
            if tau is not None:                                 # ky sirasi + kosullu yavas VM tercihi
                ad_l = []
                if kc:
                    for j in aday:
                        ad_l.append((U[j], max(av[on_vm[q]] for q in eb[j].tolist() if np.isnan(end_t[q])), j))
                vms, kor = greedy_koruma(dd, U[order], av, cls_speed, bounds, rk, ad_l, tau)
                if kc:
                    flag[order] = False
                    for (p_, vh, ch, cy, j, rj) in kor:
                        i_ = int(order[p_])
                        flag[i_] = True
                        bos = (not busy[vh]) and av[vh] == 0
                        kayit.append([t, i_, vh, bos, ch, cy, j, U[i_], U[j], t + rj, np.nan])
                        if bos:
                            if np.isnan(korunan_t[vh]):
                                korunan_t[vh] = t
                            kor_bek[vh].append(len(kayit) - 1)
                stats["plan_sn"] += time.perf_counter() - t0
                for v_ in planned:
                    queues[v_].clear()
                for i, v in zip(order.tolist(), vms.tolist()):
                    queues[v].append(i)
                planned = np.unique(vms).tolist()
                stats["karar"] += 1
                for v in planned:
                    if not busy[v] and queues[v]:
                        start(queues[v].popleft(), v, t)
                continue
            names = ["greedy", "agirlik", "yerel", "exact"] if (measure and nw > 1) else \
                ["greedy" if planner in LISTE_ECT else planner]
            R = plan_hesapla(names, dd, av, speed, cls_speed, bounds, rk, cfg,
                             stats if (planner == "exact" or measure) else None)
            vms = R["plan"]["greedy" if planner in LISTE_ECT else planner]
            stats["plan_sn"] += time.perf_counter() - t0
            if hook is not None and nw > 1:
                hook({"t": t, "order": order, "d": dd, "avail": av, "avail_gercek": avr,
                      "d_gercek": run[order], "planlar": R, "planner": planner, "speed": speed,
                      "bounds": bounds, "cls_speed": cls_speed, "rk": rk, "cfg": cfg})
            if measure and nw > 1:
                dr = run[order]
                Cg = R["maliyet"]
                real = {k: plan_cost(R["plan"][k], dr, avr, speed) for k in ("greedy", "agirlik", "yerel", "exact")}
                durum = R["durum"]
                ex = R.get("kesin_deger", Cg["exact"]) if durum != "geri" else Cg["exact"]
                ro = np.nan
                if cfg["oracle_ref"] and nw <= cfg["cap"]:
                    oo = np.argsort(dr, kind="stable")
                    ro = exact(dr[oo], avr, cls_speed, bounds, rk, cfg["K"])[1]
                lst = R["ls"]
                rows.append((t, "+".join(trig), nw, int(m - busy.sum()), durum,
                             Cg["greedy"], ex, real["greedy"], real["exact"], ro,
                             Cg["agirlik"], real["agirlik"], Cg["yerel"], real["yerel"],
                             R["ms"]["greedy"], R["ms"]["agirlik"], R["ms"]["yerel"], R["ms"]["exact"],
                             lst.get("tur", 0), lst.get("tasima", 0) + lst.get("takas", 0)))
            for v in planned:
                queues[v].clear()
            for i, v in zip(order.tolist(), vms.tolist()):
                queues[v].append(i)
            planned = np.unique(vms).tolist()
            cand = planned
            stats["karar"] += 1
        else:
            cand = freed
        for v in cand:
            if not busy[v] and queues[v]:
                start(queues[v].popleft(), v, t)

    assert done == n and not waiting
    if eb is not None:
        assert (kalan == 0).all() and gelmis.all(), "tamamlanmamis oncul ya da gelmemis is kaldi"
        ce = np.concatenate([np.full(len(ps), c, np.int64) for c, ps in enumerate(eb)] + [np.empty(0, np.int64)])
        pe = np.concatenate(list(eb) + [np.empty(0, np.int64)])
        assert (start_t[ce] >= end_t[pe]).all(), "oncul bitmeden baslayan is var"
    assert not np.isnan(hazir_t).any() and (hazir_t >= submit).all() and (start_t >= hazir_t).all()
    flow = end_t - submit
    wt = start_t - submit
    bsld = np.maximum(1.0, flow / np.maximum(end_t - start_t, TAU))
    summ = {"is": n, "ort_akis": float(flow.mean()), "ort_bekleme": float(wt.mean()),
            "ort_islem": float((end_t - start_t).mean()), "p95_bsld": float(np.quantile(bsld, .95)),
            "ort_bsld": float(bsld.mean()), "p95_akis": float(np.quantile(flow, .95)),
            "p99_bekleme": float(np.quantile(wt, .99)), "bekleyen_orani": float((wt > 0).mean()),
            "son_bitis_gun": float((end_t.max() - submit.min()) / DAY),
            "calisma_sn": time.perf_counter() - wall0, **stats}
    if wf is not None:
        summ.update(is_akisi_olcut(wf, boyut_w, eb, submit, hazir_t, start_t, end_t, run, speed))
    if kc:
        K = pd.DataFrame(kayit, columns=["t", "is", "hizli_vm", "hizli_bos", "C_hizli", "C_yavas", "gerekce",
                                         "U_is", "U_gerekce", "R_tahmin", "korunan_bos_sn"])
        K["delta"] = K.C_yavas - K.C_hizli
        K["C_hizli"] += K.t; K["C_yavas"] += K.t                      # mutlak zaman
        g = K.gerekce.to_numpy(np.int64); i_ = K["is"].to_numpy(np.int64)
        K["R_gercek"] = hazir_t[g]
        K["gerekce_basla"] = start_t[g]
        K["gerekce_hizli_vm"] = speed[on_vm[g]] == speed.max()
        K["gerekce_ayni_vm"] = on_vm[g] == K.hizli_vm.to_numpy()
        K["is_yavas_vm"] = speed[on_vm[i_]] < speed.max()
        K["is"] = J.job.to_numpy()[i_]; K["gerekce"] = J.job.to_numpy()[g]
        hf = K.R_gercek - K.R_tahmin
        summ.update({"koruma_karar": int(len(K)), "koruma_is": int(K["is"].nunique()),
                     "koruma_baslatma": int(kc_say["baslatma"]), "korunan_bos_sn": float(kc_say["bos_sn"]),
                     "koruma_hizli_bos_pay": float(K.hizli_bos.mean()) if len(K) else np.nan,
                     "gerekce_hazir_fark_medyan": float(hf.median()) if len(K) else np.nan,
                     "gerekce_hazir_once_C_hizli_pay": float((K.R_gercek < K.C_hizli).mean()) if len(K) else np.nan,
                     "gerekce_hizli_vm_pay": float(K.gerekce_hizli_vm.mean()) if len(K) else np.nan,
                     "_koruma": K})
    D = pd.DataFrame(rows, columns=["t", "tetik", "bekleyen", "bos_vm", "durum", "tahmin_hizli",
                                    "tahmin_kesin", "gercek_hizli", "gercek_kesin", "gercek_kahin",
                                    "tahmin_agirlik", "gercek_agirlik", "tahmin_yerel", "gercek_yerel",
                                    "ms_hizli", "ms_agirlik", "ms_yerel", "ms_kesin", "yerel_tur", "yerel_hamle"])
    jobs = pd.DataFrame({"job": J.job.to_numpy(), "submit": submit, "soft": soft, "runtime": run,
                         "vm": on_vm, "hiz": speed[on_vm], "start": start_t, "end": end_t,
                         "bekleme": wt, "islem": end_t - start_t, "akis": flow, "bsld": bsld})
    if wf is not None:
        jobs["is_akisi"] = wf
        jobs["boyut"] = boyut_w
        jobs["hazir"] = hazir_t
        jobs["oncul_bekleme"] = hazir_t - submit
        jobs["kuyruk_bekleme"] = start_t - hazir_t
    return summ, D, jobs


def is_akisi_olcut(wf, boyut, eb, submit, hazir, start, end, run, speed):
    """Is akisi olcutleri. F_i = (R_i - r_i) + (S_i - R_i) + (C_i - S_i) is basina denetlenir.
    LB_w = max_yol sum p_i / s_max: GERCEK surelerle, yalniz degerlendirmede; iyimser bir alt sinir.
    F_w - LB_w 'cizelgeleyicinin hatasi' degildir (sinirli makine, rekabet, hizlar); alt sinira uzaklik."""
    flow = end - submit
    assert np.allclose(flow, (hazir - submit) + (start - hazir) + (end - start))
    smax = float(speed.max())
    L = run / smax
    if eb is not None:
        L = L.copy()
        for i in topolojik_sira(eb):
            if len(eb[i]):
                L[i] = run[i] / smax + L[eb[i]].max()
    W = pd.DataFrame({"wf": wf, "r": submit, "C": end, "L": L, "n": boyut}).groupby("wf").agg(
        r=("r", "min"), C=("C", "max"), LB=("L", "max"), n=("n", "first"))
    Fw = W.C - W.r
    cw = W.n >= 2
    cok = boyut >= 2
    return {"is_akisi": int(len(W)), "cok_dugumlu_is_payi": float(cok.mean()),
            "ort_akis_cok": float(flow[cok].mean()) if cok.any() else float("nan"),
            "ort_akis_tek": float(flow[~cok].mean()) if (~cok).any() else float("nan"),
            "ort_is_akisi_akis": float(Fw.mean()),
            "ort_is_akisi_akis_cok": float(Fw[cw].mean()) if cw.any() else float("nan"),
            "ort_oncul_bekleme": float((hazir - submit).mean()),
            "ort_kuyruk_bekleme": float((start - hazir).mean()),
            "ort_alt_sinira_uzaklik_cok": float((Fw - W.LB)[cw].mean()) if cw.any() else float("nan"),
            "medyan_F_LB_orani_cok": float((Fw / np.maximum(W.LB, 1.0))[cw].median()) if cw.any() else float("nan")}


# ============================================================================ gorevler
def task_id(day, rho, planner, seed):
    return f"gun{day}_rho{rho}_{planner}_s{seed}"


def run_task(args):
    day, rho, planner, seed, measure, cfg = args
    J = pd.read_csv(window_path(cfg.get("pkok", cfg["out"]), day, cfg["ndays"]))
    J = J.sort_values(["submit", "job"], kind="stable").reset_index(drop=True)
    J = tahmin_uygula(J, cfg.get("tahmin", ""))
    dag = dag_yukle(cfg["dag"], day, cfg["ndays"], J, cfg["kenar"]) if cfg.get("dag") else None
    classes = parse_classes(cfg["classes"])
    Lw = J.runtime.sum() / (cfg["ndays"] * DAY)
    m = max(1, round(Lw / rho / sum(s * w for s, w in classes)))  # VM sayisi bozulmamis izden
    sarsinti = {}
    if seed > 0:
        g = np.random.default_rng([day, seed])
        r0 = J.runtime.to_numpy(float)
        r = r0 * np.exp(g.normal(0.0, cfg["jitter"], len(J)))
        ust = np.maximum(J.walltime.to_numpy(float), J.soft.to_numpy(float))
        J["runtime"] = np.clip(r, 1.0, ust)
        gec = r0 >= 1.0                       # ozgun suresi 1 sn'den kisa isler orana katilmaz (ayrica sayilir)
        oran = J.runtime.to_numpy(float)[gec] / r0[gec]           # gerceklesen sarsilmis / ozgun sure
        sarsinti = {"ozgun_1sn_alti_pay": float((~gec).mean()),"sarsinti_oran_ort": float(oran.mean()), "sarsinti_oran_medyan": float(np.median(oran)),
                    "sarsinti_log_ort": float(np.log(oran).mean()), "sarsinti_log_sd": float(np.log(oran).std()),
                    "sarsinti_oran_p01": float(np.percentile(oran, 1)),
                    "sarsinti_oran_p99": float(np.percentile(oran, 99)),
                    "kirpilan_ust_pay": float((r > ust).mean()), "kirpilan_alt_pay": float((r < 1.0).mean()),
                    "kirpilan_ust_is_suresi_pay": float(r0[r > ust].sum() / r0.sum())}
    if cfg.get("bilgi", "tahmin") == "gercek":  # planlayici gercek sureleri bilir (kahin deneyi)
        J["soft"] = J["runtime"]
        J["walltime"] = J["runtime"]
    speed, bounds, cls_speed = build_vms(classes, m)
    summ, D, jobs = simulate(J, speed, bounds, cls_speed, planner, seed, cfg, measure, dag=dag)
    tid = task_id(day, rho, planner, seed)
    K = summ.pop("_koruma", None)
    if K is not None and cfg.get("save_jobs"):
        os.makedirs(os.path.join(cfg["out"], "koruma"), exist_ok=True)
        K.to_csv(os.path.join(cfg["out"], "koruma", tid + ".csv.gz"), index=False)
    if measure:
        D.to_csv(os.path.join(cfg["out"], "kararlar", tid + ".csv"), index=False)
    if cfg.get("save_jobs"):
        os.makedirs(os.path.join(cfg["out"], "isler"), exist_ok=True)
        jobs.to_csv(os.path.join(cfg["out"], "isler", tid + ".csv.gz"), index=False)
    rec = {"gun": day, "rho": rho, "yontem": planner, "tohum": seed, "olcum": measure,
           "politika": kurallar.POLITIKA_SURUM,
           "bilgi": cfg.get("bilgi", "tahmin"),
           "tahmin_kaynagi": os.path.basename(cfg.get("tahmin", "")) or "soft_walltime (iz)",
           "vm": int(len(speed)), "nominal_rho": float(Lw / speed.sum()), **sarsinti, **summ}
    if cfg.get("dag"):   # yalniz --dag ile: eski kayitlar birebir ayni kalir
        meta = cfg.get("dag_meta", {})
        rec.update({"senaryo": "S0" if cfg["kenar"] == "yok" else "S2", "kenar": cfg["kenar"],
                    "dag_klasor": os.path.abspath(cfg["dag"]), "dag_tohum": meta.get("tohum"),
                    "dag_tablo_commit": meta.get("tablo", {}).get("commit")})
    with open(os.path.join(cfg["out"], "gorevler", tid + ".json"), "w") as fh:
        json.dump(rec, fh)
    return tid, rec


def surumler():
    """Sonuclari etkileyebilecek surumler (kesin plandaki esit en iyiler arasindaki secim scipy'ye bagli)."""
    import platform
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "platform": platform.platform()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", default="", help="METACENTRUM SWF (pencereler yoksa gerekli)")
    ap.add_argument("--days", required=True,
                    help="virgulle ayrilmis gun numaralari ya da @secilen_pencereler.txt")
    ap.add_argument("--ndays", type=int, default=1, help="gelis penceresi uzunlugu (gun)")
    ap.add_argument("--rho", default="0.8,1.2,2.0")
    ap.add_argument("--classes", default="1.0:0.5,1.5:0.3,2.0:0.2", help="hiz:pay,...")
    ap.add_argument("--seeds", type=int, default=3, help="tohum sayisi (0 = bozulmamis iz dahil)")
    ap.add_argument("--jitter", type=float, default=0.01, help="tohum > 0 icin gercek sure gurultusu (log-sd)")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--cap", type=int, default=600, help="bundan fazla bekleyen iste kesin plan yerine hizli kural")
    ap.add_argument("--oracle-ref", action="store_true",
                    help="karar duzeyinde gercek surelerle kesin plan (ust sinir); sureyi yaklasik ikiye katlar")
    ap.add_argument("--save-jobs", action="store_true", help="is duzeyi sonuclari isler/ altina yaz")
    ap.add_argument("--bilgi", choices=["tahmin", "gercek"], default="tahmin",
                    help="gercek: planlayici gercek sureleri bilir (ayri bir --out kullanin)")
    ap.add_argument("--planners", default="fcfs,greedy,agirlik,yerel,exact",
                    help="kapali dongu yontemleri: fcfs, greedy (ECT), agirlik, yerel, exact, ky, lpt, kcNN "
                         "(ky + kosullu yavas VM tercihi; NN = gecikme siniri yuzdesi, orn. kc10)")
    ap.add_argument("--ls-tur", type=int, default=50, help="yerel arama: en fazla tur")
    ap.add_argument("--ls-ms", type=float, default=0.0, help="yerel arama: karar basina sure siniri (0 = yok)")
    ap.add_argument("--tahmin", default="",
                    help="tahmin_uret.py ciktisi; verilirse soft_walltime yerine gonderim anindaki tahmin")
    ap.add_argument("--pencere-kok", default="",
                    help="pencereleri baska bir ciktinin altindan oku (ornek: dogrulama); yeniden cikarmaz")
    ap.add_argument("--dag", default="", help="is_akisi.py --yaz ciktisi klasoru (dugumler_GGG.csv.gz + meta)")
    ap.add_argument("--kenar", choices=["yok", "075", "100"], default=None,
                    help="--dag ile: yok = S0 (kenarlar kullanilmaz), 075 = S2 ana tasarim, 100 = duyarlilik")
    ap.add_argument("--olcum-yok", action="store_true",
                    help="karar duzeyi olcum kosusunu atla; ECT kapali dongu kosusu tohum 0'dan baslar. "
                         "Olcum uygulanan plani degistirmez: ECT'nin kapali dongu sonucu birebir aynidir")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="dogrulama")
    a = ap.parse_args()
    if bool(a.dag) != (a.kenar is not None):
        sys.exit("--dag ve --kenar birlikte verilmeli")
    a.days = a.days.strip().strip("'\"")   # cmd tirnaklari programa iletir
    spec = open(a.days[1:]).read().strip() if a.days.startswith("@") else a.days
    days = [int(x) for x in spec.split(",")]
    rhos = [float(x) for x in a.rho.split(",")]
    for sub in ("gorevler", "kararlar"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    pkok = a.pencere_kok or a.out
    extract_windows(a.trace, days, a.ndays, pkok)
    empty = [d for d in days if len(pd.read_csv(window_path(pkok, d, a.ndays))) < 2]
    if empty:
        print(f"UYARI: filtreden sonra is kalmayan pencereler atlandi: {empty}", file=sys.stderr)
        days = [d for d in days if d not in empty]
    cfg = {"out": a.out, "ndays": a.ndays, "classes": a.classes, "K": a.K, "cap": a.cap,
           "oracle_ref": a.oracle_ref, "jitter": a.jitter, "save_jobs": a.save_jobs, "bilgi": a.bilgi,
           "ls_tur": a.ls_tur, "ls_ms": a.ls_ms, "pkok": pkok, "tahmin": a.tahmin}
    dag_ek = {}
    if a.dag:
        try:
            meta = dag_meta(a.dag)
            for d in days:   # butun DAG denetimleri simulasyondan ONCE
                Jd = pd.read_csv(window_path(pkok, d, a.ndays)).sort_values(["submit", "job"], kind="stable")
                dag_yukle(a.dag, d, a.ndays, Jd.reset_index(drop=True), a.kenar)
        except ValueError as e:
            sys.exit(f"DAG HATASI: {e}")
        cfg.update({"dag": a.dag, "kenar": a.kenar, "dag_meta": meta})
        dag_ek = {"dag_meta": meta}
    with open(os.path.join(a.out, "ayarlar.json"), "w") as fh:
        json.dump({**vars(a), "days": days, "rhos": rhos, "politika": kurallar.POLITIKA_SURUM,
                   "esitlik_tol": kurallar.ESITLIK_TOL, **dag_ek, "surumler": surumler()}, fh, indent=1)

    planners = a.planners.split(",")
    bad = {p for p in planners if kc_tau(p) is None} - {"fcfs", "greedy", "agirlik", "yerel", "exact", "ky", "lpt"}
    if bad:
        sys.exit(f"bilinmeyen yontem: {bad}")
    tasks = []
    for d in days:
        for r in rhos:
            if not a.olcum_yok:
                tasks.append((d, r, "greedy", 0, True, cfg))      # karar duzeyi olcum (agir), ECT gidisati
            for p in ("exact", "yerel", "agirlik", "greedy", "ky", "lpt", "fcfs") + \
                    tuple(sorted(p_ for p_ in planners if kc_tau(p_) is not None)):   # agir olanlar once
                if p in planners:
                    ilk = 1 if (p == "greedy" and not a.olcum_yok) else 0
                    tasks += [(d, r, p, s, False, cfg) for s in range(ilk, a.seeds)]
    todo = [t for t in tasks if not os.path.exists(
        os.path.join(a.out, "gorevler", task_id(*t[:4]) + ".json"))]
    print(f"gorev: {len(tasks)}  tamamlanmis: {len(tasks) - len(todo)}  kalan: {len(todo)}  "
          f"isci: {a.workers}", file=sys.stderr)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_task, t): t for t in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                tid, rec = f.result()
            except Exception as e:  # bir gorevin hatasi butun calismayi durdurmasin
                print(f"  [{k}/{len(todo)}] HATA {task_id(*futs[f][:4])}: {e!r}", file=sys.stderr)
                continue
            print(f"  [{k}/{len(todo)}] {tid}: ort_akis={rec['ort_akis']:,.0f}  karar={rec['karar']:,}  "
                  f"geri_dusus={rec['geri_dusus']:,}  {rec['calisma_sn']:.0f}s  "
                  f"(toplam {time.time() - t0:.0f}s)", file=sys.stderr)
    print(f"Bitti. Ozet icin: python kural_ozet.py {a.out}  (ya da dogrulama_ozet.py)", file=sys.stderr)


if __name__ == "__main__":
    main()
