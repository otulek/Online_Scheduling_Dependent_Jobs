#!/usr/bin/env python3
"""
Tian, Zheng ve Wang (SoCC 2019) uretecinin Alibaba tablolarini JSON'a aktarir.
Kaynak: https://github.com/All-less/trace-generator (MIT), spar/data/distributions/

"""
import argparse, json, os, pickle
import numpy as np


class _Sahte:
    def __setstate__(self, s):
        self.state = s


def _sahte_ctor(*a, **k):
    return _Sahte()


class _Oku(pickle.Unpickler):
    def find_class(self, mod, name):
        if (mod, name) == ("numpy", "dtype"):
            return np.dtype
        if (mod, name) == ("numpy", "ndarray"):
            return np.ndarray
        if name in ("_reconstruct", "scalar") and mod in ("numpy.core.multiarray", "numpy._core.multiarray"):
            try:
                import numpy._core.multiarray as m
            except ImportError:
                import numpy.core.multiarray as m
            return getattr(m, name)
        if (mod, name) == ("scipy.stats._continuous_distns", "rv_histogram"):
            return _Sahte
        if (mod, name) == ("numpy.random._pickle", "__randomstate_ctor"):
            return _sahte_ctor
        raise pickle.UnpicklingError(f"izin verilmeyen sinif: {mod}.{name}")


def _hist(o):
    st = o.state[0] if isinstance(o.state, tuple) else o.state
    c, e = st["histogram"]
    c = np.asarray(c, float); e = np.asarray(e, float)
    assert len(e) == len(c) + 1 and (np.diff(e) > 0).all() and (c >= 0).all() and c.sum() > 0
    return {"sayim": c.tolist(), "sinir": e.tolist()}


def _oku(p):
    with open(p, "rb") as f:
        return _Oku(f).load()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor", help="spar/data/distributions")
    ap.add_argument("--out", default="alibaba_dag_tablolari.json")
    ap.add_argument("--kaynak", default="", help="ornegin depo commit kimligi")
    a = ap.parse_args()
    T = {"not": "sayim alanlari ozgun uretecte (SciPy 1.3.1 rv_histogram) yogunluk yuksekligidir: "
                "kutu olasiligi = sayim * kutu genisligi / toplam.",
         "kaynak": {"depo": "https://github.com/All-less/trace-generator", "commit": a.kaynak,
                    "makale": "Tian, Zheng, Wang. Characterizing and Synthesizing Task Dependencies of "
                              "Data-Parallel Jobs in Alibaba Cloud. SoCC 2019, Algorithm 2."}}
    T["task_num"] = _hist(_oku(os.path.join(a.klasor, "task_num_dist.pkl")))
    cp = _oku(os.path.join(a.klasor, "cpl_dist.pkl"))
    T["cpl"] = {str(k): _hist(v) for k, v in sorted(cp.items())}
    lv = _oku(os.path.join(a.klasor, "level_dist.pkl"))
    T["level"] = {str(k): _hist(v) for k, v in sorted(lv.items())}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(T, f)
    print(f"yazildi: {a.out}  task_num kutu={len(T['task_num']['sayim'])}  cpl anahtar={list(T['cpl'])[0]}..{list(T['cpl'])[-1]}"
          f"  level anahtar={list(T['level'])[0]}..{list(T['level'])[-1]}")


if __name__ == "__main__":
    main()
