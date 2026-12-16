This repository accompanies a simulation study of online scheduling on a fixed pool of heterogeneous virtual machines when jobs are linked by precedence constraints and the scheduler sees only runtime estimates. Jobs, arrival times and runtimes come from the MetaCentrum 2023 trace; runtime estimates reimplement MetaCentrum's history-based predictor and are fixed at submission; precedence structures are synthesised with the generator of Tian et al. (SoCC 2019), calibrated on Alibaba workflows. With jobs, machines and policies held fixed, an independent scenario (S0) is compared with a dependent one (S2), and a critical-path priority rule (CP) with a structure-blind control (LPT). Methods and the evaluation protocol were fixed on six development windows before twelve held-out test windows were run. On the test windows, CP increased median workflow flow time against LPT by 3.8% at medium load and 22.7% at high load.

## Repository layout

| Folder | Contents |
|---|---|
| `code/` | All Python scripts (estimate generation, workflow generation, simulator, analyses, trace checks), the batch files that run the experiments, the window lists and the command list. The scripts import each other, so they are kept in one folder and run from it. |
| `results/` | Reports and summary tables behind every number in the article; `sonuc_dosyalari.txt` lists what each file contains |

## Requirements

Python 3.11.18
numpy==2.4.6
scipy==1.17.1
pandas==3.1.1
pyarrow      # only for the ASKALON (Parquet) check; version not recorded

## Reproducing the results

All commands are run from `code/`.

1. **Generator tables.** Convert the distribution tables of Tian et al.'s generator (commit `5a68931`) to JSON. The resulting `alibaba_dag_tablolari.json` is also included in `code/`.
   ```
   python tablolari_aktar.py <trace-generator>/spar/data/distributions --out alibaba_dag_tablolari.json
   ```
2. **Runtime estimates**, computed once for the whole trace and fixed at submission:
   ```
   python tahmin_uret.py METACENTRUM-2023.swf --out tahmin_gonderim.csv.gz
   ```
4. **Development experiments**: the commands in [`code/gelistirme_komutlari.txt`](code/gelistirme_komutlari.txt), grouped by article section. Development windows: `code/secilen_pencereler.txt` (days 93, 119, 211, 274, 295, 331).
5. **Final test**: `son_test.bat`. It generates workflows for DAG seeds 0–4, runs S0 once and S2 once per seed on the twelve test windows, checks the runs and writes `son_test_analiz/rapor.txt`. Test windows: `code/test_pencereleri.txt` (days 4, 75, 81, 126, 134, 170, 177, 186, 194, 201, 212, 344).

The development runs were started by hand. The test runs were executed with `son_test.bat`.

All random draws are seeded (`SeedSequence([seed, day, stream])`), so rerunning a command reproduces its output. The reported runs were made on Windows 11; results on other platforms are expected to match, but this was not checked.

## Where each part of the article comes from

| Article | Script(s) in `code/` | Result file in `results/` |
|---|---|---|
| Sec. 3, runtime estimate | `tahmin_uret.py` | (input file `tahmin_gonderim.csv.gz`) |
| Sec. 4, grouping and estimate homogeneity | `grup_profil.py` | `grup_profil_rapor.txt` |
| Sec. 4, workflow construction, Table 1 | `is_akisi.py` | `is_akisi_rapor.txt` |
| Sec. 4, ASKALON check | `askalon_kontrol.py` | `askalon_sonuc.txt` |
| Sec. 4, Alibaba check | `instance_ozet.py`, `alibaba_kontrol.py` | `alibaba_sonuc.txt` |
| Sec. 5–6, policies and simulator | `dogrulama.py`, `kurallar.py` | (run settings: `ayarlar.json` in each run folder) |
| Sec. 6, run checks | `kosu_denetim.py` | `son_kosu_denetim.txt` |
| Sec. 7.1–7.3, Tables 4–5 | `pilot_analiz.py` | `analiz_rapor.txt` (DAG seed 0), `analiz_rapor_t1.txt` … `_t4.txt` |
| Sec. 7.4, Table 6 | `yontem_karsilastir.py` | `ky_karsilastirma_rapor.txt` |
| Sec. 7.5, speed share | `hiz_payi.py` | `rapor_hiz_payi.txt` |
| Sec. 7.5, slow-VM variant | `yontem_karsilastir.py` | `rapor_kc10.txt`, `rapor_kc25.txt` |
| Sec. 7.6, five DAG seeds; Sec. 8, comparison with development | `tohum_ozet.py` | `tohum_ozet.txt` |
| Sec. 7.6, runtime perturbation | `gurultu_analiz.py` | `gurultu_analiz_rapor.txt` |
| Sec. 7.6, edge density (k = 1.00) | `kenar_karsilastir.py` | `k100_rapor.txt` |
| Sec. 8, Tables 8–9 | `son_test_analiz.py` | `son_test_rapor.txt`, `olcutler.csv`, `farklar_kosu.csv`, `farklar.csv`, `fark_ozet.csv` |

A one-line description of every result file is given in [`results/sonuc_dosyalari.txt`](results/sonuc_dosyalari.txt).

## Evaluation protocol

The policies, seeds, measures, tolerance and decision rules were fixed in `protocol/` before any test run (Section 6). The protocol was specified internally and was not registered on an external platform.

## Acknowledgements

The MetaCentrum workload was provided by the Czech National Grid Infrastructure MetaCentrum. The generator tables are derived from https://github.com/All-less/trace-generator (MIT); please also cite Tian, Zheng and Wang (SoCC 2019). The trace checks of Section 4 use the Alibaba cluster-trace-v2018 and an ASKALON workload from the Workflow Trace Archive.

## Contact

Özlem Tülek, Balıkesir University — ozlemtulek@balikesir.edu.tr
