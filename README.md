# Online scheduling of dependent jobs on heterogeneous machines

<!-- After the Zenodo release, paste the DOI badge here. -->

Code, commands, evaluation protocol and results for the article

> Ö. Tülek, "Online Scheduling of Dependent Jobs on Heterogeneous Machines: How Much Does Workflow Structure Help?", submitted to *Journal of Grid Computing*.

This repository accompanies a simulation study of online scheduling on a fixed pool of heterogeneous virtual machines when jobs are linked by precedence constraints and the scheduler sees only runtime estimates. Jobs, arrival times and runtimes come from the MetaCentrum 2023 trace; runtime estimates reimplement MetaCentrum's history-based predictor and are fixed at submission; precedence structures are synthesised with the generator of Tian et al. (SoCC 2019), calibrated on Alibaba workflows. With jobs, machines and policies held fixed, an independent scenario (S0) is compared with a dependent one (S2), and a critical-path priority rule (CP) with a structure-blind control (LPT). Methods and the evaluation protocol were fixed on six development windows before twelve held-out test windows were run. On the test windows, CP increased median workflow flow time against LPT by 3.8% at medium load and 22.7% at high load.

> **Note on language.** The code was written with Turkish identifiers, file names and comments. They are kept unchanged so that the published results can be reproduced exactly with this code. The [glossary](#glossary) maps every Turkish name that appears in commands, options and output files to the term used in the article.

## Repository layout

| Folder | Contents |
|---|---|
| `code/` | All Python scripts (estimate generation, workflow generation, simulator, analyses, trace checks), the batch files that run the experiments, the window lists and the command list. The scripts import each other, so they are kept in one folder and run from it. |
| `protocol/` | The evaluation protocol frozen before the test runs |
| `data/` | Instructions for obtaining the traces (traces are not redistributed) |
| `results/` | Reports and summary tables behind every number in the article; `sonuc_dosyalari.txt` lists what each file contains |
| `supplementary/` | Detailed development and robustness results referred to in Section 7.6 |

## Requirements

The reported runs were made with Python 3.11.18 on Windows 10; package versions are pinned in `requirements.txt`:

```
pip install -r requirements.txt
```

The batch files are Windows `.bat` files; each line is a plain `python …` command and can be run on any platform.

## Reproducing the results

All commands are run from `code/`.

1. **Obtain the data** as described in [`data/README.md`](data/README.md).
2. **Generator tables.** Convert the distribution tables of Tian et al.'s generator (commit `5a68931`) to JSON. The resulting `alibaba_dag_tablolari.json` is also included in `code/`.
   ```
   python tablolari_aktar.py <trace-generator>/spar/data/distributions --out alibaba_dag_tablolari.json
   ```
3. **Runtime estimates** (Section 3), computed once for the whole trace and fixed at submission:
   ```
   python tahmin_uret.py METACENTRUM-2023.swf --out tahmin_gonderim.csv.gz
   ```
4. **Development experiments** (Sections 4, 6 and 7): the commands in [`code/gelistirme_komutlari.txt`](code/gelistirme_komutlari.txt), grouped by article section. Development windows: `code/secilen_pencereler.txt` (days 93, 119, 211, 274, 295, 331).
5. **Final test** (Section 8): `son_test.bat`. It generates workflows for DAG seeds 0–4, runs S0 once and S2 once per seed on the twelve test windows, checks the runs and writes `son_test_analiz/rapor.txt`. Test windows: `code/test_pencereleri.txt` (days 4, 75, 81, 126, 134, 170, 177, 186, 194, 201, 212, 344).

The development runs were started by hand. Their commands were reconstructed with `code/komutlari_yeniden_kur.py` from the `ayarlar.json` files that `dogrulama.py` writes into every run folder (these files record all arguments, including defaults). The test runs were executed with `son_test.bat`.

All random draws are seeded (`SeedSequence([seed, day, stream])`), so rerunning a command reproduces its output. The reported runs were made on Windows 10; results on other platforms are expected to match, but this was not checked.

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

## Glossary

**Policies** (`--planners`, `--yeni`, `--referans`)

| Code | Article |
|---|---|
| `fcfs` | FCFS |
| `greedy` | ECT (earliest completion time; MCT in Maheswaran et al.) |
| `agirlik` | WR (weight rule, Horowitz–Sahni type) |
| `exact` | EX (exact assignment) |
| `yerel` | local search (S0 only; not carried forward) |
| `ky` | CP (critical-path priority; *kritik yol*) |
| `lpt` | LPT (control) |
| `kc0` | CP, run within the slow-VM variant experiment |
| `kc10`, `kc25` | conditional slow-VM preference built on CP, with a 10% / 25% threshold (Section 7.5) |

**Options and terms**

| Turkish | English |
|---|---|
| `--days`, `--gunler`, `gun` | windows (day of year, 2023) |
| `test_disi` | all non-test days |
| `pencere` | window |
| `--pencere-kok` | reuse the windows and VM pools of an earlier S0 run |
| `--rho` | nominal load ρ |
| `--tahmin` | runtime-estimate file |
| `--dag` | workflow (DAG) folder |
| `--kenar yok / 075 / 100` | no edges (S0) / k = 0.75 (S2, main) / k = 1.00 (sensitivity) |
| `--tohum` | DAG seed |
| `--seeds`, `--jitter` | simulation seeds and size of the runtime perturbation |
| `--test-izni` | explicit permission to use test windows |
| `--olcum-yok` | do not record computation times |
| `ayarlar.json` | settings of a run (all arguments) |
| `is`, `is_akisi` | job, workflow |
| `dugum`, `ebeveyn`, `kok` | node, parent (predecessor), root |
| `kuyruk`, `bekleme` | queue, waiting |
| `alt_sinir` | lower bound (LB) |
| `hiz_payi` | speed share |
| `gelistirme`, `pilot`, `son` | development, development, final test |
| `rapor`, `ozet` | report, summary |
| `Dondurma belgesi` | frozen evaluation protocol |

## Evaluation protocol

The policies, seeds, measures, tolerance and decision rules were fixed in `protocol/` before any test run (Section 6). The protocol was specified internally and was not registered on an external platform.

## Licence

Code: MIT (see `LICENSE`). Reports, tables and supplementary material: CC BY 4.0.

## Acknowledgements

The MetaCentrum workload was provided by the Czech National Grid Infrastructure MetaCentrum. The generator tables are derived from https://github.com/All-less/trace-generator (MIT); please also cite Tian, Zheng and Wang (SoCC 2019). The trace checks of Section 4 use the Alibaba cluster-trace-v2018 and an ASKALON workload from the Workflow Trace Archive.

## Citation and contact

If you use this code, please cite the article and the archived release (see `CITATION.cff`).

Özlem Tülek, Balıkesir University — [e-mail] — ORCID: [0000-0000-0000-0000]
