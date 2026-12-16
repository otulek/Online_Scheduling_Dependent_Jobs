# Data

The traces are **not** redistributed in this repository. Obtain them from the original sources and place them in the repository root (or pass their paths on the command line).

| File | Source | Used for |
|---|---|---|
| `METACENTRUM-2023.swf` | MetaCentrum 2023 workload trace — **[add the exact download URL]** | All experiments |
| `spar/data/distributions/` | https://github.com/All-less/trace-generator, commit `5a68931` (MIT) | Generator tables (`code/tablolari_aktar.py`) |
| ASKALON Old workload (`tasks.parquet`, `task-states.parquet`, `workflows.parquet`) | Workflow Trace Archive — **[add URL / workload name]** | Section 4 check only |
| `batch_instance.csv`, `batch_task.csv` | Alibaba cluster-trace-v2018, https://github.com/alibaba/clusterdata | Section 4 check only |

## Checksums

To make sure the same files are used, compare their SHA-256 checksums:

```
sha256sum METACENTRUM-2023.swf        # Linux / macOS
certutil -hashfile METACENTRUM-2023.swf SHA256    # Windows
```

| File | SHA-256 |
|---|---|
| `METACENTRUM-2023.swf` | **[fill in]** |
| `alibaba_dag_tablolari.json` (generated) | **[fill in]** |
| `tahmin_gonderim.csv.gz` (generated) | **[fill in]** |

## Acknowledgement

The MetaCentrum workload was provided by the Czech National Grid Infrastructure MetaCentrum; please acknowledge it as requested by its providers.
