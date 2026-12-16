@echo off
rem DAG tohumu duyarliligi: yalniz S2 yeniden kosulur (simulasyon tohumu 0 sabit).
rem Her analizin tam ciktisi pilot_analiz_tN.log dosyasinda; basarisiz denetimde ekrana da basilir.
rem SWF'yi ilk uretimde kullandiginiz dosya yoluyla degistirin. TOHUMLAR'i isterseniz kisaltin.
set SWF=METACENTRUM-2023.swf
set TOHUMLAR=1 2 3 4

for %%t in (%TOHUMLAR%) do (
  echo === DAG tohumu %%t: uretim ===
  python is_akisi.py %SWF% --tablo alibaba_dag_tablolari.json --gunler @secilen_pencereler.txt --out dag_gelistirme_t%%t --tohum %%t --yaz || exit /b 1
  echo === DAG tohumu %%t: S2 simulasyonu ===
  python dogrulama.py --days @secilen_pencereler.txt --rho 0.8,1.2,2.0 --seeds 1 --tahmin tahmin_gonderim.csv.gz --pencere-kok pilot_s0 --dag dag_gelistirme_t%%t --kenar 075 --out pilot_s2_t%%t --save-jobs --workers 5 --olcum-yok --planners fcfs,greedy,agirlik,exact || exit /b 1
  echo === DAG tohumu %%t: analiz ===
  python pilot_analiz.py --s0 pilot_s0 --s2 pilot_s2_t%%t --dag dag_gelistirme_t%%t --out pilot_analiz_t%%t --beklenen-gorev 72 > pilot_analiz_t%%t.log 2>&1 || (type pilot_analiz_t%%t.log & exit /b 1)
)
echo === Tohum 0 analizini guncel surumle yeniden uret (dag_tohum sutunu icin) ===
python pilot_analiz.py --s0 pilot_s0 --s2 pilot_s2 --dag dag_gelistirme --out pilot_analiz --beklenen-gorev 72 > pilot_analiz_t0.log 2>&1 || (type pilot_analiz_t0.log & exit /b 1)
set LISTE=pilot_analiz
for %%t in (%TOHUMLAR%) do call set LISTE=%%LISTE%% pilot_analiz_t%%t
python tohum_ozet.py %LISTE% --beklenen-gorev 72 --out tohum_ozet.txt
