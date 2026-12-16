@echo off
rem SON TEST. Yalniz test pencereleri (test_pencereleri.txt).
rem 1) Bes DAG tohumu icin is akislari  2) S0 bir kez (pencereler izden cikarilir)  3) S2 her DAG tohumu icin
rem 4) Kosular arasi denetim  5) Analiz. Her adim hata verirse durur. Butun kosular --olcum-yok.
set SWF=METACENTRUM-2023.swf

for %%t in (0 1 2 3 4) do (
  echo === DAG tohumu %%t: is akislari ===
  python is_akisi.py %SWF% --tablo alibaba_dag_tablolari.json --gunler @test_pencereleri.txt --out dag_test_t%%t --tohum %%t --yaz --test-izni || exit /b 1
)

echo === S0 (bir kez; DAG tohumu 0 yalniz ozet icin is akisi uyeligi saglar) ===
python dogrulama.py --trace %SWF% --days @test_pencereleri.txt --rho 0.8,1.2,2.0 --seeds 1 --tahmin tahmin_gonderim.csv.gz --dag dag_test_t0 --kenar yok --out son_s0 --save-jobs --workers 5 --olcum-yok --planners fcfs,greedy,agirlik,exact || exit /b 1

for %%t in (0 1 2 3 4) do (
  echo === S2, DAG tohumu %%t ===
  python dogrulama.py --days @test_pencereleri.txt --rho 0.8,1.2,2.0 --seeds 1 --tahmin tahmin_gonderim.csv.gz --pencere-kok son_s0 --dag dag_test_t%%t --kenar 075 --out son_s2_t%%t --save-jobs --workers 5 --olcum-yok --planners fcfs,greedy,agirlik,exact,ky,lpt || exit /b 1
)

echo === Kosular arasi denetim ===
python kosu_denetim.py son_s0 son_s2_t0 son_s2_t1 son_s2_t2 son_s2_t3 son_s2_t4 --out son_kosu_denetim.txt || exit /b 1

echo === Analiz ===
python son_test_analiz.py --s0 son_s0 --s2 son_s2_t0,dag_test_t0 --s2 son_s2_t1,dag_test_t1 --s2 son_s2_t2,dag_test_t2 --s2 son_s2_t3,dag_test_t3 --s2 son_s2_t4,dag_test_t4 --pencereler test_pencereleri.txt --beklenen-tohum 5 --out son_test_analiz > son_test_analiz.log 2>&1 || (type son_test_analiz.log & exit /b 1)
echo Bitti: son_test_analiz\rapor.txt
