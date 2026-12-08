# Przycinanie sieci i rzadka warstwa w pełni połączona

**ESL · temat 18**  
Błażej Pucyk, Konrad Segełyn, Sebastian Weremko

Projekt porównuje gęstą i rzadką realizację ostatniej warstwy klasyfikatora cyfr **784 → 128 → 10**. PyTorch służy do treningu i przycinania wag. MyHDL generuje Verilog dla warstwy **128 → 10**. Cykle zmierzono w symulacji, a zasoby odczytano z raportu syntezy Yosys dla rodziny Xilinx 7 Series.

## Dokumentacja projektu

- [Sprawozdanie projektowe PDF](docs/ESL_18_dokumentacja.pdf) zawiera cel, metodykę, architekturę RTL, wyniki, wnioski i bibliografię.
- [Źródło LaTeX](docs/ESL_18_dokumentacja.tex) i [wykres do kompilacji](docs/figures/porownanie_rtl.pdf).
- [Prezentacja PowerPoint](ESL_18_prezentacja_do_oddania.pptx)
- [Tabele po pełnym eksperymencie MNIST](results_mnist/wyniki.md)
- [Zweryfikowane wyniki demonstratora RTL](results_rtl_demo/metrics.json)

| Pliki | Zawartość |
| --- | --- |
| [`experiment.py`](experiment.py), [`model.py`](pruning_fpga/model.py) | Trening, przycinanie, kwantyzacja i pomiar inferencji na CPU. |
| [`demo_rtl.py`](demo_rtl.py), [`hardware.py`](pruning_fpga/hardware.py), [`rtl_tools.py`](pruning_fpga/rtl_tools.py) | Demonstrator, implementacja MyHDL, generacja Verilogu i synteza Yosys. |
| [`tb_fc.v`](pruning_fpga/tb_fc.v) | Testbench Verilogu. Sprawdza wyniki bit w bit, latencję i zachowanie interfejsu po przerwie w danych wejściowych. |
| [`results_mnist/`](results_mnist) | Wagi modeli, parametry kwantyzacji, tabele Markdown, CSV i JSON oraz RTL dla wytrenowanych macierzy. |
| [`results_rtl_demo/`](results_rtl_demo) | Cztery warianty sprzętu na wspólnej macierzy kontrolnej. Przy każdym są plik `.v`, wektory `input.hex` i `expected.hex` oraz raport syntezy. |

### Kompilacja sprawozdania

Z katalogu głównego projektu, w środowisku TeX Live z `latexmk`:

```bash
latexmk -pdf -cd "-outdir=.build" docs/ESL_18_dokumentacja.tex
```

Wynik kompilacji znajdziesz w `docs/.build/ESL_18_dokumentacja.pdf`.

## Eksperyment MNIST

Eksperyment obejmuje model bazowy, przycinanie pojedynczych wag do 80%, 85% i 90% zer oraz przycinanie całych neuronów dla porównania przy 90%. Trening wykorzystuje 60 000 obrazów MNIST, a test 10 000 obrazów. Aktualizację Adam wykonują operacje tensorowe PyTorch. Folder `results_mnist` zawiera trafność, kompresję, czasy CPU, zapisane wagi i wyniki syntezy dla wytrenowanych macierzy. Katalog `results_rtl_demo` pokazuje dodatkowo zachowanie układu na odtwarzalnych wektorach kontrolnych.

## Uruchomienie pełnego eksperymentu

Użyj Pythona 3.12 lub 3.13. Polecenia PowerShell pobierają tę samą wersję zbioru MNIST w formacie NPZ, której użyto do zapisanych wyników. Skrypt sprawdza sumę kontrolną archiwum i zapisuje nowy pomiar w osobnym katalogu.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest -UseBasicParsing -Uri https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -OutFile data/mnist.npz
.\.venv\Scripts\python.exe experiment.py --data data/mnist.npz --out results_mnist_repeat
```

Bez `--data` skrypt pobiera cztery pliki MNIST w formacie IDX do `data/mnist`. Zapisane wyniki pochodzą z Pythona 3.12.14 i PyTorch 2.8.0+cpu, z ziarnem 42, 8 epokami treningu i 3 epokami dostrajania. Po ponownym treningu w innym środowisku mogą zmienić się wagi, trafność i wyniki RTL dla tych wag.

Skrypt używa polecenia `yosys` z PATH lub pakietu `yowasp-yosys`. Aby dodatkowo przetestować wyeksportowany Verilog, dodaj `--rtl-check` i udostępnij `iverilog` oraz `vvp` w PATH. Opcja `--skip-synthesis` pomija syntezę i pozostawia test MyHDL.

## Uruchomienie demonstracji sprzętu

Demonstracja działa z samym MyHDL. Do syntezy wymaga także Yosys lub YoWASP. Używa macierzy o nierównych długościach wierszy, z jednym pustym wierszem i 195 niezerowymi wagami. Porównuje wszystkie 10 wyjść na 28 testowych wektorach INT8.

```powershell
python -m pip install myhdl==0.11.52
python demo_rtl.py --skip-synthesis --out results_demo_repeat
```

## Sprawdzenie zapisanego Verilogu

Z katalogu głównego projektu uruchom poniższe polecenia w Bash, np. w WSL, z zainstalowanym Icarus Verilog. Test korzysta z gotowego wariantu gęstego i zapisanych wektorów.

```bash
cd results_rtl_demo/fc_dense
iverilog -g2012 -s tb_fc -DDUT=fc_dense -DVECTORS=28 -DINPUTS=128 -DCYCLES=1438 \
  -o fc_test.vvp fc_dense.v ../../pruning_fpga/tb_fc.v
vvp fc_test.vvp
```

Oczekiwany komunikat to `Verilog: 28 vectors passed, 1438 cycles/vector`. W katalogu danego wariantu testbench odczytuje `input.hex` oraz `expected.hex`. Niezależną powtórkę w Icarus Verilog 11.0 pod Ubuntu/WSL zapisano w [logu demonstratora](results_rtl_demo/icarus_replay.log) i [logu MNIST](results_mnist/icarus_replay.log). Wszystkie 17 wariantów przeszło porównanie 28 wektorów, a kompilator i symulator zakończyły pracę z kodem 0.

## Interpretacja wyników

W tabelach MNIST `models.csv` podaje trafność i rozmiar modeli, `cpu.csv` podaje czas inferencji całej sieci, a `rtl.csv` podaje cykle i zasoby ostatniej warstwy. Skrypt generuje także wykres `porownanie.png` przy dostępnej bibliotece Matplotlib.

Cykle obejmują przyjęcie 128 aktywacji i wysłanie 10 wyników przy ciągłym podawaniu danych. Pojedynczy pusty takt w teście sprawdza zachowanie interfejsu i jest odjęty od raportowanej latencji. Liczby LUT, FF, DSP i BRAM pochodzą z syntezy Yosys dla Xilinx 7 Series.
