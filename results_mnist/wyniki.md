# Wyniki eksperymentu

Ziarno 42, 60000 próbek uczących i 10000 testowych. Bazowy trening trwał 8 epok, a dostrajanie 3 epok. PyTorch 2.8.0+cpu, MyHDL 0.11.52, Python 3.12.14.

## PyTorch i kwantyzacja warstwy końcowej

| Wariant | Cel | Zera FP32 w sieci | Zera INT8 w FC | Tuż po cięciu | Dostrojony FP32 | Ostatnia FC INT8 | Plik [B] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0% | 0.00% | 2.11% | 97.97% | 97.97% | 97.95% | 409309 |
| p80 | 80% | 80.00% | 65.55% | 86.14% | 97.71% | 97.72% | 125453 |
| p85 | 85% | 85.00% | 72.50% | 77.80% | 97.33% | 97.33% | 95053 |
| p90 | 90% | 90.00% | 78.75% | 56.22% | 96.28% | 96.30% | 64717 |
| s90 | 90% | 89.84% | 89.92% | 44.15% | 91.94% | 91.94% | 65805 |

## Czas inferencji całej sieci na CPU

Mediany w µs dla pojedynczego wywołania. Pomiar FP32 na jednym wątku PyTorch, z już załadowanymi wagami. Czas dla partii 128 dotyczy 128 przykładów łącznie.

| Wariant | Gęsta, 1 | CSR, 1 | Gęsta, 128 | CSR, 128 |
| :--- | ---: | ---: | ---: | ---: |
| base | 39.91 | — | 408.05 | — |
| p80 | 40.44 | 83.86 | 383.47 | 567.44 |
| p85 | 41.32 | 76.42 | 398.91 | 429.59 |
| p90 | 39.31 | 82.31 | 385.57 | 345.17 |
| s90 | 38.36 | 67.00 | 421.35 | 347.75 |

## Symulacja i synteza warstwy 128 → 10

Cykle obejmują odbiór 128 aktywacji i emisję dziesiątego wyniku przy ciągłym podawaniu wejścia. Bity obejmują współczynniki oraz indeksy CSR. LUT liczy komórki LUT1–LUT6. Rozproszoną pamięć RAM podano jako osobne komórki.

| Wariant | Format | MAC / wektor | Cykle / wektor | Cykle obliczeń na tor | Bity | LUT | FF | DSP | BRAM | RAM rozpr. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | Gęsta | 1280 | 1438 | 1310 | 10560 | 136 | 124 | 1 | 1 | 6 |
| p80 | Gęsta | 1280 | 1438 | 1310 | 10560 | 135 | 124 | 1 | 1 | 6 |
| p80 | CSR, 1 MAC | 441 | 599 | 471 | 7034 | 754 | 139 | 1 | 0 | 6 |
| p85 | Gęsta | 1280 | 1438 | 1310 | 10560 | 136 | 125 | 1 | 1 | 6 |
| p85 | CSR, 1 MAC | 352 | 510 | 382 | 5699 | 547 | 140 | 1 | 0 | 6 |
| p90 | Gęsta | 1280 | 1438 | 1310 | 10560 | 138 | 124 | 1 | 1 | 6 |
| p90 | CSR, 1 MAC | 272 | 430 | 302 | 4499 | 448 | 139 | 1 | 0 | 6 |
| p90 | CSR, 2 MAC, stałe | 272 | 295 | 155/147 | 4496 | 596 | 617 | 2 | 0 | 12 |
| p90 | CSR, 2 MAC, równoważone | 272 | 291 | 151/151 | 4496 | 618 | 617 | 2 | 0 | 12 |
| s90 | Gęsta | 1280 | 1438 | 1310 | 10560 | 135 | 125 | 1 | 1 | 6 |
| s90 | CSR, 1 MAC | 129 | 287 | 159 | 2343 | 235 | 138 | 1 | 0 | 6 |
| s90 | CSR, 2 MAC, stałe | 129 | 220 | 79/80 | 2339 | 471 | 615 | 2 | 0 | 12 |
| s90 | CSR, 2 MAC, równoważone | 129 | 220 | 80/79 | 2339 | 480 | 615 | 2 | 0 | 12 |

Każdy wariant przeszedł symulację MyHDL oraz Verilogu w Icarus Verilog z 28 wektorami i porównaniem bitowym do referencji INT32.

Mapowanie logiki wykonano dla rodziny Xilinx 7 Series bez buforów I/O i zegara. Komórki po syntezie opisują zajętość logiki. Do wyznaczenia częstotliwości i czasu w sekundach potrzebna jest implementacja dla konkretnego układu.
