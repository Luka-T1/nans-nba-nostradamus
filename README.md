# Predikcija rezultata NBA sezone 2026/27

Projekat iz predmeta Numerički algoritmi i numerički softver. Višestrukom linearnom regresijom predviđamo razliku u poenima za svaku utakmicu, a zatim Monte Carlo simulacijom broj pobeda svakog tima.

## Pokretanje
```
pip install -r requirements.txt
jupyter notebook
```

## Sadržaj
| Fajl | Uloga |
|---|---|
| `1. Podaci.ipynb` | preuzimanje, čišćenje, spajanje igrača, nedostajuće vrednosti |
| `2. Obelezja.ipynb` | obeležja, izbor parametra k, kolinearnost |
| `3. Modeli.ipynb` | poređenje i izbor modela, pretpostavke, odgovori na pitanja 1, 3, 4 i 5 |
| `4. Test.ipynb` | test 2025/26, walk-forward, provera predikcije broja pobeda |
| `5. Sezona 2026-27.ipynb` | predikcija tekuće sezone |
| `utils_nans1.py` | pomoćne funkcije sa vežbi |
| `regresija.py` | sopstvena regresija preko normalnih jednačina |
| `podaci.py`, `obelezja.py`, `modeli.py`, `sezona.py` | funkcije koje koriste sveske |

## Rezultati
| | RMSE | MAE | tačnost |
|---|---|---|---|
| validacija 2024/25 | 13.72 | 10.67 | 68.0% |
| test 2025/26 | 14.24 | 11.17 | 69.3% |
| walk-forward, prosek 5 sezona | 13.66 | 10.69 | 67.1% |
| uvek domaćin, test | 16.43 | 13.09 | 55.5% |

Prilagođeni r² izabranog modela je 0.193 na treningu.

**Napomena:** tačnost modela (1) i (3) na sezoni 2025/26 računata je i ranije, za predlog projekta, ali k, obeležja i model izabrani su samo na treningu i validaciji.
