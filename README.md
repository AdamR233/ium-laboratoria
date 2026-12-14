# Inżynieria uczenia maszynowego – laboratoria

![CI](https://github.com/AdamR233/ium-laboratoria/actions/workflows/ci.yml/badge.svg)

Repozytorium z laboratoriów z przedmiotu Inżynieria uczenia maszynowego (Politechnika Bydgoska).

Autor: Adam Rolbiecki

| Katalog | Temat |
|---|---|
| `lab01` | Środowisko pracy: repozytorium, venv, pierwszy model |
| `lab02` | Porównanie scikit-learn i PyTorch, walidacja krzyżowa |
| `lab03` | Podział pipeline'u na moduły, konfiguracja `.env`, testy pytest |
| `lab04` | Podstawy Dockera: Dockerfile, wolumeny, porty, Docker Compose |
| `lab05` | Pipeline ML w kontenerze, Docker Compose z kilkoma usługami |
| `.github/workflows` | Lab 6: ciągła integracja w GitHub Actions |

## Uruchomienie pipeline'u (lab03)

```
cd lab03
copy .env.example .env   # i uzupełnić wartości
python data_prep.py
python train.py
python evaluate.py
pytest
```
