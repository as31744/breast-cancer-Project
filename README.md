# Breast Cancer – mendim i dytë për imazhet me ultrazë të gjirit

Projekt universitar për lëndën **ECS-609 Hyrje në Inteligjencën Artificiale**
(studentja: Azemine Saiti · profesori: Prof. Dr. Azir Aliu).

Sistemi shikon një imazh me ultrazë të gjirit dhe i përgjigjet një pyetjeje:
**a ka imazhi shenja kanceri? Po (1) / Jo (0).** Kur modeli nuk është i sigurt, rasti
shënohet **I paqartë** që radiologu ta shikojë me kujdes të veçantë.

> **Kujdes:** ky është mjet ndihmës për vendim, **jo diagnozë**. Vendimi mjekësor i takon
> gjithmonë mjekut.

---

## Përmbajtja
1. [Problemi](#1-problemi)
2. [Përdoruesi](#2-përdoruesi)
3. [Çfarë është IA dhe çfarë është softuer i zakonshëm](#3-çfarë-është-ia-dhe-çfarë-është-softuer-i-zakonshëm)
4. [Arkitektura](#4-arkitektura)
5. [Të dhënat](#5-të-dhënat)
6. [Teknologjitë](#6-teknologjitë)
7. [Instalimi](#7-instalimi)
8. [Komandat `make`](#8-komandat-make)
9. [Komandat `bc`](#9-komandat-bc)
10. [Trajnimi në Google Colab](#10-trajnimi-në-google-colab)
11. [Aplikacioni](#11-aplikacioni)
12. [KPI dhe rezultatet](#12-kpi-dhe-rezultatet)
13. [Kufizimet](#13-kufizimet)
14. [Privatësia](#14-privatësia)
15. [Përdorimi i IA-së në këtë projekt](#15-përdorimi-i-ia-së-në-këtë-projekt)
16. [Struktura e projektit](#16-struktura-e-projektit)
17. [Historia e zhvillimit (git)](#17-historia-e-zhvillimit-git)

---

## 1. Problemi
Imazhet me ultrazë janë të zhurmshme dhe varen nga operatori. Lezionet beninje dhe malinje
shpesh duken ngjashëm. Një mendim i dytë i shpejtë ndihmon radiologun të mos humbasë raste të
dyshimta. Prandaj metrika kryesore është **recall për klasën Po**: sa nga kanceret e vërteta
i gjen sistemi.

Detyra është **klasifikim binar**: `malignant → 1 (Po)`, `benign + normal → 0 (Jo)`.
Modeli kryesor është **ResNet-101** (transfer learning). Ai krahasohet me **ViT-B/16** mbi të
njëjtat të dhëna dhe me një **bazë pa IA** që duhet mundur.

## 2. Përdoruesi
**Radiologu** që do një mendim të dytë të shpejtë. Ai ngarkon një imazh dhe merr:
- përgjigjen **Po / Jo / I paqartë**;
- probabilitetin e modelit dhe pragjet e përdorura;
- opsionalisht hartën Grad-CAM: **ku "shikoi" modeli**;
- kohën e përgjigjes dhe një paralajmërim të qartë se nuk është diagnozë.

## 3. Çfarë është IA dhe çfarë është softuer i zakonshëm
Vetëm **modeli** (ResNet-101 / ViT-B/16) është IA: gjatë trajnimit **mëson peshat** nga
imazhet e etiketuara dhe në përdorim **i zbaton** ato. Gjithçka tjetër është softuer i
zakonshëm me rregulla fikse.

| Pjesa | IA? | Kodi |
|---|---|---|
| Mësimi i peshave (loss → backward → hapi i optimizuesit) | **IA (trajnim)** | `src/breastcancer/training/loop.py` |
| Probabiliteti për një imazh të ri | **IA (inferencë)** | `src/breastcancer/inference/predictor.py` |
| Shkarkimi, pastrimi, dublikatat, ndarja | softuer | `src/breastcancer/data/` |
| Baza pa IA (zona e errët + forma; klasa më e shpeshtë) | softuer | `src/breastcancer/baseline/` |
| Pragjet `T_LOW` / `T_HIGH` dhe triazhi | softuer (rregull) | `src/breastcancer/inference/triage.py` |
| Metrikat, krahasimi, raportet, Grad-CAM | softuer | `src/breastcancer/evaluation/` |
| Ngarkimi, mesazhet, regjistrimi në DB, ndërfaqja | softuer | `src/breastcancer/inference/service.py`, `app/` |

Rregulli i triazhit: **p ≥ T_HIGH → Po**, **p ≤ T_LOW → Jo**, përndryshe **I paqartë**.
Vlerat fillestare janë `T_LOW = 0.35`, `T_HIGH = 0.65`. Ato rregullohen **vetëm në val**.

## 4. Arkitektura
Më shumë detaje (diagrami i sekuencës dhe diagrami ER i bazës së të dhënave):
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
    subgraph SW1["Softuer (rregulla fikse)"]
        K[(Kaggle BUSI)] --> IN[shkarkim + pastrim<br/>dublikatat SHA-256 / pHash]
        IN --> SP[ndarje 70/15/15<br/>seed 42]
        SP --> BL[baza pa IA]
    end
    subgraph AI["IA (peshat e mësuara)"]
        TR[trajnimi<br/>ResNet-101 / ViT-B/16]
        PR[parashikuesi<br/>imazh → probabilitet p]
        TR --> PR
    end
    subgraph SW2["Softuer (rregulla fikse)"]
        TG[triazhi<br/>Po / Jo / I paqartë]
        UI[aplikacioni Streamlit]
        DB[(SQLite<br/>vetëm SHA-256)]
        EV[metrikat, krahasimi,<br/>Grad-CAM]
    end
    SP --> TR
    PR --> TG --> UI --> DB
    TR --> DB
    BL --> DB
    DB --> EV

    classDef ai fill:#f47230,stroke:#7a3412,color:#ffffff,stroke-width:2px;
    class TR,PR ai;
```

## 5. Të dhënat
**BUSI** (Breast Ultrasound Images, Kaggle `aryashah2k/breast-ultrasound-images-dataset`):
780 imazhe në tri klasa: `normal` 133, `benign` 437, `malignant` 210. Çdo imazh ka edhe
një maskë `_mask.png` të tumorit. Maskat përdoren vetëm për të kontrolluar Grad-CAM-in.

Numrat realë pas `make data` (nga `artifacts/reports/dataset_report.md`):
- 780 imazhe të gjetura, 0 skedarë të pavlefshëm, 0 dublikata identike;
- 39 dublikata pothuajse identike u hoqën (i njëjti pHash, e njëjta etiketë);
- 6 imazhe u hoqën sepse i njëjti skanim ishte edhe te `benign` edhe te `malignant`;
- **735 imazhe** mbetën: train 514 (143 Po), val 110 (31 Po), test 111 (31 Po).

Ndarja është e stratifikuar sipas etiketës, me seed 42. Ajo ngrihet në
`data/processed/splits.csv` dhe nuk ndryshon më. **Seti i testit preket vetëm një herë**, me
`bc evaluate --split test --final`.

Të dhënat nuk futen kurrë në git (`data/` dhe `artifacts/` injorohen).

## 6. Teknologjitë
- **Python 3.11**, menaxheri i paketave **uv**, struktura `src/`, paketa `breastcancer`.
- **PyTorch + torchvision**: ResNet-101 (`IMAGENET1K_V2`), ViT-B/16 (`IMAGENET1K_V1`).
- numpy, pandas, Pillow, imagehash, scikit-learn, matplotlib.
- pydantic + pydantic-settings (konfigurimi në `configs/default.yaml`).
- Typer + rich (komanda `bc`), Streamlit (aplikacioni), SQLite (`sqlite3`, pa ORM).
- kagglehub (shkarkimi i BUSI).
- Cilësia: pytest + pytest-cov, ruff, mypy (strict), pre-commit, GitHub Actions.
- Pajisja: CUDA → Apple MPS → CPU, zgjidhet automatikisht.

## 7. Instalimi
Duhen: **git**, **uv** dhe **make**. uv e instalon vetë Python 3.11.

- Windows: `winget install astral-sh.uv` dhe `winget install ezwinports.make`
- macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh` (`make` zakonisht është i instaluar)

```bash
git clone <REPO_URL> breast-cancer-ai
cd breast-cancer-ai
make setup        # uv sync + pre-commit install
make check        # ruff + mypy + pytest
uv run bc version # duhet të shkruajë: breastcancer 0.1.0
```

**Kredencialet e Kaggle** (vetëm për `make data`): vendoseni `kaggle.json` te
`~/.kaggle/kaggle.json` (Windows: `C:\Users\<emri>\.kaggle\kaggle.json`) ose përdorni
variablat `KAGGLE_USERNAME` dhe `KAGGLE_KEY`. Mos e vendosni kurrë `kaggle.json` brenda
projektit.

## 8. Komandat `make`

| Komanda | Çfarë bën |
|---|---|
| `make help` | liston komandat |
| `make setup` | instalon varësitë (`uv sync`) dhe hook-un pre-commit |
| `make lint` | ruff: kontrolli i kodit dhe i formatimit |
| `make format` | rregullon automatikisht formatimin |
| `make type` | mypy strict mbi `src/breastcancer` |
| `make test` | pytest me mbulim (coverage) |
| `make check` | `lint` + `type` + `test` (njësoj si CI) |
| `make app` | nis aplikacionin Streamlit |
| `make baseline-synthetic` | krijon 36 imazhet sintetike dhe ekzekuton dy bazat pa IA |
| `make data` | BUSI: shkarkim → ingest → ndarje → raport (duhen kredencialet e Kaggle) |
| `make smoke` | trajnim shumë i vogël (32 imazhe sintetike, 1 epokë): provon vetëm që kodi punon, **nuk është trajnim i vërtetë** |

Dëshmitë për raportin (daljet reale të komandave kryesore ruhen në `artifacts/evidence/`):

```bash
bash scripts/collect_evidence.sh
```

## 9. Komandat `bc`
Të gjitha komandat ekzekutohen me `uv run bc ...` (në Colab thjesht `bc ...`).
`uv run bc --help` dhe `uv run bc <komanda> --help` tregojnë të gjitha opsionet.

```bash
uv run bc version
uv run bc db init                     # krijon artifacts/bc.db
uv run bc db show                     # numri i rreshtave dhe 5 run-et e fundit

uv run bc data download               # BUSI -> data/raw/busi
uv run bc data ingest                 # maskat, etiketat, dublikatat
uv run bc data split                  # 70/15/15 -> data/processed/splits.csv
uv run bc data report                 # artifacts/reports/dataset_report.md

uv run bc baseline synthetic          # 36 imazhe sintetike + dy bazat pa IA
uv run bc baseline run --source busi --split val
uv run bc baseline test-log           # 11 rastet e javës 2 -> docs/TEST_LOG.md

uv run bc train --model resnet101 --epochs 25 --lr 3e-5 --patience 5   # i plotë: në Colab me GPU
uv run bc train --model vit_b16 --epochs 1 --limit 32 --source synthetic --no-pretrained
uv run bc compare --split val
uv run bc evaluate --split val        # matrica e konfuzionit + ROC (modeli me AUC më të lartë)
uv run bc gradcam --run <run_id_i_ResNet-101> --n 8

uv run bc evaluate --split test --final   # VETËM NJË HERË, në javën 5
```

Pa `--final`, komanda `bc evaluate --split test` refuzohet.

## 10. Trajnimi në Google Colab
Trajnimi i plotë bëhet në Colab me GPU, jo në laptop. Notebook-u
[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) është i hollë: ai vetëm thërret
komandat `bc`.

1. Hapni notebook-un në Colab dhe zgjidhni *Runtime → Change runtime type → T4 GPU*.
2. Kodi: lëreni `REPO_URL` bosh dhe ngarkoni zip-in e projektit kur qeliza e dytë e kërkon
   (ose vendosni `REPO_URL`, nëse projekti është në GitHub). Zip-i krijohet në laptop:

   ```bash
   uv run python scripts/make_colab_zip.py   # -> breastcancer_colab.zip
   ```

   Ai nuk përmban `.venv/`, `.git/`, `data/`, `artifacts/`, `*.db`, `*.pt` dhe sekrete
   (`kaggle.json`, `.env`). Mos e krijoni me *Compress-Archive* ose *Send to → Compressed
   folder*: ato e fusin edhe `.venv/` (shumë i madh).
3. Në *Secrets* të Colab shtoni `KAGGLE_USERNAME` dhe `KAGGLE_KEY`. Përndryshe notebook-u
   i kërkon gjatë ekzekutimit, pa i shfaqur.
4. *Runtime → Run all*. Notebook-u shkarkon BUSI, ekzekuton bazën pa IA, trajnon
   ResNet-101 dhe ViT-B/16 (receta 2: deri në 25 epoka, learning rate `3e-5`, patience 5),
   krahason në val dhe krijon Grad-CAM. Trajnimi 1 (2026-12-15) përdori 12 epoka, `1e-4`
   dhe patience 3.
5. Në fund shkarkohet `artifacts.zip` (checkpoint-et, raportet, `bc.db`). Shpaketojeni në
   dosjen e projektit, që `artifacts/` të zëvendësohet.
6. Qeliza e testit final është e komentuar. Ekzekutohet **vetëm një herë**, në javën 5.

Notebook-u krijohet nga një skript, që të jetë gjithmonë i njëjtë:

```bash
uv run python scripts/build_colab_notebook.py
```

## 11. Aplikacioni

```bash
make app
```

Hapet në shfletues (zakonisht `http://localhost:8501`).
- Në anën e majtë zgjidhet modeli (data e trajnimit dhe recall në val).
- Ngarkohet një imazh PNG ose JPG (maksimumi 10 MB, të paktën 64 px).
- Rezultati: **Po / Jo / I paqartë**, probabiliteti, pragjet, koha e përgjigjes dhe,
  me çelësin "Shfaq ku shikoi modeli", harta Grad-CAM (vetëm për ResNet-101).
- Pa checkpoint, aplikacioni shkruan "Modeli nuk është trajnuar ende" dhe ofron vetëm
  "Baza pa IA".
- Një checkpoint *smoke* (nga `make smoke`) shfaqet me paralajmërim të kuq: peshat e tij nuk
  janë trajnuar.

## 12. KPI dhe rezultatet
Modelet u trajnuan në Colab (GPU T4, 2026-12-15) mbi BUSI të vërtetë: 514 imazhe trajnimi,
110 imazhe val. Vlerat përfundimtare maten **një herë**, në setin e testit (javën 5). Deri
atëherë kolona e testit shkruan "nuk është matur ende".

| KPI | Objektivi | ViT-B/16 (val) | ResNet-101 (val) | Test (përfundimtar) |
|---|---|---|---|---|
| Recall (Po), p ≥ 0.5 | ≥ 0.85 (KPI kryesor) | **0.935** ✔ | 0.742 ✘ | nuk është matur ende |
| Saktësia (accuracy) | ~0.80 (vlerësim, jo premtim) | 0.936 | 0.882 | nuk është matur ende |
| Shkalla e rasteve "I paqartë" | ≤ 20 % | 13.6 % ✔ | 20.0 % ✔ (në kufi) | nuk është matur ende |
| Koha: ngarkim → rezultat¹ | < 3 s për imazh | mediana 232 ms, maks. 306 ms ✔ | mediana 157 ms, maks. 310 ms ✔ | nuk varet nga seti |

Pragjet dhe epoka më e mirë u zgjodhën në val, prandaj vlerat e val-it janë optimiste.
Vlera që vlen për raportin është ajo e testit.

Me pragjet e rregulluara në val, secili model e quan "Jo" 3 nga 31 kancerat e val-it
(28 nga 31, pra 90.3 %, nuk quhen "Jo"). ViT-B/16: 18 "Po" dhe 10 "I paqartë";
ResNet-101: 16 "Po" dhe 12 "I paqartë". Pragjet: ViT-B/16 `T_LOW` 0.58 / `T_HIGH` 0.98,
ResNet-101 `T_LOW` 0.17 / `T_HIGH` 0.92.

¹ E matur në CPU-në e laptopit me checkpoint-et e trajnuara, me të njëjtin kod si aplikacioni
(validim → model → pragje), në 20 imazhe val, me modelin e ngarkuar. Ngarkimi i modelit bëhet
një herë, kur hapet aplikacioni (≈ 6 s ResNet-101, ≈ 2 s ViT-B/16). Grad-CAM shton ≈ 0.5 s.

**Krahasimi në BUSI val (110 imazhe, 31 "Po")**, nga `uv run bc compare --split val`
(`artifacts/reports/compare_val.md`):

| Metoda | Recall (Po) | Precision | Accuracy | F1 | AUC | "I paqartë" |
|---|---|---|---|---|---|---|
| Klasa më e shpeshtë (gjithmonë "Jo") | 0.000 | n/a | 0.718 | 0.000 | 0.500 | 0.000 |
| Rregulli i formës | 1.000 | 0.287 | 0.300 | 0.446 | 0.443 | 0.000 |
| ResNet-101 | 0.742 | 0.821 | 0.882 | 0.780 | 0.953 | 0.200 |
| ViT-B/16 | **0.935** | **0.853** | **0.936** | **0.892** | **0.973** | 0.136 |

ViT-B/16 është më i miri në val sipas recall-it dhe saktësisë, dhe i mund të dyja bazat pa IA
në saktësi, F1 dhe AUC. Rregulli i formës ka recall 1.000 vetëm sepse thotë "Po" pothuajse
gjithmonë. ResNet-101 (modeli kryesor në plan) u ndal nga early stopping pas 6 epokash
(epoka më e mirë: 3) dhe nuk e arrin recall 0.85 me pragun 0.5.

Rregulli i formës u ndërtua për imazhet sintetike. Në ultrazë reale pothuajse çdo imazh ka zona
të errëta dhe të parregullta, prandaj ai thotë "Po" pothuajse gjithmonë (77 alarme të rreme nga
79 imazhe "Jo"). Pikërisht këtë bazë duhet ta mundin modelet.

Historia e plotë e punës dhe numrat realë: [`docs/PROGRESS.md`](docs/PROGRESS.md).

## 13. Kufizimet
- **Nuk është pajisje mjekësore** dhe nuk zëvendëson radiologun. Rezultati është mendim i dytë.
- **Të dhëna të pakta:** 735 imazhe pas pastrimit; val dhe test kanë vetëm 31 raste "Po" secili.
  Prandaj metrikat kanë pasiguri të madhe dhe pragjet e rregulluara në val mund të mos
  përgjithësohen.
- **Një burim i vetëm:** BUSI vjen nga një spital dhe nga pajisje të caktuara. Në imazhe nga
  pajisje të tjera saktësia mund të bjerë.
- **Etiketa binare:** `benign` dhe `normal` bashkohen në "Jo". Sistemi nuk dallon lezionet
  beninje nga indi normal.
- **Grad-CAM** tregon se cilat zona ndikuan te vendimi, jo pse. Ai nuk është prova, dhe
  ekziston vetëm për ResNet-101.
- **Jashtë fushës:** klasifikimi në 3 klasa, segmentimi, lokalizimi i lezionit, të dhënat e
  pacientëve realë, integrimi në klinikë, llogaritë e përdoruesve.

## 14. Privatësia
- Aplikacioni **nuk ruan asnjë imazh** dhe asnjë të dhënë personale. Ai nuk ruan as emrin e
  skedarit.
- Në `artifacts/bc.db` (tabela `inference_log`) ruhen vetëm: **SHA-256** e skedarit, metoda,
  probabiliteti, triazhi, koha e përgjigjes dhe ora.
- BUSI është set publik dhe i anonimizuar. Projekti nuk përdor të dhëna të pacientëve realë.
- Kredencialet e Kaggle, të dhënat, checkpoint-et dhe baza e të dhënave nuk futen kurrë në git.
  Këtë e kontrollojnë `.gitignore`, një test dhe CI.

## 15. Përdorimi i IA-së në këtë projekt
Claude Code u përdor për të implementuar task-et 01–08 sipas specifikimeve në `tasks/`. Çdo
task u verifikua me `make check`. Asnjë rezultat nuk është shpikur: vlerat e pamatura
shkruhen "nuk është matur ende". Deklarata e plotë, që e plotëson studentja:
[`docs/AI_USAGE.md`](docs/AI_USAGE.md).

## 16. Struktura e projektit

```
├─ app/streamlit_app.py          aplikacioni (shqip)
├─ configs/default.yaml          konstantet: seed, madhësia, ndarja, pragjet, KPI
├─ schema/schema.sql             tabelat SQLite
├─ src/breastcancer/             paketa: config, cli, db, data, baseline, models,
│                                training, evaluation, inference
├─ notebooks/train_colab.ipynb   trajnimi i plotë në Colab
├─ scripts/                      collect_evidence.sh, build_colab_notebook.py, make_colab_zip.py
├─ tests/                        testet (pytest)
├─ docs/                         ARCHITECTURE, DATA_DICTIONARY, PROGRESS, TEST_LOG, AI_USAGE
├─ tasks/                        specifikimet e task-eve
├─ data/        (jo në git)      raw/, processed/, synthetic/
└─ artifacts/   (jo në git)      checkpoints/, reports/, evidence/, bc.db
```

## 17. Historia e zhvillimit (git)
Projekti u ndoq me git lokalisht që nga commit-i i parë (8 dhjetor 2026), me një ose më shumë
commit-e për çdo task (Conventional Commits: `feat:`, `fix:`, `docs:`, `chore:`). Repo-ja në
GitHub u hap më 23 dhjetor 2026, dhe e gjithë historia lokale u dërgua atëherë me një push.
Datat e commit-eve janë ato reale të punës lokale. Etiketat (tags) shënojnë fundin e çdo hapi:

| Etiketa | Hapi |
|---|---|
| `task-01` | skeleti i projektit: uv, ruff, mypy, pytest, pre-commit, CI |
| `task-02` | modeli i të dhënave: SQLite, repository, `bc db` |
| `task-03` | të dhënat sintetike dhe dy bazat pa IA |
| `task-04` | BUSI: shkarkimi, ingest, dublikatat, ndarja 70 / 15 / 15 |
| `task-05` | ResNet-101, ViT-B/16 dhe cikli i trajnimit |
| `task-06` | vlerësimi, pragjet, krahasimi, Grad-CAM |
| `task-07` | aplikacioni Streamlit |
| `task-08` | notebook-u për Colab dhe dokumentet |
| `colab-run-1` | rezultatet e trajnimit 1 në Colab (BUSI val) |

Nga tani çdo hap dërgohet në GitHub menjëherë pas commit-it.
