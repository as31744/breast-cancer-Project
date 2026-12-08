# Si t’i përdorësh këta skedarë me Claude Code (VS Code)

Këta skedarë i japin Claude Code-it gjithçka që i duhet për ta ndërtuar projektin **Breast Cancer** vetë, task pas tasku, pa pasur nevojë të ndërhysh në çdo hap.

## Çfarë ndërton agjenti
- Strukturën profesionale të projektit (Python 3.11, `uv`, `ruff`, `mypy`, `pytest`, CI në GitHub).
- Databazën SQLite (images, features, model_runs, predictions, ingest_log, inference_log).
- Dataset-in sintetik dhe **bazën pa IA**, me 11 testet e javës 2.
- Pipeline-in e të dhënave reale BUSI: heqja e maskave, Po/Jo, heqja e dyfishtave, ndarja 70/15/15.
- Kodin e trajnimit për **ResNet-101** dhe **ViT** (i provuar vetëm me një “smoke test” të vogël).
- Vlerësimin, raportet dhe Grad-CAM.
- Aplikacionin **Streamlit**: ngarkon foton → Po / Jo / i paqartë.
- Dokumentimin dhe një notebook për Colab.

**Çfarë NUK bën:** trajnimin e plotë. Atë e bën ti më vonë në Google Colab me një komandë.

## Hapat
1. Krijo një dosje të re bosh, p.sh. `breast-cancer-ai`.
2. Kopjo brenda saj **të gjithë përmbajtjen** e kësaj pakete (`CLAUDE.md`, dosjen `tasks/` dhe këtë skedar).
3. Opsionale: nëse ke kodin e javës 2 (`AzemineSaiti_Week2_Code.zip`), hape dhe vendose në `reference/week2_baseline/`. Agjenti e përdor si referencë.
4. Hap dosjen në VS Code dhe nis Claude Code.
5. Shkruaji këtë mesazh:

   > Read CLAUDE.md, then execute the tasks in tasks/ in order, starting from tasks/00_PLAN.md. Work autonomously, follow the Definition of Done for each task, and keep docs/PROGRESS.md updated.

6. Kur agjenti kërkon leje për komanda (p.sh. `uv sync`, `pytest`), lejoji.

## Kur do të të duhesh ti
- **Kaggle (task 04):** për të shkarkuar BUSI, agjenti mund të kërkojë çelësin tënd të Kaggle (*Kaggle → Settings → API → Create New Token*). Nëse nuk e ke gati, agjenti e shënon në `BLOCKED.md` dhe vazhdon me tasket e tjera.
- **GitHub (opsionale):** nëse do linkun e repository-t për profesorin.
- **Trajnimi i plotë:** në fund, hap `notebooks/train_colab.ipynb` në Colab dhe ekzekutoje.

## Pas çdo seance
Lexo `docs/PROGRESS.md`: aty agjenti shkruan çfarë përfundoi, çfarë testesh kaluan dhe çfarë mbeti.

> Kujdes: kodi i shkruar nga agjenti duhet ta kuptosh vetë, sepse profesori pyet. Përdorimin e Claude Code shënoje te deklarimi i IA-së.
