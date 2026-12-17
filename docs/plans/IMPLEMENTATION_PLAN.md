# Hyperspectral crop disease (fork of Gauravch-dev/…) — update plan (2026-12-17)

Remotes: `origin` = nadarallen fork, `upstream` = Gauravch-dev. Rules as in Mobsec: one milestone per run,
**STOP after it, do not push**, branch `t3/hyperspectral-<milestone>`, 7-field report, AG reads the ponytail skill first.

## Recurring — upstream sync (CP, weekly)
Same as EduGraph: fetch upstream, fast-forward only, report conflicts, never force-push.

## H1 — Repo hygiene (CP)
Owned: crop_disease/*.log, crop_disease/*.txt (logs only, NOT models/classification_report.txt), crop_disease/zlibwapi.dll, crop_disease/.gitignore, requirements.txt, README.md
- [ ] Remove committed logs, pip output, stdout/stderr dumps and the Windows DLL; ignore them.
- [ ] Create requirements.txt from the imports actually used (numpy, scipy, scikit-learn, tensorflow …), with pinned versions.
- [ ] README: setup and how to run main.py / fast_main.py.

## H2 — Refactor and tests (AG, high) — after H1 merged
Owned: crop_disease/**/*.py, tests/**
- [ ] Merge the duplicated pipelines main.py / fast_main.py / run_main.py into one CLI with a `--fast` flag.
- [ ] Fixed random seeds; paths via argparse rather than hard-coded.
- [ ] pytest for preprocessing (noise_removal, patch_extractor) on small synthetic arrays; `python -m pytest -q` passes on CPU.
