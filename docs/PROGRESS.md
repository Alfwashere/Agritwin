# Project progress

## 2026-12-28 · Batch 1 · Phase 1

Sample-data and simulation-based results only. See [AUDIT.md](AUDIT.md) for the full validation transcript, comparisons and limitations.

### Files changed

* Created AgriTwin_DigitalTwin/results/legacy/ with 12 outputs, 14 original source and supporting files under source/, and SHA256SUMS.txt. Added .gitattributes to preserve exact archive bytes across Git checkouts.
* Pinned seven direct dependencies in AgriTwin_DigitalTwin/requirements.txt. Added docs/AUDIT.md and this log. No live Python, workbook, model, figure or CSV changed.
* Removed three project cache directories and 15 bytecode files, including 14 tracked files. The ignored .venv is outside the deliverable.

### Commands and outcomes

Commands ran from the repository root using Windows PowerShell and the existing CPython 3.12.4 virtual environment.

* `git status --short`, `git ls-files` and `Get-Content` identified the initial files, project instructions and source. Inline `.venv/Scripts/python.exe -B -` checks used pathlib, shutil and hashlib to snapshot and byte-compare the originals before edits. All 26 SHA-256 entries verified again after edits.
* `pip install --target "$env:TEMP/agritwin-audit-pdf-1228" --disable-pip-version-check pypdf` via the virtual environment installed a temporary PDF reader outside the project. Reading it required access to that temporary directory. Extracted all six pages. Inline Python read every workbook sheet, model metadata, training curves and evaluation tables.
* `git rm --cached -- 'AgriTwin_DigitalTwin/**/__pycache__/*.pyc'` staged 14 deletions. The first cleanup guard stopped on OneDrive reparse points. After checking paths and link types, PowerShell `Remove-Item -LiteralPath` removed only project bytecode and empty cache directories. `git ls-files '*.pyc'` and the project filesystem scan were empty.
* `.venv/Scripts/python.exe -B -m pip check` found no broken requirements. `.venv/Scripts/python.exe -B -m pip install --dry-run --no-index --no-deps -r AgriTwin_DigitalTwin/requirements.txt` confirmed all seven pins installed.
* `.venv/Scripts/python.exe -B AgriTwin_DigitalTwin/main.py validate` passed eight scenarios and matched 160/160 storage and drainage rows. A repeat run matched the transcript exactly. Inline Python replayed seven policies in memory and matched 11,200 saved rows. Matplotlib could not persist its user font cache in the sandbox, which did not prevent evaluation.

### Not tested

No fresh dependency installation, PPO retraining, figure regeneration, independent dataset, physical validation or field trials. No later-phase features implemented.

### Open problems

The same sample informed the dynamics, reward and weather pool. Reported losses omit overflow. PPO irrigated on 11/4,800 simulated decisions and the objective penalizes every irrigation action immediately. No independent evidence supports real-world effectiveness. The existing validation verdict omits several checks. See the audit for details.
