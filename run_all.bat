@echo off
REM ==========================================================================================
REM  PVAD: every experiment of the paper, in order. Run from the code folder in the "pvad" environment:
REM      conda activate pvad
REM      run_all.bat
REM  Finished runs are skipped, so you can
REM  stop (Ctrl+C) and start again at any time. Rough times on one RTX 3060.
REM ==========================================================================================

REM ---- 0. Data checks and fixed lists (seconds; the lists use fixed seeds, always the same) ----
python check_data.py
python make_splits.py

REM ---- 1. Main comparison: every trained model is saved in models\ --------------------------
REM 1a. The 12 classifiers of the PharmaVision paper, seeds 7, 8 and 9 (about 6 h)
python run_classifiers.py --seeds 7 8 9
REM 1b. Convolutional autoencoder (about 10 min)
python run_autoencoder.py
REM 1c. The 22 Anomalib models, seed 0 (about 10 h)
python run_ad.py --full-only --seeds 0

REM ---- 2. Fewer training images ------------------------------------------------------------------
REM 2a. Defect scarcity: 3 classifiers x 4 levels x 5 subsets (about 7 h)
python run_classifiers.py --scarcity
REM 2b. Few-shot: PatchCore, PaDiM, DFM, DFKDE, AnomalyDINO, WinCLIP with 1-128 normal images (about 1-2 h)
python run_ad.py --fewshot-only

REM ---- 3. Tables and figures ---------------------------------------------------------------------
python evaluate.py
python make_figures.py
