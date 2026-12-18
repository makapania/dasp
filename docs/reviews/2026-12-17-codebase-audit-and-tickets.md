# 2026-12-17 Codebase Audit & Prioritized Ticket List (`DASP-01`–`DASP-15`)

## Context

Full 7-pass codebase audit + independent skeptical cross-reviews by Fable (`claude -p --model fable`) and Astra 6.3 (`codex exec -m gpt-6.3-astra`) + empirical `.venv314` verification on `main` @ `929dea8`.

---

## Mandatory Domain & Engineering Rules (User-Confirmed 2026-12-17)

1. **Chemometrics conventions (Unscrambler / SIMCA / PLS_Toolbox) govern — NOT generic ML photo/genomics rules:**
   - Variable selection stays fixed on the calibration set (never nest or re-select/scramble variables inside CV folds; external validation is the independent honesty check).
   - Row-wise preprocessing (`SNV`, `SG`) AND standard unsupervised preprocessing (`MSC`, `autoscale`) before CV stay as-is (do NOT move unsupervised one-shot `autoscale`/`MSC` or `simca` `per_class_cv` scaling into folds; only genuinely `y`-supervised transforms `OSC`, `DOSC`, `GLSW(method='residual')` belong in-fold when wired into CV per roadmap F3).
   - Keep standard chemometrics outlier & CV conventions (F-based Hotelling T², iPLS block CV). In `outlier_detection.py`, fix only real defects (remove double-counted Mahalanobis vote in `Total_Flags >= 2`, fix `NaN` `y` disabling Y-check, use Jackson-Mudholkar Q instead of empirical 95th percentile); for `diagnostics.compute_leverage` (`p >= n`), use latent-space leverage `T(T'T)^-1 T'`.
   - Enforce user-selected spectral bands everywhere (`DASP-04` / M1).
   - General chemometrics software only (no instrument/sample-specific modes; no CLI).

2. **NIR + FTIR float coordinates:**
   - Preserve float wavelengths/wavenumbers in CSV/JCAMP directory readers (never `.round(0).astype(int)`), and widen `identify_wavelength_columns` above `10,000` (e.g. `1..25000`) to cover FT-NIR (>10,000 cm⁻¹) and low Raman shifts.

3. **No legacy SQLite `oc_revision` plumbing:**
   - Fix one-class/SIMCA bugs cleanly and directly.

4. **Dead code removal approved (in `DASP-14`):**
   - After confirming zero callers/tests, delete `bayesian_config.py`, `interactive.py`, `interactive_gui.py`, `scripts/verify_shared_model_fix.py`, shadowed `class EPO` (`interference.py:598-634`, shadowed `class EPO` already deleted in `DASP-01`), commented Instrument Lab (`gui:47938-48692`), and `_bind_figure_resize`.

5. **Hard technical invariants from cross-review:**
   - Preserve the physical SG edge trim at `search.py:3091-3098` (saved models depend on it at predict time, `model_io.py:1075-1083`); only remove the redundant `_apply_edge_mask` calls at `3929`, `5579`, `6939`.
   - Do not edit `unified_bayesian.suggest_model_params` without explicit approval (T-51 hash-pinned).
   - Do not add global `--timeout` to CI (deliberately omitted per `ci.yml:68-75` for the ~60-min Windows GUI test).
   - Keep 2 CV passes for `SVC` when optimizing Bayesian classification CV (`P3`: `predict` and `argmax(predict_proba)` can disagree).
   - Separate zero-numbers-change PRs from numbers-change PRs (each numbers-change PR gets before/after checks on a reference dataset).
   - Establish cross-engine numerical parity tests *before* consolidating duplicated search/pipeline code (`DASP-14`).
   - Use `.venv314\Scripts\python` for all Python/pytest commands (never bare `python`), and clean up any windows/loky workers before finishing.
   - Follow the repo merge/review workflow in `PROJECT_STATUS.md` (worktrees, Fable / Astra 6.3 / periodic Opus 5.5 & Sol 6.2 reviews on significant diffs, `PROJECT_STATUS.md` + `SESSION_LOG.md` updates).

---

## Master Prioritized Ticket List (`DASP-01`–`DASP-15`)

### Wave A — Stability, Hygiene & Zero-Numbers-Change Fixes (Disjoint files — safe to run in parallel worktrees)

- **`DASP-01` [P0] Windows `loky` commit-memory cap + CI reliability:**
  - `src/spectral_predict/parallel_policy.py` (`plan_cv`): for `loky` on Windows only, cap `workers` at `max(1, floor(0.75 * ullAvailPageFile / 1 GiB))` via `ctypes` `GlobalMemoryStatusEx` (patchable helper; never cap frozen threading). Add unit tests in `tests/test_parallel_policy.py` and verify `tests/gui/test_tab7_booster_round_selection.py` passes cleanly without hanging/orphaning workers.
  - `.github/workflows/ci.yml`: remove broken `test-optional-deps` (`[asd]` does not exist in `pyproject.toml`), install from `requirements-lock.txt` with pip cache, add `F811` to blocking flake8 (after deleting shadowed stub `class EPO` at `src/spectral_predict/interference.py:598-634` and shadowed `TestEPO` at `tests/test_interference.py:518`).
  - Test isolation: migrate `tests/test_run_logging.py:332,493` and `tests/test_baseline_advanced.py:93-107` onto `conftest.py`'s `reimport_modules` fixture; replace false-green `pytest.skip` in `tests/gui/test_workflows.py:186,196` with assertions.

- **`DASP-02` [P0] Encoding, packaging & low-risk safety batch (zero numbers change):**
  - Add `encoding="utf-8"` to `src/spectral_predict/report.py:51,153` (R032) and all 11 other text write `open('w')` sites (`calibration_transfer.py:751,776`, `data_management.py:737`, `instrument_profiles.py:368`, `io.py:2004`, `library_search.py:522`, `model_io.py:2167`, `gui:48913,63251,63763`, etc.); add `one_class` branch in `report.py`; replace 13 cp1252-unsafe glyphs (`⚠️`, `✓`, `✗`, `cm⁻¹`) in production `print()` calls (`io.py`, `wavelength_selection.py`, `readers/{agilent,opus}_reader.py`) with ASCII or `logging`.
  - Fix `pyproject.toml:85-87`: `where = ["src"]`, `include = ["spectral_predict*"]` (currently omits `readers` & `templates` from wheels).
  - Move `EPOWithLibrary` to module scope (`preprocess.py`); store `exclude_ranges` verbatim in `WavelengthExcluder.__init__` (`interference.py:122`); copy `metadata` in `model_io.save_ensemble` instead of mutating via `.pop()`.
  - Reconstruct `_active_storage_url` from validated `storage_path` (`run_state.py:1061`); guard `val_acc > 1e-10` in `scoring.py:225`.
  - Fix `analysis_subset.build_filter_dict` rejecting `0` and failing `%` columns; fix `library_search._save` `'wl_wl___grid__'` double prefix (`L519,525`) & disable `interp1d(..., fill_value='extrapolate')` (`L322`, R093); fix `peak_calculator.extract_bone_ftir_indices` (`L1725-1731`) turning missing `NaN` peaks into `0.0` ratios.

- **`DASP-03` [P0] Data merge integrity & NIR/FTIR spectral reader fixes:**
  - `src/spectral_predict/data_management.py` (`L342-358, 443-564`, R059): replace broken duplicate loops (`X_subset.index[0]` bug, no-op `keep_first`/`keep_last`, in-place `source.y`/`source.ref` mutation, `object`-dtype interpolation) with shared `_deduplicate_sources()` on copies + float64 vectorized interpolation.
  - `src/spectral_predict/io.py` & `readers/`: preserve float coordinates in `read_csv_dir` (`L292,300`) and `read_jcamp_dir` (`L1862`, R060); widen `identify_wavelength_columns` (`L1358`, R061) to `1 <= wl <= 25000`; fix `read_spectra` (`L3122-3156`) so single `.asd` reads 1 file (not `path.parent`) and add `is_dir()` dispatch for JCAMP/Excel/OPUS/PerkinElmer/Agilent; fix `read_opus_dir` replicate overwrite by `stem` (`opus_reader.py:315`); fix Omnic `.spg` duplicate-name crash & dir metadata (`omnic_reader.py`, `io.py:4645`); fix SPC magic-byte offset (`io.py:2999`); fail fast on `ImportError` in vendor dir loops.
  - `src/spectral_predict/calibration_transfer.py:751-805`: use `with np.load(...)`, single JSON write, preserve `None`/`list`/`dict` params.

### Wave B — Silent Settings, Persistence & GUI Integrity

- **`DASP-04` [P0] Enforce user wavelength restrictions everywhere & remove double SG edge-masking:**
  - Thread analysis wavelength range and custom multi-region masks uniformly into Bayesian (`gui:31562`), NSGA-II (`gui:31910`), Multiclass SIMCA (`gui:31373`), and One-Class custom regions (`gui:30703, 31171`).
  - Remove redundant `_apply_edge_mask` calls at `search.py:3929, 5579, 6939` while **keeping** physical trim at `search.py:3091-3098`.

- **`DASP-05` [P0] GUI run snapshot, dataset reset, unwired controls & CT Step-2 guard:**
  - Extend PR #79 launch snapshot to all Tk vars read in `_run_analysis_thread` (`gui:28648-32408`) and `_train_ensemble_thread` (`gui:26034-26222`), keeping no-snapshot fallback for unit tests; build `last_training_config` (`gui:32222-32226, 32334`) from the snapshot; marshal `validation_status_label.config` (`gui:27208`) via `root.after(0, ...)`.
  - Wire `mlp_batch_256` & `mlp_momentum_{07,08,095,099}` (`gui:30444-30472`); remove dead Tab 1a `oc_hyperparams_frame` (`gui:6926-6956, 17649`); fix/remove broken Tab 7 `ga_optimized` import of nonexistent `optimize_ga_preprocessing` (`gui:42891`); clean up unwired Tab 4a/11c/11d toggles.
  - Clear stale `results_df`, `training_data_cache`, `ensemble_results`, `RefinedState` on `mode="replace"` (`gui:19441-19455`); freeze `_save_selected_ensemble` metadata at train time (`gui:35673-35811`); add `_ct_refuse_uncovered_grid` to CT Mode A Step 2 (`gui:53509-53512`, R012 partial).
  - Fix Peak Calc `<Destroy>` `unbind_all('<MouseWheel>')` guard (`gui:9688`), Tab 6 sort column width (`gui:33834`), Tab 8 hidden per-model errors (`gui:46618`), and 5 unclosed `plt.subplots()` memory leaks (`gui:23728, 39339, 59868, 60083, 63535`).

- **`DASP-06` [P0] One-class Bayesian SQLite persistence & Bayesian `'advanced'` baseline:**
  - Keep fitted `cal_scaler`/`cal_pca_reducer` out of Optuna `user_attrs` (`unified_bayesian.py:1555-1560`).
  - Wire `'advanced'` baseline in `unified_bayesian.apply_preprocessing` (`L744-757`, R008/R027) and fix `BaselineAdvanced.clone()` (`baseline_advanced.py:387`, R081).
  - Fix `selected_wavelengths[:50]` ascending order (`unified_bayesian.py:1432, 1473, 1648, 1685, 2204`) and `cross_val_predict_pooled` DataFrame indexing (`cv_utils.py:573-606, 1994`).

- **`DASP-07` [P1] Executable exports, bundle fidelity & ensemble persistence:**
  - Fix `export_bundle.py` (R015: ship raw full-spectrum `X`, guard `data_X is None`, pass `data_path='../data/spectra.csv'` to `RCodeGenerator`).
  - Fix `code_generator.py`: `_resolve_x_var()` for `raw + autoscale`, support `sg3`/`sg4`/`snv_sg3`/`snv_sg4` via `SAVGOL_POLYORDER_DEFAULTS`, stop injecting `random_state=42` into `SVR` (`L1000-1005, 1037-1040`), fix GUI 1-decimal wavelength keys (`gui:44585`), fix `templates/header.py` & `visualization.py`.
  - Persist `MixtureOfExpertsEnsemble.expert_assignment_`/`soft_gating` and external `preprocessor_configs` in `model_io.py`; reuse `_internals['X_processed']` in `predict_with_uncertainty` (`model_io.py:1457-1494`); fix `PreprocessorConfig` `deriv*_snv` step order (`preprocessing_wrapper.py:68-140`).

### Wave C — Isolated Scientific & Modeling Fixes (One Topic per PR, Before/After Reference Checks)

- **`DASP-08` [P1] Imbalance cloning, weighting & final refit parity:** `ClassificationResampler` `clone()` + `SMOTE` `random_state` (`imbalance.py:229-274`, R065); `RegressionSampleWeighter` `y.max()` extra bin (`imbalance.py:837`, R066); apply regression weights in calibration refit & remove double fold fit (`search.py:4464-4483, 5192`); skip `fit_resample` steps in `_run_single_config` importances (`search.py:5566`).
- **`DASP-09` [P1] One-class & multi-class SIMCA metrics and scaling parity (no `oc_revision`):** Deduplicate per-outlier predictions in ordinary K-fold `run_one_class_cv` (`contamination.py:679-686, 765-801`); fix multiclass leaderboard AUC duplicate-`fr` collapse (`search.py:7688-7697`) + `simca.novelty_tradeoff_auc` `>1.0` anchor (`simca.py:1291-1315`); replace hardcoded `n_class < 20` (`simca.py:425`) with surviving null `1/(m+1) < alpha`; cap `PCASIMCA` at `min(n_samples - 2, n_features - 1)` (R076) and switch `_fisher_stat` (+ template copy) to `chi2.logsf`; add `baseline_params` to OC validation `cache_key`; align one-class autoscale fitting between search (inliers) and validation/Tab 7 (`contamination.py:1234`, `gui:42521`).
- **`DASP-10` [P1] Model-specific correctness:** Fix `get_model_grids` SVR/SVM overwrite (`models.py:1363, 1791`, R067), stop `'SVR'` enabling `'SVM'` (`L1790`), add `'SVM'` to `MODELS_WITH_FEATURE_IMPORTANCE`, fix `build_model` CatBoost `bagging_temperature`/duplicate kwargs; fix `NeuralBoostedClassifier` MRO `(ClassifierMixin, BaseEstimator)` (`neural_boosted.py:416`), `init_score_` prior in `predict_proba` (R068), and Huber gradient; fix `run_search:3299` XGBoost classification label encoding; fix `ga_pls`/`ga_preprocessing` classification fitness (R070) & `exhaustive_search` polyorder/17× raw/snv duplicates; replace global `np.random.seed()` calls with local RNGs.
- **`DASP-11` [P1] NSGA-II scientific reproducibility:** One shared estimator/pipeline builder in `nsga2_search.py` used by fitness, `decode_solution` (R023), and all 5 post-hoc metric helpers (fixes `StandardScaler`, `'SVM'`, active genes); fix `_compute_top_variables` 4-arg call (`L3647`); index `problem.model_types` in `SmartMutation`; seed RNGs; fix `nsga2_best` (`L4316-4363`).
- **`DASP-12` [P1] Chemometrics validation sub-PRs (synthetic known-signal benchmarks):** (a) In-fold `y`-supervised `OSC`/`DOSC`/`GLSW` (coordinate with F3; keep unsupervised `SNV`/`SG`/`MSC`/`autoscale` as-is); (b) `GLSW(method='residual')` & `ContaminantOPLSDA` `PLSRegression(scale=False)` + S-plot `Cov`/`Corr` + vectorized `MSC` (fixes NumPy 2 `np.RankWarning`); (c) synthetic two-direction test + normalized `physical_match._primary_blur_better` + `estimate_noise` short-block/centering + `equalization.choose_common_grid` overshoot + `transfer_evaluation` `tsr_bias` `n=1` + F2 acceptance rerun; (d) deduplicate UVE cores, scale noise `1e-10 * std(X)` & `|mean(b)|/std(b)`, fix CARS weight inversion (selection stays on calibration set); (e) `outlier_detection` remove duplicate Mahalanobis vote (keep F-based T²!), Jackson-Mudholkar Q, `NaN` `y` fix, and latent-space `diagnostics.compute_leverage` for `p >= n` (R092).

### Wave D — Performance, Consolidation & GUI Decomposition

- **`DASP-13` [P2] Hot-path performance wins (exact numerical parity tests required):** `O(R)` cumulative `booster_staged_predict` (`cv_utils.py:1198`); single-pass Bayesian classification CV (keep 2 passes for `SVC`) + LRU `preprocessing_cache`; `search.py` list-accumulate + `logger.debug` + hoisted varsel caches; incremental Gram-Schmidt SPA; low-rank EPO/DOSC + factored `nspfce` + vectorized CT loops + single bootstrap in `analyze_multiple_contaminants`; cached NSGA-II preprocessing & single inner-OOF in `cross_validate_ensembles`; PyInstaller spec cleanup + fast Excel/CSV/OPUS I/O.
- **`DASP-14` [P2] Cross-engine parity suite, pipeline deduplication & dead-code removal:** Build cross-engine numerical parity tests first, then consolidate `SCALE_SENSITIVE_MODELS` / PLS-DA / `class_weight` / binary-GA core / `io.py` split, delete approved dead files, and trim `docs/PROJECT_STATUS.md` < 40 KB.
- **`DASP-15` [P2] Phased decomposition of `spectral_predict_gui_optimized.py` (65K lines):** Keep it as a backward-compatible facade preserving all 39 test files; extract `gui/{theme,tooltips,widgets,task_runner}.py` (`ScrollableTabFrame` + `BackgroundTaskRunner` + lazy Tab 2 + fast Tab 6 sort), move non-Tk services to `src/spectral_predict/`, extract tabs as mixins, then introduce typed `AppState` slices.
