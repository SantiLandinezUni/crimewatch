<!--
Draft v1, Hamza, 18 Nov 2026.
Report Section 9 "Contribution table" (0.5 pages, docs/report_outline.md).
Built from `git log --all` on 18 Nov (91 commits, 3-18 Nov) plus the ownership list in CLAUDE.md.
Author names were merged across aliases: SantiLandinezUni/SantiLandinez06, Massimo Vitale/MassimoVitale,
Fmendez18/fmendez.
EVERYONE: check your own row and correct it before submission. The course guidelines say the
professor may adjust individual grades using this table, so it must be accurate, not generous.
-->

# 9. Contribution table

| Member | What they built | Key files | Status |
|---|---|---|---|
| **Santiago Landínez** | Repository skeleton and shared conventions; the whole data pipeline (frame extraction with ffmpeg, ResNet-18 feature caching, metadata, dev subset, team packaging); SLURM jobs and cluster documentation for the IE cluster; the I3D feature download and crop averaging; the Streamlit operator dashboard and its screenshots; report drafts for the data pipeline and the prototype | `frames.py`, `features.py`, `config.py`, `utils.py`, `share.py`, `app/`, `scripts/`, `README.md`, `docs/section_data_pipeline.md`, `docs/section_prototype.md` | Merged |
| **Carla Palmes** | Face blurring with YuNet and a strict whole-frame fallback, bundled with its licence; the shared colour-blind-safe plot style and all report figure helpers; the full exploratory data analysis — class balance, train/test shift, crime event durations, crime coverage, lighting and image quality, the shortcut check and t-SNE; the Data section of the report; error-analysis helpers and a first run of notebook 06 | `privacy.py`, `viz.py`, `eda.py`, `errors.py`, `notebooks/01_eda.ipynb`, `notebooks/06_error_analysis.ipynb`, `docs/data_section.md` | EDA and privacy merged; **error analysis pending on `carla/error-analysis`** |
| **Massimo Vitale** | The PyTorch datasets used by every model (FrameDataset, ClipDataset, FeatureSequenceDataset) with tests; the frame-level CNN (ResNet-18 and EfficientNet-B0) with the CNNScorer wrapper and frame aggregation; two-stage fine-tuning in `train_cnn.py` with validation-only model choices and a single test evaluation; the trained results and two ablations; the 14-class task | `datasets.py`, `models/cnn.py`, `train_cnn.py`, `results/cnn_*` | Merged; 14-class trained (macro-F1 0.209, AUC 0.897), PR from `massimo/multiclass` pending |
| **Federico Mendez** | The evaluation module every result in this report passes through: threshold rules chosen on validation, bootstrap AUC confidence intervals, frame-level AUC against the temporal annotations, `save_results` and the comparison table builder. Stratified train/validation/test splits from the official UCF-Crime lists, with leakage checks. The frozen-feature baseline | `metrics.py`, `splits.py`, baseline | Merged; baseline run pending |
| **Sofia Paparo** | Temporal models: CNN-LSTM over cached features, R(2+1)D-18 and a Transformer encoder, plus training. The Transformer encoder was selected on validation and reaches test ROC-AUC 0.925 [0.891, 0.955] | `models/temporal.py`, `train_temporal.py` | Trained; results on `sofia/temporal`, merge pending |
| **Hamza Almadi** | Report structure and page budget; the business case with sourced market figures; the Responsible AI section (EU AI Act, GDPR and Spanish CCTV rules, dataset bias, risks); the results summary and comparison table; the slides outline with timings and presenters; Q&A preparation for the whole team; the AI-use declaration template | `docs/report_outline.md`, `docs/business_case.md`, `docs/responsible_ai.md`, `docs/qa_business.md`, `docs/qa_prep.md`, `docs/slides_outline.md`, `docs/ai_use_declaration.md`, `results/summary.md` | Merged / pushed |

## Note on how this was compiled

Taken from `git log --all` on 18 November: 91 commits between 3 and 18 November, across
20 pull requests. Author names were merged where the same person committed under more
than one GitHub identity.

**Commit counts are not in this table on purpose.** They would misrepresent the work.
Federico's two commits delivered the entire evaluation module that every number in this
report runs through; Carla's twenty-seven include many small edits to notebook wording.
The table records what each person built, which is what the work actually was.

An earlier draft of this table credited the frozen-feature baseline to Massimo. It is
Federico's. Corrected 19 November on his own correction, which is the reason every member
is asked to check their own row.

## For the team to confirm

- [ ] Each member reads their own row and corrects anything wrong or missing.
- [ ] Sofia: if `sofia/temporal` merges before submission, move her row to "Merged" and
      add the results. If it does not, the row stays as it is — accurate about what was
      written and what was not finished.
- [ ] Carla: same for `carla/error-analysis`.
- [ ] Add anything done outside git — cluster runs, debugging sessions, review work —
      that the commit history does not show.
