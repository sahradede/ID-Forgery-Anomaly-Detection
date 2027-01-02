# Decision log

## 2026-10-28: Decisions after data exploration
- The official SIDTD split will not be used:
  - train and test share 252 source documents (leakage),
  - most CSV rows point to files missing from templates.zip (1,700 of 2,511 train rows).
  The split will be rebuilt grouped by source document.
- SIDTD forgery types: Inpaint_and_Rewrite 1,077, Crop_and_Replace 145. Unseen-attack experiment: the supervised model is trained on inpainting and tested on Crop & Replace.
- Crop & Replace results will be pooled across templates because each template has few samples.
- SIDTD forged-region boxes will be built by combining field boxes from the genuine-document JSON with the field name in the forgery JSON.
- FantasyID provides altered-field boxes (region_provenance = altered). It will be used for the cross-dataset test and the Turkish-template experiment; the Turkish split will be grouped by card.

## 2026-10-28: Source-grouped split
- SIDTD split rebuilt with `src/data/splits.py` (seed 42): 70/10/20 source documents per document type, stratified by document type. A source document and all forgeries derived from it are always in the same split.
- 76 Crop & Replace forgeries take a field from a second source document that lies in another split. They were kept, with a planned with/without sensitivity check.

## 2026-10-28: Linked-source grouping (supersedes the previous entry)
- 30 of the 32 Crop & Replace forgeries in the test split had their second source in another split, so a with/without sensitivity check would leave almost no test samples.
- The split now groups documents linked by a forgery (source and second source, union-find) and assigns whole groups to splits. No forgery has a source in another split; `check_split` enforces this. Result: 701/101/198 genuine documents; 107/8/30 Crop & Replace forgeries in train/val/test.
- `.gitignore` now ignores only the root `/data/` and `/results/` folders; the previous `data/` pattern also ignored `src/data/`.

## 2026-10-28: FantasyID card-grouped folds
- The file stem identifies a physical card: the same stem is used for the three capture devices and for every manipulation of that card.
- The official FantasyID split leaks at card level: e.g. turkiye-008_03 is a genuine training card and also a digital_3 test attack.
- `src/data/splits_fantasyid.py` assigns cards with genuine images to 5 folds per template (seed 42). Cards that only appear as attacks get fold -1 and are added to every test fold.
- The Turkish-template experiment uses 5-fold cross-validation (25 genuine cards) and reports mean and standard deviation.

## 2026-10-28: JPEG-quality shortcut in SIDTD
- Genuine SIDTD templates are stored at JPEG quality 92 (4:4:4 chroma), forged ones at quality 75 (4:2:0, the Pillow default). Image sizes are identical.
- A supervised EfficientNet-B0 reached test AUROC 1.000 on unseen Crop & Replace forgeries when trained on inpainting only, which this compression difference can explain.
- `src/data/normalize_jpeg.py` re-encodes every template at quality 75, 4:2:0 into `data/sidtd_q75`. Forged images barely change; genuine images get the same compression. All SIDTD experiments use this copy by default (`jpeg_q75=True`); `--raw-jpeg` reproduces the original setting.
- Without the shortcut, test AUROC on unseen Crop & Replace drops to 0.677 after 10 epochs.

## 2026-10-29: Baseline training length
- After 10 epochs the supervised baseline had not converged (validation AUROC still rising). The reference baseline is trained for 30 epochs, keeping the checkpoint with the best validation AUROC.
- `--resume` continues an interrupted run from `last.pt` (model, optimizer, epoch, best validation AUROC).

## 2026-10-29: PatchCore implementation
- PatchCore is implemented in `src/models/patchcore.py` following Roth et al. (2022): WideResNet-50 layer2 + layer3 features with 3x3 averaging, greedy coreset (10%), nearest-neighbour distance, image score = maximum patch score. These match the anomalib 2.7 defaults.
- The anomalib Folder/Engine pipeline is not used: it reads folders while our splits are CSV files, and its default validation split is taken from the test set (`val_split_mode=FROM_TEST`). The in-house version uses the same splits, transforms and metrics as the supervised baseline.
- One memory bank per document type. Scores are z-normalized with the validation genuine documents of the same type and pooled across types, because each type has only about three Crop & Replace test forgeries.

## 2026-10-30: Field-aware PatchCore
- Plain PatchCore on esp_id: test AUROC 0.54. Diagnostics: the anomaly-map peak lies inside the forged field for only 7% of forgeries; peaks sit on the signature and the face, which vary between genuine documents.
- Diagnostic only (normalized with test genuine documents, forged field known): comparing each forged field with the same field of genuine documents gives AUROC 0.97, against 0.56 for the plain image score and 0.64 with face, photo and signature masked.
- New model `src/models/field_patchcore.py`: one memory bank of all genuine training patches per document type, fixed field boxes (union of training annotations), per-field z-normalization with leave-one-document-out training statistics, document score = maximum field z-score. The arg-max field is the predicted forged field (field hit rate).

## 2026-10-30: Field-aware PatchCore uses all fields
- All templates, all fields: AUROC 0.853 (inpainting) and 0.743 (Crop & Replace). Excluding face, photo and signature: 0.858 and 0.728. The difference is within noise.
- All fields are kept: simpler, and excluding fields would miss forgeries of those fields. The per-field z-normalization already compensates for fields that vary between genuine documents.
- Week 3 gate passed: the one-class model is clearly above chance and, on unseen Crop & Replace forgeries, above the supervised baseline (0.613 when trained on inpainting only). A paired bootstrap tests whether the difference is significant.

## 2026-11-27: Product v0 (web demo)
- `src/models/export_field_patchcore.py` fits field-aware PatchCore for one document type and saves an artifact (memory bank in float16, field boxes, per-field statistics, threshold). Only `esp_id` for now (best per-type AUROC, 0.924).
- The product uses a per-type threshold (validation genuine documents, BPCER 5%) instead of the pooled experiment threshold. For esp_id it is 1.908. It rests on 10 validation documents, so it is noisy: on the esp_id test set it rejects 5 of 20 genuine documents (BPCER 25%) and misses 2 of 27 forgeries.
- `src/inference/predictor.py` re-encodes every input as JPEG quality 75 (4:2:0), like the training data, so that compression differences cannot look like forgeries. Scoring every esp_id test image through the predictor gives the same AUROC as the experiment script (0.924); the predicted field matches the forged field for 67% of forgeries.
- The heatmap shades each field by its z-score instead of showing raw patch distances: raw distances peak on the face and signature of every document, while the z-scores are what the decision uses.
- `app/main.py` (FastAPI) serves `/api/doc-types`, `/api/predict` and a plain web page (`app/static/index.html`). v0 expects a flat, cropped image and a user-selected document type; perspective correction and type detection are left to the iOS app.

## 2026-11-27: Methodology review
A review of the experiments so far found seven points that must be handled before results are final:
1. **Test-set reuse.** The field-aware design came from diagnostics on esp_id test images, and the all-fields choice was made on SIDTD test results. From now on every setting is chosen on validation data only. The method is frozen as it is now (field-aware PatchCore, all fields, WideResNet-50 layer2+layer3, 256x384) and evaluated on data not looked at yet: SIDTD smartphone clips and FantasyID. The SIDTD template numbers are reported with this caveat.
2. **Smartphone captures not tested yet.** All results are on flat, aligned SIDTD templates; field boxes depend on that alignment. The smartphone clip and FantasyID tests are required before claiming results for captured documents.
3. **Bootstrap unit.** Several forgeries come from one source document, so images are not independent. `src/evaluation/bootstrap.py` now resamples source-document groups by default. Result: the main comparison (field-aware PatchCore minus E2 on unseen Crop & Replace) is +0.130 with a 95% group interval of [-0.011, +0.258], which includes zero. It is reported as a trend, not a significant difference.
4. **Single seed.** The supervised baselines were trained once. They will be retrained with 3-5 seeds and reported as mean and standard deviation.
5. **Possible residual JPEG shortcut.** In `data/sidtd_q75` genuine images are compressed at quality 75 once and forged images twice. `src/experiments/jpeg_control.py` trains the baseline to separate single from double compression of the same genuine documents. If its test AUROC is clearly above 0.5, genuine images will be re-encoded a second time so that both classes share the same compression history, and the experiments will be rerun.
6. **Unequal information.** The field-aware model uses the template field layout; the supervised baseline does not. This is stated as part of the method; a supervised model on field crops may be added as a control.
7. **Product threshold.** The per-type threshold rests on 10 validation documents (esp_id test BPCER 25%). It will be set with cross-validation over the training documents.

## 2026-11-27: Residual JPEG shortcut confirmed and removed
- Control experiment (`src/experiments/jpeg_control.py`, seed 42, 30 epochs): the supervised baseline separated single- from double-compressed copies of the same genuine documents with test AUROC 0.647 (95% group interval [0.612, 0.688]; 198 documents). Training loss barely fell, so the cue is weak, but the interval excludes 0.5: compression history is still a usable shortcut in `data/sidtd_q75`.
- Following the rule set in the methodology review, genuine images are now re-encoded a second time. `data/sidtd_q75x2` holds genuine images compressed at quality 75 twice and forged images copied from `data/sidtd_q75` (already compressed at 75 twice). Both classes now have the same compression history; the only difference is the forgery.
- `sidtd_dataset(..., jpeg="equal")` reads this copy by default (`"q75"` and `"raw"` reproduce earlier results). The product predictor compresses inputs twice at quality 75 to match the training images.
- Every SIDTD experiment is rerun on the equalized copy with `scripts/rerun_equal.sh`: supervised baselines E1 and E2 with seeds 42, 43, 44, field-aware PatchCore (all fields), the esp_id product artifact, and a group bootstrap against every baseline seed (`src/evaluation/summarize_rerun.py`). Results before this date (`*_q75` folders) used the single-compression copy.
- Check on esp_id: field-aware PatchCore gives test AUROC 0.930 on the equalized copy against 0.924 before, so the one-class model was not relying on the compression difference.

## 2026-11-29: Reference results on the equalized images
- `scripts/rerun_equal.sh` finished: baselines E1 and E2 with three seeds, field-aware PatchCore and the esp_id product artifact (threshold 1.915) on `data/sidtd_q75x2`. These are the reference SIDTD numbers; earlier numbers are superseded (see `docs/results.md`).
- Main SIDTD claim, restated: on Crop & Replace the field-aware one-class model is ahead of every supervised seed, but the difference is significant for only one of six seed comparisons. It is reported as a consistent trend.
- E1 (trained with Crop & Replace) is not better than E2 on Crop & Replace, so on SIDTD the advantage cannot be attributed to the forgery type being unseen. The unseen-attack hypothesis is tested on FantasyID (different attacks in training and test).
- Earlier statements that the advantage is "significant" (presentation, progress report, competition application) must be corrected to "a consistent trend".
- Next, with the method frozen: SIDTD smartphone clips and FantasyID (cross-dataset and Turkish template). No setting will be chosen from those test results.

## 2026-11-29: FantasyID protocol (written before any full-data FantasyID result)
Smoke tests on a 14-card subset of two templates only checked that the code runs; their numbers were not used for any choice below.
**Data findings**
- FantasyID has the same kind of JPEG shortcut as SIDTD: genuine captures and digital_3 attacks are stored at high quality (luminance table sums 369 or 463), digital_1, digital_2, facedancer and textdiffuser attacks at quality 75 (Pillow default). `src/data/normalize_jpeg_fantasyid.py` writes `data/fantasyid_eq`, where every image ends with exactly three quality-75 compressions (images already at 75: two more, others: three). Remaining difference: digital_3 has one extra high-quality save.
- After equalization, facedancer and textdiffuser images are identical to their genuine capture outside the altered fields (mean absolute difference 0.00-0.01 grey levels), but digital_1 and digital_2 still differ by about 0.6 grey levels everywhere: their generation pipeline left a global fingerprint. `src/experiments/fantasyid_fingerprint_control.py` tests whether a supervised model can learn it (forgery removed by copying the genuine pixels back into the altered fields).
- The official split leaks at card level (digital_3 attacks are made from training cards) and has genuine test images only for three templates (chinese2, netherland, singapore). The card-grouped 5-fold protocol is used instead (`src/data/fantasyid_protocol.py`); cards that only appear as attacks get an evaluation fold round-robin per template.

**Protocol**
- Field-aware PatchCore, frozen as on SIDTD (WideResNet-50 layer2+layer3, 256x384, full memory bank, union field boxes, per-field z-score, document score = maximum). One model per template and fold, fitted on genuine captures of the other four folds. Statistics leave-one-card-out (a card's three captures are excluded together). Field boxes from the per-image annotations, normalized by image size. Threshold from the leave-one-card-out training scores at BPCER 5%.
- Supervised baseline: EfficientNet-B0 with the SIDTD settings (30 epochs, seed 42 + fold), trained on genuine captures plus digital_1/2 of three folds, validated on the next fold (same classes), tested on the held-out fold.
- Metrics per attack type (genuine captures of the templates that attack occurs in, plus that attack): pooled out-of-fold AUROC, per-fold mean and standard deviation, and a paired bootstrap of the difference that resamples cards. A difference counts as significant only if its 95% interval excludes zero; all five attack types are reported whatever the outcome.

**Hypotheses**
- H1: on unseen attacks (digital_3, textdiffuser) field-aware PatchCore has a higher AUROC than the supervised baseline.
- H2: on seen attacks (digital_1, digital_2) the supervised baseline is better.
- Facedancer is a face swap of the same kind as in digital_2 on card designs without training attacks; it tests the supervised model on a new design.

**Decision rule for the fingerprint control** (fold 0, 30 epochs): if test AUROC is below 0.60 and its 95% interval includes 0.5, the supervised comparison is run as above. Otherwise the supervised model is trained and validated on "transplanted" digital_1/2 attacks (the genuine capture with only the altered fields, plus a 3% margin, taken from the attack), so that it cannot use the fingerprint; this is recorded before stage 2 is run.

## 2026-11-30: FantasyID fingerprint control result, supervised training on transplanted attacks
- Fingerprint control (fold 0, 30 epochs): test AUROC 0.579, 95% card-bootstrap interval [0.543, 0.617]. It is below 0.60 but the interval excludes 0.5, so the pre-registered condition for using the original digital_1/2 files is not met.
- As decided on 2026-11-29, the supervised baseline is trained and validated on transplanted attacks: the genuine capture of the same card and device, with only the altered fields (plus a 3% margin) copied from the attack. `src/models/baseline_fantasyid.py --train-attacks transplanted` (default). Attacks without a genuine capture of the same card and device, or whose capture has a different image size, are left out of training and validation. Only three images are affected: the digital_2 attacks of card chinese-001_03 (all three devices) are a few pixels larger or smaller than their genuine capture. In the fingerprint control these three were training images (fold 3), so their copy-back was misaligned by a few pixels; with 3 of 1,071 training images and no test image affected, the control result stands. Test images are always the original files of every attack type, so both models are evaluated on the same images.
- Consequence to keep in mind: at test time digital_1/2 still carry the fingerprint, but the model never had it available during training, so it cannot have learned it. Transplanting can leave a faint edge at the box border; this is a property of the training images only.
- Stage 1 field-aware results were looked at before this entry; they do not affect the supervised setup, which was fixed on 2026-11-29 apart from this pre-registered switch.

## 2026-11-30: E4, SIDTD smartphone frames: design before any frame is scored
**Capture confound.** In SIDTD the genuine videos are the MIDV-2020 videos (filmed by the MIDV-2020 authors around 2020, iPhone XR and Samsung S10), while the 191 forged videos were printed by the SIDTD authors on an HP Color LaserJet E65050, laminated, and filmed by CVC staff on many different phones. Printer, lamination, phones, people and year all differ between the classes. The file names already show it: forged frames in `clips_cropped` are about five times larger than genuine frames (mean 1.48 MB against 0.28 MB), and genuine frames are named `_template` while forged frames are named `_dewarped`. A detector can therefore separate the two classes by capture pipeline alone; the near-perfect video-task results reported for SIDTD may reflect this. E4 as planned ("genuine clips against forged clips") does not measure forgery detection under real capture.

**Leakage.** The genuine videos show the same 1,000 documents as the genuine templates, so only videos of documents in the test part of the grouped split are used (198 genuine, 31 forged videos: 24 inpainting, 7 Crop & Replace).

**Frames.** Chosen from file names only (`src/data/sidtd_clips_select.py`): 10 frames per video, evenly spaced over its frame numbers (one forged video has 9): 1,980 genuine and 309 forged frames, fetched by range requests (`src/data/sidtd_clips_remote.py`, about 1 GB) instead of the 28.5 GB archive. Frame list: `splits/sidtd_clips_test.csv`.

**Model.** The frozen field-aware PatchCore of the SIDTD reference results, unchanged: per document type, memory bank and field statistics from the genuine training templates in `data/sidtd_q75x2`, threshold at BPCER 5% on the validation genuine templates. Each frame is compressed twice at quality 75 before scoring, as in the product. Nothing is tuned on frames.

**E4a (main): genuine documents under smartphone capture.** BPCER of genuine frames at the template threshold, per frame and per video (a video counts as rejected when the median score of its frames exceeds the threshold), with 95% intervals from a bootstrap over videos. Compared with the BPCER on the genuine test templates. This measures whether genuine documents filmed with a phone are wrongly rejected, and is free of the confound.

**E4b (secondary, confound-checked): forged against genuine frames.** AUROC and field hit rate, bootstrap over source groups. Control: the same AUROC computed only on fields that were not altered (z-scores of unaltered fields of forged frames against all field z-scores of genuine frames, per document type). If the control AUROC is at least 0.60 and its interval excludes 0.5, unaltered fields alone separate the classes, and the E4b AUROC is reported as dominated by the capture difference, not as forgery detection. Field hit rate is reported in any case.
- Addendum, from the fetched files before scoring: genuine frames are JPEG quality 95 (Pillow's standard tables, 4:2:0, the same for all 1,980), forged frames are PNG with a `.jpg` name. Both have exactly the template geometry (dewarped to the template size), so the template field boxes apply unchanged. Forged frames are encoded once at quality 95, 4:2:0 before the usual two quality-75 compressions, so both classes share the same compression history. The unaltered-field control is also computed on the test templates, as the value expected without a capture difference.

## 2026-11-30: E4c, the model fitted on genuine smartphone frames (before any E4c score)
- Reason: in E4 the template-fitted model rejected every genuine frame, so the reference set has to come from the capture conditions the model is used on. E4c tests this on SIDTD, as the product would do it.
- Reference frames (`python -m src.data.sidtd_clips_select --reference`, file names only): genuine videos of the training documents (701) and validation documents (101), two interior frames per video at 1/3 and 2/3 of its frames (1,402 and 202 frames, `splits/sidtd_clips_reference.csv`). Two frames, not ten, keep the full memory bank at about 140 images per document type, twice the number of training templates; consecutive frames add little new.
- Method otherwise frozen (`src/experiments/sidtd_clips_e4c.py`): per document type, memory bank and field statistics from the training frames, statistics leave-one-video-out, union field boxes of the training documents, threshold at BPCER 5% on the validation frames. Same test frames, compression handling and metrics as E4.
- E4c-a (main): BPCER of the genuine test frames, per frame and per video; a value close to 5% means the method works under phone capture when its reference set is captured the same way.
- E4c-b: forged against genuine frames with the same unaltered-field control and rule as E4b. The genuine reference and test frames are MIDV-2020 captures and the forged frames CVC captures, so a confound is expected here; if the rule flags it, the E4c-b AUROC is reported as dominated by the capture difference and only the field hit rate is discussed.

## 2026-11-30: FantasyID supervised baseline with seeds 43 and 44
- The FantasyID comparison used one supervised seed (42 + fold). To match the SIDTD reference results, the baseline is trained again with seeds 43 and 44, nothing else changed (`scripts/run_fantasyid_seeds.sh`). All three seeds are reported; no seed is selected.

## 2026-12-02: Hybrid model on FantasyID (before any hybrid score)
- Motivation from the FantasyID results: the supervised model is near-perfect on the attacks it was trained on and at chance on new ones; field-aware PatchCore is weaker on known attacks but clearly above chance on new ones, and at its 5% BPCER threshold most forgeries still pass (APCER 77-92% on the Turkish template).
- Rule, fixed here (`src/models/hybrid_fantasyid.py`): each model's score is standardized against genuine documents only (supervised: logits of the genuine captures of its validation fold; field-aware: the leave-one-card-out training scores of its template and fold model), and the hybrid score is the larger of the two. A document is suspicious when either model finds it unusual for a genuine document. No weights are fitted and no attack image is used to build or threshold the hybrid. Threshold: BPCER 5% of the hybrid score on the genuine captures of the validation fold.
- Inputs: the existing out-of-fold models. The supervised checkpoints score their validation-fold genuine captures and their test fold again as logits (`src/models/baseline_fantasyid_logits.py`, no training). Field-aware PatchCore is run again with the frozen settings to save its leave-one-card-out training scores (`--name equal_loo`); its test scores must equal the earlier run.
- Reported for every attack type and all three supervised seeds: AUROC of the three scores; APCER and BPCER at their thresholds; paired card-bootstrap differences of the hybrid against each single model.
- Hypothesis H3: on every attack type the hybrid's AUROC is significantly higher than that of the weaker single model, and on the unseen attacks (digital_3, textdiffuser) its APCER at BPCER 5% is lower than the supervised model's. Whether it also matches the better single model is reported, not assumed: taking the maximum of two scores can cost some AUROC where one model is near-perfect.

## 2026-12-02: One-class baselines without fields: plain PatchCore and PaDiM (before any score)
- Question: is the advantage of field-aware PatchCore due to its field-wise scoring, or would any one-class model do as well? Two baselines without field information, both fitted on genuine documents only:
  - plain PatchCore: the same memory bank as field-aware PatchCore, document score = largest patch distance in the whole image. On FantasyID it is saved by the same run as the hybrid inputs (`plain_score`, own leave-one-card-out threshold). It was tried only on esp_id at the start of the project and never on the other SIDTD types or on FantasyID.
  - PaDiM (`src/models/padim.py`): the same features (to compare methods, not backbones), 100 channels chosen at random with a fixed seed, a Gaussian per position (covariance + 0.01 I), score = largest Mahalanobis distance. SIDTD: per document type, threshold on validation genuine templates; FantasyID: per template and fold, threshold on leave-one-card-out training scores. Settings are PaDiM's published defaults; none is tuned.
- Reported on every SIDTD forgery type and FantasyID attack type with card or source-group bootstrap intervals, next to field-aware PatchCore. On FantasyID this is a clean ablation, since the field-aware design was frozen before FantasyID was used; on SIDTD the field-aware design was developed while looking at SIDTD test results (see 2026-11-27), so the SIDTD comparison favours it and is reported with that caveat.

## 2026-12-02: Scope before the iOS app
- **Product model:** the product uses field-aware PatchCore fitted on genuine phone frames, exactly as evaluated in E4c (`python -m src.models.export_field_patchcore --reference phone`, artifacts in `results/artifacts/field_patchcore_phone`), because the template-fitted model rejects every genuine phone capture (E4). The predictor and the web demo use these artifacts when they exist (`FORGERY_ARTIFACTS=templates` selects the old ones). Input must be the document cropped and rectified to the template geometry; on the phone this is done by document detection before scoring. Exported for esp_id first (about 0.7 GB per document type with the full memory bank).
- **E5 (SIDTD-trained models tested on FantasyID) is dropped.** A one-class model needs genuine documents of the same design, so it cannot be transferred to unseen card designs at all, and a supervised SIDTD model tested on FantasyID mixes a design shift, a capture shift and an attack shift, so its result would not answer a question of this project. Generalization to new attacks is already tested within FantasyID (H1), to a new design for the supervised model by facedancer, and to phone capture by E4/E4c.
- **Week-8 ablations are limited to plain PatchCore (fields removed) and PaDiM** (2026-12-02 entry). Resolution, layer and coreset variants are not run: they would be chosen on test data already used, and the field-wise scoring is the design choice the project's claim rests on.

## 2026-12-03: Wording for the FantasyID `turkiye` template
- The `turkiye` template is a fantasy card ("Anadolu Cumhuriyeti Kimlik Kartı", Turkish field labels, crescent and star), not the Turkish national ID card (TC kimlik kartı): FantasyID mimics real IDs without using real document designs. Reports, slides and texts call it a Turkish-language fantasy template and make no claim about the real Turkish ID card. E6 ("Results on a Turkish ID design" in `docs/plan.md`) is read in this sense.

## 2026-12-15: Fixes after an independent review
- **Fingerprint control did not rerun cleanly.** The recorded result (2026-11-30, AUROC 0.579) was produced before the copy-back was moved into `paste_altered_fields`, which now refuses the three size-mismatched digital_2 attacks of chinese-001_03 (three training images); a clean rerun stopped with `ValueError`. Both the control and the supervised baseline now use one shared check (`same_size_as_genuine` in `src/data/fantasyid_protocol.py`) and leave these three attacks out. The control is rerun into `results/fantasyid/fingerprint_control_v2`; the earlier result is kept and both are reported. The decision rule is applied to the rerun as well; the supervised setup (transplanted attacks) stays as it is either way, since it removes the fingerprint whatever the control shows.
- **Field hit rate wording** corrected in `docs/results.md` (counted over all forged images, not detected ones); the rate among detected images and the joint rate are added.
- **Summary files carry the seed** (`summary_equal_transplanted_s<seed>.json`); the older file without a seed was a copy of seed 43 and is not used.

## 2026-12-15: Resolution experiment on FantasyID (before any score at the new resolution)
- Motivation: at 256x384 the text fields (names, dates) span only a few feature-map cells, so a changed value may be averaged away. A higher input resolution may help; it is tested without touching the unseen attacks for the choice.
- Run: field-aware PatchCore exactly as frozen, only the input size changed to 384x576 (feature map 48x72 instead of 32x48): `bash scripts/run_resolution.sh` (`src/models/field_patchcore_fantasyid.py --size 384 576 --name equal_384x576`). 512x768 is not run: the stored features of the largest templates would need about 11 GB of memory.
- Selection rule (`src/evaluation/resolution_selection.py`): 384x576 replaces 256x384 only if its mean pooled out-of-fold AUROC over the seen attacks digital_1 and digital_2 is at least 0.01 higher. These are the attack types a developer has examples of; the unseen attacks (digital_3, textdiffuser) and facedancer are not used for the choice and are reported for both resolutions whatever is selected. The selection uses the test folds' digital_1/2 images, so after a switch the digital_1/2 numbers are development numbers, while the unseen-attack numbers remain a held-out test.
- If 384x576 is selected, the hybrid and the ablations are rerun at that resolution with the same rules; otherwise nothing changes.

## 2026-12-16: After the resolution experiment
- 384x576 was selected by the rule above (seen-attack mean AUROC 0.750 → 0.871). The FantasyID field-aware, hybrid and ablation results are reported at 384x576 from here on; the 256x384 results stay in `docs/results.md` next to them.
- The hybrid, plain PatchCore and the operating points were rerun from saved scores; PaDiM is rerun at 384x576 with the same channel subset (seed 0) and regularization.
- SIDTD stays at 256x384: the rule was written for FantasyID only, and SIDTD has no attack split that could select a resolution without touching its test set.
- The demo artifacts (`results/artifacts/field_patchcore_phone`) stay at 256x384 for now. They are re-exported at 384x576 together with the planned threshold calibration on genuine cards outside the memory bank, so that the demo changes once and the thresholds are set by the new rule.

## 2026-12-16: Threshold calibration on genuine cards outside the model (before any score under the new rule)
- Problem: at the current thresholds, 11.7% (256x384) and 12.6% (384x576) of the genuine test captures on the ten digital-attack templates are rejected, against a 5% target. The field-aware threshold comes from leave-one-card-out training scores, which do not behave fully like new cards; the supervised and hybrid thresholds come from the validation-fold genuine captures, which the supervised model was selected on.
- Rule (cross-fitted calibration): the threshold of the model for evaluation fold f is set at BPCER 5% (`threshold_for_bpcer`) on the genuine test captures of the other four evaluation folds, each scored by the model of its own fold, which never saw those cards. No image of fold f and no attack is used for the threshold of fold f. Field-aware PatchCore: per template, as before (genuine captures of the same template in the other folds). Supervised and hybrid: pooled over the templates, as before (one threshold per fold model and seed).
- Computed from the saved scores at 384x576 (`results/fantasyid/hybrid_equal_384x576/scores_s<seed>.csv`, seeds 42, 43, 44), no model is rerun: `python -m src.evaluation.threshold_calibration`.
- Reported for both rules, per attack type and for all three models: BPCER on the genuine captures of the attack's templates, APCER, and counts. The new rule replaces the old one for all three models if the test BPCER pooled over the ten digital-attack templates (field-aware) is closer to 5% than under the old rule; attack scores play no part in this choice. Whatever the outcome, both are reported.
- For the demo, the same idea applies: the exported model's threshold is set on genuine captures it did not see (the held-out evaluation-fold cards of its template).
- Outcome (2026-12-16): the new rule was selected (field-aware BPCER 0.126 → 0.082; `docs/results.md`). The FantasyID demo artifacts are re-exported at 384x576 with their threshold at BPCER 5% on the fold-0 genuine captures (`bash scripts/export_demo_384.sh`). The predictor now takes the input size and the JPEG history from the artifact (three quality-75 steps for FantasyID, two for SIDTD) instead of applying the SIDTD settings to every artifact. The SIDTD phone artifact (`esp_id`) is unchanged.

## 2026-12-16: TruFor under this project's protocol (before any TruFor score)
- Why: the FantasyID paper reports TruFor at AUC 0.999 on the textdiffuser attacks (its Attack-3) and 0.558 on facedancer (Attack-2), with the released weights, no training on FantasyID, on the images as distributed. Our numbers are on equalized JPEG histories and card-grouped folds, so they cannot be compared with the paper directly.
- Run: TruFor exactly as released (code from github.com/grip-unina/TruFor, weights `trufor.pth.tar`, config `trufor_ph3`), full resolution, its image-level integrity score, no tuning. Only change: the attention is computed in chunks of queries to fit in memory, which gives identical outputs (checked: largest difference 0.0 on a test input). `src/baselines/trufor_fantasyid.py`, `bash scripts/run_trufor.sh`.
- Two conditions on all 3,284 images: `equal` (data/fantasyid_eq, the images all our models are evaluated on) and `raw` (the files as distributed, as in the paper).
- Expectations written down now: on `raw`, TruFor's textdiffuser AUROC is close to the paper's (≥ 0.95); if it drops clearly on `equal`, part of its paper score comes from the compression difference between genuine and manipulated files (docs/decisions.md, FantasyID JPEG equalization). Neither outcome changes any of our models.
- Reported (`src/evaluation/trufor_fantasyid_eval.py`): AUROC per attack type for both conditions; on `equal`, paired card-bootstrap differences field-aware − TruFor and hybrid − TruFor; APCER/BPCER at TruFor's 0.5 cut-off and at the cross-fitted threshold of 2026-12-16 (pooled over templates).
- If full-resolution images do not run on the Mac (out of memory), the run stops and the protocol is revisited before any score is looked at.
- Outcome of the timing check (2026-12-16, no score looked at): on the Mac (MPS) one full-resolution image took about 1,400 s, so the 6,568 images would take months. The protocol stays as written (full resolution, released weights, both conditions); only the hardware changes: the run moves to a Kaggle GPU (`scripts/kaggle_trufor.sh`). The equalized images are rebuilt there with the same script and checked byte for byte against the Mac copies (`splits/fantasyid_eq_md5.csv`); the scores of the timing check are discarded.
- Outcome (2026-12-17): run on Kaggle as planned; the expectation of a drop on equalized images was not confirmed (`docs/results.md`). TruFor outperforms the project's models on the text attacks. Any model that combines TruFor with field-aware PatchCore would be a new, separately pre-registered experiment; nothing is changed after seeing these numbers.


## 2026-12-26: Field-aware PatchCore hyperparameters

- SIDTD esp_id (retrospective entry from the completed pilot). On the grouped training split, use five GroupKFold folds, pool out-of-fold scores and rank by recall at the 95th genuine percentile. Break ties by AUROC, then smaller k and m. Refit on genuine training templates and calibrate on genuine validation templates. Compare the locked setting and (1,1) on the existing test split.
- FantasyID (before this run). Run the same 12 settings at 384x576 with JPEG equalization. k = 1, 3, 5, 9 nearest Euclidean distances averaged per patch. m = 1, 3, 5 largest patch scores averaged per field (cap at field size). Keep the maximum standardized field score. Refit field means and SD for each setting with all captures of the query card excluded.
- Single grouped holdout on all 13 templates. Fit the memory and boxes using genuine cards in folds 2–4. Use fold 1 genuine captures per template for the 95th percentile, and select one shared setting on fold 1 digital_1 and digital_2 only. Rank by mean recall over those attacks, then mean AUROC against matching genuine templates, then smaller k and m. Include fold -1 attack-only cards according to their evaluation fold. Freeze the selection and thresholds before scoring fold 0. Report all five attacks separately with corresponding genuine captures. No tuning on digital_3, FaceDancer or TextDiffuser.
- This is a development experiment. The earlier five-fold tests informed earlier design decisions. The single holdout uses less memory data and cannot be compared directly to the old five-fold numbers. Keep demo artifacts unchanged.

### 2026-12-26: Deployment decision after the search

Keep the current demo and the previous five-fold results unchanged. SIDTD esp_id
(k=1, m=5) changed one decision. FantasyID (k=5, m=5) caught 32 more forgeries
overall but missed all 33 FaceDancer captures. The digital templates also had
three extra false alarms. Next, rotate the outer test fold and perform selection
and threshold calibration inside each training partition. Review per-attack
recall, BPCER and field hits before exporting any new configuration.

## 2026-12-26: Rotate the FantasyID holdout

Before running the four remaining folds, keep the 384×576 protocol above.
For outer fold i, validation is (i+1) mod 5 and the remaining three folds
supply genuine memory. One inner validation split per outer fold. Use the same
12 candidates, validation objective, exclusions and tie breaks. Fold 0 is
the completed pilot, so report the remaining four folds separately too.

Cache distances to genuine patches by reference fold, excluding the query
card. Merge only the three permitted banks. Compute layouts, field moments
and cutoffs within each split. Lock k and m per outer fold before evaluating
its held-out scores. Pool all out-of-fold predictions once per image and report
each attack with its matched genuine templates, localization and per-fold
counts. Use the existing paired card bootstrap conditional on fitted models.
Keep the demo fixed. This evaluates a selection procedure on familiar data.

## 2026-12-26: Top-m with the four-fold memory (before any score of this run)

- Why: the rotating search above fits its memory on three genuine folds, because one fold is kept for validation, so its results cannot be compared directly with the reported five-fold results (four-fold memory). On the same images its selected settings are not better than the reported model. This run tests the finding under the reported protocol.
- Candidates: k = 1 with m = 5 and m = 9, against the current k = 1, m = 1. The setting (k = 1, m = 5) ranks first when the five validation folds are averaged, and it beats (1, 1) in each of them. The choice between k = 1 and k = 5 changed with the fold, so the simpler k = 1 is fixed. m = 5 was the upper edge of the earlier grid, so one larger value, m = 9, is added. No further value of k or m will be tried on FantasyID, even if m = 9 is selected at the new edge.
- Run: `bash scripts/run_topm.sh` (`src/experiments/field_topm_fantasyid.py`). Field-aware PatchCore as reported at 384x576; only the field score changes, from the largest patch distance in the box to the mean of the m largest (capped at the number of cells in the box). All three settings come from the same distance maps, and m = 1 must reproduce the reported scores.
- Selection rule (`src/evaluation/topm_selection.py`): the candidate is the m with the higher mean pooled out-of-fold AUROC over digital_1 and digital_2 (smaller m on a tie at three decimals). It replaces m = 1 only if that mean is at least 0.01 higher than for m = 1, the margin already used for the resolution. digital_3, textdiffuser and facedancer are not used for the choice and are reported for every m whatever is selected.
- Reported: AUROC with paired card-bootstrap differences against m = 1, field hit rate, and the forged images caught and genuine images rejected at the cross-fitted thresholds of 2026-12-16. If a new m is selected, the hybrid and its thresholds are recomputed with it by the same rules; otherwise the reported results stay as they are. The demo artifacts are not changed by this run.
- What this can and cannot show: the validation folds of the search contain the same digital_1 and digital_2 captures as this run, so the seen-attack numbers are development numbers. The unseen-attack results of the search (three-fold memory) had already been seen when this rule was written, so they are not a fully untouched test either; they were not used to choose the candidates or the rule.
- Wording: the memory, the field statistics and the thresholds use genuine documents only, but the resolution and m are selected with labelled digital_1 and digital_2 forgeries. The method is therefore described as fitted on genuine documents, with its settings selected on seen forgeries, and not as using no forgeries at all.
- Code check (after this rule was written): the whole path was run on four to ten cards of two templates at 96x144 pixels. m = 1 reproduced the current model exactly. The other numbers of that check are not results and changed nothing above.
- Outcome (2026-12-27): m = 9 was selected (seen-attack mean AUROC 0.871 → 0.887; `docs/results.md`). The FantasyID field-aware and hybrid results are reported with k = 1, m = 9 at 384x576 from here on; the m = 1 results stay in `docs/results.md` next to them. The search on FantasyID is closed. The demo artifacts still use m = 1 until they are re-exported.

## 2026-12-27: Demo cards for the presentation

- Why: many FantasyID forgeries have broken letters and stained faces, so a viewer sees the forgery without the model. A first replacement, simulated cards of an invented country, was dropped the same day because it did not look like an identity document (it is in the git history).
- The demo now uses IDNet (Guan et al., arXiv:2408.01690; Xie et al., IEEE BigData 2024; CC0), a public set of synthetic identity documents. Three types are shown: the Greek and Azerbaijani passports and the Slovak identity card (the same designs as in SIDTD). Portraits and personal details are synthetic, and the forgeries are the ones published with the data, not ours.
- Setup: per type, 160 cards drawn with a fixed seed and split by card into 60 reference, 60 threshold and 40 test cards. Test cards come with three forgeries: one value rewritten in another typeface, all personal details replaced, photo replaced. Model and settings are the reported ones (field-aware PatchCore, 384x576, k = 1, m = 9); nothing was tuned on IDNet.
- File history: genuine cards are PNG and one forgery type is JPEG in IDNet. All images are brought to one JPEG setting (and at most 1400 pixels of width) before use, so that the file format does not give the class away.
- Status: a demo, not a result. The images are flat renderings and not phone captures, IDNet is not part of the pre-registered evaluation, and the gallery shows chosen examples. No number from it enters `docs/results.md` or the thesis unless a separate experiment is registered first.
- Two faults found in the first run with three types and corrected the same day. (1) Fields printed identically on every card ("GRC", "Bratislava") have almost no spread in the leave-one-card-out statistics, so the smallest difference between two files was scored as an anomaly: all 40 rewritten Greek passports were flagged, but the edited field came first in only 3. These fields are now left out. (2) The reduced Azerbaijani scans had a different JPEG history for one forgery type; that type is not used for them. With the first fault corrected, 12 of 28 rewritten Greek passports are flagged. The reported SIDTD and FantasyID results use other field lists and are not touched by this change; the effect of constant fields on them was checked on 2026-12-30 (below).
- The page blurs the portraits of the example cards on the screen (a button shows them; they appear when the answer is a replaced photo). The model always receives the whole image. The rewritten examples were picked by hand among the detected ones, for a typeface close to the printed one.

## 2026-12-30: Constant fields in the reported SIDTD results

- Question: the demo showed that fields printed identically on every card can be scored as anomalies by accident. Do the reported results depend on such fields?
- Check: saved field scores only, no new model run (`src/evaluation/constant_fields.py`; table in `docs/results.md`). A field counts as constant if its annotated text is the same on all genuine documents of the type.
- Outcome: FantasyID has none, so the main results are unaffected. On SIDTD the AUROC over all forgeries is 0.809 without these fields against 0.837 with them.
- Decision: the reported SIDTD numbers are not changed. The check was made after the results were known, and removing the fields also hides 26 forgeries that alter them. It is reported as a limitation.

## 2027-01-02: Report one pooled decision per system

The per-attack tables do not say what a user sees when the attack is unknown. `src/evaluation/pooled_systems.py` pools all FantasyID images and applies each system's existing cross-fitted threshold. This is descriptive: it was defined after the per-attack results were known, and no model, threshold rule or setting was changed because of it. All four systems are reported, TruFor included.

## 2027-01-02: Three-source decision (rule written before it is computed)

- Question: the hybrid and TruFor are equal when all attacks are pooled, and they fail on different attacks. Does adding TruFor to the same maximum rule help?
- Rule, fixed here: H3 = max(z_supervised, z_field, z_trufor). z_supervised and z_field stay as they are. z_trufor is the logit of the saved TruFor score (equalized images, clipped to [1e-6, 1 - 1e-6]), standardised with the mean and standard deviation of the genuine captures of the other evaluation folds. Threshold: cross-fitted, 5% BPCER target, as for the hybrid. No weights, no other rule is tried.
- Report: all three seeds, pooled and per attack, next to the hybrid and TruFor alone, whatever the outcome. Paired card bootstrap, 1,000 samples.
- Also reported: the pooled result split into attacks seen in the supervised training (digital_1, digital_2), the two text attacks without a training example (digital_3, textdiffuser) and facedancer (same tool as in digital_2), and how often the field suggested by the field-aware arm is an altered one among the forgeries the hybrid catches.
- Status: exploratory. The per-attack results of each source were known when the rule was written, so this is not a test on untouched data.
- Added after the main result was seen, as an ablation: the same maximum without the field-aware arm and without the supervised arm, to show what each arm contributes.

## 2027-01-02: Boxes or standardisation? (rule written before it is computed)

- Question: field-aware PatchCore changes two things at once. It looks only inside the field boxes, and it standardises each field on genuine documents. The reported gain over standard PatchCore (textdiffuser 0.494 to 0.965) does not say which of the two brings it.
- Design: a 2 x 2 comparison on the same patch-distance maps in the frozen setting (256 x 384, k = 1, m = 1): whole image or boxes, raw distance or standardised. The cell without boxes standardises each map position. `src/experiments/box_ablation_fantasyid.py`, run with `bash scripts/run_box_ablation.sh`.
- Report: AUROC of the four scores on all five attacks and the paired card-bootstrap differences boxed - plain, position - plain, field - boxed, field - position, field - plain, whatever the outcome. `plain` and `field` must reproduce the saved scores. No setting is chosen from it.

## 2027-01-02: Chance level of the field hit and a template shortcut

- The field hit rate is now given next to the expected hit of a random choice among the template's fields (`src/evaluation/field_hit_chance.py`), because digital_1 and digital_2 alter several fields at once.
- Found while checking an outside review: chinese2, netherland and singapore have no seen attack, so their 300 genuine captures enter the supervised training with the genuine label only. Their genuine captures get much lower logits than those of the other designs (median -14.2 against -9.5, seed 42), and so do the textdiffuser attacks on them (-14.1). The supervised network may have learned "this design is genuine", which would lower its recall on facedancer and textdiffuser. digital_3 is not affected, its designs have both classes. Reported as a limitation; the networks are not retrained.

## 2027-01-02: The three-source hybrid is the final system

- The thesis now proposes the three-source hybrid (supervised, field-aware, TruFor) as the final system and reports the two-arm hybrid next to it. It has the highest pooled result among the systems that also name the field to inspect. Supervised + TruFor without the field-aware arm scores slightly higher (AUROC 0.980) and is reported in the same table.
- This choice was made after the results were known. The rule itself was fixed before it was computed and has not been changed.
- The box ablation registered above is not run for the thesis. The text says that the two components of the gain are not separated.
