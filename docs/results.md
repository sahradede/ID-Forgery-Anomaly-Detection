# Results

All SIDTD results use the source-grouped split (`splits/sidtd_grouped.csv`). Test sets: 198 genuine documents plus the forgeries of one type (214 inpainting, 30 Crop & Replace). The threshold is chosen on validation genuine documents at BPCER 5%.

## Supervised baseline (EfficientNet-B0, 256x384)

| Experiment | Train forgeries | JPEG | Epochs | AUROC inpainting | AUROC Crop & Replace |
| --- | --- | --- | --- | --- | --- |
| E2 | inpainting | raw | 10 | 1.000 | 1.000 |
| E1 | all | raw | 10 | 0.998 | 0.992 |
| E2 | inpainting | q75 | 10 | 0.849 | 0.677 |
| E1 | all | q75 | 10 | 0.835 | 0.591 |
| **E2** | **inpainting** | **q75** | **30** | **0.966** | **0.613** |
| **E1** | **all** | **q75** | **30** | **0.978** | **0.697** |

"raw" uses the original files, which contain the JPEG-quality shortcut; "q75" re-encodes all images at quality 75 (see `docs/decisions.md`). The 30-epoch q75 rows are the reference baseline.

### Error rates of the reference baseline (threshold at validation BPCER 5%)

| Experiment | Test forgeries | APCER | BPCER | ACER |
| --- | --- | --- | --- | --- |
| E2 | inpainting | 0.154 | 0.025 | 0.090 |
| E2 | Crop & Replace | 0.833 | 0.025 | 0.429 |
| E1 | inpainting | 0.089 | 0.051 | 0.070 |
| E1 | Crop & Replace | 0.733 | 0.051 | 0.392 |

### Observations
- Removing the JPEG-quality shortcut drops test AUROC from about 1.00 to 0.97-0.98 on inpainting and to 0.61-0.70 on Crop & Replace.
- Trained on inpainting only (E2), the model misses 83% of the unseen Crop & Replace forgeries at the chosen threshold.
- Even when Crop & Replace forgeries are in the training set (E1), AUROC on them is only 0.70: they are hard for this model at 256x384, possibly because the pasted field is small.
- Only 30 Crop & Replace test forgeries: these numbers have a wide uncertainty.

## Field-aware PatchCore (one-class, genuine documents only)

| Model | AUROC inpainting [95% CI] | AUROC Crop & Replace [95% CI] | Field hit rate (inpainting / C&R) |
| --- | --- | --- | --- |
| Plain PatchCore (esp_id only) | 0.55 | - | - |
| **Field-aware PatchCore, all fields** | **0.853 [0.815, 0.887]** | **0.743 [0.655, 0.828]** | 0.65 / 0.37 |
| Field-aware PatchCore, without face, photo, signature | 0.858 | 0.728 | 0.65 / 0.37 |

Per document type (all fields, all forgeries): alb_id 0.867, aze_passport 0.855, esp_id 0.924, est_id 0.871, fin_id 0.845, grc_passport 0.763, lva_passport 0.840, rus_internalpassport 0.883, srb_passport 0.650, svk_id 0.801.

### Paired bootstrap: field-aware PatchCore minus supervised baseline (2,000 replicates)

| Supervised model | Test forgeries | AUROC difference | 95% CI |
| --- | --- | --- | --- |
| E2 (inpainting only) | Inpainting (seen) | -0.113 | [-0.147, -0.080] |
| E2 (inpainting only) | Crop & Replace (unseen) | **+0.130** | **[+0.005, +0.261]** |
| E1 (all forgeries) | Inpainting (seen) | -0.125 | [-0.161, -0.092] |
| E1 (all forgeries) | Crop & Replace (seen) | +0.046 | [-0.088, +0.177] |

### Observations
- On the forgery type the supervised model never saw, the one-class model is significantly better; the lower bound of the interval is close to zero (30 forged test documents), so the result is borderline.
- Without seeing any forgery, the one-class model matches the supervised model trained with Crop & Replace (no significant difference).
- On forgery types seen during training the supervised model is clearly better, which motivates a hybrid model.

### Group bootstrap (supersedes the image-level intervals above)

Several forgeries come from the same source document, so images are not independent. Resampling source-document groups (183 groups in the test split) instead of images (`src/evaluation/bootstrap.py --unit group`, 2,000 replicates):

| Supervised model | Test forgeries | AUROC difference | 95% CI (group) | Share of replicates with difference ≤ 0 |
| --- | --- | --- | --- | --- |
| E2 (inpainting only) | Inpainting (seen) | -0.113 | [-0.145, -0.081] | 1.000 |
| E2 (inpainting only) | Crop & Replace (unseen) | +0.130 | [-0.011, +0.258] | 0.037 |
| E1 (all forgeries) | Inpainting (seen) | -0.125 | [-0.158, -0.093] | 1.000 |
| E1 (all forgeries) | Crop & Replace (seen) | +0.046 | [-0.119, +0.188] | 0.290 |

Per-model intervals (group): field-aware PatchCore 0.853 [0.819, 0.886] on inpainting, 0.743 [0.657, 0.820] on Crop & Replace; E2 0.613 [0.479, 0.752] on Crop & Replace.

- With the correct resampling unit the 95% interval for the main comparison includes zero. The result is a trend in favour of the one-class model on the unseen forgery type, not a significant difference. It must be tested on more data (smartphone captures, FantasyID).
- The image-level run reproduces the earlier numbers exactly, which checks the new code.
- Caveat: the field-aware design and the all-fields choice were made after looking at SIDTD test results (see `docs/decisions.md`, 2026-11-27), so these SIDTD numbers are not a fully held-out evaluation.

## JPEG double-compression control

| Task | Test AUROC | 95% CI (group) | Documents |
| --- | --- | --- | --- |
| Single vs double compression of the same genuine documents (supervised EfficientNet-B0, 30 epochs) | 0.647 | [0.612, 0.688] | 198 |

The difference is weak but detectable, so all SIDTD experiments are rerun on `data/sidtd_q75x2`, where genuine and forged images share the same compression history (see `docs/decisions.md`). Field-aware PatchCore on esp_id: 0.930 (equalized) against 0.924 (single compression).

## Reference results: equal JPEG history, three seeds (2026-11-29)

These numbers replace all earlier SIDTD numbers. Images: `data/sidtd_q75x2` (genuine and forged both compressed at quality 75 twice). Supervised baselines trained with seeds 42, 43, 44 (mean ± standard deviation). Produced by `scripts/rerun_equal.sh`.

| Model | Seeds | AUROC inpainting | AUROC Crop & Replace |
| --- | --- | --- | --- |
| Supervised E2, inpainting only | 3 | 0.961 ± 0.011 | 0.637 ± 0.037 |
| Supervised E1, all forgeries | 3 | 0.952 ± 0.003 | 0.599 ± 0.078 |
| Field-aware PatchCore (no forgeries) | - | 0.851 | 0.737 |

Per seed, Crop & Replace AUROC: E2 0.608 / 0.679 / 0.623; E1 0.512 / 0.621 / 0.664.

Field-aware PatchCore per document type (all forgeries): alb_id 0.850, aze_passport 0.858, esp_id 0.930, est_id 0.869, fin_id 0.835, grc_passport 0.758, lva_passport 0.833, rus_internalpassport 0.883, srb_passport 0.648, svk_id 0.801. Field hit rate: 0.65 (inpainting), 0.37 (Crop & Replace).

### Group bootstrap: field-aware PatchCore minus each baseline seed (2,000 replicates)

| Baseline | Seed | Test forgeries | Difference | 95% CI (group) | Share ≤ 0 |
| --- | --- | --- | --- | --- | --- |
| E2 | 42 | Inpainting | -0.122 | [-0.154, -0.090] | 1.000 |
| E2 | 42 | Crop & Replace | +0.129 | [-0.017, +0.274] | 0.037 |
| E2 | 43 | Inpainting | -0.102 | [-0.137, -0.067] | 1.000 |
| E2 | 43 | Crop & Replace | +0.058 | [-0.055, +0.189] | 0.153 |
| E2 | 44 | Inpainting | -0.105 | [-0.138, -0.071] | 1.000 |
| E2 | 44 | Crop & Replace | +0.114 | [-0.019, +0.248] | 0.045 |
| E1 | 42 | Inpainting | -0.099 | [-0.132, -0.065] | 1.000 |
| E1 | 42 | Crop & Replace | +0.224 | [+0.066, +0.382] | 0.004 |
| E1 | 43 | Inpainting | -0.104 | [-0.139, -0.069] | 1.000 |
| E1 | 43 | Crop & Replace | +0.116 | [-0.060, +0.278] | 0.099 |
| E1 | 44 | Inpainting | -0.100 | [-0.133, -0.065] | 1.000 |
| E1 | 44 | Crop & Replace | +0.073 | [-0.084, +0.212] | 0.160 |

### Observations
- **Inpainting (seen by the supervised models):** the supervised baseline is clearly better, by about 0.10 AUROC; all six intervals exclude zero.
- **Crop & Replace:** the field-aware model is ahead of every baseline seed (+0.06 to +0.22), but five of the six intervals include zero. Only one comparison (E1, seed 42) is significant, and it should not be singled out: with six comparisons one such result is not strong evidence. The honest summary is a consistent trend in favour of the one-class model, not a proven difference.
- **"Unseen" is not what makes Crop & Replace hard on SIDTD.** E1, which is trained with Crop & Replace forgeries, is not better on them than E2 (0.599 against 0.637). The supervised model fails on Crop & Replace whether or not it saw them (they are only 7% of its training forgeries and the pasted field is small at 256x384). The SIDTD result therefore supports "the one-class model is more robust on the harder forgery type", not yet "the one-class model generalizes better to unseen forgery types". The unseen-attack claim has to be tested on FantasyID, whose test attacks differ from its training attacks.
- **Seed variance is large on Crop & Replace** (E1 ranges from 0.51 to 0.66). Single-seed comparisons, including the earlier ones in this file, are not reliable.
- **Effect of the residual JPEG shortcut:** E1 on inpainting drops from 0.978 (single compression) to 0.952 ± 0.003, so the supervised model did use the compression difference a little. Field-aware PatchCore is unchanged (0.853 → 0.851; 0.743 → 0.737), so the one-class model did not rely on it.
- **Caveat:** the field-aware design was developed while looking at SIDTD test results (see `docs/decisions.md`); the SIDTD numbers are not a fully held-out evaluation.

## FantasyID, stage 1 (2026-11-30)

Protocol as pre-registered in `docs/decisions.md` (2026-11-29): card-grouped 5-fold cross-validation, 13 templates, 3,284 images. Produced by `bash scripts/run_fantasyid.sh 1`.

### Fingerprint control (digital_1/2 with the altered fields copied back from the genuine capture)

| Test AUROC | 95% CI (card bootstrap) | Best validation AUROC | Test genuine / attacks |
| --- | --- | --- | --- |
| 0.579 | [0.543, 0.617] | 0.544 | 141 / 282 |

The interval excludes 0.5: the global fingerprint is weak but learnable. By the pre-registered rule, the supervised baseline is trained on transplanted attacks (see `docs/decisions.md`, 2026-11-30).

### Field-aware PatchCore (no forgeries used)

Pooled out-of-fold AUROC, per-fold mean ± standard deviation, error rates at the threshold set to BPCER 5% on the training scores (leave-one-card-out), and the share of all forged images (detected or not) whose top field is an altered field. Genuine: captures of the templates the attack occurs in.

| Attack | FantasyID category | AUROC (equal JPEG) | Per fold | APCER | BPCER | Field hit rate | AUROC (original files) | Genuine / forged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| digital_1 | seen attack, seen design | 0.724 | 0.727 ± 0.027 | 0.706 | 0.117 | 0.83 | 0.727 | 633 / 633 |
| digital_2 | seen attack, seen design | 0.775 | 0.775 ± 0.025 | 0.556 | 0.117 | 0.85 | 0.775 | 633 / 633 |
| digital_3 | unseen attack, same design | 0.713 | 0.713 ± 0.029 | 0.637 | 0.117 | 0.58 | 0.714 | 633 / 786 |
| facedancer | seen attack, unseen design | 0.461 | 0.463 ± 0.033 | 0.980 | 0.083 | 0.28 | 0.462 | 300 / 150 |
| textdiffuser | unseen attack, unseen design | 0.965 | 0.966 ± 0.009 | 0.168 | 0.083 | 0.94 | 0.965 | 300 / 149 |

("Seen" refers to the supervised model; the field-aware model sees no attack at all.)

### Observations
- **No JPEG shortcut in the one-class model:** results on the original files and on the equalized copy differ by at most 0.003 AUROC. As on SIDTD, a model fitted only on genuine captures cannot exploit a compression difference between classes.
- **Text edits are found, face swaps are not.** Text replacement (textdiffuser 0.965, digital_1/2 0.72-0.78) is detected, and for most forged images the top field is an edited one (0.83-0.94, counted over all forged images, not only detected ones; see the correction of 2026-12-15). Face swaps (facedancer) are not detected at all: AUROC 0.46 is at chance level, and the photo field rarely has the highest score (0.28). A likely reason is that a swapped face is still a natural, well-aligned face, so the features of the photo field stay close to those of genuine photos; this was not tested. This is a limitation of the method, not of the protocol, and is reported as such.
- **digital_3** (0.713) is detected about as well as digital_1/2 but less often at the right field (0.58).
- **BPCER on the test folds is 8-12%, not the targeted 5%.** The threshold from the leave-one-card-out training scores is too low for new cards. The per-fold standard deviations are small (≤ 0.033), so the AUROC values are stable across folds.
- The comparison with the supervised baseline (hypotheses H1, H2) follows in stage 2.

## FantasyID, stage 2: field-aware PatchCore against the supervised baseline (2026-11-30)

Supervised baseline: EfficientNet-B0, trained on genuine captures and transplanted digital_1/2 attacks (see `docs/decisions.md`, 2026-11-30), one model per fold, seed 42 + fold. Both models scored on the same out-of-fold test images (original files after JPEG equalization). Difference = field-aware minus supervised, paired bootstrap resampling cards (2,000 replicates). Produced by `bash scripts/run_fantasyid.sh 2`; summary in `results/fantasyid/summary_equal_transplanted.json`.

| Attack | FantasyID category | Field-aware PatchCore AUROC [95% CI] | Supervised AUROC [95% CI] | Difference [95% CI] | Share ≤ 0 | Genuine / forged |
| --- | --- | --- | --- | --- | --- | --- |
| digital_1 | seen attack, seen design | 0.724 [0.697, 0.751] | 0.996 [0.993, 0.999] | -0.272 [-0.299, -0.244] | 1.000 | 633 / 633 |
| digital_2 | seen attack, seen design | 0.775 [0.750, 0.802] | 0.993 [0.988, 0.997] | -0.219 [-0.244, -0.192] | 1.000 | 633 / 633 |
| digital_3 | unseen attack, seen design | 0.713 [0.686, 0.741] | 0.499 [0.485, 0.513] | +0.214 [+0.184, +0.246] | 0.000 | 633 / 786 |
| facedancer | seen attack, unseen design | 0.461 [0.427, 0.495] | 0.889 [0.849, 0.930] | -0.428 [-0.480, -0.374] | 1.000 | 300 / 150 |
| textdiffuser | unseen attack, unseen design | 0.965 [0.947, 0.980] | 0.516 [0.483, 0.553] | +0.449 [+0.406, +0.486] | 0.000 | 300 / 149 |

Per-fold AUROC, mean ± standard deviation (field-aware / supervised): digital_1 0.727 ± 0.027 / 0.997 ± 0.003; digital_2 0.775 ± 0.025 / 0.995 ± 0.005; digital_3 0.713 ± 0.029 / 0.502 ± 0.019; facedancer 0.463 ± 0.033 / 0.903 ± 0.076; textdiffuser 0.966 ± 0.009 / 0.511 ± 0.090.

Supervised AUROC per capture device (huawei / iphone / scan): digital_1 0.993 / 0.999 / 0.997; digital_2 0.991 / 0.996 / 0.993; digital_3 0.488 / 0.500 / 0.509; facedancer 0.896 / 0.888 / 0.885; textdiffuser 0.521 / 0.499 / 0.528.

### Observations
- **H1 (unseen attacks) is supported.** On both attack types the supervised model never saw, it is at chance level (digital_3 0.499, textdiffuser 0.516), while field-aware PatchCore reaches 0.713 and 0.965. Both differences are large and their intervals exclude zero (+0.214 and +0.449). This is the result SIDTD could not give: here the test attacks really differ from the training attacks.
- **H2 (seen attacks) is supported.** On digital_1/2 the supervised model is nearly perfect (0.99) and clearly better than the one-class model (by 0.22-0.27). It was trained without the global fingerprint, so this is detection of the edited fields, not of the generation pipeline.
- **Face swaps:** the supervised model, trained with face swaps of the same kind, also detects facedancer on card designs it has no attacks for (0.889); the one-class model does not (0.461). The field-aware model's blind spot is the photo field, not new designs.
- **The two models are complementary.** Each is strong where the other fails: the supervised model on attack types it was trained on, the one-class model on new ones, with the suspicious field indicated. This is the motivation for the hybrid model in the plan; it has not been built or tested yet.
- **Limits:** one supervised seed per fold (seed 42 + fold), against three seeds on SIDTD; the per-fold standard deviations are small except supervised textdiffuser (0.090) and facedancer (0.076). FantasyID cards are fantasy designs printed and captured by the dataset authors, not real documents.

## E4: SIDTD smartphone frames (2026-11-30)

Design and rules in `docs/decisions.md` (2026-11-30), written before scoring. Frozen field-aware PatchCore fitted on the genuine training templates; threshold 3.49 (BPCER 5% on the validation genuine templates). Test documents only: 1,980 genuine frames from 198 videos, 309 forged frames from 31 videos, both with the same compression history. The same run reproduces the reference template results (AUROC 0.851 inpainting, 0.737 Crop & Replace). Produced by `python -m src.experiments.sidtd_clips_e4`; numbers in `results/sidtd_clips/metrics.json`.

### E4a: genuine documents filmed with a phone

| Images | BPCER at the template threshold [95% CI] | Median document score |
| --- | --- | --- |
| Genuine test templates | 0.056 [0.021, 0.092] | 1.5 |
| Genuine test frames, per frame | 1.000 [1.000, 1.000] | 30.4 |
| Genuine test videos, median frame score | 1.000 [1.000, 1.000] | - |

Every genuine frame of every document type is rejected. Median document scores per type range from 14.6 (rus_internalpassport) to 46.4 (aze_passport), against a threshold of 3.49. A third of all field z-scores of genuine frames are above the threshold, and the highest scores sit in small fields with little variation between templates (gender, number, MRZ).

### E4b: forged against genuine frames

| Forgeries | Frames AUROC [95% CI] | Templates AUROC | Field hit rate (frames) | Forged frames / videos |
| --- | --- | --- | --- | --- |
| All | 0.538 [0.458, 0.617] | 0.837 | 0.045 | 309 / 31 |
| Inpainting | 0.522 [0.428, 0.620] | 0.851 | 0.059 | 239 / 24 |
| Crop & Replace | 0.594 [0.474, 0.771] | 0.737 | 0.000 | 70 / 7 |

Control (unaltered fields only, forged against genuine): 0.496 [0.468, 0.525] on frames, 0.541 [0.520, 0.561] on templates. By the pre-registered rule the frame result is not dominated by the capture difference; there is simply no signal left to be confounded.

### Observations
- **The template-fitted model does not transfer to phone captures.** All genuine frames are rejected and forged frames are not separated from genuine ones (AUROC ≈ 0.5, field hit rate ≈ 0.05). Capture changes (blur, lighting, print, lamination, dewarping) push every field far outside the narrow variation of clean templates; the per-field z-scores of small fixed fields, whose template spread is tiny, are affected most.
- **The model must be fitted on images from the same capture conditions it is used on.** On FantasyID, where the memory bank was built from genuine captures of the same devices, the same method reaches 0.71-0.97 on new attacks. For the product, the reference set per document type has to consist of genuine phone captures, not templates.
- **Report as a negative result with its cause**, not as a failure of the experiment: it fixes the product requirement above. A follow-up that fits the model on genuine frames of the training documents is possible, but then genuine (MIDV-2020) and forged (CVC) captures differ in pipeline, so it would need the same unaltered-field control and a new pre-registered rule.
- Bootstrap: replicates that draw no forged group are now skipped (`group_bootstrap_auroc`), as in `paired_bootstrap`; this only affected the Crop & Replace interval here (7 forged groups). Earlier results are unchanged because no earlier replicate lacked a class.

## E4c: the model fitted on genuine smartphone frames (2026-11-30)

Design in `docs/decisions.md` (2026-11-30), written before scoring. Memory bank and field statistics per document type from 1,402 genuine frames of the 701 training videos (two per video, statistics leave-one-video-out); threshold 3.67 at BPCER 5% on 202 frames of the 101 validation videos. Same 1,980 genuine and 309 forged test frames as E4. Produced by `python -m src.experiments.sidtd_clips_e4c`; numbers in `results/sidtd_clips_e4c/metrics.json`.

### E4c-a: genuine documents filmed with a phone

| Reference set | BPCER per frame [95% CI] | BPCER per video, median score [95% CI] | Median genuine score |
| --- | --- | --- | --- |
| Templates (E4) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 30.4 |
| Phone frames (E4c) | 0.048 [0.031, 0.067] | 0.025 [0.005, 0.051] | 0.75 |

Per document type (per frame): alb_id 0.040, aze_passport 0.015, esp_id 0.010, est_id 0.045, fin_id 0.140, grc_passport 0.095, lva_passport 0.058, rus_internalpassport 0.045, srb_passport 0.005, svk_id 0.026.

### E4c-b: forged against genuine frames

| Forgeries | AUROC [95% CI] | APCER | Field hit rate | Forged frames / videos |
| --- | --- | --- | --- | --- |
| All | 0.869 [0.829, 0.905] | 0.715 | 0.139 | 309 / 31 |
| Inpainting | 0.871 [0.823, 0.912] | 0.724 | 0.151 | 239 / 24 |
| Crop & Replace | 0.866 [0.824, 0.908] | 0.686 | 0.100 | 70 / 7 |

Control (unaltered fields only): 0.863 [0.828, 0.893]. By the pre-registered rule the E4c-b AUROC is dominated by the capture difference between MIDV-2020 (genuine) and CVC (forged) videos and is not a forgery-detection result.

### Observations
- **With a reference set captured like the test images, genuine phone captures pass.** BPCER drops from 100% to 4.8% per frame (2.5% per video), matching the 5% target set on validation frames; the threshold transfers from validation to test videos. Two types are above target (fin_id 14%, grc_passport 9.5%), with 20-21 test videos each.
- **E4c-b confirms the SIDTD video confound.** Fields that were never altered separate forged from genuine frames as well as the whole document does (0.863 against 0.869), and the top field is rarely the altered one (14%). The forged videos are recognised as coming from another capture pipeline, not by their forgery. SIDTD's video data therefore cannot measure forgery detection under phone capture; FantasyID, where genuine and attack images come from the same captures, is the valid test of that.
- **Product requirement, now measured:** the reference set per document type must be genuine phone captures. With about 140 frames from 70 documents, false rejections stay near the 5% target.

## FantasyID: supervised baseline with three seeds (2026-12-02)

Seeds 43 and 44 trained with the same settings as seed 42 (`scripts/run_fantasyid_seeds.sh`); summaries in `results/fantasyid/summary_equal_transplanted_s{42,43,44}.json`. Field-aware PatchCore has no training randomness, so its values are the same for all seeds.

| Attack | Category (supervised model) | Field-aware AUROC | Supervised AUROC, seeds 42 / 43 / 44 | Supervised mean ± SD | Difference [95% CI], seeds 42 / 43 / 44 |
| --- | --- | --- | --- | --- | --- |
| digital_1 | seen | 0.724 | 0.996 / 0.998 / 0.996 | 0.997 ± 0.001 | −0.272 [−0.299, −0.244] / −0.275 [−0.301, −0.247] / −0.272 [−0.298, −0.244] |
| digital_2 | seen | 0.775 | 0.993 / 0.995 / 0.992 | 0.994 ± 0.002 | −0.219 [−0.244, −0.192] / −0.221 [−0.246, −0.194] / −0.217 [−0.243, −0.191] |
| digital_3 | unseen | 0.713 | 0.499 / 0.490 / 0.509 | 0.499 ± 0.010 | +0.214 [+0.184, +0.246] / +0.224 [+0.193, +0.258] / +0.204 [+0.173, +0.236] |
| facedancer | face swap of a seen kind, unseen design | 0.461 | 0.889 / 0.878 / 0.836 | 0.868 ± 0.028 | −0.428 [−0.480, −0.374] / −0.416 [−0.471, −0.364] / −0.374 [−0.430, −0.321] |
| textdiffuser | unseen | 0.965 | 0.516 / 0.516 / 0.497 | 0.510 ± 0.011 | +0.449 [+0.406, +0.486] / +0.449 [+0.413, +0.484] / +0.468 [+0.429, +0.502] |

- **H1 and H2 hold for every seed.** On both unseen attacks all three differences are positive with intervals excluding zero; on the seen attacks all three are negative with intervals excluding zero. Unlike SIDTD, the FantasyID result does not depend on the seed: the supervised model's AUROC on unseen attacks varies by at most 0.02 between seeds.
- Facedancer varies most between seeds (0.836-0.889) and between folds (per-fold SD up to 0.12); the conclusion (supervised better) is the same for all seeds.
- Note on the run: both nights the script stopped after the last fold of a seed, before its summary, with no error in the log; the summaries were computed afterwards from the saved scores with the same script (`src.evaluation.summarize_fantasyid`).

## E6: per template and the Turkish-language template (2026-12-02)

No new model: the out-of-fold FantasyID scores above, split by card template (`python -m src.evaluation.fantasyid_per_template`; `results/fantasyid/per_template.csv`, `results/fantasyid/turkiye.json`). Each template has 14-41 genuine cards, so per-template values are descriptive and their intervals are wide.

### Turkish-language template `turkiye` (25 genuine cards, 75 genuine captures)

This is a fantasy design, "Anadolu Cumhuriyeti Kimlik Kartı" (Anatolia Republic Identity Card), with Turkish field labels, Turkish names and a crescent and star; FantasyID does not reproduce real document designs, so it does not have the layout of the Turkish national ID card (TC kimlik kartı). Results on it are results on a Turkish-language card design, not on the real Turkish ID.

| Attack | Altered fields | Field-aware AUROC [95% CI] | Supervised AUROC, seeds 42 / 43 / 44 | Difference [95% CI], seed 42 | APCER / BPCER (field-aware, fold thresholds) | Field hit rate |
| --- | --- | --- | --- | --- | --- | --- |
| digital_1 (seen) | name, dates, face | 0.674 [0.604, 0.764] | 0.996 / 1.000 / 0.997 | −0.322 [−0.392, −0.234] | 0.907 / 0.040 | 0.87 |
| digital_2 (seen) | name, dates, face | 0.649 [0.590, 0.723] | 0.998 / 1.000 / 0.996 | −0.350 [−0.408, −0.275] | 0.920 / 0.040 | 0.84 |
| digital_3 (unseen) | name, dates | 0.669 [0.608, 0.741] | 0.460 / 0.445 / 0.429 | +0.209 [+0.124, +0.317] | 0.765 / 0.040 | 0.63 |

Seeds 43 and 44 give the same picture (digital_3: +0.224 [+0.134, +0.332] and +0.240 [+0.140, +0.350]).

### All templates

| Attack | Field-aware AUROC, min / median / max over templates | Supervised AUROC (mean of 3 seeds), min / median / max |
| --- | --- | --- |
| digital_1 | 0.606 / 0.675 / 0.956 | 0.981 / 0.999 / 1.000 |
| digital_2 | 0.619 / 0.781 / 0.943 | 0.970 / 0.998 / 1.000 |
| digital_3 | 0.592 / 0.674 / 0.999 | 0.440 / 0.508 / 0.524 |
| facedancer | 0.458 / 0.464 / 0.467 | 0.768 / 0.890 / 0.940 |
| textdiffuser | 0.911 / 0.975 / 1.000 | 0.489 / 0.497 / 0.545 |

### Observations
- **The Turkish-language template behaves like the others.** Its AUROCs are close to the median of the ten templates. The pattern holds: on the unseen attack (digital_3) the field-aware model is ahead for every seed, with intervals above zero even with 25 cards; on the seen attacks the supervised model is ahead.
- **The pattern holds on every template, not only on average.** On digital_3 the field-aware model is ahead on all ten templates (lowest 0.592 against the supervised model's highest 0.524), on textdiffuser on all three. On digital_1/2 the supervised model is ahead on all ten, on facedancer on all three.
- **At the operating threshold most forgeries pass.** On the Turkish-language template BPCER stays at 4% but APCER is 77-92%: the field-aware model ranks forgeries higher (AUROC 0.65-0.67), yet the separation is too small for a 5% BPCER threshold to catch most of them. The model is a screening signal with field localisation, not a stand-alone decision; this is part of the case for the hybrid model.
- Template difficulty differs a lot for the field-aware model (portugal digital_3 0.999, arabic 0.592), so averages over templates hide large differences between card designs.

## Hybrid model on FantasyID (2026-12-02)

Design and hypothesis H3 in `docs/decisions.md` (2026-12-02), written before scoring. Hybrid score = the larger of the two models' scores, each standardized against genuine documents only; no weights fitted, no attack used; threshold at BPCER 5% on the validation-fold genuine captures. The field-aware rerun (`equal_loo`) reproduces the earlier scores exactly (largest difference 0.0 over 3,284 images). Produced by `bash scripts/run_hybrid_padim.sh`; numbers in `results/fantasyid/hybrid/metrics.json`.

| Attack | Seed | AUROC field-aware / supervised / hybrid | APCER at the thresholds: field-aware / supervised / hybrid | BPCER hybrid | Hybrid − field-aware [95% CI] | Hybrid − supervised [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| digital_1 (seen) | 42 | 0.724 / 0.996 / 0.977 | 0.706 / 0.003 / 0.008 | 0.122 | +0.253 [+0.228, +0.278] | −0.019 [−0.033, −0.008] |
| digital_2 (seen) | 42 | 0.775 / 0.993 / 0.980 | 0.556 / 0.014 / 0.014 | 0.122 | +0.205 [+0.182, +0.229] | −0.014 [−0.025, −0.003] |
| digital_3 (unseen) | 42 | 0.713 / 0.499 / 0.670 | 0.637 / 0.927 / 0.665 | 0.122 | −0.044 [−0.058, −0.031] | +0.171 [+0.143, +0.202] |
| facedancer | 42 | 0.461 / 0.889 / 0.771 | 0.980 / 0.687 / 0.727 | 0.053 | +0.310 [+0.254, +0.368] | −0.119 [−0.163, −0.078] |
| textdiffuser (unseen) | 42 | 0.965 / 0.516 / 0.956 | 0.168 / 1.000 / 0.201 | 0.053 | −0.009 [−0.016, −0.003] | +0.440 [+0.394, +0.479] |

Seeds 43 and 44 (hybrid AUROC; hybrid − weaker single model): digital_1 0.972 / 0.979 (+0.248, +0.255 over field-aware); digital_2 0.976 / 0.982 (+0.201, +0.207); digital_3 0.663 / 0.661 (+0.173, +0.151 over supervised); facedancer 0.782 / 0.758 (+0.321, +0.296 over field-aware); textdiffuser 0.959 / 0.958 (+0.443, +0.461 over supervised). All intervals exclude zero; full table in `results/logs/fantasyid_hybrid.md`.

- **H3 is supported for all seeds.** On every attack type the hybrid is significantly better than the weaker single model, and on the unseen attacks its APCER is far below the supervised model's (digital_3 0.66 against 0.91-0.93; textdiffuser 0.18-0.21 against 0.99-1.00).
- **The price:** the hybrid is slightly but significantly below the better single model on every attack (−0.01 to −0.05), and more on facedancer (−0.08 to −0.12), where the field-aware model adds only noise. Taking the larger of two standardized scores lets the weaker model's false alarms through.
- **BPCER on the test folds is 12-13% on the ten templates with digital attacks** (target 5%), as for field-aware PatchCore alone (11.7%): the threshold from validation genuine captures does not carry over fully to new cards. On the three templates of facedancer and textdiffuser it holds (4-5%).
- The hybrid is the only model without a blind spot among the five attack types: its lowest AUROC is 0.66 (digital_3), against 0.46 for field-aware PatchCore and 0.49 for the supervised model.

## One-class baselines without fields: plain PatchCore and PaDiM (2026-12-02)

Design in `docs/decisions.md` (2026-12-02). `python -m src.evaluation.fantasyid_ablation` (FantasyID) and `python -m src.models.padim` (both datasets); numbers in `results/fantasyid/ablation.json` and `results/padim/*/metrics.json`.

### FantasyID (field-aware design frozen before FantasyID: a clean ablation)

| Attack | Field-aware PatchCore | Plain PatchCore | PaDiM | Field-aware − plain [95% CI] | Field-aware − PaDiM [95% CI] |
| --- | --- | --- | --- | --- | --- |
| digital_1 | 0.724 [0.697, 0.751] | 0.578 [0.562, 0.596] | 0.574 [0.556, 0.594] | +0.146 [+0.119, +0.174] | +0.150 [+0.120, +0.180] |
| digital_2 | 0.775 [0.750, 0.802] | 0.589 [0.572, 0.610] | 0.582 [0.563, 0.603] | +0.186 [+0.158, +0.214] | +0.193 [+0.164, +0.222] |
| digital_3 | 0.713 [0.686, 0.741] | 0.573 [0.554, 0.594] | 0.561 [0.544, 0.579] | +0.140 [+0.113, +0.167] | +0.153 [+0.128, +0.178] |
| facedancer | 0.461 [0.427, 0.495] | 0.496 [0.464, 0.528] | 0.494 [0.462, 0.525] | −0.034 [−0.073, +0.003] | −0.033 [−0.078, +0.009] |
| textdiffuser | 0.965 [0.947, 0.980] | 0.494 [0.461, 0.525] | 0.566 [0.525, 0.609] | +0.472 [+0.434, +0.507] | +0.399 [+0.356, +0.442] |

### SIDTD (field-aware design developed on SIDTD: comparison favours it)

| Model | Inpainting AUROC [95% CI] | Crop & Replace AUROC [95% CI] |
| --- | --- | --- |
| Field-aware PatchCore | 0.851 | 0.737 |
| PaDiM | 0.547 [0.505, 0.594] | 0.445 [0.343, 0.543] |

- **The field-wise scoring is what makes the one-class approach work.** With the same memory bank, plain PatchCore loses 0.14-0.47 AUROC on every text attack; PaDiM, a second standard method, is equally weak (0.56-0.58 on FantasyID, 0.45-0.55 on SIDTD). All differences on text attacks have intervals far from zero.
- On face swaps all three one-class models are at chance (0.46-0.50); field-wise scoring neither helps nor hurts there (intervals include zero).
- Standard one-class methods score an image by its most unusual patch, which on ID documents is almost always a field that varies between genuine documents (photo, signature); this is the reason given in `src/models/field_patchcore.py`, now measured on a dataset the design was not developed on.


## Correction: what the field hit rate counts (2026-12-15)

An independent review found that the text above described the FantasyID field hit rate as the share of *detected* attacks whose top field is an altered field, while the code counts *all* forged images, detected or not. The numbers in the tables are unchanged; the definition is corrected above. Three different questions, field-aware PatchCore on FantasyID (equal JPEG, fold thresholds):

| Attack | Forged | Top field is an altered field (all forged) | Flagged at the threshold | Flagged and top field altered | Top field altered, among flagged |
| --- | --- | --- | --- | --- | --- |
| digital_1 | 633 | 0.833 (527) | 0.294 | 0.261 (165) | 0.887 |
| digital_2 | 633 | 0.850 (538) | 0.444 | 0.414 (262) | 0.932 |
| digital_3 | 786 | 0.580 (456) | 0.363 | 0.237 (186) | 0.653 |
| facedancer | 150 | 0.280 (42) | 0.020 | 0.000 (0) | 0.000 |
| textdiffuser | 149 | 0.940 (140) | 0.832 | 0.799 (119) | 0.960 |

"Field hit rate" elsewhere in this file (SIDTD, E4, E4c, E6) also counts all forged images.

## Results at the operating threshold (2026-12-15)

`python -m src.evaluation.operating_points` (saved scores, no model run; `results/operating_points.csv`). Each model at the threshold it was evaluated with (BPCER 5% on validation or training-LOO genuine documents). Supervised and hybrid: seed 42; seeds 43 and 44 are in the CSV and give the same picture.

| Dataset | Attack | Model | ROC-AUC | PR-AUC | EER | Forged caught | Genuine rejected | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SIDTD | Inpainting | Field-aware | 0.851 | 0.880 | 0.243 | 111 / 214 | 11 / 198 | 0.661 |
| SIDTD | Crop & Replace | Field-aware | 0.737 | 0.357 | 0.280 | 5 / 30 | 11 / 198 | 0.217 |
| FantasyID | digital_1 (seen) | Field-aware / supervised / hybrid | 0.724 / 0.996 / 0.977 | 0.686 / 0.996 / 0.962 | 0.337 / 0.029 / 0.070 | 186 / 631 / 628 of 633 | 74 / 44 / 77 of 633 | 0.417 / 0.965 / 0.939 |
| FantasyID | digital_2 (seen) | Field-aware / supervised / hybrid | 0.775 / 0.993 / 0.980 | 0.767 / 0.995 / 0.971 | 0.286 / 0.032 / 0.052 | 281 / 624 / 624 of 633 | 74 / 44 / 77 of 633 | 0.569 / 0.959 / 0.936 |
| FantasyID | digital_3 (unseen) | Field-aware / supervised / hybrid | 0.713 / 0.499 / 0.670 | 0.747 / 0.554 / 0.721 | 0.339 / 0.505 / 0.380 | 285 / 57 / 263 of 786 | 74 / 44 / 77 of 633 | 0.498 / 0.129 / 0.467 |
| FantasyID | facedancer | Field-aware / supervised / hybrid | 0.461 / 0.889 / 0.771 | 0.309 / 0.860 / 0.630 | 0.530 / 0.205 / 0.273 | 3 / 47 / 41 of 150 | 25 / 0 / 16 of 300 | 0.034 / 0.477 / 0.396 |
| FantasyID | textdiffuser (unseen) | Field-aware / supervised / hybrid | 0.965 / 0.516 / 0.956 | 0.941 / 0.356 / 0.934 | 0.107 / 0.492 / 0.114 | 124 / 0 / 119 of 149 | 25 / 0 / 16 of 300 | 0.832 / 0.000 / 0.838 |

- On the unseen attacks the counts make the AUROC difference concrete: of 149 textdiffuser forgeries the supervised model catches none (all seeds: 0-1), the field-aware model 124 and the hybrid 118-122; of 786 digital_3 forgeries 57-69 against 285 and 263-265.
- The genuine rejections on the ten digital-attack templates (74 of 633 for field-aware PatchCore, 11.7%; 77-83 for the hybrid) are above the 5% target, as reported before: the threshold should be set on genuine cards that did not build the memory bank (planned, see `docs/decisions.md`).
- Crop & Replace on SIDTD: PR-AUC 0.357 and 5 of 30 caught show that the 0.737 AUROC does not translate into useful detection at this threshold.

## Fingerprint control rerun (2026-12-16)

`python -m src.experiments.fantasyid_fingerprint_control --name fingerprint_control_v2`, with the shared size check (`docs/decisions.md`, 2026-12-15). Test AUROC 0.582 [0.544, 0.620] (141 genuine, 282 attacks), against 0.579 [0.543, 0.617] in the first run. The two runs agree; the conclusion (a global fingerprint separates digital_1/2 from genuine captures even without any altered field, so the supervised baseline is trained on transplanted attacks) is unchanged.

## Resolution experiment: 256x384 against 384x576 (2026-12-16)

Rule written before the run (`docs/decisions.md`, 2026-12-15): 384x576 replaces 256x384 only if the mean AUROC over the seen attacks digital_1 and digital_2 rises by at least 0.01. It rose from 0.750 to 0.871, so **384x576 is selected**. `bash scripts/run_resolution.sh`; `results/fantasyid/resolution_selection.json`. Differences: paired card bootstrap, 2,000 replicates.

| Attack | AUROC 256x384 | AUROC 384x576 | Difference [95% CI] | Field hit 256 / 384 |
| --- | --- | --- | --- | --- |
| digital_1 (seen, used for the choice) | 0.724 | 0.872 | +0.148 [+0.128, +0.168] | 0.83 / 0.94 |
| digital_2 (seen, used for the choice) | 0.775 | 0.869 | +0.095 [+0.077, +0.113] | 0.85 / 0.93 |
| digital_3 (unseen) | 0.713 | 0.764 | +0.051 [+0.032, +0.069] | 0.58 / 0.72 |
| facedancer | 0.461 | 0.470 | +0.008 [−0.014, +0.032] | 0.28 / 0.31 |
| textdiffuser (unseen) | 0.965 | 0.974 | +0.008 [−0.005, +0.022] | 0.94 / 0.85 |

- The gain on the unseen digital_3 attacks (+0.051, interval above zero) is the held-out evidence: it was not used for the choice. The digital_1/2 numbers at 384x576 are development numbers from here on, since they decided the resolution.
- textdiffuser and facedancer do not change significantly. The field hit rate on textdiffuser drops from 0.94 to 0.85: at the higher resolution the largest standardized field score is more often a field next to the replaced text.
- Genuine captures rejected at the training-LOO threshold on the ten digital-attack templates: 80 of 633 (12.6%) against 74 (11.7%) at 256x384. The threshold problem is unchanged by the resolution.

## Hybrid and plain PatchCore at 384x576 (2026-12-16)

Rerun with the same rules, as the resolution rule requires (`python -m src.models.hybrid_fantasyid --field-run equal_384x576`; `src.evaluation.fantasyid_ablation --field-run equal_384x576`; `src.evaluation.operating_points --hybrid-run hybrid_equal_384x576`). Same supervised logits as before (seeds 42, 43, 44). Hybrid AUROC as the mean of the three seeds, 256x384 values in brackets.

| Attack | Field-aware | Supervised | Hybrid | Hybrid APCER | Hybrid BPCER | Plain PatchCore | Field-aware − plain [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| digital_1 (seen) | 0.872 (0.724) | 0.997 | 0.982 (0.976) | 0.000-0.005 | 0.13 | 0.594 (0.578) | +0.278 [+0.250, +0.304] |
| digital_2 (seen) | 0.869 (0.775) | 0.993 | 0.985 (0.979) | 0.002-0.011 | 0.13 | 0.589 (0.589) | +0.281 [+0.256, +0.304] |
| digital_3 (unseen) | 0.764 (0.713) | 0.499 | 0.697 (0.665) | 0.63-0.64 | 0.13 | 0.565 (0.573) | +0.198 [+0.171, +0.227] |
| facedancer | 0.470 (0.461) | 0.868 | 0.772 (0.770) | 0.60-0.70 | 0.05-0.07 | 0.495 (0.496) | −0.025 [−0.064, +0.013] |
| textdiffuser (unseen) | 0.974 (0.965) | 0.510 | 0.967 (0.958) | 0.11-0.13 | 0.05-0.07 | 0.507 (0.494) | +0.467 [+0.430, +0.501] |

- H3 still holds for every seed: the hybrid is significantly better than the weaker single model on every attack type (seed 42: +0.112 and +0.117 over field-aware on digital_1/2, +0.204 and +0.450 over supervised on digital_3 and textdiffuser, +0.298 over field-aware on facedancer; seeds 43 and 44 in `results/logs/fantasyid_hybrid_384x576.md`).
- The hybrid's lowest AUROC over the five attack types rises from 0.66 to 0.69 (digital_3).
- On the unseen attacks, seed 42 at the operating threshold: textdiffuser 131 of 149 caught (supervised 0), digital_3 281 of 786 (supervised 57). The field-aware model alone catches 135 of 149 and 329 of 786.
- Plain PatchCore (same memory bank, largest patch distance in the image) barely moves with the resolution; the gap to field-aware PatchCore on digital_1/2/3 widens from +0.14 to +0.19 at 256x384 to +0.20 to +0.28. The field step, not the resolution alone, makes the difference.

PaDiM at 384x576 (`bash scripts/run_resolution_followup.sh`, same 100 channels and regularization; 256x384 in brackets):

| Attack | PaDiM AUROC [95% CI] | Field-aware − PaDiM [95% CI] |
| --- | --- | --- |
| digital_1 (seen) | 0.596 [0.576, 0.617] (0.574) | +0.276 [+0.247, +0.304] |
| digital_2 (seen) | 0.604 [0.585, 0.625] (0.582) | +0.265 [+0.242, +0.288] |
| digital_3 (unseen) | 0.566 [0.549, 0.586] (0.561) | +0.198 [+0.171, +0.224] |
| facedancer | 0.502 [0.471, 0.533] (0.494) | −0.032 [−0.069, +0.004] |
| textdiffuser (unseen) | 0.557 [0.517, 0.600] (0.566) | +0.416 [+0.373, +0.457] |

- Both one-class baselines without fields stay near chance (0.50-0.60) at the higher resolution too. Field-aware PatchCore is significantly better than both on the four text and digital attack types; on facedancer (face swap) none of the three one-class models works, and the differences are not significant.

## Threshold calibration on genuine cards outside the model (2026-12-16)

Rule pre-registered in `docs/decisions.md` (2026-12-16): the threshold of fold f is set at BPCER 5% on the genuine test captures of the other four folds, each scored by the model that never saw them (cross-fitting). `python -m src.evaluation.threshold_calibration` (saved scores at 384x576, no model run; `results/fantasyid/threshold_calibration_hybrid_equal_384x576.csv`).

BPCER on the genuine captures of the ten digital-attack templates (target 5%):

| Model | Old rule | New rule |
| --- | --- | --- |
| Field-aware | 0.126 | 0.082 |
| Supervised (seeds 42 / 43 / 44) | 0.070 / 0.092 / 0.074 | 0.082 / 0.074 / 0.077 |
| Hybrid (seeds 42 / 43 / 44) | 0.130 / 0.134 / 0.131 | 0.063 / 0.063 / 0.071 |

The field-aware BPCER moves closer to 5%, so by the pre-registered rule **the new thresholds replace the old ones** for all three models.

Forged caught at the new thresholds (old in brackets); supervised and hybrid seed 42, the other seeds in the CSV:

| Attack | Field-aware | Supervised | Hybrid |
| --- | --- | --- | --- |
| digital_1 (seen) | 267 / 633 (395) | 631 / 633 (631) | 609 / 633 (633) |
| digital_2 (seen) | 344 / 633 (433) | 624 / 633 (624) | 619 / 633 (628) |
| digital_3 (unseen) | 237 / 786 (329) | 61 / 786 (57) | 203 / 786 (281) |
| facedancer | 9 / 150 (14) | 52 / 150 (47) | 23 / 150 (45) |
| textdiffuser (unseen) | 130 / 149 (135) | 0 / 149 (0) | 115 / 149 (131) |
| Genuine rejected, digital templates | 52 / 633 (80) | 52 / 633 (44) | 40 / 633 (82) |
| Genuine rejected, other three templates | 18 / 300 (29) | 0 / 300 (0) | 7 / 300 (15) |

- The hybrid now meets the target closely (6.3-7.1%); the field-aware model is still above it (8.2%). Its thresholds are set per template on about 50-80 genuine captures from the other folds, so the 95% point rests on a few captures in the tail and is still estimated somewhat low. This is reported as it is; no further rule is tried on the same test folds.
- The price of the honest threshold is detection: the field-aware model catches 92 fewer digital_3 forgeries, the hybrid 78 fewer. On textdiffuser the field-aware model still catches 130 of 149 and the hybrid 115, against 0 for the supervised model.
- The supervised model was already close to 5% (7-9%), as its threshold came from separate validation cards; the new rule leaves it about the same.
- AUROC does not depend on the threshold and is unchanged.

## Demo artifacts at 384x576 (2026-12-16)

`bash scripts/export_demo_384.sh`. Thresholds at BPCER 5% on the fold-0 genuine captures the model never saw: portugal 1.717 (18 captures), turkiye 1.206. With so few captures the threshold is a rough estimate; it is meant for the demo, not as a reported operating point. Demo examples (Portuguese template): genuine 0.411 (not flagged); unseen-attack forgery 5.219 and face/name/date forgery 9.414 (flagged, top fields dob and doe); the former "missed" example now scores 2.689 and is flagged. A fold-0 digital_2 forgery with an evaluation score of 1.15 (below the threshold) replaces it as the missed example.

## TruFor under this project's protocol (2026-12-17)

Protocol pre-registered in `docs/decisions.md` (2026-12-16). Run on a Kaggle GPU (T4, full resolution, released weights, one condition per GPU, 8.4 h). All 3,284 raw and all 3,284 equalized images on Kaggle were byte-identical to the Mac copies the other models were evaluated on. `python -m src.evaluation.trufor_fantasyid_eval`; `results/fantasyid/trufor/comparison.json`. Differences: paired card bootstrap against field-aware PatchCore (384x576) and the hybrid (seed 42).

| Attack | TruFor, equalized [95% CI] | TruFor, raw | Field-aware − TruFor [95% CI] | Hybrid − TruFor [95% CI] |
| --- | --- | --- | --- | --- |
| digital_1 | 0.983 [0.978, 0.988] | 0.985 | −0.111 [−0.135, −0.087] | +0.001 [−0.011, +0.011] |
| digital_2 | 0.695 [0.680, 0.711] | 0.688 | +0.175 [+0.148, +0.199] | +0.291 [+0.273, +0.309] |
| digital_3 | 0.996 [0.994, 0.998] | 0.993 | −0.232 [−0.261, −0.204] | −0.293 [−0.320, −0.264] |
| facedancer | 0.639 [0.608, 0.673] | 0.613 | −0.169 [−0.217, −0.126] | +0.129 [+0.062, +0.193] |
| textdiffuser | 0.999 [0.997, 1.000] | 0.999 | −0.025 [−0.042, −0.011] | −0.032 [−0.052, −0.016] |

Error rates on the equalized images (APCER / BPCER):

| Attack | At TruFor's 0.5 cut-off | At the cross-fitted threshold |
| --- | --- | --- |
| digital_1 | 0.000 / 0.596 | 0.065 / 0.066 |
| digital_2 | 0.120 / 0.596 | 0.875 / 0.066 |
| digital_3 | 0.000 / 0.596 | 0.015 / 0.066 |
| facedancer | 0.207 / 0.610 | 0.960 / 0.017 |
| textdiffuser | 0.000 / 0.610 | 0.013 / 0.017 |

- The pre-registered expectation that TruFor's score would drop on equalized images is not confirmed: equalized and raw AUROC differ by at most 0.03. TruFor's high scores in the FantasyID paper (0.995 on its Attack-1, our digital_3; 0.999 on textdiffuser) are reproduced under our protocol and do not come from the compression difference.
- TruFor is clearly better than every model of this project on the text attacks digital_1, digital_3 and textdiffuser. Field-aware PatchCore is better only on digital_2 (+0.175), and the hybrid on digital_2 and facedancer.
- At TruFor's own 0.5 cut-off about 60% of the genuine captures are flagged, so the cut-off has to be calibrated; at the cross-fitted threshold its BPCER is 2-7%, and it then catches 98.5% of digital_3 and 98.7% of textdiffuser forgeries.
- Consequence for the claims: the one-class field-aware model generalizes to unseen attacks better than the supervised baseline trained on this dataset, but not better than a general forensic detector trained on large external manipulation data. Its remaining advantages are that it needs no forged training data, localizes the suspicious field, and is better on digital_2.

## 2026-12-26: Field-aware PatchCore hyperparameter search

Frozen WideResNet-50-2, full genuine memory, equalized JPEG inputs. At each patch,
average the k smallest Euclidean distances. Within each field, average its m
largest patch scores, then take the maximum standardized field score. The grid
crosses k ∈ {1, 3, 5, 9} with m ∈ {1, 3, 5}. Fitting uses only genuine images.
Selecting the pair uses labeled forgeries, so this stage is supervised.
The search does not fine-tune the backbone. See `docs/decisions.md` for tie breaks.

Intervals below are paired 95% percentile intervals for selected minus baseline,
using 5,000 resamples of test groups or cards with seed 42. They condition on the
fitted memory, chosen setting and calibration. A genuine 95th percentile on a
small validation set does not guarantee 5% false alarms on new data.

### SIDTD esp_id

Five-fold GroupKFold across 64 linked training groups (70 genuine, 83 forged).
At four false alarms on 70 genuine out-of-fold scores, detections increased
from 36 to 43 of 83. The winner was k=1, m=5. After refitting, 10 separate
genuine validation images set the thresholds.

| Setting | Threshold | Test AUROC | AP | TP | FN | FP | TN | Recall | BPCER | Field hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| k=1, m=1 | 1.91457 | 0.9296 | 0.9469 | 25 | 2 | 5 | 15 | 92.59% | 25% | 19/27 |
| k=1, m=5 | 1.95875 | 0.9444 | 0.9620 | 25 | 2 | 4 | 16 | 92.59% | 20% | 19/27 |

One genuine decision changed. Both detected 24/25 Inpaint & Rewrite and 1/2
Crop & Replace. The AUROC difference was +0.0148 (95% interval −0.0115 to
+0.0455). This sample gives limited evidence for an improvement. Re-running
the pilot reproduced its CSVs. Baseline AUROC matches the archived all-fields
run and the largest absolute score difference is 0.000114.

### FantasyID at 384×576

One card-grouped split across 13 templates. Memory uses 531 genuine captures
of 177 cards from folds 2–4. Fold 1 contributes 195 genuine and 270 forged
captures (135 each for digital_1 and digital_2) from 65 cards. Each template
has 9–24 genuine calibration images. Fold 0 contains 735 captures of 82 cards,
including 207 genuine. Each attack is compared with genuine captures of its
own templates, so the denominators overlap. These results describe a single
development split and should be kept separate from the historical five-fold results.

Validation selected k=5, m=5. On digital_1 and digital_2 together, detections
rose from 169/270 (62.59%) to 190/270 (70.37%). Both settings flagged 14/195
genuine captures across all templates. The grid reports 7.41% BPCER on the
matching templates only. The runner saved the choice before scoring fold 0.

Each pair below shows baseline → selected. Field hits count the highest-scoring
field matching an altered region on all forged captures regardless of alarm.

| Attack | AUROC | Detected | Recall | False alarms | Field hits |
| --- | --- | --- | --- | --- | --- |
| digital_1 | .8049 → .8069 | 89 → 100 / 141 | 63.12% → 70.92% | 30 → 33 / 141 | 133 → 126 |
| digital_2 | .8010 → .8094 | 90 → 103 / 141 | 63.83% → 73.05% | 30 → 33 / 141 | 127 → 126 |
| digital_3 | .7138 → .7223 | 78 → 86 / 180 | 43.33% → 47.78% | 30 → 33 / 141 | 128 → 129 |
| FaceDancer | .4995 → .4871 | 3 → 0 / 33 | 9.09% → 0% | 5 → 0 / 66 | 15 → 15 |
| TextDiffuser | .9288 → .9601 | 21 → 24 / 33 | 63.64% → 72.73% | 5 → 0 / 66 | 33 → 32 |

Counting each capture once, recall increased from 281/528 (53.22%) to 313/528
(59.28%), a gain of 6.06 percentage points (paired interval +2.44 to +10.08).
False alarms fell from 35/207 to 33/207 (16.91% to 15.94%, difference interval
−5.13 to +3.43 points). The digital attacks dominate the aggregate. On their
templates false alarms increased to 23.40%. On FaceDancer the selected model
missed every attack and ranked near chance. Field hits across all attacks fell
from 436 to 428. These trade-offs rule out a general improvement claim.

Reproduce with `bash scripts/run_field_hpo.sh`. Per-image scores, thresholds,
rankings and checks are local under `results/hpo` and `results/logs`.

## FantasyID 384×576 grouped cross-validation

Inner validation rotates one fold ahead of each outer test fold. Three genuine folds supply the memory. The new subset excludes pilot fold 0. The demo remains unchanged.

| Scope | k,m | Attack | TP before → after | FP before → after | AUROC before → after | Field hits before → after |
|---|---|---|---|---|---|---|
| pooled | varies | all | 1262 → 1332 / 2351 | 133 → 132 / 933 | 0.7985 → 0.8116 | 1866 → 1893 |
| pooled | varies | digital_1 | 377 → 410 / 633 | 96 → 104 / 633 | 0.8460 → 0.8581 | 582 → 587 |
| pooled | varies | digital_2 | 414 → 436 / 633 | 96 → 104 / 633 | 0.8478 → 0.8579 | 571 → 576 |
| pooled | varies | digital_3 | 329 → 344 / 786 | 96 → 104 / 633 | 0.7488 → 0.7574 | 537 → 554 |
| pooled | varies | facedancer | 17 → 14 / 150 | 37 → 28 / 300 | 0.4872 → 0.4864 | 44 → 40 |
| pooled | varies | textdiffuserft_bfei | 125 → 128 / 149 | 37 → 28 / 300 | 0.9592 → 0.9731 | 132 → 136 |
| new | varies | all | 981 → 1019 / 1823 | 98 → 99 / 726 | 0.8099 → 0.8218 | 1430 → 1465 |
| new | varies | digital_1 | 288 → 310 / 492 | 66 → 71 / 492 | 0.8583 → 0.8742 | 449 → 461 |
| new | varies | digital_2 | 324 → 333 / 492 | 66 → 71 / 492 | 0.8629 → 0.8743 | 444 → 450 |
| new | varies | digital_3 | 251 → 258 / 606 | 66 → 71 / 492 | 0.7604 → 0.7689 | 409 → 425 |
| new | varies | facedancer | 14 → 14 / 117 | 32 → 28 / 234 | 0.4816 → 0.4839 | 29 → 25 |
| new | varies | textdiffuserft_bfei | 104 → 104 / 116 | 32 → 28 / 234 | 0.9658 → 0.9764 | 99 → 104 |
| 0 | 5,5 | all | 281 → 313 / 528 | 35 → 33 / 207 | 0.7608 → 0.7778 | 436 → 428 |
| 1 | 1,5 | all | 289 → 286 / 501 | 30 → 27 / 195 | 0.7986 → 0.8204 | 395 → 411 |
| 2 | 5,5 | all | 247 → 279 / 471 | 26 → 28 / 186 | 0.8064 → 0.8123 | 342 → 346 |
| 3 | 1,5 | all | 246 → 242 / 437 | 24 → 27 / 174 | 0.8107 → 0.8197 | 344 → 353 |
| 4 | 1,5 | all | 199 → 212 / 414 | 18 → 17 / 171 | 0.8262 → 0.8364 | 349 → 355 |

Paired 95% card bootstrap intervals for absolute rate changes, conditional on fitted models. Attack rows may share genuine images.

- pooled auc +0.0131 [+0.0076, +0.0189]
- pooled recall +0.0298 [+0.0142, +0.0459]
- pooled bpcer -0.0011 [-0.0171, +0.0152]
- new auc +0.0119 [+0.0059, +0.0182]
- new recall +0.0208 [+0.0049, +0.0373]
- new bpcer +0.0014 [-0.0152, +0.0187]

## Top-m with the four-fold memory (2026-12-27)

Rule pre-registered in `docs/decisions.md` (2026-12-26). `bash scripts/run_topm.sh` on the Mac; field-aware PatchCore at 384x576 with k = 1, the field score being the mean of the m largest patch distances. For all 13 templates m = 1 reproduces the reported scores exactly (largest difference 0.0), so the three settings differ only in m.

Seen-attack mean AUROC (digital_1 and digital_2): m = 1 0.8707, m = 5 0.8852, m = 9 0.8874. The gain of m = 9 is +0.017, above the 0.01 margin, so by the rule **m = 9 replaces m = 1**.

AUROC, paired 95% card-bootstrap intervals; caught and rejected at the cross-fitted thresholds:

| Attack | Used for selection | m = 1 | m = 5 | m = 9 | m = 9 − m = 1 [95% CI] | Caught, m = 1 → 9 | Genuine rejected, m = 1 → 9 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| digital_1 | yes | 0.872 | 0.887 | 0.888 | +0.016 [+0.008, +0.025] | 267 → 301 / 633 | 52 → 52 / 633 |
| digital_2 | yes | 0.869 | 0.883 | 0.887 | +0.017 [+0.011, +0.024] | 344 → 362 / 633 | 52 → 52 / 633 |
| digital_3 | no | 0.764 | 0.781 | 0.792 | +0.028 [+0.019, +0.038] | 237 → 245 / 786 | 52 → 52 / 633 |
| facedancer | no | 0.470 | 0.480 | 0.482 | +0.012 [+0.000, +0.026] | 9 → 9 / 150 | 18 → 17 / 300 |
| textdiffuser | no | 0.974 | 0.984 | 0.988 | +0.015 [+0.007, +0.025] | 130 → 138 / 149 | 18 → 17 / 300 |

Hybrid with the new field-aware scores (same supervised logits; AUROC as the mean of seeds 42, 43 and 44; difference from a paired card bootstrap of that mean, 1,000 resamples):

| Attack | Supervised | Hybrid, m = 1 | Hybrid, m = 9 | Difference [95% CI] | Caught, seed 42, m = 1 → 9 |
| --- | --- | --- | --- | --- | --- |
| digital_1 | 0.997 | 0.982 | 0.985 | +0.003 [+0.000, +0.007] | 609 → 607 / 633 |
| digital_2 | 0.994 | 0.986 | 0.988 | +0.003 [+0.000, +0.007] | 619 → 621 / 633 |
| digital_3 | 0.499 | 0.697 | 0.727 | +0.030 [+0.020, +0.040] | 203 → 194 / 786 |
| facedancer | 0.868 | 0.772 | 0.778 | +0.005 [−0.006, +0.017] | 23 → 24 / 150 |
| textdiffuser | 0.510 | 0.967 | 0.985 | +0.018 [+0.009, +0.030] | 115 → 131 / 149 |

Hybrid BPCER on the digital-attack templates at the cross-fitted thresholds: 0.063 / 0.063 / 0.071 before, 0.058 / 0.062 / 0.074 with m = 9 (seeds 42 / 43 / 44).

Against TruFor on the equalized images (1,000 resamples):

| Attack | TruFor | Field-aware, m = 9 − TruFor [95% CI] | Hybrid (seed 42), m = 9 − TruFor [95% CI] |
| --- | --- | --- | --- |
| digital_1 | 0.983 | −0.095 [−0.119, −0.072] | +0.003 [−0.006, +0.012] |
| digital_2 | 0.695 | +0.192 [+0.167, +0.215] | +0.294 [+0.276, +0.309] |
| digital_3 | 0.996 | −0.204 [−0.233, −0.175] | −0.263 [−0.289, −0.235] |
| facedancer | 0.639 | −0.157 [−0.200, −0.112] | +0.136 [+0.070, +0.198] |
| textdiffuser | 0.999 | −0.011 [−0.020, −0.003] | −0.013 [−0.024, −0.004] |

- The gain is also present on digital_3 and textdiffuser, which took no part in the choice of m. Within templates, m = 9 is better than m = 1 on 8, 10 and 8 of the ten digital-attack templates (digital_1, digital_2, digital_3).
- At a fixed false-alarm rate the gain on digital_3 is small: 8 more of 786 forgeries for the field-aware model, and 9 fewer for the hybrid of seed 42 (which also rejects 3 fewer genuine captures). About 69% of digital_3 forgeries still pass the field-aware model.
- Face swaps (facedancer) remain at chance for the field-aware model.
- The conclusions against TruFor do not change: it stays better on digital_1 and digital_3 than the field-aware model and slightly better on textdiffuser; the field-aware model is better on digital_2.
- m = 9 is again the largest value tried. By the rule no further value is tried on FantasyID, so it is not claimed to be the best m.
- digital_1 and digital_2 are development numbers. The unseen-attack results of the earlier three-fold search had been seen before this rule was written, so digital_3 and textdiffuser are not a fully untouched test here.

## Constant fields on SIDTD (2026-12-30)

A check of existing scores, made after the results were known: fields printed identically on every genuine card (nationality, country code, document type, issuing authority) have almost no spread, which made the demo models unstable (`docs/decisions.md`, 2026-12-27). No FantasyID template has a text field of this kind, so the FantasyID results are not affected. On SIDTD, 8 of the 10 document types have one or more (none in `est_id` and `rus_internalpassport`). The document score was recomputed from the saved field scores without them (`python -m src.evaluation.constant_fields`; bootstrap over linked source groups, 2,000 replicates).

| Forgeries | n | All fields | Without constant fields | Difference [95% CI] |
| --- | --- | --- | --- | --- |
| Inpaint & Rewrite | 214 | 0.851 | 0.834 | -0.017 [-0.033, -0.004] |
| Crop & Replace | 30 | 0.737 | 0.631 | -0.106 [-0.258, -0.005] |
| All | 244 | 0.837 | 0.809 | -0.028 [-0.048, -0.011] |
| All, altered field constant | 26 | 0.843 | 0.646 | -0.197 [-0.302, -0.093] |
| All, altered field varies | 218 | 0.837 | 0.829 | -0.008 [-0.024, +0.005] |

- Most of the drop comes from the 26 forgeries that alter a constant field: once the field is left out, the model cannot see them. For the other 218 the interval includes zero.
- The reported SIDTD results stay as they are (all annotated fields, as defined before the test). The Crop & Replace result depends on whether constant fields are scored and rests on 30 images.
- Leaving constant fields out is therefore not a general fix: it removes a source of false alarms and also hides edits of those fields. A minimum spread, or a direct comparison with the fixed text, is left for later work.

## One decision for all attacks: pooled systems on FantasyID (2027-01-02)

The tables above are split by attack type. In use the attack is not known, so here every image gets one decision: all 3,284 images (362 cards) are pooled and each system uses its cross-fitted threshold (5% BPCER target on the genuine captures of the other folds). Computed from saved scores after the per-attack results were known; no model was run and no setting was chosen from it (`python -m src.evaluation.pooled_systems`, 1,000 card bootstrap samples).

| System (seed 42) | AUROC [95% CI] | Caught / 2,351 | Recall | False alarms / 933 | BPCER | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Field-aware, m = 9 | 0.840 [0.824, 0.857] | 1,055 | 0.449 | 69 | 0.074 | 0.939 | 0.607 |
| Supervised | 0.805 [0.797, 0.813] | 1,359 | 0.578 | 49 | 0.053 | 0.965 | 0.723 |
| Hybrid, m = 9 | 0.895 [0.884, 0.906] | 1,577 | 0.671 | 45 | 0.048 | 0.972 | 0.794 |
| TruFor | 0.892 [0.885, 0.898] | 1,598 | 0.680 | 47 | 0.050 | 0.971 | 0.800 |

Hybrid with the other seeds: AUROC 0.894 and 0.892, caught 1,551 and 1,533, false alarms 46 and 52.

Hybrid by capture device (seed 42):

| Device | Genuine | Forged | AUROC | Recall | BPCER | TruFor AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| Huawei phone | 311 | 783 | 0.887 | 0.642 | 0.045 | 0.865 |
| iPhone 15 Pro | 211 | 684 | 0.890 | 0.706 | 0.081 | 0.961 |
| iPhone 15 | 100 | 100 | 0.898 | 0.570 | 0.020 | 0.871 |
| Scanner | 311 | 784 | 0.900 | 0.681 | 0.039 | 0.865 |

- The hybrid is above both of its parts: AUROC +0.045 to +0.066 against the field-aware model and +0.079 to +0.103 against the supervised one (95% intervals of the paired difference).
- Hybrid and TruFor do not differ overall (AUROC difference −0.009 to +0.016, recall −0.033 to +0.014). They fail on different attacks: the hybrid on digital_3, TruFor on digital_2.
- digital_1 and digital_2 took part in the supervised training and in the choice of m and of the resolution, and the pooled numbers depend on the mix of attacks in the dataset. The per-attack tables remain the evidence on unseen attacks.
- The iPhone 15 captures come from other templates and attacks than those of the other phones, so the device rows do not isolate the effect of the device.

## Three-source decision: hybrid and TruFor together (2027-01-02)

Rule written in `docs/decisions.md` before it was computed: the document score is the largest of the standardised supervised, field-aware and TruFor scores, with the same cross-fitted threshold as the hybrid. Saved scores only, 1,000 card bootstrap samples (`python -m src.evaluation.three_source`). The last two rows were added afterwards to show what each arm contributes.

| System (seed 42) | AUROC [95% CI] | Caught / 2,351 | Recall | False alarms / 933 | BPCER | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid | 0.895 [0.884, 0.906] | 1,577 | 0.671 | 45 | 0.048 | 0.972 | 0.794 |
| TruFor | 0.892 [0.885, 0.898] | 1,598 | 0.680 | 47 | 0.050 | 0.971 | 0.800 |
| Three-source | 0.972 [0.966, 0.978] | 2,158 | 0.918 | 44 | 0.047 | 0.980 | 0.948 |
| Supervised + TruFor | 0.980 [0.975, 0.985] | 2,198 | 0.935 | 50 | 0.054 | 0.978 | 0.956 |
| Field-aware + TruFor | 0.928 [0.919, 0.937] | 1,793 | 0.763 | 47 | 0.050 | 0.974 | 0.856 |

Three-source with seeds 43 and 44: AUROC 0.972 and 0.971, caught 2,133 and 2,118, false alarms 48 and 48.

AUROC / recall by attack (seed 42, same thresholds):

| Attacks | Forged | Supervised | Field-aware | Hybrid | TruFor | Three-source |
| --- | --- | --- | --- | --- | --- | --- |
| seen (digital_1, digital_2) | 1,266 | 0.996 / 0.991 | 0.887 / 0.524 | 0.988 / 0.970 | 0.839 / 0.530 | 0.989 / 0.983 |
| unseen text (digital_3, textdiffuser) | 935 | 0.552 / 0.062 | 0.826 / 0.410 | 0.800 / 0.348 | 0.997 / 0.985 | 0.991 / 0.956 |
| digital_1 | 633 | 0.997 / 0.997 | 0.888 / 0.476 | 0.987 / 0.959 | 0.983 / 0.935 | 0.992 / 0.992 |
| digital_2 | 633 | 0.995 / 0.986 | 0.887 / 0.572 | 0.989 / 0.981 | 0.695 / 0.125 | 0.985 / 0.975 |
| digital_3 | 786 | 0.500 / 0.074 | 0.792 / 0.312 | 0.733 / 0.247 | 0.996 / 0.985 | 0.988 / 0.949 |
| textdiffuserft_bfei | 149 | 0.509 / 0.000 | 0.988 / 0.926 | 0.985 / 0.879 | 0.999 / 0.987 | 0.999 / 0.993 |
| facedancer | 150 | 0.891 / 0.307 | 0.482 / 0.060 | 0.775 / 0.160 | 0.639 / 0.040 | 0.779 / 0.127 |

- Against the hybrid: AUROC +0.067 to +0.085, recall +0.229 to +0.265. Against TruFor: AUROC +0.073 to +0.087, recall +0.223 to +0.253 (95% intervals of the paired difference).
- The gain comes from the supervised network and TruFor. Without the field-aware arm the result is slightly better (three-source minus supervised + TruFor: AUROC −0.012 to −0.004, recall −0.025 to −0.010). Next to TruFor the field-aware arm does not raise detection; it names the field to inspect.
- The field suggested by the field-aware arm is an altered one in 92.3% of the forgeries caught by the hybrid and in 88.0% of those caught by the three-source decision.
- FaceDancer stays the weak point of every combination.
- Exploratory: the per-attack results of each source were known when the rule was written.
- Turkish template (252 attacks, 75 genuine captures of 25 cards): 249 caught, 1 false alarm, AUROC 0.999.
- By device (AUROC / recall / BPCER): Huawei 0.969 / 0.916 / 0.035, iPhone 15 Pro 0.988 / 0.984 / 0.085, iPhone 15 0.908 / 0.620 / 0.020, scanner 0.971 / 0.901 / 0.042.

## Processing time for one image (2027-01-02)

`python -m src.evaluation.latency` on two cores of an Intel Xeon at 2.30 GHz, without a GPU, PyTorch 2.16. Random weights and a random memory bank of the real size (33 to 99 reference images per FantasyID template and fold, median 57). Median of 10 runs for the networks and 3 for the search.

| Step | Median (s) |
| --- | --- |
| EfficientNet-B0, 256×384 | 0.03 |
| WideResNet-50-2 features, 384×576 | 0.37 |
| Nearest neighbour, 33 reference images | 7.1 |
| Nearest neighbour, 57 reference images | 12.9 |
| Nearest neighbour, 99 reference images | 20.6 |

The search takes 97% of the 13.3 s at the median bank size. The script uses MPS or CUDA when available.

## Chance level of the field hit rate (2027-01-02)

A hit means that the field suggested by the field-aware model is one of the altered fields. An attack that alters many fields is easier to hit, so the rate is compared with picking one of the template's fields at random (`python -m src.evaluation.field_hit_chance`, saved predictions and annotations only).

| Forgeries | n | Altered / template fields (mean) | Random choice | Hit, selected by inner validation | Hit, m = 9 | m = 9 minus random [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| all | 2,351 | 3.7 / 7.6 | 52.2% | 80.5% | 84.4% | +32.2 [29.9, 34.5] points |
| digital_1 | 633 | 4.6 / 7.7 | 65.2% | 92.7% | 96.5% | +31.3 [28.5, 33.8] points |
| digital_2 | 633 | 4.2 / 7.7 | 58.1% | 91.0% | 93.4% | +35.2 [32.7, 37.7] points |
| digital_3 | 786 | 3.0 / 7.7 | 43.0% | 70.5% | 76.0% | +33.0 [28.8, 36.7] points |
| facedancer | 150 | 1.9 / 7.3 | 26.1% | 26.7% | 29.3% | +3.2 [-6.0, 12.0] points |
| textdiffuser | 149 | 3.4 / 7.4 | 47.3% | 91.3% | 95.3% | +48.0 [43.9, 51.5] points |
| caught by the hybrid | 1,577 | 4.1 / 7.5 | 58.7% | 89.5% | 92.3% | +33.6 [31.4, 36.0] points |
| caught by the three-source decision | 2,158 | 3.8 / 7.7 | 53.9% | 84.0% | 88.0% | +34.0 [31.6, 36.3] points |

- On every text attack the suggested field is right far more often than a random one. On facedancer it is not: there the suggestion carries no information.
- TruFor also outputs a localisation map. Its maps were not saved, so the two are not compared on localisation.
