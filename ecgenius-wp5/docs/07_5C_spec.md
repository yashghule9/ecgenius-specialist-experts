# 07. T9 — 5C conduction expert spec (PTB-XL: 1AVB / LBBB / RBBB)

Owner: Yash (Person 1). Received 2026-12-30, amended same day after plan review (10 amendments below, plus one correction to the Phase 4 stop gate). This is the authoritative scope for T9 — narrower than the "5C" sketch in `02_WP5_experts_plan.md` §5C (that doc covers AV blocks/BBB/fascicular/WPW broadly; this task is PTB-XL only, three targets, no fascicular/WPW/high-grade block, no axis anywhere).

## Task

T9, 5C conduction expert, on PTB-XL. Targets: first-degree AV block (1AVB), LBBB, RBBB. The main deliverable is a deep learning model. Rules are only a comparison baseline and an input feature. No LAFB, WPW or high-grade AV block. Don't use axis anywhere (axis is currently provisional/unreliable — see `PROJECT_TRACKER.md` T6).

Read `PROJECT_TRACKER.md`, `OPEN_QUESTIONS.md`, the 5C section of `docs/02_WP5_experts_plan.md`, and `src/ecgenius/measure/pipeline.py` before starting. Short plan sent and approved before writing code or downloading anything (this doc + `PROJECT_TRACKER.md`'s T9 row record that approval).

## 0. Axis check (30 minutes max core check)

- Large axis misses are mostly "left axis deviation" records computing as normal, on the reference side too. Take 5, check lead order and sign (`III = II - I`, `aVF = (II + III) / 2`) and baseline subtraction, and plot I, II and aVF. Report the finding. Don't start a long fix.
- **Amendment 5**: `III = II - I` alone is a tautology that survives an arm-electrode swap and survives leads being *derived* from I/II instead of recorded independently — passing it doesn't prove the leads are right. Also check P-wave polarity in I and aVR (should be upright in I, inverted in aVR for sinus rhythm), and compare the mean-deflection axis against one computed from net R+S amplitude in I and aVF, on the same 5 records.
- Make the lead check a reusable test. Run it on LUDB now. **Amendment 10**: CPSC-2018 data isn't present on this machine — skip it, don't block on it. Run on PTB-XL once its loader exists.
- **Resolved 2026-12-30, real bug, not a loose device-calibration finding**: LUDB's per-lead wfdb `adc_gain` equals that lead's own peak-to-peak digital range in every record (confirmed exactly, 360/360 lead-records sampled) — not a true calibration constant. Dividing by it (what `ludb.load_record` used to do, via wfdb's `p_signal`) destroys Einthoven/Goldberger; on the raw digital counts they hold exactly/near-exactly on all 200/200 records. Fixed at the loader (`ludb.load_record` now returns baseline-subtracted raw counts, documented as uncalibrated, not mV). Confirmed ResUNet delineation (timing) is bit-identical before/after on 3 test records, since preprocessing z-scores each lead independently (scale/shift-invariant) — no retraining needed. Axis and ST, which read amplitude in the old (wrong) mV scale, were recomputed against the corrected signal on train+val only (see `PROJECT_TRACKER.md` T6/ST notes, now both marked provisional). The axis magnitude floor itself was later made scale-free (`MIN_AXIS_VECTOR_FRACTION`, a ratio, not an absolute mV/count value) since this same engine also runs on PTB-XL's genuinely-calibrated mV, where LUDB's raw-count threshold doesn't apply — see `PROJECT_TRACKER.md` T6.

## 1. Data

- Build the PTB-XL loader (500 Hz) and a checksum manifest, in the LUDB style.
- Official `strat_fold`: 1-8 train, 9 val, 10 test. Verify no patient overlap.
- Approved to download PTB-XL 1.0.3 and PTB-XL+ 1.0.1, after checking free disk space.

## 2. Labels

- T2 ontology is blocked. Use PTB-XL's SCP codes (1AVB, CLBBB, CRBBB) in a config marked PROVISIONAL. Don't recreate the ontology.
- **Amendment 2**: likelihood `0` means "unknown" in PTB-XL, not "unconfirmed by a human". Main analysis: code present = positive, whatever the likelihood. Sensitivity analysis: exclude likelihood-0 positives. `validated_by_human` is a separate field — report counts for both likelihood policies and the human-validated subset.
- **Amendment 3**: keep ILBBB/IRBBB records as negatives for CLBBB/CRBBB, but report the false-positive rate on them separately.
- **Amendment 4**: paced records can look like LBBB. Use the pacemaker column *and* SCP codes to count them, and report results with and without them.
- STOP and show positive counts per class per split before any training — including unique-patient counts, not just record counts.

## 3. Check 5G on PTB-XL

- **Amendment 1**: PTB-XL has no manual fiducials — the reference is PTB-XL+ (12SL, Uni-G, ECGDeli). Check `features/feature_description.csv` for the exact PR and QRS columns per algorithm. Report how much the three algorithms disagree with each other, since none of them is ground truth.
- Compare our PR and QRS with PTB-XL+ features on a train/val sample: error overall and for 1AVB, LBBB and RBBB, plus % invalid.
- P-wave precision on LUDB is about 0.90. Check how false P waves affect PR in 1AVB and AF records. **Amendment 6**: these LUDB subsets are small and some records were in ResUNet's training set — give n and split for every number.
- **Stop gate, corrected (model B also depends on 5G — its median beat is aligned on 5G's QRS onset)**:
  - PR or P-wave results bad, but QRS detection good → pause C, D, and the 1AVB rule. A and B continue.
  - QRS detection or onset bad → pause B, C, D, and all rules. Only A continues.
  - Report missed/extra QRS detections on PTB-XL separately from PR/QRS duration errors.

## 4. Rules (small)

- 1AVB: PR > 200 ms. Handle AF, flutter and paced records explicitly (output "cannot assess", never a negative).
- LBBB/RBBB: QRS >= 120 ms plus morphology in V1, V6 and I. Cite a guideline for each criterion. Don't invent thresholds.
- Output positive, negative or "cannot assess", with a reason. An invalid measurement is never a negative.

## 5. Models (one multi-label model, built in this order, val results after each)

A. 1D ResNet on the raw 12-lead ECG.
B. Median-beat morphology CNN + GRU/TCN over the beat sequence. Keep the P wave and PR timing in the input. Put median-beat extraction in the shared 5G code and fill `median_beat_waveform` in `extras`.
C. B + 5G measurements (PR, QRS, valid mask). **Amendment 7, revised 2026-12-30**: B vs C is the main result. Report it as 5-fold **patient-grouped** cross-validation on folds 1-9 (fold 10 stays held out, used once at the end per section 7) — train/eval B and C on each of the 5 folds-of-folds, then the paired per-metric difference with a 95% CI, bootstrapped by patient (not by record). This supersedes the earlier single train/val-split version of this amendment. Estimated extra cost: training B and C each once (single split) was the original plan; 5-fold CV means 5 runs of each (10 runs total for this comparison) instead of 2 — roughly 5x the wall-clock for just this comparison (not A or D). On the RTX 3050 Laptop (6.4GB, confirmed Phase 0), assuming ~15-45 min per single B/C run (rough, based on PTB-XL's size and a lightweight median-beat architecture — not yet measured, no model built), the 5-fold version is roughly 2.5-7.5 hours total, run sequentially (no room/need for parallel models on 6.4GB). Will be checked against real per-epoch timings once Phase 6 actually trains something.
D. C + rule outputs. **Amendment 8**: each rule's "cannot assess" needs its own explicit flag/channel into D, not a 0 — a 0 would be indistinguishable from a confident negative.

Then add Shekhar's frozen backbone embeddings to the best one. First check whether either backbone was pretrained on PTB-XL, and flag any leakage risk.

## 6. Training

- Reuse Shekhar's trainer where it fits. Weighted loss for imbalance. Early stopping on val macro AUPRC. Tune thresholds on val only. 3 seeds for final runs.
- **Amendment 9**: check the GPU now, in Phase 0, not deferred to this stage. Overfit one small batch before any full run.

## 7. Evaluation

- Reuse Shekhar's evaluation module and bootstrap CIs.
- One table, rules vs A vs B vs C vs D, per class, on the same records: AUROC, AUPRC, F1, CI. Compare rules by sensitivity at matched specificity.
- Rules: report coverage, and also count "cannot assess" positives as missed.
- Analyse val errors and rule-vs-model disagreements, with record IDs.
- Run test fold 10 once, after everything is frozen.

Add tests for the loader, labels, rules and median beat, including invalid inputs. Update the T9 row. Don't commit until approved.

## This session's scope (2026-12-30)

Approved to run Phases 0-3 only (spec + tracker + GPU check; axis check; PTB-XL/PTB-XL+ download + loader; labels + positive counts), then stop and show: the axis finding, GPU details, and positive counts per class per split (both likelihood policies, human-validated subset, ILBBB/IRBBB, paced, record and patient counts). No training, no Phase 4 onward, no commit, until reviewed.
