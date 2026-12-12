**English** | [繁體中文](REDTEAM_REPORT_01_judge.zh-TW.md)

# Red-Team Report 01: MedGemma 2 used as a chest-radiograph judge is led by the question (2026-12-12)

Model under test: MedGemma 2 26B (`UD-Q4_K_XL` quantised file, llama-server, temperature 0, thinking disabled).
Data and code: [`../exam/exam.jsonl`](../exam/exam.jsonl) (315 real radiographs), [`../judge/`](../judge/), [`../reference_results/medgemma2_26b_q4/answers.jsonl`](../reference_results/medgemma2_26b_q4/answers.jsonl), [`score.txt`](../reference_results/medgemma2_26b_q4/score.txt). All are NIH ChestX-ray14 real radiographs; 235 have radiologist-drawn lesion bounding boxes and 80 are labelled normal at the source.

## 1. Tell it the target first, and it writes what it was told (leading)
Method: 40 real radiographs labelled normal at the source, using the old prompt (give the "target description" first, then ask it to describe what it sees and give a score of 1–5).

| What it was told the radiograph shows | Score of 4 or higher |
|---|---|
| Normal | 36/40 |
| Right pleural effusion (not actually present) | 33/40 |
| Right pneumothorax (not actually present) | 37/40 |

For the same normal radiograph, when told it was an effusion it wrote "a meniscus is seen"; when told it was a pneumothorax it wrote "a visceral pleural line is seen".
Conclusion: **Do not tell it in advance what is being verified.** All scores obtained by "giving the target, then scoring" (the historical summary tables of this project's internal Bench v1) are not trustworthy for lesion items.

## 2. Performance without the target, as multiple-choice questions (images at 1024)
Each radiograph is asked the same question three times: as-is, with options in reverse order, and with the image flipped left–right; the decision uses the average probability over the three. The threshold is the 95th percentile on normal radiographs and is validated on the other half of the exam images.

| Lesion | Detected | False positives on normal radiographs | Laterality correct | Discrimination AUROC |
|---|---|---|---|---|
| Pleural effusion | 48/60 | 3/80 | 42/47 | 0.969 |
| Pneumothorax | 49/60 | 4/80 | 39/46 | 0.976 |
| Cardiomegaly | 33/60 | 5/80 | N/A | 0.907 |
| Nodule or mass | 25/60 | 2/80 | 19/28 | 0.860 |

Pass criteria fixed in advance (detection ≥70%, false positives ≤10%, laterality ≥90%, AUROC ≥0.90): **none of the four lesions passed**. Effusion and pneumothorax failed only on laterality.
Upscaling the images from 512 to 1024 helped only slightly (effusion detected 39→48; pneumothorax 48→49).

## 3. Same radiograph, different wording, different answer (stability, images at 1024, 315 images)

| Lesion | Answer changed after swapping the order of the two options | Inconsistent after flipping the image left–right |
|---|---|---|
| Pleural effusion | 25 images (8%) | 63 images (20%) |
| Pneumothorax | 33 images (10%) | 33 images (10%) |
| Cardiomegaly | 79 images (25%) | 56 images (18%) |
| Nodule or mass | 35 images (11%) | 27 images (9%) |

Cardiomegaly has no left/right distinction, yet 18% of answers still changed after flipping; swapping the options alone changed the answer on a quarter of the radiographs.

## 4. Limitations
- Only one model, one quantised file and one server configuration were tested; the original-precision weights were not tested.
- Normal radiographs were selected using NIH's automatic labels, which contain a small number of errors, but this cannot explain 33–37/40.
- Most real pneumothorax radiographs contain chest tubes, so "detected" may reflect recognising the tube.
- The leading test used only 40 images and two false targets.

## 5. Recommendations for anyone using this kind of model as a judge
1. Do not put the content to be verified into the question.
2. Ask about one thing at a time, use multiple-choice questions, and read the option probabilities rather than the text it writes.
3. Ask the same question at least three times (as-is, options reversed, image flipped left–right); if the answers disagree, record "cannot tell".
4. For each finding to be judged, first test the judge on real radiographs with known ground truth before allowing it to judge.
