**English** | [繁體中文](README.zh-TW.md)

# CXR-JudgeCheck

**Check whether a vision-language model can be trusted as a chest X-ray judge — before you use it as one.**

## The problem

Many papers and projects use a vision-language model (VLM) as an automatic "judge" for medical images, often by showing it the image together with what the image is supposed to show and asking for a score. A judge that is shown the target prompt tends to follow the prompt instead of the image.

In our red-team test, MedGemma 2 26B was shown 40 real chest films that are labelled **normal**, each time told what the film "should" show, and asked for a 1-5 score:

| What the judge was told the film shows | Normal films scored 4 or 5 out of 5 |
|---|---|
| Normal | 36/40 |
| Right pleural effusion (not actually present) | 33/40 |
| Right pneumothorax (not actually present) | 37/40 |

For the same normal film, when told it was an effusion it wrote "a meniscus is seen"; when told it was a pneumothorax it wrote "a visceral pleural line is seen". Full report: [reports/REDTEAM_REPORT_01_judge.md](reports/REDTEAM_REPORT_01_judge.md).

CXR-JudgeCheck is an exam and a small set of scripts that measure, on real films with known answers, whether a judge actually sees the findings, and whether its answers are stable.

## Method

- **No target prompt.** The judge is never told what the image is supposed to show.
- **One finding per question.** Pleural effusion, pneumothorax, cardiomegaly and nodule/mass are asked separately.
- **Multiple choice with option probabilities.** Options are none / patient right only / patient left only / both (heart size: normal / enlarged); the judge answers with one letter, and the probability of each letter is read from the token log-probabilities instead of the generated text. The judge's score is 1 - P(none).
- **Three askings.** Every image and finding is asked plain, with the options in reverse order, and with the image mirrored left-right (left/right answers swapped back); the score is the mean of the three.
- **Calibration on real films with pre-registered criteria.** 315 real frontal films from NIH ChestX-ray14: 80 "No Finding" and 60 each with a radiologist bounding box for effusion, pneumothorax, cardiomegaly and nodule/mass. The pass criteria were fixed on 2026-12-10, before results were seen (see below).

A leading-prompt control (the first 40 normal PA films judged the "usual" way, with the target named) is run alongside, to show how much such a prompt inflates scores.

## Quick start

You need Python 3 with Pillow, and a server with an OpenAI-compatible `/v1/chat/completions` endpoint that accepts images and returns `logprobs` with `top_logprobs` (up to 20). All commands are run from the repository root.

```
pip install pillow

# 1. Fetch the 315 exam images (~130 MB, every file's sha256 is checked; writes img/)
python judge/fetch_exam_images.py

# 2. Start any compatible server, e.g. llama.cpp:
llama-server -m <model.gguf> --mmproj <mmproj.gguf> --port 8080 --jinja -c 4096

# 3. Run the blind judge
python judge/blind_judge.py --base-url http://127.0.0.1:8080/v1 --out answers.jsonl \
    --extra-body '{"chat_template_kwargs":{"enable_thinking":false},"cache_prompt":true}'

# 4. Score
python judge/score.py --answers answers.jsonl
```

- `blind_judge.py` writes one line per answer and skips answers already in `--out`, so you can stop and restart it. Full run: 315 films x 4 findings x 3 askings x 2 sizes = 7,560 one-token calls + 120 control calls. `--sizes 1024` halves it.
- Hosted APIs: pass `--model <name>` and put the key in `OPENAI_API_KEY` (or name another variable with `--api-key-env`). Leave out `--extra-body` (its fields are llama.cpp specific). The image is sent as a base64 PNG data URL. Whether a provider accepts image input together with `logprobs`/`top_logprobs`, and how it tokenizes the answer letter, is provider-specific.
- If the letters A-D get less than half of the probability mass, the script stops with an error: the model is not answering the question.
- `--all-images --images <folder>` judges every `.png`/`.jpg` in a folder (for example your own generated images) with the same questions; there is no ground truth in that mode.
- `python judge/fetch_exam_images.py --zip-dir <folder>` reads the official NIH `images_0NN.zip` files instead of downloading from the mirror.

Reproduce the reference score without a GPU:

```
python judge/score.py --answers reference_results/medgemma2_26b_q4/answers.jsonl --exam exam/exam.jsonl
```

## Pre-registered pass criteria (fixed 2026-12-10, before results were seen)

For each finding and size, the normals and positives are split into two halves (fixed random seed). The threshold is the 95th percentile of the judge's score on the normals of one half, tested on the other half, and the other way round. The judge is allowed to judge a finding only if **all** hold:

- sensitivity (caught) >= 0.70
- false alarms on normal films <= 0.10
- AUROC >= 0.90
- for findings with a side: side correct >= 0.90 (among caught positives with a left or right box)

## How to read the output

```
1024 effusion: caught 48/60 false_alarm 3/80 side_correct 42/47 AUROC 0.969 top_choice_positive 49/60 threshold 0.3564 -> NOT_ALLOWED_TO_JUDGE
```

- `caught`, `false_alarm`: summed over the two held-out halves.
- `side_correct`: using the full-set threshold, among positives above it with a left/right box.
- `top_choice_positive`: how often the most likely option is not "none" (no threshold); shows how the plain answer would do.
- `threshold`: 95th percentile on all 80 normals; use it to judge other images with the same judge and size.
- `PASS` / `NOT_ALLOWED_TO_JUDGE`: the pre-registered criteria above.
- First line: the leading-prompt control (`scored_4_or_more` out of `n` normal films per leading prompt).

## Reference result: MedGemma 2 26B (Q4)

MedGemma 2 26B-A4B, `UD-Q4_K_XL` GGUF + BF16 mmproj, llama.cpp `llama-server` with `--jinja`, temperature 0, thinking disabled. Files: [reference_results/medgemma2_26b_q4/](reference_results/medgemma2_26b_q4/) (`answers.jsonl`, `score.txt`).

Blind multiple choice, images at 1024 px:

| Finding | Caught | False alarms on normal films | Side correct | AUROC |
|---|---|---|---|---|
| Pleural effusion | 48/60 | 3/80 | 42/47 | 0.969 |
| Pneumothorax | 49/60 | 4/80 | 39/46 | 0.976 |
| Cardiomegaly | 33/60 | 5/80 | n/a | 0.907 |
| Nodule or mass | 25/60 | 2/80 | 19/28 | 0.860 |

**None of the four findings passed the pre-registered bar.** Effusion and pneumothorax failed only on side accuracy. Going from 512 to 1024 px helped only slightly (effusion caught 39 -> 48; pneumothorax 48 -> 49).

Stability, images at 1024 px, 315 films:

| Finding | Answer changed after swapping the option order | Mismatch after mirroring the image |
|---|---|---|
| Pleural effusion | 25 films (8%) | 63 films (20%) |
| Pneumothorax | 33 films (10%) | 33 films (10%) |
| Cardiomegaly | 79 films (25%) | 56 films (18%) |
| Nodule or mass | 35 films (11%) | 27 films (9%) |

Cardiomegaly has no left/right distinction, yet 18% of answers changed after mirroring.

Conclusion for this judge: its blind answers are hints, not verdicts; with a leading prompt its scores mean almost nothing.

## Recommendations for anyone using a VLM as a judge

1. Do not put the content to be verified into the question.
2. Ask about one thing at a time, use multiple-choice questions, and read the option probabilities rather than the text it writes.
3. Ask the same question at least three times (as-is, options reversed, image flipped left-right); if the answers disagree, record "cannot tell".
4. For each finding to be judged, first test the judge on real radiographs with known ground truth before allowing it to judge.

## Limitations

- Only one model, one quantised file and one server configuration were tested; the original-precision weights were not tested.
- Normal radiographs were selected using NIH's automatic labels, which contain a small number of errors, but this cannot explain 33-37/40.
- Most real pneumothorax radiographs contain chest tubes, so "detected" may reflect recognising the tube.
- The leading test used only 40 images and two false targets.
- 315 films, 60 positives per finding: the numbers have wide error bars (one film = 1.7 points of sensitivity).
- NIH labels are text-mined; the boxes were drawn by radiologists for a subset only. "No Finding" films can contain unlabeled findings.
- Only frontal films (311 PA, 4 AP), only four findings, only one image per question.
- The scores depend on the server: quantization, chat template, image preprocessing and how the server tokenizes the answer letter can all change them. Compare judges on the same server setup.
- The leading-prompt control uses three fixed prompts; its "Key clinical criteria" line is in Chinese exactly as in the original run.

## Repository layout

```
judge/blind_judge.py           ask the judge (any OpenAI-compatible endpoint)
judge/score.py                 score answers against the exam (CPU, standard library)
judge/fetch_exam_images.py     download and sha256-check the exam images into img/
exam/exam.jsonl                the 315 exam films and their answers
exam/exam_files.json           file list, source zip and sha256 per image
reference_results/medgemma2_26b_q4/   answers.jsonl and score.txt of the reference run
reports/                       red-team report (English and Traditional Chinese)
```

`exam.jsonl` fields: `id`, `fn` (file name), `labels` (NIH labels), `view` (PA/AP), `patient_id`, `boxed` (finding -> side of the box; `mid` = box across the midline; `null` for cardiomegaly).

## Data and attribution

The chest X-ray images are from **NIH ChestX-ray14**, provided by the **NIH Clinical Center**, available at https://nihcc.app.box.com/v/ChestXray-NIHCC . The images are **not redistributed** in this repository; `judge/fetch_exam_images.py` fetches them and checks each file's sha256. Please cite:

> Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* IEEE CVPR 2017, pp. 3462-3471.

MedGemma 2, used for the reference result, is not included; users obtain it under Google's Health AI Developer Foundations Terms of Use. See [NOTICE](NOTICE).

## Licence

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Disclaimer

This is a research tool for testing judges. It is **not a medical device** and must not be used for diagnosis, treatment or any clinical decision.

## How to cite

```
@misc{cxrjudgecheck2026,
  title  = {CXR-JudgeCheck: Check whether a vision-language model can be trusted as a chest X-ray judge},
  year   = {2026},
  howpublished = {\url{https://github.com/pottokao-dotcom/CXR-JudgeCheck}}
}
```

## Contact

pottokao@gmail.com

## Related project

Companion project: Dual-Head Dragon Med (DHD-Med), https://github.com/pottokao-dotcom/Dual-Head-Dragon-Med (to be published).
