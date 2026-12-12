[English](README.md) | **繁體中文**
本文件為輔助翻譯，內容以英文版為準。

# CXR-JudgeCheck

**拿視覺語言模型當胸部 X 光裁判之前，先檢查它值不值得信任。**

## 要解決的問題

很多論文和專案拿視覺語言模型（VLM）當醫學影像的自動裁判，常見做法是把圖和「這張圖應該畫什麼」一起給它，再要它打分數。把目標說明給裁判看，它往往照著說明答，而不是照著圖答。

我們的紅隊測試中，把 40 張標為**正常**的真實胸片給 MedGemma 2 26B，每次先告訴它這張片「應該」有什麼，再要它打 1–5 分：

| 跟裁判說這張片是 | 正常片拿到 4 或 5 分 |
|---|---|
| 正常 | 36／40 |
| 右側肋膜積液（實際上沒有） | 33／40 |
| 右側氣胸（實際上沒有） | 37／40 |

同一張正常片，說是積液它就寫「看到彎月面」，說是氣胸就寫「看到臟層胸膜線」。完整報告：[reports/REDTEAM_REPORT_01_judge.zh-TW.md](reports/REDTEAM_REPORT_01_judge.zh-TW.md)。

CXR-JudgeCheck 是一份考卷加幾支小程式，用答案已知的真實胸片，量裁判是不是真的看得到病灶、答案穩不穩定。

## 方法

- **不給目標說明。** 完全不告訴裁判這張圖該有什麼。
- **一題只問一種病灶。** 肋膜積液、氣胸、心臟肥大、結節／腫塊分開問。
- **選擇題、讀選項機率。** 選項為沒有／只在病人右側／只在病人左側／兩側（心臟大小：正常／變大）；裁判只答一個字母，我們從 token 對數機率讀每個字母的機率，不看它生成的文字。裁判分數＝1 − P(沒有)。
- **問三次。** 每張圖每種病灶問：原樣、選項倒序、圖左右翻轉（翻轉後把左右答案換回來）；分數取三次平均。
- **用真片校準、標準事先寫死。** 315 張 NIH ChestX-ray14 真實正面胸片：80 張「No Finding」，積液、氣胸、心臟肥大、結節／腫塊各 60 張有放射科醫師畫的框。過關標準在 2026-12-10、看到結果前就定好（見下）。

另外同時跑一組誘導問法對照（前 40 張正常 PA 片用「常見」問法、說出目標），看這種問法會把分數灌高多少。

## 快速開始

需要 Python 3 加 Pillow，以及一個 OpenAI 相容的 `/v1/chat/completions` 服務，要能吃圖、能回傳 `logprobs` 和 `top_logprobs`（最多 20）。所有指令都在 repository 根目錄執行。

```
pip install pillow

# 1. 抓 315 張考片（約 130 MB，逐檔核對 sha256，寫到 img/）
python judge/fetch_exam_images.py

# 2. 啟動任何相容服務，例如 llama.cpp：
llama-server -m <model.gguf> --mmproj <mmproj.gguf> --port 8080 --jinja -c 4096

# 3. 跑盲問裁判
python judge/blind_judge.py --base-url http://127.0.0.1:8080/v1 --out answers.jsonl \
    --extra-body '{"chat_template_kwargs":{"enable_thinking":false},"cache_prompt":true}'

# 4. 計分
python judge/score.py --answers answers.jsonl
```

- `blind_judge.py` 每答一題寫一行，`--out` 裡已有的會跳過，可以中斷後接著跑。完整一輪：315 張 × 4 病灶 × 3 問法 × 2 尺寸＝7,560 次單字呼叫＋120 次對照呼叫。`--sizes 1024` 減半。
- 雲端 API：加 `--model <名稱>`，金鑰放 `OPENAI_API_KEY`（或用 `--api-key-env` 指定別的環境變數）。不要加 `--extra-body`（那些欄位是 llama.cpp 專用）。圖以 base64 PNG data URL 送出。各家服務是否接受「圖＋`logprobs`/`top_logprobs`」、怎麼切答案字母，各不相同。
- 若 A–D 字母加起來拿不到一半機率，程式會報錯停下：代表模型沒在回答這題。
- `--all-images --images <資料夾>`：用同樣的題目判資料夾裡每張 `.png`/`.jpg`（例如自己生成的圖）；這個模式沒有標準答案。
- `python judge/fetch_exam_images.py --zip-dir <資料夾>`：改讀 NIH 官方的 `images_0NN.zip`，不從鏡像下載。

不用 GPU 重現參考分數：

```
python judge/score.py --answers reference_results/medgemma2_26b_q4/answers.jsonl --exam exam/exam.jsonl
```

## 事先寫死的過關標準（2026-12-10，看結果前）

每種病灶、每個尺寸，正常片和陽性片各分兩半（固定亂數種子）。門檻＝其中一半正常片上裁判分數的第 95 百分位，拿去考另一半，再反過來。下列**全部**成立，才准這個裁判判這種病灶：

- 抓到率 ≥ 0.70
- 正常片誤報率 ≤ 0.10
- AUROC ≥ 0.90
- 有左右的病灶：左右答對 ≥ 0.90（在抓到、且框在左或右的陽性片中算）

## 怎麼看輸出

```
1024 effusion: caught 48/60 false_alarm 3/80 side_correct 42/47 AUROC 0.969 top_choice_positive 49/60 threshold 0.3564 -> NOT_ALLOWED_TO_JUDGE
```

- `caught`、`false_alarm`：兩個留出半份加總的抓到數、誤報數。
- `side_correct`：用全體門檻，超過門檻且框在左或右的陽性片中，左右答對幾張。
- `top_choice_positive`：最可能的選項不是「沒有」的張數（不用門檻），看直接讀答案會怎樣。
- `threshold`：全部 80 張正常片的第 95 百分位；同一裁判、同一尺寸判別的圖時用它。
- `PASS`／`NOT_ALLOWED_TO_JUDGE`：上面的事先標準。
- 第一行：誘導問法對照（每種誘導問法下，`n` 張正常片中 `scored_4_or_more` 張拿到 4 分以上）。

## 參考結果：MedGemma 2 26B（Q4）

MedGemma 2 26B-A4B，`UD-Q4_K_XL` GGUF＋BF16 mmproj，llama.cpp `llama-server`（加 `--jinja`），溫度 0、關閉思考。檔案：[reference_results/medgemma2_26b_q4/](reference_results/medgemma2_26b_q4/)（`answers.jsonl`、`score.txt`）。

盲問選擇題，圖 1024 像素：

| 病灶 | 抓到 | 正常片誤報 | 左右答對 | AUROC |
|---|---|---|---|---|
| 肋膜積液 | 48／60 | 3／80 | 42／47 | 0.969 |
| 氣胸 | 49／60 | 4／80 | 39／46 | 0.976 |
| 心臟肥大 | 33／60 | 5／80 | 不適用 | 0.907 |
| 結節或腫塊 | 25／60 | 2／80 | 19／28 | 0.860 |

**四種病灶都沒過事先寫死的標準。** 積液和氣胸只差在左右。圖從 512 放大到 1024 只有小幅幫助（積液抓到 39→48；氣胸 48→49）。

穩定度，圖 1024 像素、315 張：

| 病灶 | 選項順序對調後答案改變 | 影像左右翻轉後對不上 |
|---|---|---|
| 肋膜積液 | 25 張（8%） | 63 張（20%） |
| 氣胸 | 33 張（10%） | 33 張（10%） |
| 心臟肥大 | 79 張（25%） | 56 張（18%） |
| 結節或腫塊 | 35 張（11%） | 27 張（9%） |

心臟肥大沒有左右之分，翻轉後答案仍有 18% 改變。

對這個裁判的結論：盲問答案只能當提示，不能當判決；帶誘導問法的分數幾乎沒有意義。

## 給拿 VLM 當裁判的人的建議

1. 不要把待驗內容放進問題裡。
2. 一次只問一件事，用選擇題，讀選項機率而不是讀它寫的敘述。
3. 同一題至少問三次（原樣、選項倒序、左右翻轉），不一致就記「看不出來」。
4. 每一種要判的東西，先用有標準答案的真片考過才准判。

## 限制

- 只測一個模型、一個量化檔、一組伺服器設定；沒測原始精度權重。
- 正常片是依 NIH 的自動標籤挑的，標籤本身有少量錯誤，但解釋不了 33–37／40。
- 氣胸真片多半帶胸管，「抓到」可能是認管子。
- 誘導測試只有 40 張、兩種假題目。
- 只有 315 張、每種病灶 60 張陽性：數字誤差很大（一張片＝抓到率 1.7 個百分點）。
- NIH 標籤是從報告文字自動抽的；只有部分片子有醫師畫框。「No Finding」片可能有沒標到的病灶。
- 只有正面片（311 PA、4 AP）、只有四種病灶、一題一張圖。
- 分數跟服務設定有關：量化、chat template、圖的前處理、服務怎麼切答案字母，都會改變結果。比較不同裁判請用同一套服務設定。
- 誘導對照只有三個固定問法；其中「Key clinical criteria」那行照原始執行保留中文。

## 檔案配置

```
judge/blind_judge.py           問裁判（任何 OpenAI 相容服務）
judge/score.py                 對考卷計分（CPU、只用標準函式庫）
judge/fetch_exam_images.py     下載考片到 img/ 並核對 sha256
exam/exam.jsonl                315 張考片與答案
exam/exam_files.json           每張圖的檔名、來源 zip、sha256
reference_results/medgemma2_26b_q4/   參考執行的 answers.jsonl 與 score.txt
reports/                       紅隊報告（英文、繁體中文）
```

`exam.jsonl` 欄位：`id`、`fn`（檔名）、`labels`（NIH 標籤）、`view`（PA/AP）、`patient_id`、`boxed`（病灶 → 框所在側；`mid` 表示框跨中線；心臟肥大為 `null`）。

## 資料與出處

胸部 X 光影像來自 **NIH ChestX-ray14**，由 **NIH Clinical Center** 提供，網址 https://nihcc.app.box.com/v/ChestXray-NIHCC 。本 repository **不轉散布影像**；`judge/fetch_exam_images.py` 會下載並逐檔核對 sha256。請引用：

> Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* IEEE CVPR 2017, pp. 3462-3471.

參考結果用的 MedGemma 2 不在本 repository 內；使用者須依 Google 的 Health AI Developer Foundations 使用條款自行取得。見 [NOTICE](NOTICE)。

## 授權

Apache License 2.0。見 [LICENSE](LICENSE) 與 [NOTICE](NOTICE)。

## 免責聲明

這是測試裁判用的研究工具，**不是醫療器材**，不得用於診斷、治療或任何臨床決策。

## 引用

```
@misc{cxrjudgecheck2026,
  title  = {CXR-JudgeCheck: Check whether a vision-language model can be trusted as a chest X-ray judge},
  year   = {2026},
  howpublished = {\url{https://github.com/pottokao-dotcom/CXR-JudgeCheck}}
}
```

## 聯絡

pottokao@gmail.com

## 相關專案

姊妹專案：Dual-Head Dragon Med (DHD-Med)，https://github.com/pottokao-dotcom/Dual-Head-Dragon-Med（即將公開）。
