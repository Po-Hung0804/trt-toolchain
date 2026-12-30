# 團隊紀錄

由 team lead 維護，記錄每位 engineer 的交件、reviewer 的發現、雙方意見不同之處，以及最後的決定。
只寫實際回報或驗證過的內容；未驗證的會標明。

## 目標

完成 README roadmap 剩下的三項。分支：`feat/complete-roadmap`。

| 組別 | 工作 | Engineer | Reviewer |
|---|---|---|---|
| A | YOLO11s / YOLO11m 的 INT8、跨模型比較 | 已修正 | 有條件通過，lead 已核對 |
| B | Depth Anything V2 Small | 已修正 | 有條件通過，lead 已核對 |
| C | GPU 前處理、端到端延遲、CUDA Graphs、Nsight | 已修正 | 有條件通過，lead 已核對 |

## Lead 的決定

| 日期 | 決定 | 原因 |
|---|---|---|
| 2026-12-24 | 每個檔案只有一位負責人；README、`run.sh`、Dockerfile、`.gitignore` 由 lead 修改 | 三組共用同一個工作目錄，避免互相覆蓋 |
| 2026-12-24 | `run.sh` 加上 GPU 鎖，一次只跑一個容器 | 只有一張 GPU，同時量測會讓延遲失真 |
| 2026-12-24 | Engineer 只跑小型測試，輸出放 `data/_dev/`；正式量測由 lead 最後依序執行 | 不讓測試資料混進 `results/` |
| 2026-12-24 | Depth Anything 量「和 PyTorch FP32 輸出的一致性」，不稱為深度準確度 | 沒有深度標準答案資料集 |
| 2026-12-24 | Docker image 加裝 `transformers`，舊 image 保留為 `trt-toolchain:pre-roadmap` | 載入 Depth Anything V2 需要；`huggingface_hub` 因此從 1.4.1 升到 2.8.0；之後 INT8 量化正常執行 |
| 2026-12-24 | YOLO11n 所有 INT8 版本都要重新量化、重新量測，README 的 INT8 結論暫時視為未定（已完成，見「正式量測結果」） | 見下方「重要發現 1」 |

## 重要發現

### 1. INT8 校正其實只用了一張圖片（已確認）

- **回報**：Engineer A，2026-12-24。
- **問題**：ModelOpt 0.41 的 `calib_utils.py` 用 `[{}] * n_itr` 建立校正資料，N 個項目指向同一個 dict，所以每次送出的都是最後一張圖片。
- **驗證**：lead 另外寫測試重現，輸入值為 0、1、2、3 的四張圖，實際送出 3、3、3、3。
- **影響**：README 目前的 YOLO11n INT8 結果（mAP 0.3793 等）是用 1 張圖重複 256 次校正的，不是 256 張不同的圖。PyTorch、TF32、FP16 不受影響。重跑前無法得知數字會變多少。
- **處理**：Engineer A 已在 `quantize_int8.py` 加入 `patch_calibration_provider`，待加回歸測試與審查；Engineer B 的 `depth_quantize.py` 共用同一個修正。

## A 組：較大模型的 INT8

### Engineer A 交件（2026-12-24，審查中）

**改動**
- `quantize_int8.py`：修正校正 bug；有圖片沒用到，或排除的 Conv 仍被量化時會停止。
- `pipeline.py`：新增 `int8-mixed`、`--models-dir`、`--results-dir`。
- `compare_models.py`（新）：n / s / m 的比較表。
- `tests/test_yolo_pipeline.py`（新）：17 個測試，包含校正的回歸測試。

**回報已修正的其他 bug**
- `pipeline.py` 的摘要只用時間篩選，可能混入其他模型的資料。
- 缺少某個 batch 時，`pipeline.py` 的摘要會當掉。
- 使用 `--exclude` 但沒給 tag 時，結果會被標成一般的 `int8`；現在會報錯。
- 類別名稱一律取自 `yolo11n.pt`。
- `build_engine.py` 會覆蓋量化紀錄；量化紀錄改存 `<stem>.quant.json`。

**小型測試的 batch 8 p50**（20 次、8 張校正圖，部分時間有其他 CPU 工作，不是正式數字）

| 模型 | FP16 | INT8 | INT8 混合 |
|---|---|---|---|
| YOLO11s | 10.08 ms | 15.84 ms | 12.18 ms |
| YOLO11m | 24.66 ms | 31.53 ms | 26.87 ms |

初步來看，模型越大差距越小，但 INT8 仍比 FP16 慢，還不支持 README「較大模型上 INT8 會划算」的推測。

**未驗證**：s / m 的 4,500 張 mAP、1,000 次延遲、s 的 256 張校正、YOLO11n 重跑。

**Lead 的疑問（已交給 Reviewer A）**：m 的 profile 顯示量化工作多 9.1 ms、資料搬移多 6.1 ms、卷積只省 4.7 ms，但總延遲只慢 2.2 ms，數字對不起來，要查清楚才能寫進 README。

### Reviewer A

**結論：有條件通過。** 校正修正正確：修正前 8 次都送出同一張圖，修正後 8 張各送出一次，entropy 和 max 都一樣。

**Lead 疑問的答案**：兩個數字都有問題。
- 2.2 ms 的差距是 20 次小型測試的雜訊。交替量測 300 次後，YOLO11m 的 FP16 約 22.6 ms、混合版約 27.6 ms，實際慢約 5 ms（22%）。
- 「量化工作多 9.1 ms」是分類造成的誤導，沒有扣掉其他逐點運算減少的時間。合併計算是多 3.9 ms。
- 正確的分項：卷積 −4.7、逐點運算 +3.9、資料搬移 +6.1、其他 −0.1，合計約 +5.1 ms。最大的成本是資料搬移。

| # | 嚴重度 | 發現 | Lead 決定 | 狀態 |
|---|---|---|---|---|
| 1 | 高 | `parse_profile.py` 的分類讓量化成本看起來過高 | 接受，合併成一列並顯示總計 | 已修正 |
| 2 | 高 | 小型測試的延遲差距不可靠 | 接受，README 只用完整量測 | 已完成 |
| 3 | 高 | `compare_models.py` 會選到舊的 INT8 結果（只用一張圖校正），而且沒有警告 | 接受 | 已修正 |
| 4 | 中 | 比較表可能把不同次執行的資料配在一起 | 接受，記錄量測次數和執行編號 | 已修正 |
| 5 | 中 | ModelOpt 會直接改寫來源 ONNX；同時量化同一個模型會失敗 | 接受，改用暫存副本 | 已修正 |
| 6 | 中 | README 的混合精度範例會存成一般 INT8 的檔名 | 接受，由 lead 修改 README | 已修正 |

第 5 項也解釋了 Engineer B 遇到的量化失敗。

**事故**：Reviewer A 測試時違反規則，改寫了 `models/yolo11n.onnx`（不在 Git 內），並主動通報。檢查顯示檔案有效，可比對的 190 個權重都相同，但沒有事前的雜湊值可以完全確認。正式量測會重新匯出這個檔案。

**Reviewer 未驗證**：完整的 mAP、YOLO11s 的延遲、`pipeline.py` 從頭到尾的執行。

### 修正結果（2026-12-24）

- Engineer A 同意全部發現，第 1、3、4、5 項已修正。
- **Lead 核對**：A 組 25 個測試通過；重新解析 YOLO11m 的 profile，分項加總為 22.67 對 27.81 ms，和 Reviewer A 的數字一致；比較表現在會拒絕沒有執行編號的舊資料。
- **比較規則**：INT8、FP16 和 mAP 必須來自同一次執行，至少量測 1,000 次，INT8 至少用 256 張不同的圖校正。
- 發布的 CSV 會在下次寫入時自動加上新欄位，舊資料保留（Engineer A 用副本測試過，lead 未重測）。

## B 組：Depth Anything V2 Small

### Engineer B 交件（2026-12-24，審查中）

**新增**：`depth_common.py`、`depth_export.py`、`depth_quantize.py`、`depth_bench.py`、`depth_fidelity.py`、`depth_pipeline.py`，以及 17 個測試。

**設計決定**
- ImageNet 正規化放在模型圖內，所有 backend 的輸入完全相同。
- PyTorch 基準有 TF32 和 FP16 兩種，才能把「精度」和「TensorRT」的效果分開。
- 比較對象是嚴格 FP32 的 PyTorch 輸出，量的是一致性，不是深度準確度。

**小型測試結果**（不是正式數字）

| 版本 | Batch 1 p50 | Batch 8 p50 | AbsRel（越低越好） |
|---|---|---|---|
| PyTorch TF32 | 23.5 ms | 166 ms | – |
| PyTorch FP16 | 9.3 ms | 68 ms | – |
| TensorRT TF32 | 18.7 ms | 141 ms | – |
| TensorRT FP16 | 5.2 ms | 39 ms | 0.0021 |
| TensorRT INT8 | 5.2 ms | 38 ms | 0.145 |
| TensorRT INT8（只量化線性層） | 5.1 ms | 38 ms | 0.055–0.061 |

- 建議部署 FP16；200 張圖沒有溢位。INT8 幾乎沒有變快，輸出誤差卻明顯變大。
- ~~INT8 誤差的最大單一來源是 MLP `fc2` 的輸入。~~（審查後更正，見 Reviewer B）增加校正圖片或改用 entropy 都沒有解決。
- INT8 讓線性層變快，但 attention kernel 變慢，加上額外的轉換，抵銷了好處。attention 變慢的原因不明。
- 修正校正 bug 前後（16 張校正圖），INT8 的 AbsRel 從 0.154 變成 0.145。

**未驗證**：完整長度的執行、4,500 張圖的一致性。

**注意**：不要同時量化同一個 ONNX 檔。Engineer B 遇過一次失敗，推測是共用了 ModelOpt 的暫存檔。

### Reviewer B

**結論：有條件通過。** 量測方法、FP32 參考輸出和校正修正都正確。PyTorch 基準公平：batch 8 只用 2.9 GB 顯示記憶體。

| # | 嚴重度 | 發現 | Lead 決定 | 狀態 |
|---|---|---|---|---|
| 1 | 高 | 「`fc2` 是最大誤差來源」在完整 INT8 上不成立 | 接受，更正結論 | 已修正 |
| 2 | 中 | 量化會改寫來源 ONNX（和 A 組第 5 項相同） | 接受，和 A 組用同一種作法 | 已修正 |
| 3 | 中 | 22 種故意改壞的版本，有 13 種測試沒抓到 | 接受，補上測試 | 已修正 |
| 4 | 低 | 遮罩略過的像素比例沒有充分回報；有一張圖只剩 19.5% 的像素 | 接受，加上最差值 | 已修正 |
| 5 | 低 | `sm_clock_mhz` 在這台機器上不可靠（滿載時仍顯示 180 MHz） | 接受，不拿來判斷降頻 | 已修正 |
| 6 | 低 | 沒有說明中央裁切會丟掉 640×480 圖片約 25% 的寬度 | 接受，補上說明 | 已修正 |

**更正：INT8 的誤差來源。** 交件時的說法不採用。每次只量化一組（24 張圖）的平均 AbsRel：殘差加法 0.075、`fc1` 0.062、neck + head 0.051、`fc2` 0.039、attention 線性層 0.019。誤差來自多個地方，不是單一來源。

**已確認的重點**
- 遮罩門檻從 0.1% 到 10%，FP16 > 只量化線性層 > 完整 INT8 的排名都不變。
- PyTorch FP16 比 TF32 快約 2.5 倍，部分原因是用了不同的 attention 實作，不能全歸功於精度。

**Reviewer 未驗證**：完整長度的執行、全部評估圖片、匯出步驟；TensorRT 的延遲和 profile 只讀了 B 組的檔案。

### 修正結果（2026-12-24）

- Engineer B 同意全部發現，6 項都已修正，並撤回 `fc2` 的說法。
- 24 種故意改壞的版本，現在抓到 23 種；剩下一種不影響結果（Engineer B 回報）。
- **Lead 核對**：三組的測試一起執行，全部通過。

**新發現：不量化 `o_proj` 後，部分 INT8 比 FP16 快。** 這是 Reviewer B 的建議，Engineer B 實測（200 次、各兩輪，不是正式數字）：

| 版本 | Batch 1 p50 | Batch 8 p50 | AbsRel |
|---|---|---|---|
| FP16 | 5.10–5.14 ms | 35.3–36.9 ms | 0.0021 |
| INT8 只量化線性層 | 5.03–5.05 ms | 34.2–34.8 ms | 0.057 |
| 同上，但不量化 `o_proj` | 4.65 ms | 32.1–32.2 ms | 0.054 |

- 這也解開了 attention 變慢的疑問：不量化 `o_proj` 後，attention 時間從 11.6 降回 8.0 ms（FP16 是 7.9 ms）。
- **決定**：`int8-linear` 改為排除 `o_proj`；仍建議部署 FP16，因為約 10% 的加速換來約 25 倍的輸出誤差。最後以正式量測為準。

## C 組：前處理、CUDA Graphs、Nsight

### Engineer C 交件（2026-12-24，審查中）

**新增**：`preprocess_gpu.py`、`bench_e2e.py`、`bench_cuda_graph.py`、`profile_nsight.py`、`parse_nsight.py`，以及 23 個測試。

**設計決定**
- 端到端比較分三種：`cpu`、`gpu`、`hybrid`（CPU 縮放、GPU 轉換格式）。加入 `hybrid` 是因為 Ultralytics 就是這樣做，只比 `cpu` 會讓基準偏弱。
- 端到端時間不含 JPEG 解碼和 NMS。
- 分段時間另外量，每段都同步，所以加總會大於總時間。

**小型測試結果**（同時有其他 CPU 工作，不是正式數字）

| YOLO11n FP16，p50 | CPU 發送時間 | GPU 延遲 |
|---|---|---|
| Batch 1，一般 → CUDA Graph | 1.45 → 0.017 ms | 2.36 → 0.81 ms |
| Batch 8，一般 → CUDA Graph | 1.59 → 0.028 ms | 5.25 → 4.68 ms |

- CUDA Graph 的輸出和一般執行逐位元相同（3 組輸入）。
- 端到端 batch 1（cpu / hybrid / gpu）：2.65 / 1.60 / 1.38 ms；batch 8：15.6 / 8.8 / 6.9 ms。
- 來源圖片寬 1920 px 時，`hybrid` 比 `gpu` 快，因為上傳整張圖比 CPU 縮放更花時間。不能宣稱 GPU 前處理一定比較快。
- GPU 和 CPU 前處理的像素最多差 1 個灰階；200 張圖中，CPU 版的 1086 個偵測全部對得上，GPU 版多 2 個。
- Nsight，batch 1：PyTorch 每次推論 372 個 kernel，TensorRT 190 個；用 CUDA Graph 後只需 1 次發送。

**限制與未驗證**
- WSL2 上 Nsight 無法做 CPU 取樣；追蹤會拖慢執行，所以延遲以量測腳本為準。
- CUDA Graph 的好處可能有一部分來自 WSL2 的發送方式（推測，未證實），在原生 Linux 或 Jetson 上可能較小。
- 沒有量測使用 GPU 前處理時的 mAP。

### Reviewer C

**結論：有條件通過。** CUDA Graph 的加速屬實。Reviewer 改用一般時鐘計時、另開全新的 context，並在重播前先跑不同的輸入，結果是 batch 1 從 2.23 → 0.90 ms，batch 8 從 5.58 → 5.00 ms，輸出仍完全相同。

| # | 嚴重度 | 發現 | Lead 決定 | 狀態 |
|---|---|---|---|---|
| 1 | 中 | CPU 前處理在 batch 內逐張執行，基準偏弱；改用 8 執行緒後，batch 8 前處理從 7.6 降到 3.3 ms | 接受，加入執行緒池 | 已修正 |
| 2 | 中 | 輸出一致性檢查可能漏掉失效的步驟，而且只印訊息、不會報錯 | 接受，改為檢查失敗就停止 | 已修正 |
| 3 | 中 | `hybrid` 和 `gpu` 的差距被高估；真正的 1080p 在 batch 8 是平手 | 接受，記錄圖片大小，結果接近時不排名 | 已修正 |
| 4 | 低 | 200 張圖只有 33 張需要縮放，偵測比對大多沒有測到縮放 | 接受，分開回報 | 已修正 |
| 5 | 低 | Nsight 解析會默默略過找不到對應發送紀錄的 kernel | 接受，計數並警告 | 已修正 |
| 6 | 低 | `replay()` 依賴呼叫端先切換 stream | 接受 | 已修正 |
| 7 | 低 | 12 種故意改壞的版本，測試只抓到 8 種 | 接受，補上測試 | 已修正 |

**README 寫法**
- 372 對 190 個 kernel 是 PyTorch FP32 對 TensorRT FP16，不能全歸功於層融合。
- CUDA Graph 的好處主要來自省去發送之間的空檔，而且只在 WSL2 上量過。
- 交件時的「GPU 前處理快約 2 倍」不採用，等修正後的正式量測。

**Reviewer 未驗證**：INT8 的 CUDA Graph 重播、原生 Linux、完整 1,000 次量測、重新錄製的 Nsight 紀錄。

### 修正結果（2026-12-24）

- Engineer C 同意全部發現，7 項都已修正。
- **Lead 核對**：34 個測試通過。故意關掉 GPU 前處理或 CPU 版的上傳，程式都會報錯停止，也不寫入 CSV；正常版可以跑完。其餘各項是 Engineer C 的回報，lead 未逐一重測。
- **前處理的比較**：差距小於 5%，或在不到 90% 的回合中較慢，就標示為「太接近，不排名」。
- **小型測試的 batch 8 p50**（CUDA Graph，cpu / hybrid / gpu）：COCO 圖片 12.8 / 9.1 / 6.9 ms；1080p 12.9 / 9.9 / 10.6 ms，後兩者太接近，不排名。
- **偵測比對**：33 張需要縮放的圖，CPU 201 個、GPU 203 個，201 個對得上。放大到 1500 px 的 200 張圖，CPU 1089 個、GPU 1086 個，1082 個對得上。所以兩者是「非常接近」，不是完全相同。

## 正式量測結果（2026-12-24）

由 lead 依序執行，共 23 個步驟，全部成功。每項延遲量測 1,000 次；mAP 和深度一致性用 4,500 張圖。
校正紀錄確認 YOLO 用了 256 張、Depth Anything 用了 64 張不同的圖。完整表格在 README 和 `results/`。

**結論**

- **YOLO11：三種大小都建議用 FP16。** INT8 都沒有比 FP16 快；最好的情況是 11n 混合版在 batch 1 打平（2.13 對 2.05 ms，差距在雜訊範圍內）。
- **README 原本「較大模型上 INT8 會划算」的推測不成立。** YOLO11m 混合版的卷積省 4.8 ms，但資料搬移多 6.1 ms、逐點運算多 3.9 ms。
- **校正 bug 的影響不大。** 改用 256 張不同的圖後，YOLO11n INT8 的 mAP 從 0.3793 變成 0.3772，混合版從 0.3845 變成 0.3834；延遲幾乎不變。
- **Depth Anything：建議用 FP16。** 只量化線性層的 INT8 在 batch 1 / 8 快 11% / 14%，但輸出誤差約 26 倍（AbsRel 0.0516 對 0.0020）。batch 8 量測時 FP16 是 86°C、INT8 是 82°C，差距可能有一部分來自溫度。
- **CUDA Graph**：batch 1 從 2.12 降到 0.90 ms，batch 8 從 5.41 降到 4.78 ms，輸出相同。
- **GPU 前處理**：COCO 圖片全 GPU 最快；1080p 在 batch 1 是混合模式最快，batch 8 兩者太接近，不排名。

**其他確認**

- 舊的 CSV 資料全部保留，數值未變；`compare_models.py` 會拒絕沒有執行編號的舊資料。
- 固定 `transformers==5.27.1` 後，Dockerfile 可以重建，套件版本不變。

## 未解決的問題

- pip 警告 `huggingface_hub` 2.8.0 與 `datasets` 4.5.0 的版本要求衝突。INT8 量化不受影響，`datasets` 本身沒有測試。
- `gpu` 前處理在 batch 8 的小型測試中，有幾次 p99 高達 60–106 ms。正式量測沒有再出現（最高 13.2 ms），原因仍未證實。
- 沒有量測使用 GPU 前處理時的 mAP。
- CUDA Graph 只在 WSL2 上量過，沒有原生 Linux 或 Jetson 的資料。
- 修正校正 bug 之前的紀錄仍在 repo 內：舊的 `summary_yolo11n_*.md`、`profile_{fp16,int8}_b8.txt`、`models/yolo11n_int8-nohead*.json`。其中 INT8 的數字不要再引用。

## 設計討論：支援非視覺模型（2026-12-24）

使用者希望這個 tool 能用在視覺以外的模型。三位 engineer 各自提案，三位 reviewer 審查，lead 定案。
這一輪只讀程式，沒有改專案程式、沒有跑 GPU。**以下是計畫，尚未實作，等使用者同意。**

### 共識

- 第一個新模型用文字 embedding 模型 `all-MiniLM-L6-v2`；LLM 不放進這個 tool。
- Lead 原本的順序（先搬 YOLO 和 Depth Anything，再做文字模型）被推翻：六人都沒有支持先搬舊模型，三位 engineer 指出那樣介面會只適合單一圖片輸入。
- 最大的風險不是程式當掉，而是輸入有錯，結果看起來卻很正常。

### 分歧與決定

| 問題 | 意見 | Lead 決定 |
|---|---|---|
| 舊模型要不要搬到共用核心 | Engineer A：先搬 Depth，YOLO 最後或不搬；Engineer C：MiniLM 之後搬；Reviewer A：不搬 | **不搬。** 新程式直接使用現有的共用函式；兩個非視覺模型完成後再考慮 |
| 輸入規格 | Engineer A：從樣本資料推得；Engineer B、C、Reviewer A：明確寫出 | **明確寫出**輸入和輸出的名稱、型別、變動維度，並依名稱傳入 |
| 變動長度 | Engineer A：每種長度一個 engine；B：大範圍和分段比較；C：一個 engine 多個 profile | **採 Reviewer C 的作法**：只匯出一個變動長度的 ONNX，先建 32 和 128 兩個固定長度的 engine，再和一個大範圍的 engine 比較；差距都在 5% 內就用大範圍的 |
| 第二個模型 | Engineer A、C：Whisper encoder；Engineer B、Reviewer A、B：wav2vec2 | **先不做。** MiniLM 完成後再由使用者決定；若要做語音，優先 wav2vec2，因為一個 engine 就能量辨識錯誤率 |
| INT8 版本 | Engineer B：四種；Reviewer A：完整、只量化線性層；Reviewer B：完整、線性層但排除 attention 輸出層 | **採 Reviewer B 的兩種**；如果 batch 32、長度 256 仍比 FP16 慢，就不再做 INT8 |
| 第一版要不要 CUDA Graph | Engineer C：要，在分段之後；Reviewer A、C：不要 | **不要** |

### 介面要修改的地方

- `samples()` 改為一筆一筆回傳，因為句子長度不同，不能放進同一個陣列（Reviewer A、B）。
- 輸入依名稱傳入。依順序傳時，如果 mask 和 token type 對調，PyTorch 和 ONNX 會一起錯，匯出檢查仍會通過（Reviewer A）。
- 不做登錄機制或設定檔系統（Engineer A）。

### 準確度與檢查

- 主要指標：STS-B 測試集的 Spearman，再加上和 FP32 的 cosine 相似度。
- 不只看平均：加上最差值、第 1 百分位、前 10 名鄰居的重疊率，以及接到約 64 / 128 / 256 個 token 的長句（Reviewer B）。
- 最佳化之前，PyTorch 必須先重現模型公布的分數。
- 每個 engine 都要檢查：同一句話不論補多長，結果都相同（在誤差範圍內）。
- 校正使用沒有補長度的真實句子，並比對量化後記錄的範圍和 PyTorch 實際的最大值。這個方法在 Depth Anything 上能看出校正 bug。
- 延遲量測必須用真實的 token，不能用亂數。

### 現有程式的檢查漏洞

| # | 漏洞 | 發現者 | 對已發布結果的影響 | 狀態 |
|---|---|---|---|---|
| 1 | `bench_cuda_graph.py` 的 `verify()` 抓不到只出現在 graph 輸出的 NaN | Engineer C | 沒有：修正後用同一個 engine 重跑 batch 1、8，輸出差異仍是 0 | 已修正 |
| 2 | `bench_trt.py` 沒有檢查 `execute_async_v3` 是否成功 | Engineer A | 沒有：修正後所有 engine 在 batch 1、4、8 都執行成功；原本的延遲資料也沒有異常短的時間（Reviewer C） | 已修正 |
| 3 | `quantized_convs` 只檢查卷積層，用在文字模型上永遠會通過 | Reviewer A、C | 沒有：新檢查跑過全部 11 個量化後的 ONNX，沒有該排除的層被量化（`int8-nohead` 沒有排除紀錄，無法核對） | 已修正 |

### 計畫

1. ~~修正上面三個漏洞，並補上測試。~~ 已完成（2026-12-24），見下方。
2. 加入 MiniLM：匯出、FP16、準確度檢查、延遲；通過後才做 INT8。需要先取得使用者同意才能下載模型和資料集。
3. 看結果，再決定是否做 wav2vec2、分段長度或 CUDA Graph。

未驗證：TensorRT 對 INT64 輸入的支援、MiniLM 能否順利匯出、模型與資料集的大小和授權（都只憑記憶）。

### 三個漏洞的修正結果（2026-12-24）

由 lead 修正並測試，沒有另外請 reviewer 審查。

- **CUDA Graph**：NaN 和 inf 一律視為無限大的差異；engine 本身輸出 NaN 或 inf 時也會停止。
- **延遲量測**：engine 執行失敗或不接受輸入形狀時立即停止。`bench_trt.py`、`bench_cuda_graph.py`、`depth_fidelity.py` 共用同一個檢查。
- **量化檢查**：除了卷積，現在也檢查 MatMul、Gemm、ConvTranspose；完全沒有層被量化時會停止。`depth_quantize.py` 原本沒有這項檢查，已加上。
- 量化紀錄 `.quant.json` 的 `quantized_convs` 改成 `quantized_layers`，按層的種類計數；舊紀錄沒有更改。
- **測試**：從 84 個增加到 102 個，全部通過。13 種故意改壞的版本都抓得到。
- **限制**：量化檢查不包含 Add、LayerNormalization 等其他運算。這些運算可能只是共用別層量化過的輸入，無法只從圖判斷是否漏掉。
