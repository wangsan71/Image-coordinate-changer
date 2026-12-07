# FROM GEMINI 4 Carbon (Medium)

我完整看完了你的專案（從早期的 `Photo_location_change_software_v1.0.py`、`v2_0_2_2.py` 到最新的 `Photo_Labeller_Pro.py` v3.0）。

先說亮點：從程式碼能明顯看出這是為 **JetBot / 自動駕駛道路跟隨（`XYDataset` `x_y_uid.jpg` 格式 + ResNet18 回歸）** 打造的實戰工具，而且從 v1 到 v3 的進步非常明顯——你已經自己完成了**從全域變數腳本重構為 `PhotoLabeller` 類別（OOP）**、**雙視窗合併為單一視窗面板**，以及 **`lazy_load_torch()` 延遲載入加速啟動**。

如果以現在的軟體工程與 AI 工具開發角度來看，可以從 **5 個層面** 做很有感的優化：

---

### 1. 現存可直接修復的程式碼 Bug（`Photo_Labeller_Pro.py`）

1. **`Prev (A)` / `Next (D)` 雙重巢狀按鈕問題**：
   - 在 `render_main()` 中，`if cvui.button(..., "Prev (A)"):` 裡面又包了一層完全同座標的 `if cvui.button(..., "Prev (A)"):`。在 `cvui` 這種即時模式（Immediate Mode）GUI 下同位置重複繪製按鈕容易導致點擊判定異常，且 README 寫的「首尾張按鈕自動變灰停用」在程式碼中其實尚未實作。
2. **座標變更判斷寫成 `and`（應為 `or`）**：
   - `if self.hit_x != self.orig_x and self.hit_y != self.orig_y:` 導致如果使用者「只水平調整 X、但 Y 沒變」（這在固定高度標註車道中心點時很常見），黃色的 `Target` 標記就不會顯示。
3. **重標上一張會產生「重複錯標資料」，最後一張連按也會重複存檔**：
   - 每次存檔都會隨機產生 8 碼 UID 寫出新檔（`{x}_{y}_{uid}.jpg`）。如果標錯按 `Prev (A)` 回去重存，**剛才存錯的那張舊檔不會被刪除或覆蓋**；在最後一張連按 `W` 也會不斷複製出同一張圖，造成訓練集資料重複（Data Leakage）。
4. **圖片外空白處誤點擊 & Windows 中文路徑問題**：
   - 點擊判定只檢查 `m.x > UI_WIDTH`，若圖片縮放後高度小於左側面板高度（`850px`），點到圖片下方的黑底區會算出超出原圖範圍的 `hit_y`（建議加上範圍檢查與 `np.clip`）。
   - `cv2.imread` / `cv2.imwrite` 在 Windows 遇到中文資料夾路徑會靜默失敗，且存檔時沒檢查回傳值就 `save_count += 1`，建議改用 `np.fromfile` + `cv2.imdecode` 或 `Pillow` / `shutil`。

---

### 2. 資料品質與檔案處理優化

- **避免 JPEG 重複有損壓縮（Generation Loss）**：
  - 工具本身並沒有修改圖片像素，只是把座標寫進檔名，但每次都用 `cv2.imread` 再 `cv2.imwrite(..., ".jpg")` 重新編碼，修幾輪後畫質會劣化。直接用 `shutil.copy2(src, dst)` 複製原檔並改名，**零畫質損失且速度快上許多**。
- **支援斷點續標與唯一 ID 追蹤**：
  - 保留原檔的唯一識別碼（而非每次重骰隨機 UID），重標時覆蓋舊檔；並在目標資料夾記錄進度，幾千張圖標到一半關掉程式，下次打開能自動跳到「尚未標註」的那一張。
- **擴充標準標註格式匯出**：
  - 除了相容原本 JetBot 的 `x_y_uid.jpg` 檔名格式外，可額外支援匯出 `CSV` / `JSON` 或 YOLO Keypoints 格式（儲存 `0.0 ~ 1.0` 正規化浮點座標，不受圖片解析度限制，未來也能擴充多點標註）。

---

### 3. AI 輔助標註體驗（Human-in-the-Loop / Data-Centric AI）升級

這會是整個專案最能體現「現代 AI 工具思維」的升級點：

- **「一鍵採用 AI 預測點」快捷鍵**：
  - 目前畫面雖然畫出紫色 `AI` 預測點，但使用者覺得預測很準時還是得拿滑鼠去點它。加上一個快捷鍵（例如按 `F` 或滑鼠右鍵）直接將 `Target` 設為 `AI` 預測座標，效率會翻倍。
- **自動篩選「高誤差圖片（Hard Examples / 錯標清洗）」模式** ⭐️：
  - 與其一張張從第 1 張看到第 2,000 張，不如載入模型後**先在背景對整個資料夾做一次 Batch 推論**，計算每張圖 `Orig 原本座標` 與 `AI 預測座標` 的歐氏距離誤差，**直接按誤差由大到小排序**！這樣你只要花 3 分鐘就能把整個資料集裡「以前手滑標錯」的 Outlier 全部抓出來修掉。
- **支援 ONNX Runtime 與新版 PyTorch 安全載入**：
  - 新版 PyTorch 的 `torch.load()` 建議加上 `weights_only=True`。
  - 若進一步支援載入 `.onnx` 模型（`onnxruntime`），工具就不需要綁定肥大的 PyTorch + CUDA 環境，在一般輕薄筆電 CPU 上也能毫秒級推論，打包成單一 `.exe` 分發也從幾 GB 縮小到幾十 MB。

---

### 4. GUI 技術棧統一（解決 `PyQt5` + `cvui` 混用）

- 目前專案為了彈出資料夾選擇視窗已經引入了龐大的 `PyQt5`，主畫面卻用早已停止維護（約 2018 年停更）、不支援中文、高 DPI 容易模糊、且要手算像素排版的 `cvui` + `cv2.imshow`。
- **兩個現代化重構方向**：
  1. **純桌面端：全面改用 `PySide6`（Qt6）**：原生支援圖片滾輪放大縮小、平移、十字準星輔助線（把你 v2 實作過但 v3 拿掉的車道輔助線做成開關加回來）、中文介面與背景執行緒推論不卡頓。
  2. **Web 端（現在最流行）：`FastAPI` / `Gradio` + 瀏覽器 Canvas**：最大的好處是**可以直接跑在你的 Jetson 或 Linux 訓練主機上**，打開電腦或平板瀏覽器連線就能直接標註遠端機器上的資料集，省去把幾千張照片搬來搬去的麻煩。

---

### 5. GitHub 專案工程結構整理（作品集加分項）

- **用 Git 管理歷史，清理根目錄的多版本檔案**：
  - 目前根目錄同時放了 `v1.0.py`、`v2.py`、`v2_0_1.py`、`v2_0_2.py`、`v2_0_2_2.py`、`Photo_Labeller_Pro.py` 以及 3 份不同版本的 README。建議把舊版用 Git Tag 封存或移至 `legacy/`，主分支只保留乾淨的模組化結構（例如拆分為 `ui`、`dataset`、`predictor`）。
- **補齊環境與專案規範檔案**：
  - 新增 `requirements.txt` 或 `pyproject.toml`（目前 README 的 `pip install` 漏列了程式碼有使用到的 `torch`、`torchvision`、`Pillow`）。
  - 補上 `.gitignore`、`LICENSE`，並在 `README.md` 放上一張實際標註畫面的截圖或 GIF 動圖，在 GitHub 上的專業度會立刻拉滿。

---
