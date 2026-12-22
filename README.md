# 重複圖片清理 imgdedup

找出資料夾裡重複或相似的圖片（特別針對動漫圖），分組列出讓你勾選，再移到回收區（可還原）；也能把低解析度的圖片用 AI 放大。

## 下載 Android App

到 [Releases](../../releases/latest) 下載最新的 `imgdedup-*.apk` 安裝。之後可在 App 的「設定 → 檢查更新」線上更新。

第一次開啟需要允許「所有檔案存取權」。

## 功能

- **重複／相似比對**：完全相同、同圖低畫質、差分、整體相似、旋轉／鏡像
- **比對檢視**：切換對照圖，或兩張疊在一起用滑桿比對
- **回收區**：刪除只會移到掃描資料夾內的 `_dedup_trash`，可全部還原；可設定 30 天後自動清空
- **找同一個角色**：用動漫角色辨識模型 CCIP 把同一角色的圖排在一起，方便整理收藏；不會刪除或移動檔案。模型（約 143 MB）在第一次使用時由裝置直接向原作者下載
- **排序與篩選**：依可省空間、檔案大小、日期、資料夾排序；依類型或資料夾篩選
- **AI 判斷差分**：用動漫 LPIPS 模型找出像素比對漏掉的差分（換表情、換姿勢、加字）；可在設定關閉
- **超解析度**：Real-CUGAN／waifu2x，2× 或 4×，結果另存新檔（只有 Android 版）
- **分享進來找相似**：在相簿選一張圖分享給本 App
- **設定**：語言（繁中／簡中／英文）、縮圖大小、排除資料夾、保留規則與優先資料夾、保留掃描結果、清理統計

## 比對方式

1. SHA-256：完全相同的檔案
2. 感知雜湊（pHash，含 8 個旋轉／鏡像方向）：快速找候選
3. 分區像素比對：分成「同圖低畫質」「差分／局部不同」「整體相似」
4. AI 判斷差分（可關閉）：指紋差距稍大、長寬比相同的圖，每張再挑最接近的 3 張交給 AI；差異值 < 0.45 歸為差分。結果依 SHA 快取，重新掃描不必重算。AI 不判斷裁切過的圖

只有「完全相同」和「同圖低畫質」會被「勾選建議項」自動勾選。

## 電腦 / Termux 直接執行

核心程式是單一檔案 [`app/src/main/python/imgdedup.py`](app/src/main/python/imgdedup.py)，需要 Python 3.9+、Pillow、numpy（超解析度只有 Android 版有）。想用 AI 判斷差分，另外 `pip install onnxruntime`，並把兩個模型放在 `models/lpips/`（或用環境變數 `IMGDEDUP_LPIPS` 指定資料夾）；想用「找同一個角色」，再把 [deepghs/ccip_onnx](https://huggingface.co/deepghs/ccip_onnx) 的 `ccip-caformer-24-randaug-pruned/model_feat.onnx` 放在 `models/ccip/`（或用 `IMGDEDUP_CCIP` 指定）：

```
python imgdedup.py
```

## 專案結構

- `app/src/main/python/imgdedup.py`：比對引擎 + 網頁介面（電腦、Termux、App 共用）
- `app/src/main/java/…`：Android 外殼（WebView、檔案權限、前景服務、分享、線上更新）
- `app/src/main/cpp/`：超解析度原生程式（ncnn）
- `scripts/fetch_native.sh`：建置前下載 ncnn 預編譯檔與模型（含 SHA-256 檢查）
- `tests/test_core.py`：核心自動測試
- `.github/workflows/build.yml`：推送到 main 後自動建置並發布 APK

第三方元件與授權見 [THIRD_PARTY.md](THIRD_PARTY.md)。
