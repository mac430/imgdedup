# 重複圖片清理 imgdedup

找出資料夾裡重複或相似的圖片（特別針對動漫圖），分組列出讓你勾選，再移到回收區（可還原）。

## 下載 Android App

到 [Releases](../../releases/latest) 下載最新的 `imgdedup-*.apk` 安裝。之後可在 App 的「設定 → 檢查更新」線上更新。

第一次開啟需要允許「所有檔案存取權」。

## 比對方式

1. SHA-256：完全相同的檔案
2. 感知雜湊（pHash）：快速找候選
3. 分區像素比對：分成「同圖低畫質」「差分／局部不同」「整體相似」

只有「完全相同」和「同圖低畫質」會被「勾選建議項」自動勾選；刪除只會移到掃描資料夾內的 `_dedup_trash`。

## 電腦 / Termux 直接執行

核心程式是單一檔案 [`app/src/main/python/imgdedup.py`](app/src/main/python/imgdedup.py)，需要 Python 3.9+、Pillow、numpy：

```
python imgdedup.py
```

## 專案結構

- `app/src/main/python/imgdedup.py`：比對引擎 + 網頁介面（電腦、Termux、App 共用）
- `app/src/main/java/…`：Android 外殼（WebView、檔案權限、前景服務、線上更新）
- `tests/test_core.py`：核心自動測試
- `.github/workflows/build.yml`：推送到 main 後自動建置並發布 APK

App 以 [Chaquopy](https://github.com/chaquo/chaquopy)（MIT）在 Android 上執行 Python。比對做法參考 Czkawka、ImageHash 的思路，未複製其程式碼。
