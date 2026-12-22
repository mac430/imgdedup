# 第三方元件

| 元件 | 用途 | 授權 |
|---|---|---|
| [Chaquopy](https://github.com/chaquo/chaquopy) | 在 Android 執行 Python | MIT |
| [Pillow](https://github.com/python-pillow/Pillow) | 讀寫圖片 | MIT-CMU |
| [NumPy](https://github.com/numpy/numpy) | 數值運算 | BSD-3-Clause |
| [ncnn](https://github.com/Tencent/ncnn) | 超解析度推論（預編譯檔，建置時下載） | BSD-3-Clause |
| [realcugan-ncnn-vulkan](https://github.com/nihui/realcugan-ncnn-vulkan) | Real-CUGAN 模型（models-se）；分塊做法參考 | MIT |
| [waifu2x-ncnn-vulkan](https://github.com/nihui/waifu2x-ncnn-vulkan) | waifu2x 模型（models-cunet）；分塊做法參考 | MIT |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | AI 判斷差分與角色辨識推論（onnxruntime-android） | MIT |
| [deepghs/imgutils](https://github.com/deepghs/imgutils) | 動漫 LPIPS 模型（`deepghs/imgutils-models` 的 `lpips/`，建置時下載並核對 SHA-256）與前處理方式、0.45 門檻 | MIT |
| [deepghs/ccip_onnx](https://huggingface.co/deepghs/ccip_onnx) | 動漫角色辨識模型 CCIP（`ccip-caformer-24-randaug-pruned`）。**不包含在本專案或安裝檔中**，由使用者的裝置直接向原作者下載並核對 SHA-256；前處理與 0.178475 門檻參考 imgutils（MIT） | OpenRAIL（含使用限制） |
| [AndroidX](https://developer.android.com/jetpack/androidx) | Activity、Core | Apache-2.0 |

- `app/src/main/cpp/sr_core.cpp` 的分塊、補邊與前後處理移植自 nihui 的 realcugan-ncnn-vulkan 與 waifu2x-ncnn-vulkan（MIT License, Copyright (c) 2019 nihui）。
- Real-CUGAN 原始模型由 bilibili 發表（[bilibili/ailab](https://github.com/bilibili/ailab)，MIT）；waifu2x 原始模型由 nagadomi 發表（[nagadomi/waifu2x](https://github.com/nagadomi/waifu2x)，MIT）。
- pHash 演算法與 [ImageHash](https://github.com/JohannesBuchner/imagehash)（BSD-2-Clause）的 phash 相同；比對流程參考 [Czkawka](https://github.com/qarmin/czkawka) 的思路，未複製其程式碼。
- LPIPS 方法出自 [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity)（BSD-2-Clause）；動漫版模型由 deepghs 訓練並以 imgutils 發布。
