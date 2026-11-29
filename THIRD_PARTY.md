# 第三方元件

| 元件 | 用途 | 授權 |
|---|---|---|
| [Chaquopy](https://github.com/chaquo/chaquopy) | 在 Android 執行 Python | MIT |
| [Pillow](https://github.com/python-pillow/Pillow) | 讀寫圖片 | MIT-CMU |
| [NumPy](https://github.com/numpy/numpy) | 數值運算 | BSD-3-Clause |
| [ncnn](https://github.com/Tencent/ncnn) | 超解析度推論（預編譯檔，建置時下載） | BSD-3-Clause |
| [realcugan-ncnn-vulkan](https://github.com/nihui/realcugan-ncnn-vulkan) | Real-CUGAN 模型（models-se）；分塊做法參考 | MIT |
| [waifu2x-ncnn-vulkan](https://github.com/nihui/waifu2x-ncnn-vulkan) | waifu2x 模型（models-cunet）；分塊做法參考 | MIT |
| [AndroidX](https://developer.android.com/jetpack/androidx) | Activity、Core | Apache-2.0 |

- `app/src/main/cpp/sr_core.cpp` 的分塊、補邊與前後處理移植自 nihui 的 realcugan-ncnn-vulkan 與 waifu2x-ncnn-vulkan（MIT License, Copyright (c) 2019 nihui）。
- Real-CUGAN 原始模型由 bilibili 發表（[bilibili/ailab](https://github.com/bilibili/ailab)，MIT）；waifu2x 原始模型由 nagadomi 發表（[nagadomi/waifu2x](https://github.com/nagadomi/waifu2x)，MIT）。
- pHash 演算法與 [ImageHash](https://github.com/JohannesBuchner/imagehash)（BSD-2-Clause）的 phash 相同；比對流程參考 [Czkawka](https://github.com/qarmin/czkawka) 的思路，未複製其程式碼。
