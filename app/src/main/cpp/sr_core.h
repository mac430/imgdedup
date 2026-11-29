// imgdedup 超解析度核心（ncnn）
// 分塊、補邊與前後處理的做法移植自 nihui 的 realcugan-ncnn-vulkan 與 waifu2x-ncnn-vulkan
// （MIT License, Copyright (c) 2019 nihui），簡化為只處理 RGB 並使用 CPU 端前後處理。
#pragma once

#include "net.h"

namespace sr {

enum Type { REALCUGAN = 0, WAIFU2X = 1 };

class Model {
public:
    Model(int type, int scale, bool gpu, int tilesize);

    // 載入模型（一般檔案路徑；Android 版另在 JNI 用 AAssetManager 載入）
    int load_files(const char* param, const char* bin);

    // rgb：w*h*3 位元組；out：(w*scale)*(h*scale)*3 位元組。回傳 0 表示成功
    // waifu2x 每次只放大 2 倍，scale 必須是 2
    int process(const unsigned char* rgb, int w, int h, unsigned char* out) const;

    ncnn::Net net;
    int type;
    int scale;
    int prepadding;
    int tilesize;
};

}  // namespace sr
