// imgdedup 超解析度核心（ncnn）
// 分塊、補邊與前後處理的做法移植自 nihui 的 realcugan-ncnn-vulkan 與 waifu2x-ncnn-vulkan
// （MIT License, Copyright (c) 2019 nihui）。
#include "sr_core.h"

#include <algorithm>

#include "cpu.h"

namespace sr {

Model::Model(int type_, int scale_, bool gpu, int tilesize_)
    : type(type_), scale(scale_), tilesize(tilesize_)
{
    // 兩種模型在 2x / 4x 時上游使用的補邊大小
    prepadding = (type == REALCUGAN && scale == 4) ? 19 : 18;

    net.opt.use_vulkan_compute = gpu;
    net.opt.use_fp16_packed = gpu;
    net.opt.use_fp16_storage = gpu;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_int8_storage = gpu;
    net.opt.num_threads = std::max(1, ncnn::get_big_cpu_count());
}

int Model::load_files(const char* param, const char* bin)
{
    if (net.load_param(param) != 0) return -1;
    if (net.load_model(bin) != 0) return -2;
    return 0;
}

int Model::process(const unsigned char* rgb, int w, int h, unsigned char* outdata) const
{
    const char* in_name = type == REALCUGAN ? "in0" : "Input1";
    const char* out_name = type == REALCUGAN ? "out0" : "Eltwise4";
    const int TILE = tilesize;
    const int xtiles = (w + TILE - 1) / TILE;
    const int ytiles = (h + TILE - 1) / TILE;
    const int ow = w * scale;

    for (int yi = 0; yi < ytiles; yi++)
    {
        const int tile_h_nopad = std::min((yi + 1) * TILE, h) - yi * TILE;
        int prepadding_bottom = prepadding;
        if (scale == 1 || scale == 3) prepadding_bottom += (tile_h_nopad + 3) / 4 * 4 - tile_h_nopad;
        if (scale == 2 || scale == 4) prepadding_bottom += (tile_h_nopad + 1) / 2 * 2 - tile_h_nopad;

        const int in_tile_y0 = std::max(yi * TILE - prepadding, 0);
        const int in_tile_y1 = std::min((yi + 1) * TILE + prepadding_bottom, h);

        for (int xi = 0; xi < xtiles; xi++)
        {
            const int tile_w_nopad = std::min((xi + 1) * TILE, w) - xi * TILE;
            int prepadding_right = prepadding;
            if (scale == 1 || scale == 3) prepadding_right += (tile_w_nopad + 3) / 4 * 4 - tile_w_nopad;
            if (scale == 2 || scale == 4) prepadding_right += (tile_w_nopad + 1) / 2 * 2 - tile_w_nopad;

            const int in_tile_x0 = std::max(xi * TILE - prepadding, 0);
            const int in_tile_x1 = std::min((xi + 1) * TILE + prepadding_right, w);

            // 取出這一塊（含周圍補邊用的鄰近像素），正規化到 0~1
            ncnn::Mat in = ncnn::Mat::from_pixels_roi(rgb, ncnn::Mat::PIXEL_RGB, w, h, in_tile_x0, in_tile_y0,
                                                      in_tile_x1 - in_tile_x0, in_tile_y1 - in_tile_y0);
            if (in.empty()) return -10;
            ncnn::Mat in_tile;
            in_tile.create(in.w, in.h, 3);
            if (in_tile.empty()) return -11;
            for (int q = 0; q < 3; q++)
            {
                const float* ptr = in.channel(q);
                float* outptr = in_tile.channel(q);
                for (int i = 0; i < in.w * in.h; i++) *outptr++ = *ptr++ * (1 / 255.f);
            }

            // 圖片邊緣用複製邊界補齊
            {
                const int pad_top = std::max(prepadding - yi * TILE, 0);
                const int pad_bottom = std::max(std::min((yi + 1) * TILE + prepadding_bottom - h, prepadding_bottom), 0);
                const int pad_left = std::max(prepadding - xi * TILE, 0);
                const int pad_right = std::max(std::min((xi + 1) * TILE + prepadding_right - w, prepadding_right), 0);
                ncnn::Mat padded;
                ncnn::copy_make_border(in_tile, padded, pad_top, pad_bottom, pad_left, pad_right,
                                       ncnn::BORDER_REPLICATE, 0.f, net.opt);
                if (padded.empty()) return -12;
                in_tile = padded;
            }

            ncnn::Mat out_tile;
            {
                ncnn::Extractor ex = net.create_extractor();
                if (ex.input(in_name, in_tile) != 0) return -13;
                if (ex.extract(out_name, out_tile) != 0) return -14;
            }

            ncnn::Mat out;
            out.create(tile_w_nopad * scale, tile_h_nopad * scale, 3);
            if (out.empty()) return -15;
            if (out_tile.w < out.w || out_tile.h < out.h || out_tile.c < 3) return -16;

            const bool residual = (type == REALCUGAN && scale == 4);   // 上游 4x 模型輸出的是殘差
            for (int q = 0; q < 3; q++)
            {
                float* outptr = out.channel(q);
                for (int i = 0; i < out.h; i++)
                {
                    const float* ptr = out_tile.channel(q).row(i);
                    if (residual)
                    {
                        const float* inptr = in_tile.channel(q).row(prepadding + i / 4) + prepadding;
                        for (int j = 0; j < out.w; j++) *outptr++ = *ptr++ * 255.f + 0.5f + inptr[j / 4] * 255.f;
                    }
                    else
                    {
                        for (int j = 0; j < out.w; j++) *outptr++ = *ptr++ * 255.f + 0.5f;
                    }
                }
            }

            out.to_pixels(outdata + ((size_t)yi * scale * TILE * ow + (size_t)xi * scale * TILE) * 3,
                          ncnn::Mat::PIXEL_RGB, ow * 3);
        }
    }
    return 0;
}

}  // namespace sr
