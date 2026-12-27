// Java ↔ ncnn 超解析度橋接
#include <jni.h>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <android/log.h>

#include <memory>
#include <mutex>
#include <new>
#include <string>

#include "gpu.h"
#include "sr_core.h"

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "imgdedup_sr", __VA_ARGS__)

static std::mutex g_lock;
static jobject g_assets_ref = nullptr;
static AAssetManager* g_mgr = nullptr;
static bool g_gpu = false;
static std::unique_ptr<sr::Model> g_model;
static std::string g_key;

// 依模型、倍率、去噪程度選擇 assets 內的模型檔
static std::string model_name(int type, int scale, int noise)
{
    if (type == sr::REALCUGAN)
    {
        std::string base = "models/realcugan/up" + std::to_string(scale) + "x-";
        if (noise >= 3) return base + "denoise3x";
        if (noise >= 1 && scale == 2) return base + "denoise1x";
        return base + "conservative";
    }
    if (noise < 0) return "models/waifu2x/scale2.0x_model";
    return std::string("models/waifu2x/noise") + (noise >= 3 ? "3" : "1") + "_scale2.0x_model";
}

static sr::Model* get_model(int type, int scale, int noise, bool gpu)
{
    const int model_scale = type == sr::WAIFU2X ? 2 : scale;
    const std::string name = model_name(type, model_scale, noise);
    const std::string key = name + (gpu ? "#gpu" : "#cpu");
    if (g_model && g_key == key) return g_model.get();
    g_model.reset();
    g_key.clear();
    std::unique_ptr<sr::Model> m(new sr::Model(type, model_scale, gpu, 200));
    if (m->net.load_param(g_mgr, (name + ".param").c_str()) != 0 || m->net.load_model(g_mgr, (name + ".bin").c_str()) != 0)
    {
        LOGE("load model failed: %s", name.c_str());
        return nullptr;
    }
    g_model = std::move(m);
    g_key = key;
    return g_model.get();
}

extern "C" JNIEXPORT jboolean JNICALL
Java_io_github_mac430_imgdedup_Upscaler_nativeInit(JNIEnv* env, jclass, jobject assets)
{
    std::lock_guard<std::mutex> guard(g_lock);
    if (!g_assets_ref)
    {
        g_assets_ref = env->NewGlobalRef(assets);
        g_mgr = AAssetManager_fromJava(env, g_assets_ref);
        ncnn::create_gpu_instance();
        g_gpu = ncnn::get_gpu_count() > 0;
    }
    return g_gpu ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_io_github_mac430_imgdedup_Upscaler_nativeUpscale(JNIEnv* env, jclass, jbyteArray rgb, jint w, jint h,
                                                      jint type, jint scale, jint noise, jboolean use_gpu)
{
    std::lock_guard<std::mutex> guard(g_lock);
    if (!g_mgr || w <= 0 || h <= 0 || (scale != 2 && scale != 4)) return nullptr;
    if (env->GetArrayLength(rgb) < (jsize)((size_t)w * h * 3)) return nullptr;
    const bool gpu = use_gpu && g_gpu;

    sr::Model* m = get_model(type, scale, noise, gpu);
    if (!m) return nullptr;

    // 用 nothrow 配置：記憶體不足時回報失敗。ncnn 關閉了 C++ 例外，std::vector 配置失敗會讓整個 App 閃退
    typedef std::unique_ptr<unsigned char[]> Buffer;
    size_t size = (size_t)w * h * 3;
    Buffer in(new (std::nothrow) unsigned char[size]);
    if (!in) return nullptr;
    env->GetByteArrayRegion(rgb, 0, (jsize)size, (jbyte*)in.get());

    // waifu2x 每次 2 倍，4 倍時跑兩次；Real-CUGAN 有 4 倍模型
    const int passes = (type == sr::WAIFU2X && scale == 4) ? 2 : 1;
    int cw = w, ch = h;
    for (int p = 0; p < passes; p++)
    {
        size = (size_t)cw * m->scale * ch * m->scale * 3;
        Buffer out(new (std::nothrow) unsigned char[size]);
        if (!out)
        {
            LOGE("out of memory: %zu", size);
            return nullptr;
        }
        const int r = m->process(in.get(), cw, ch, out.get());
        if (r != 0)
        {
            LOGE("process failed %d", r);
            return nullptr;
        }
        in.swap(out);
        cw *= m->scale;
        ch *= m->scale;
    }

    jbyteArray result = env->NewByteArray((jsize)size);
    if (!result) return nullptr;    // 記憶體不足時 Java 端會收到 OutOfMemoryError
    env->SetByteArrayRegion(result, 0, (jsize)size, (const jbyte*)in.get());
    return result;
}
