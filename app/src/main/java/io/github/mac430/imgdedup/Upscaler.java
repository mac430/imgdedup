package io.github.mac430.imgdedup;

import android.content.Context;
import android.content.res.AssetManager;

/** 原生超解析度（ncnn + Real-CUGAN / waifu2x）。Python 端透過 Chaquopy 呼叫。 */
public final class Upscaler {
    private static boolean loaded;
    private static boolean inited;
    private static boolean gpu;

    static {
        try {
            System.loadLibrary("imgdedup_sr");
            loaded = true;
        } catch (Throwable t) {
            loaded = false;
        }
    }

    private Upscaler() {
    }

    public static synchronized void init(Context c) {
        if (!loaded || inited) return;
        try {
            gpu = nativeInit(c.getApplicationContext().getAssets());
            inited = true;
        } catch (Throwable t) {
            inited = false;
        }
    }

    public static boolean available() {
        return loaded && inited;
    }

    public static boolean gpu() {
        return gpu;
    }

    /** rgb：w*h*3；回傳放大後的 RGB，失敗回傳 null。GPU 失敗時自動改用 CPU 再試一次。 */
    public static byte[] upscale(byte[] rgb, int w, int h, String model, int scale, int noise) {
        if (!available()) return null;
        int type = "waifu2x".equals(model) ? 1 : 0;
        try {
            byte[] out = nativeUpscale(rgb, w, h, type, scale, noise, gpu);
            if (out == null && gpu) out = nativeUpscale(rgb, w, h, type, scale, noise, false);
            return out;
        } catch (OutOfMemoryError e) {
            return null;
        }
    }

    private static native boolean nativeInit(AssetManager assets);

    private static native byte[] nativeUpscale(byte[] rgb, int w, int h, int type, int scale, int noise, boolean gpu);
}
