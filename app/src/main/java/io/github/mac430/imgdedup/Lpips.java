package io.github.mac430.imgdedup;

import android.content.Context;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/**
 * AI 判斷差分：deepghs/imgutils 的動漫 LPIPS 模型（MIT），用 ONNX Runtime 執行。
 * 輸入是 400×400 RGB；回傳差異值（越小越像，小於 0.45 代表同一組差分），失敗回傳 -1。
 */
public final class Lpips {
    private static final int SIZE = 400;
    private static final long[][] SHAPES = {{1, 64, 99, 99}, {1, 192, 49, 49}, {1, 384, 24, 24},
            {1, 256, 24, 24}, {1, 256, 24, 24}};
    private static final Map<String, float[][]> CACHE = new LinkedHashMap<>(8, 0.75f, true);
    private static OrtEnvironment env;
    private static OrtSession feat, diff;
    private static boolean tried, ok;

    private Lpips() {
    }

    static synchronized void init(Context c) {
        if (tried) return;
        tried = true;
        try {
            byte[] f = read(c, "models/lpips/lpips_feature.onnx");
            byte[] d = read(c, "models/lpips/lpips_diff.onnx");
            env = OrtEnvironment.getEnvironment();
            OrtSession.SessionOptions o = new OrtSession.SessionOptions();
            o.setIntraOpNumThreads(Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors())));
            feat = env.createSession(f, o);
            diff = env.createSession(d, o);
            ok = true;
        } catch (Throwable t) {
            ok = false;     // 沒有模型或載入失敗：關閉這個功能
        }
    }

    public static boolean available() {
        return ok;
    }

    /** Python 用來判斷要不要再送一次圖片 */
    public static synchronized boolean cached(String key) {
        return CACHE.containsKey(key);
    }

    public static synchronized float distance(String keyA, byte[] rgbA, String keyB, byte[] rgbB) {
        if (!ok) return -1;
        Map<String, OnnxTensor> in = new HashMap<>();
        try {
            float[][] fb = CACHE.get(keyB);      // 先拿住 B：算 A 的時候可能把它擠出快取
            float[][] fa = features(keyA, rgbA);
            if (fb == null) fb = features(keyB, rgbB);
            for (int i = 0; i < 5; i++) {
                in.put("feat_x_" + i, OnnxTensor.createTensor(env, FloatBuffer.wrap(fa[i]), SHAPES[i]));
                in.put("feat_y_" + i, OnnxTensor.createTensor(env, FloatBuffer.wrap(fb[i]), SHAPES[i]));
            }
            try (OrtSession.Result r = diff.run(in)) {
                return ((OnnxTensor) r.get(0)).getFloatBuffer().get(0);
            }
        } catch (Throwable t) {
            return -1;
        } finally {
            for (OnnxTensor t : in.values()) t.close();
        }
    }

    private static float[][] features(String key, byte[] rgb) throws Exception {
        float[][] hit = CACHE.get(key);
        if (hit != null) return hit;
        if (rgb == null || rgb.length != SIZE * SIZE * 3) throw new IllegalArgumentException("bad input");
        float[] x = new float[3 * SIZE * SIZE];
        int plane = SIZE * SIZE;
        for (int i = 0; i < plane; i++) {           // HWC 位元組 → CHW 0~1 浮點
            x[i] = (rgb[i * 3] & 255) / 255f;
            x[plane + i] = (rgb[i * 3 + 1] & 255) / 255f;
            x[2 * plane + i] = (rgb[i * 3 + 2] & 255) / 255f;
        }
        float[][] out = new float[5][];
        try (OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), new long[]{1, 3, SIZE, SIZE});
             OrtSession.Result r = feat.run(Collections.singletonMap("input", t))) {
            for (int i = 0; i < 5; i++) {
                FloatBuffer fb = ((OnnxTensor) r.get("feat_" + i).get()).getFloatBuffer();
                out[i] = new float[fb.remaining()];
                fb.get(out[i]);
            }
        }
        CACHE.put(key, out);
        while (CACHE.size() > 6) {                  // 每張約 6 MB，只留最近 6 張
            String oldest = CACHE.keySet().iterator().next();
            CACHE.remove(oldest);
        }
        return out;
    }

    private static byte[] read(Context c, String asset) throws Exception {
        try (InputStream in = c.getAssets().open(asset); ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] buf = new byte[1 << 16];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            return out.toByteArray();
        }
    }
}
