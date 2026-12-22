package io.github.mac430.imgdedup;

import android.content.Context;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Collections;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/**
 * 找同一個角色：deepghs 的 CCIP 模型（OpenRAIL 授權），用 ONNX Runtime 執行。
 * 模型不在安裝檔裡，由 ModelStore 向原作者下載。輸入 384×384 RGB，輸出 768 個浮點數。
 */
public final class Ccip {
    private static final int SIZE = 384;
    private static final float[] MEAN = {0.48145466f, 0.4578275f, 0.40821073f};
    private static final float[] STD = {0.26862954f, 0.26130258f, 0.27577711f};
    private static volatile File model;
    private static OrtEnvironment env;
    private static OrtSession session;

    private Ccip() {
    }

    static synchronized void init(Context c) {
        model = ModelStore.modelFile(c);
    }

    /** 模型檔案已下載（下載時已核對過 SHA-256） */
    public static boolean ready() {
        return model != null && model.length() == ModelStore.SIZE;
    }

    public static synchronized boolean open() {
        if (session != null) return true;
        if (!ready()) return false;
        try (OrtSession.SessionOptions o = new OrtSession.SessionOptions()) {
            env = OrtEnvironment.getEnvironment();
            o.setIntraOpNumThreads(Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors())));
            session = env.createSession(model.getPath(), o);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    public static synchronized void close() {
        try {
            if (session != null) session.close();
        } catch (Exception ignored) {
        }
        session = null;
    }

    /** 刪除模型檔；正在使用時不刪 */
    static synchronized boolean delete() {
        return session == null && model != null && (!model.exists() || model.delete());
    }

    /** 回傳 768 個 little-endian float 的位元組；失敗回傳 null */
    public static synchronized byte[] feature(byte[] rgb) {
        if (session == null || rgb == null || rgb.length != SIZE * SIZE * 3) return null;
        int plane = SIZE * SIZE;
        float[] x = new float[3 * plane];
        for (int c = 0; c < 3; c++) {              // HWC 位元組 → 正規化的 CHW 浮點
            for (int i = 0; i < plane; i++) x[c * plane + i] = ((rgb[i * 3 + c] & 255) / 255f - MEAN[c]) / STD[c];
        }
        try (OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), new long[]{1, 3, SIZE, SIZE});
             OrtSession.Result r = session.run(Collections.singletonMap("input", t))) {
            FloatBuffer f = ((OnnxTensor) r.get(0)).getFloatBuffer();
            ByteBuffer out = ByteBuffer.allocate(f.remaining() * 4).order(ByteOrder.LITTLE_ENDIAN);
            out.asFloatBuffer().put(f);
            return out.array();
        } catch (Throwable e) {
            return null;
        }
    }
}
