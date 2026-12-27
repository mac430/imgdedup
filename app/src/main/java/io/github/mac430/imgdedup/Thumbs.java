package io.github.mac430.imgdedup;

import android.content.ContentUris;
import android.content.Context;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Build;
import android.provider.MediaStore;
import android.util.Size;

import java.io.File;
import java.nio.ByteBuffer;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * 讀取系統相簿已產生的縮圖，用來快速計算圖片指紋（不必解碼整張大圖）。
 * 回傳格式：4 位元組寬、4 位元組高、1 位元組是否有透明區、之後是白底 RGB 像素。
 */
public final class Thumbs {
    private static Context ctx;
    private static final Map<String, long[]> IDS = new ConcurrentHashMap<>();

    private Thumbs() {
    }

    static void init(Context c) {
        if (ctx == null) ctx = c.getApplicationContext();
    }

    public static boolean available() {
        return ctx != null && Build.VERSION.SDK_INT >= 29;
    }

    /** 建立「檔案路徑 → 相簿編號、相簿記錄的修改時間（秒）」對照表，每次掃描前呼叫一次 */
    @SuppressWarnings("deprecation")
    public static int prepare() {
        if (!available()) return 0;
        IDS.clear();
        String[] cols = {MediaStore.Images.Media._ID, MediaStore.Images.Media.DATA,
                MediaStore.Images.Media.DATE_MODIFIED};
        try (Cursor c = ctx.getContentResolver().query(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cols, null, null, null)) {
            while (c != null && c.moveToNext()) {
                String p = c.getString(1);
                if (p != null) IDS.put(p, new long[]{c.getLong(0), c.getLong(2)});
            }
        } catch (Exception ignored) {
            // 查不到就全部改用原圖
        }
        return IDS.size();
    }

    public static byte[] get(String path, int size) {
        if (!available()) return null;
        long[] rec = IDS.get(path);
        if (rec == null) return null;
        // 檔案改過但相簿還沒更新：縮圖是舊內容，改讀原圖
        if (Math.abs(new File(path).lastModified() / 1000 - rec[1]) > 2) return null;
        Bitmap b = null;
        try {
            Uri uri = ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, rec[0]);
            b = ctx.getContentResolver().loadThumbnail(uri, new Size(size, size), null);
            int w = b.getWidth(), h = b.getHeight();
            int[] px = new int[w * h];
            b.getPixels(px, 0, w, 0, 0, w, h);
            byte[] out = new byte[9 + w * h * 3];
            ByteBuffer.wrap(out).putInt(w).putInt(h);
            boolean transparent = false;
            int o = 9;
            for (int p : px) {
                int a = p >>> 24, r = (p >> 16) & 255, g = (p >> 8) & 255, bl = p & 255;
                if (a < 250) transparent = true;
                if (a < 255) {           // 透明處補白，跟 Python 讀原圖時一樣
                    r = (r * a + 255 * (255 - a)) / 255;
                    g = (g * a + 255 * (255 - a)) / 255;
                    bl = (bl * a + 255 * (255 - a)) / 255;
                }
                out[o++] = (byte) r;
                out[o++] = (byte) g;
                out[o++] = (byte) bl;
            }
            out[8] = (byte) (transparent ? 1 : 0);
            return out;
        } catch (Throwable t) {
            return null;
        } finally {
            if (b != null) b.recycle();
        }
    }
}
