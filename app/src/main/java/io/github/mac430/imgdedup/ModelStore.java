package io.github.mac430.imgdedup;

import android.app.DownloadManager;
import android.content.Context;
import android.content.SharedPreferences;
import android.net.Uri;

import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.security.MessageDigest;
import java.util.ArrayDeque;
import java.util.Locale;

/**
 * 角色模型的下載：交給系統下載管理員（關螢幕、切到背景都會繼續），完成後核對 SHA-256 才啟用。
 * 直接向原作者的 HuggingFace 下載，本專案不轉發模型。
 */
class ModelStore {
    static final long SIZE = 150248245L;
    private static final String SHA256 = "4ea118d16496274f4f6e08d3afc768cc592389e8f7f32f8732ce2215c228ac5f";
    private static final String URL = "https://huggingface.co/deepghs/ccip_onnx/resolve/main/"
            + "ccip-caformer-24-randaug-pruned/model_feat.onnx";
    private static final String DIR = "models", NAME = "ccip_feat.onnx", PART = "ccip_feat.download", KEY_ID = "modelId";

    private final Context app;
    private final Updater.Sink sink;
    private int gen;                 // 每次開始或停止輪詢就加一，舊的輪詢執行緒看到就結束

    ModelStore(Context c, Updater.Sink sink) {
        app = c.getApplicationContext();
        this.sink = sink;
    }

    static File modelFile(Context c) {
        File dir = c.getExternalFilesDir(DIR);
        return dir == null ? null : new File(dir, NAME);
    }

    void download() {
        if (activeId() >= 0) {           // 已經在下載：接上進度就好
            resume();
            return;
        }
        if (Ccip.ready()) {
            send("ready", new JSONObject());
            return;
        }
        try {
            File part = partFile();
            if (part.exists() && !part.delete()) throw new Updater.UpdateError("storage", "");
            DownloadManager.Request r = new DownloadManager.Request(Uri.parse(URL))
                    .setTitle(Lang.text(app, "modelTitle"))
                    .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE)
                    .setAllowedOverMetered(true)
                    .setAllowedOverRoaming(false)
                    .setDestinationInExternalFilesDir(app, DIR, PART);
            r.addRequestHeader("User-Agent", "imgdedup-android");
            prefs().edit().putLong(KEY_ID, dm().enqueue(r)).apply();
            send("downloading", new JSONObject().put("percent", 0));
            resume();
        } catch (Exception e) {
            fail(e);
        }
    }

    void cancel() {
        pause();
        long id = activeId();
        if (id >= 0) forget(id);
        send("idle", new JSONObject());
    }

    void delete() {
        if (Ccip.delete()) send("idle", new JSONObject());
        else fail(new Updater.UpdateError("inUse", ""));
    }

    synchronized void pause() {
        gen++;
    }

    private synchronized boolean alive(int g) {
        return gen == g;
    }

    /** 回到 App 時呼叫：接上進行中的下載，或處理背景時已經完成的檔案 */
    synchronized void resume() {
        final long id = activeId();
        if (id < 0) return;
        final int g = ++gen;
        new Thread(() -> {
            boolean finished = false;
            ArrayDeque<long[]> win = new ArrayDeque<>();
            try {
                while (alive(g)) {
                    long[] st = Updater.query(dm(), id);
                    if (st == null) {                       // 使用者從通知列取消了
                        forget(id);
                        throw new Updater.UpdateError("cancelled", "");
                    }
                    if (st[0] == DownloadManager.STATUS_SUCCESSFUL) {
                        finished = true;
                        finish(id);
                        return;
                    }
                    if (st[0] == DownloadManager.STATUS_FAILED) {
                        forget(id);
                        throw Updater.failure(st[3]);
                    }
                    send("downloading", Updater.progress(win, st));
                    Thread.sleep(500);
                }
            } catch (Exception e) {
                if (finished || alive(g)) fail(e);     // 核對失敗時就算 App 在背景也要回報，否則畫面會停在「核對中」
            }
        }, "imgdedup-model").start();
    }

    /** 核對大小與 SHA-256，正確才改成正式檔名。同一時間只會有一個執行緒在做 */
    private void finish(long id) throws Exception {
        synchronized (ModelStore.class) {
            if (activeId() != id) return;                   // 另一個執行緒已經處理完了
            send("verifying", new JSONObject());
            File part = partFile(), model = modelFile(app);
            boolean good = part.length() == SIZE && SHA256.equals(sha256(part));
            boolean moved = good && (!model.exists() || model.delete()) && part.renameTo(model);
            forget(id);
            if (!good) throw new Updater.UpdateError("badFile", "");
            if (!moved) throw new Updater.UpdateError("storage", "");
        }
        send("ready", new JSONObject());
    }

    private static String sha256(File f) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(f)) {
            byte[] buf = new byte[1 << 16];
            int n;
            while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
        }
        StringBuilder sb = new StringBuilder();
        for (byte b : md.digest()) sb.append(String.format(Locale.ROOT, "%02x", b));
        return sb.toString();
    }

    private File partFile() throws Updater.UpdateError {
        File dir = app.getExternalFilesDir(DIR);
        if (dir == null || (!dir.isDirectory() && !dir.mkdirs())) throw new Updater.UpdateError("storage", "");
        return new File(dir, PART);
    }

    private long activeId() {
        return prefs().getLong(KEY_ID, -1);
    }

    private void forget(long id) {
        prefs().edit().remove(KEY_ID).apply();
        dm().remove(id);                 // 也會刪掉沒下載完的檔案；已改名的模型不受影響
    }

    private DownloadManager dm() {
        return (DownloadManager) app.getSystemService(Context.DOWNLOAD_SERVICE);
    }

    private SharedPreferences prefs() {
        return app.getSharedPreferences("updater", Context.MODE_PRIVATE);
    }

    private void fail(Exception e) {
        boolean known = e instanceof Updater.UpdateError;
        try {
            send("error", new JSONObject()
                    .put("code", known ? ((Updater.UpdateError) e).code : "unknown")
                    .put("detail", known ? ((Updater.UpdateError) e).detail : e.getClass().getSimpleName()));
        } catch (Exception ignored) {
        }
    }

    private void send(String state, JSONObject data) {
        try {
            data.put("state", state);
        } catch (Exception ignored) {
        }
        sink.emit("model", data.toString());
    }
}
