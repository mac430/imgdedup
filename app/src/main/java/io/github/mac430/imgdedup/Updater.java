package io.github.mac430.imgdedup;

import android.app.Activity;
import android.app.DownloadManager;
import android.content.Context;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.os.SystemClock;
import android.provider.Settings;

import androidx.core.content.FileProvider;
import androidx.core.content.pm.PackageInfoCompat;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.ConnectException;
import java.net.HttpURLConnection;
import java.net.SocketTimeoutException;
import java.net.URL;
import java.net.UnknownHostException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.Collections;
import java.util.Map;

import javax.net.ssl.SSLException;

/** 從 GitHub Releases 檢查並安裝新版。錯誤只回傳代碼，文字由網頁依語言顯示。 */
class Updater {
    static final String LATEST_API = "https://api.github.com/repos/mac430/imgdedup/releases/latest";

    interface Sink {
        void emit(String name, String json);
    }

    /** 帶錯誤代碼的例外，代碼對應網頁裡的 ue_xxx 文字 */
    static class UpdateError extends Exception {
        final String code;
        final String detail;

        UpdateError(String code, String detail) {
            super(code);
            this.code = code;
            this.detail = detail;
        }
    }

    private final Activity act;
    private final Sink sink;
    private volatile boolean working;
    private volatile String apkUrl;
    private int gen;                 // 每次開始或停止輪詢就加一，舊的輪詢執行緒看到就結束
    private static final String KEY_ID = "downloadId", APK_NAME = "imgdedup-update.apk",
            APK_MIME = "application/vnd.android.package-archive";

    Updater(Activity act, Sink sink) {
        this.act = act;
        this.sink = sink;
    }

    static String versionName(Activity a) {
        try {
            return a.getPackageManager().getPackageInfo(a.getPackageName(), 0).versionName;
        } catch (PackageManager.NameNotFoundException e) {
            return "?";
        }
    }

    private long localCode() throws PackageManager.NameNotFoundException {
        return PackageInfoCompat.getLongVersionCode(
                act.getPackageManager().getPackageInfo(act.getPackageName(), 0));
    }

    /** 版本號碼 1.0.N → N */
    static long codeOf(String version) {
        String[] parts = version.split("\\.");
        try {
            return Long.parseLong(parts[parts.length - 1].replaceAll("\\D", ""));
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    void check() {
        if (working) return;
        working = true;
        new Thread(() -> {
            try {
                send("checking", new JSONObject());
                HttpURLConnection c = open(LATEST_API,
                        Collections.singletonMap("Accept", "application/vnd.github+json"));
                int code = c.getResponseCode();
                if (code == 404) throw new UpdateError("noRelease", "");
                if (code != 200) throw new UpdateError("http", String.valueOf(code));
                JSONObject j = new JSONObject(new String(readAll(c.getInputStream()), StandardCharsets.UTF_8));
                String latest = j.getString("tag_name").replaceFirst("^v", "");
                apkUrl = null;
                JSONArray assets = j.optJSONArray("assets");
                for (int i = 0; assets != null && i < assets.length(); i++) {
                    JSONObject a = assets.getJSONObject(i);
                    if (a.getString("name").endsWith(".apk")) apkUrl = a.getString("browser_download_url");
                }
                boolean newer = codeOf(latest) > localCode() && apkUrl != null;
                send(newer ? "available" : "latest", new JSONObject()
                        .put("latest", latest)
                        .put("current", versionName(act))
                        .put("notes", j.optString("body", ""))
                        .put("canInstall", newer));
            } catch (Exception e) {
                fail(e);
            } finally {
                working = false;
            }
        }, "imgdedup-update").start();
    }

    void downloadAndInstall() {
        if (working) return;
        if (activeId() >= 0) {          // 已經在下載：接上進度就好
            resume();
            return;
        }
        if (apkUrl == null) {
            check();
            return;
        }
        if (Build.VERSION.SDK_INT >= 26 && !act.getPackageManager().canRequestPackageInstalls()) {
            act.runOnUiThread(() -> {
                try {
                    act.startActivity(new Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                            Uri.parse("package:" + act.getPackageName())));
                } catch (RuntimeException e) {
                    fail(e);
                }
            });
            try {
                send("needPermission", new JSONObject().put("canInstall", true));
            } catch (Exception ignored) {
            }
            return;
        }
        try {
            new File(act.getCacheDir(), "updates/imgdedup.apk").delete();   // 舊版留下的檔案
            File apk = apkFile();
            if (apk.exists() && !apk.delete()) throw new UpdateError("storage", "");
            // 交給系統下載管理員：螢幕關閉、切到背景都會繼續，斷線會自動續傳，通知列也有進度
            DownloadManager.Request r = new DownloadManager.Request(Uri.parse(apkUrl))
                    .setTitle(act.getString(R.string.app_name))
                    .setMimeType(APK_MIME)
                    .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
                    .setAllowedOverMetered(true)
                    .setAllowedOverRoaming(true)
                    .setDestinationInExternalFilesDir(act, Environment.DIRECTORY_DOWNLOADS, APK_NAME);
            r.addRequestHeader("User-Agent", "imgdedup-android");
            long id = dm().enqueue(r);
            prefs().edit().putLong(KEY_ID, id).apply();
            send("downloading", new JSONObject().put("percent", 0));
            watch(id);
        } catch (Exception e) {
            fail(e);
        }
    }

    /** 回到 App 時呼叫：接上進行中的下載，或處理背景時已經下載完成的檔案 */
    void resume() {
        long id = activeId();
        if (id >= 0) watch(id);
    }

    private long activeId() {
        return prefs().getLong(KEY_ID, -1);
    }

    /** 這筆下載由誰收尾：只有第一個執行緒會拿到 true，避免跳出兩次安裝畫面 */
    private synchronized boolean claim(long id) {
        if (activeId() != id) return false;
        prefs().edit().remove(KEY_ID).apply();
        return true;
    }

    /** App 切到背景時停止輪詢（下載本身由系統繼續）；回來時 resume() 會接上 */
    synchronized void pause() {
        gen++;
    }

    private synchronized boolean alive(int g) {
        return gen == g;
    }

    /** 每 0.5 秒查一次進度，算出最近幾秒的平均速度 */
    private synchronized void watch(long id) {
        final int g = ++gen;
        new Thread(() -> {
            boolean finished = false;
            ArrayDeque<long[]> win = new ArrayDeque<>();   // {時間毫秒, 已下載位元組}
            try {
                while (alive(g)) {
                    long[] st = query(dm(), id);
                    if (st == null) {                       // 使用者從通知列取消了
                        if (!claim(id)) return;
                        send("error", new JSONObject().put("code", "cancelled").put("detail", "")
                                .put("canInstall", apkUrl != null));
                        return;
                    }
                    int status = (int) st[0];
                    long reason = st[3];
                    if (status == DownloadManager.STATUS_SUCCESSFUL) {
                        if (!claim(id)) return;
                        finished = true;
                        install(id);
                        return;
                    }
                    if (status == DownloadManager.STATUS_FAILED) {
                        if (!claim(id)) return;
                        finished = true;
                        dm().remove(id);                    // 也會刪掉沒下載完的檔案
                        throw failure(reason);
                    }
                    JSONObject j = progress(win, st);
                    send("downloading", j);
                    Thread.sleep(500);
                }
            } catch (Exception e) {
                if (finished || alive(g)) fail(e);          // 已經收尾的下載不會再有人處理，一定要回報
            }
        }, "imgdedup-download").start();
    }

    /** 進度、最近 4 秒平均速度與暫停原因；win 存 {時間毫秒, 已下載位元組} */
    static JSONObject progress(ArrayDeque<long[]> win, long[] st) throws JSONException {
        long done = st[1], total = st[2], now = SystemClock.elapsedRealtime();
        win.addLast(new long[]{now, done});
        while (win.size() > 2 && now - win.peekFirst()[0] > 4000) win.removeFirst();
        long dt = now - win.peekFirst()[0], speed = dt >= 900 ? (done - win.peekFirst()[1]) * 1000 / dt : -1;
        boolean paused = st[0] == DownloadManager.STATUS_PAUSED;
        return new JSONObject()
                .put("percent", total > 0 ? (int) (done * 100 / total) : 0)
                .put("done", done).put("total", total).put("speed", speed)
                .put("paused", paused)
                .put("pauseReason", paused ? pauseCode(st[3]) : "");
    }

    /** {狀態, 已下載, 總大小, 原因}；找不到這筆下載回傳 null */
    static long[] query(DownloadManager dm, long id) {
        try (Cursor c = dm.query(new DownloadManager.Query().setFilterById(id))) {
            if (c == null || !c.moveToFirst()) return null;
            return new long[]{
                    c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS)),
                    c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR)),
                    c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_TOTAL_SIZE_BYTES)),
                    c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_REASON))};
        }
    }

    private static String pauseCode(long reason) {
        if (reason == DownloadManager.PAUSED_WAITING_FOR_NETWORK) return "network";
        if (reason == DownloadManager.PAUSED_QUEUED_FOR_WIFI) return "wifi";
        if (reason == DownloadManager.PAUSED_WAITING_TO_RETRY) return "retry";
        return "other";
    }

    static UpdateError failure(long reason) {
        if (reason == DownloadManager.ERROR_INSUFFICIENT_SPACE || reason == DownloadManager.ERROR_DEVICE_NOT_FOUND
                || reason == DownloadManager.ERROR_FILE_ERROR || reason == DownloadManager.ERROR_FILE_ALREADY_EXISTS)
            return new UpdateError("storage", "");
        if (reason >= 400 && reason < 600) return new UpdateError("http", String.valueOf(reason));
        if (reason == DownloadManager.ERROR_TOO_MANY_REDIRECTS) return new UpdateError("redirect", "");
        if (reason == DownloadManager.ERROR_HTTP_DATA_ERROR || reason == DownloadManager.ERROR_CANNOT_RESUME
                || reason == DownloadManager.ERROR_UNHANDLED_HTTP_CODE)
            return new UpdateError("network", "");
        return new UpdateError("unknown", "DownloadManager " + reason);
    }

    private void install(long id) throws Exception {
        File apk = apkFile();
        PackageInfo info = apk.isFile() ? act.getPackageManager().getPackageArchiveInfo(apk.getPath(), 0) : null;
        if (info == null || !act.getPackageName().equals(info.packageName)) {
            dm().remove(id);
            throw new UpdateError("notThisApp", "");
        }
        if (PackageInfoCompat.getLongVersionCode(info) <= localCode()) {
            dm().remove(id);              // 已經裝好這一版了：清掉舊檔，不用提示
            send("latest", new JSONObject().put("latest", versionName(act)).put("canInstall", false));
            return;
        }
        Uri uri = FileProvider.getUriForFile(act, act.getPackageName() + ".files", apk);
        Intent i = new Intent(Intent.ACTION_VIEW)
                .setDataAndType(uri, APK_MIME)
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_ACTIVITY_NEW_TASK);
        act.runOnUiThread(() -> {
            try {
                act.startActivity(i);
                send("installing", new JSONObject());
            } catch (RuntimeException e) {       // 裝置沒有可用的安裝程式
                fail(e);
            }
        });
    }

    private File apkFile() throws UpdateError {
        File dir = act.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS);
        if (dir == null || (!dir.isDirectory() && !dir.mkdirs())) throw new UpdateError("storage", "");
        return new File(dir, APK_NAME);
    }

    private DownloadManager dm() {
        return (DownloadManager) act.getSystemService(Context.DOWNLOAD_SERVICE);
    }

    private SharedPreferences prefs() {
        return act.getSharedPreferences("updater", Context.MODE_PRIVATE);
    }

    /** 開啟連線並自己處理轉址；所有標頭都要在連線前設定 */
    private static HttpURLConnection open(String url, Map<String, String> headers) throws IOException, UpdateError {
        for (int hop = 0; hop < 6; hop++) {
            HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
            c.setConnectTimeout(15000);
            c.setReadTimeout(30000);
            c.setInstanceFollowRedirects(false);
            c.setRequestProperty("User-Agent", "imgdedup-android");
            for (Map.Entry<String, String> h : headers.entrySet()) c.setRequestProperty(h.getKey(), h.getValue());
            int code = c.getResponseCode();
            String loc = c.getHeaderField("Location");
            if (code >= 300 && code < 400 && loc != null) {
                url = new URL(new URL(url), loc).toString();
                if (!url.startsWith("https://")) throw new UpdateError("redirect", "");
                c.disconnect();
                continue;
            }
            return c;
        }
        throw new UpdateError("redirect", "");
    }

    private static byte[] readAll(InputStream in) throws IOException {
        try (InputStream i = in; ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] buf = new byte[16 * 1024];
            int n;
            while ((n = i.read(buf)) > 0) out.write(buf, 0, n);
            return out.toByteArray();
        }
    }

    private void fail(Exception e) {
        String code, detail = "";
        if (e instanceof UpdateError) {
            code = ((UpdateError) e).code;
            detail = ((UpdateError) e).detail;
        } else if (e instanceof UnknownHostException || e instanceof ConnectException || e instanceof SSLException) {
            code = "network";
        } else if (e instanceof SocketTimeoutException) {
            code = "timeout";
        } else {
            code = "unknown";
            detail = e.getClass().getSimpleName();
        }
        try {
            send("error", new JSONObject().put("code", code).put("detail", detail).put("canInstall", apkUrl != null));
        } catch (Exception ignored) {
        }
    }

    private void send(String state, JSONObject data) {
        try {
            data.put("state", state);
        } catch (Exception ignored) {
        }
        sink.emit("update", data.toString());
    }
}
