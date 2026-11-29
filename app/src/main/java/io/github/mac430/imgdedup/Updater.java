package io.github.mac430.imgdedup;

import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.provider.Settings;

import androidx.core.content.FileProvider;
import androidx.core.content.pm.PackageInfoCompat;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.ConnectException;
import java.net.HttpURLConnection;
import java.net.SocketTimeoutException;
import java.net.URL;
import java.net.UnknownHostException;
import java.nio.charset.StandardCharsets;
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
        if (apkUrl == null) {
            check();
            return;
        }
        if (Build.VERSION.SDK_INT >= 26 && !act.getPackageManager().canRequestPackageInstalls()) {
            act.runOnUiThread(() -> act.startActivity(new Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                    Uri.parse("package:" + act.getPackageName()))));
            try {
                send("needPermission", new JSONObject().put("canInstall", true));
            } catch (Exception ignored) {
            }
            return;
        }
        working = true;
        new Thread(() -> {
            try {
                File dir = new File(act.getCacheDir(), "updates");
                if (!dir.isDirectory() && !dir.mkdirs()) throw new UpdateError("storage", "");
                File apk = new File(dir, "imgdedup.apk");
                HttpURLConnection c = open(apkUrl, Collections.emptyMap());
                if (c.getResponseCode() != 200) throw new UpdateError("http", String.valueOf(c.getResponseCode()));
                long total = c.getContentLengthLong();
                try (InputStream in = c.getInputStream(); OutputStream out = new FileOutputStream(apk)) {
                    byte[] buf = new byte[64 * 1024];
                    long done = 0;
                    int lastPct = -1, n;
                    while ((n = in.read(buf)) > 0) {
                        out.write(buf, 0, n);
                        done += n;
                        int pct = total > 0 ? (int) (done * 100 / total) : 0;
                        if (pct != lastPct) {
                            lastPct = pct;
                            send("downloading", new JSONObject().put("percent", pct));
                        }
                    }
                }
                PackageInfo info = act.getPackageManager().getPackageArchiveInfo(apk.getPath(), 0);
                if (info == null || !act.getPackageName().equals(info.packageName))
                    throw new UpdateError("notThisApp", "");
                if (PackageInfoCompat.getLongVersionCode(info) <= localCode())
                    throw new UpdateError("notNewer", "");
                Uri uri = FileProvider.getUriForFile(act, act.getPackageName() + ".files", apk);
                Intent i = new Intent(Intent.ACTION_VIEW)
                        .setDataAndType(uri, "application/vnd.android.package-archive")
                        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_ACTIVITY_NEW_TASK);
                act.runOnUiThread(() -> act.startActivity(i));
                send("installing", new JSONObject());
            } catch (Exception e) {
                fail(e);
            } finally {
                working = false;
            }
        }, "imgdedup-download").start();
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
