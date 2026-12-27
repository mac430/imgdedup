package io.github.mac430.imgdedup;

import android.Manifest;
import android.annotation.SuppressLint;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.database.Cursor;
import android.graphics.Color;
import android.media.MediaScannerConnection;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.OpenableColumns;
import android.provider.Settings;
import android.text.TextUtils;
import android.webkit.JavascriptInterface;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;

import androidx.activity.ComponentActivity;
import androidx.activity.OnBackPressedCallback;
import androidx.core.content.ContextCompat;
import androidx.core.content.IntentCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.core.view.WindowInsetsControllerCompat;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.concurrent.atomic.AtomicReference;

/** App 外殼：在背景啟動 Python 網頁伺服器，用 WebView 顯示介面。 */
public class MainActivity extends ComponentActivity {
    private static final Object START_LOCK = new Object();
    private static volatile String serverUrl;      // 同一個程序內只啟動一次伺服器

    private WebView web;
    private Updater updater;
    private ModelStore models;
    private boolean askedNotification;
    private final AtomicReference<String> pendingShare = new AtomicReference<>();   // 從相簿分享進來、尚未交給網頁的圖片路徑

    @SuppressLint({"SetJavaScriptEnabled", "AddJavascriptInterface"})
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        boolean night = (getResources().getConfiguration().uiMode
                & Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES;
        int bg = night ? Color.rgb(15, 15, 18) : Color.rgb(243, 244, 247);

        WindowCompat.setDecorFitsSystemWindows(getWindow(), false);
        getWindow().setStatusBarColor(Color.TRANSPARENT);
        getWindow().setNavigationBarColor(Color.TRANSPARENT);

        // 外層容器負責避開狀態列與導覽列（WebView 本身會忽略 padding）
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(bg);
        web = new WebView(this);
        web.setBackgroundColor(bg);
        root.addView(web, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
        setContentView(root);
        WindowInsetsControllerCompat bars = WindowCompat.getInsetsController(getWindow(), root);
        bars.setAppearanceLightStatusBars(!night);
        bars.setAppearanceLightNavigationBars(!night);
        ViewCompat.setOnApplyWindowInsetsListener(root, (v, insets) -> {
            Insets i = insets.getInsets(WindowInsetsCompat.Type.systemBars()
                    | WindowInsetsCompat.Type.displayCutout() | WindowInsetsCompat.Type.ime());
            v.setPadding(i.left, i.top, i.right, i.bottom);
            return WindowInsetsCompat.CONSUMED;
        });

        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        web.setWebChromeClient(new WebChromeClient());
        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
                Uri u = req.getUrl();
                if ("127.0.0.1".equals(u.getHost())) return false;
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, u));
                } catch (ActivityNotFoundException ignored) {
                }
                return true;
            }

            /** 網頁程序被系統回收（通常是記憶體不足）：重建畫面。不處理的話整個 App 會跟著閃退，掃描也會中斷 */
            @Override
            public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
                if (view == web) {
                    web = null;
                    root.removeView(view);
                    view.destroy();
                    if (!isFinishing()) recreate();
                }
                return true;
            }
        });
        updater = new Updater(this, this::emit);
        models = new ModelStore(this, this::emit);
        web.addJavascriptInterface(new Bridge(), "ImgdedupApp");

        getOnBackPressedDispatcher().addCallback(this, new OnBackPressedCallback(true) {
            @Override
            public void handleOnBackPressed() {
                if (web == null) {
                    moveTaskToBack(true);
                    return;
                }
                web.evaluateJavascript("window.appBack?appBack():false", v -> {
                    if (!"true".equals(v)) moveTaskToBack(true);
                });
            }
        });

        // 畫面重建或從「最近使用的 App」重新打開時，系統會再送一次舊的分享，不要重複處理
        if (savedInstanceState == null
                && (getIntent().getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) == 0) handleShareIntent(getIntent());
        if (serverUrl != null) {
            web.loadUrl(serverUrl);
        } else {
            showMessage(night, Lang.text(this, "starting"), Lang.text(this, "startingHint"));
            new Thread(() -> startServer(night), "imgdedup-start").start();
        }
    }

    private void startServer(boolean night) {
        try {
            synchronized (START_LOCK) {
                if (serverUrl == null) {
                    serverUrl = PyBoot.module(this)
                            .callAttr("android_start", PyBoot.dbPath(this), PyBoot.version(this)).toString();
                }
            }
            runOnUiThread(() -> {
                if (web != null) web.loadUrl(serverUrl);      // 啟動期間畫面可能已經被關掉
            });
        } catch (Throwable t) {
            runOnUiThread(() -> showMessage(night, Lang.text(this, "startFailed"), String.valueOf(t)));
        }
    }

    private void showMessage(boolean night, String title, String detail) {
        if (web == null) return;
        String html = "<html><body style='margin:0;display:flex;align-items:center;justify-content:center;"
                + "height:100vh;font-family:sans-serif;background:" + (night ? "#0f0f12;color:#eee" : "#f3f4f7;color:#1c1c1e")
                + "'><div style='text-align:center;padding:24px'><h2>" + TextUtils.htmlEncode(title)
                + "</h2><p style='opacity:.7;word-break:break-all'>" + TextUtils.htmlEncode(detail)
                + "</p></div></body></html>";
        web.loadDataWithBaseURL(null, html, "text/html", "utf-8", null);
    }

    /** 把事件送進網頁：window.appEvent(name, data) */
    void emit(String name, String json) {
        runOnUiThread(() -> {
            if (web != null) web.evaluateJavascript("window.appEvent&&window.appEvent("
                    + JSONObject.quote(name) + "," + (json == null ? "{}" : json) + ")", null);
        });
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleShareIntent(intent);
    }

    /** 收到分享的圖片：取得真實路徑（取不到就複製到暫存），交給網頁去找相似圖 */
    private void handleShareIntent(Intent it) {
        if (it == null || !Intent.ACTION_SEND.equals(it.getAction())) return;
        Uri uri = IntentCompat.getParcelableExtra(it, Intent.EXTRA_STREAM, Uri.class);
        if (uri == null) return;
        new Thread(() -> {
            String path = resolveShared(uri);
            if (path == null) return;
            pendingShare.set(path);
            emit("share", null);          // 網頁收到後用 takeShare() 取走；網頁還沒載入完成的話，載入後會自己來拿
        }, "imgdedup-share").start();
    }

    private String resolveShared(Uri uri) {
        if ("file".equals(uri.getScheme())) return uri.getPath();
        try (Cursor c = getContentResolver().query(uri, new String[]{"_data"}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                String p = c.getString(0);
                if (p != null && new File(p).canRead()) return p;
            }
        } catch (Exception ignored) {
            // 部分 App 分享的網址查不到 _data，改用複製
        }
        String name = "shared.jpg";
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst() && c.getString(0) != null) name = new File(c.getString(0)).getName();
        } catch (Exception ignored) {
        }
        File dir = new File(getCacheDir(), "shared");
        File[] old = dir.listFiles();
        if (old != null) for (File f : old) f.delete();
        if (!dir.isDirectory() && !dir.mkdirs()) return null;
        File out = new File(dir, name);
        try (InputStream in = getContentResolver().openInputStream(uri); OutputStream os = new FileOutputStream(out)) {
            if (in == null) return null;
            byte[] buf = new byte[64 * 1024];
            int n;
            while ((n = in.read(buf)) > 0) os.write(buf, 0, n);
            return out.getPath();
        } catch (Exception e) {
            return null;
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        emit("resume", null);
        if (updater != null) updater.resume();
        if (models != null) models.resume();
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] perms, int[] results) {
        super.onRequestPermissionsResult(code, perms, results);
        emit("resume", null);
    }

    @Override
    protected void onPause() {
        if (updater != null) updater.pause();
        if (models != null) models.pause();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        if (web != null) {
            web.destroy();
            web = null;
        }
        super.onDestroy();
    }

    boolean hasStorage() {
        if (Build.VERSION.SDK_INT >= 30) return Environment.isExternalStorageManager();
        return ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE)
                == PackageManager.PERMISSION_GRANTED;
    }

    void requestStorage() {
        if (Build.VERSION.SDK_INT >= 30) {
            try {
                startActivity(new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                        Uri.parse("package:" + getPackageName())));
            } catch (ActivityNotFoundException e) {
                try {
                    startActivity(new Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION));
                } catch (ActivityNotFoundException ignored) {
                    // 少數裝置沒有這個設定頁
                }
            }
        } else {
            requestPermissions(new String[]{Manifest.permission.READ_EXTERNAL_STORAGE,
                    Manifest.permission.WRITE_EXTERNAL_STORAGE}, 1);
        }
    }

    void setBusy(boolean busy) {
        if (busy) {
            if (Build.VERSION.SDK_INT >= 33 && !askedNotification
                    && ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                    != PackageManager.PERMISSION_GRANTED) {
                askedNotification = true;
                requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, 2);
            }
            try {
                ScanService.start(this);
            } catch (RuntimeException ignored) {
                // 系統不允許時仍可在前景繼續掃描
            }
        } else {
            ScanService.stop(this);
        }
    }

    /** 給網頁呼叫的介面（window.ImgdedupApp） */
    private class Bridge {
        @JavascriptInterface
        public String version() {
            return Updater.versionName(MainActivity.this);
        }

        @JavascriptInterface
        public boolean hasStorage() {
            return MainActivity.this.hasStorage();
        }

        @JavascriptInterface
        public void requestStorage() {
            runOnUiThread(MainActivity.this::requestStorage);
        }

        @JavascriptInterface
        public void setBusy(boolean busy) {
            runOnUiThread(() -> MainActivity.this.setBusy(busy));
        }

        @JavascriptInterface
        public String takeShare() {
            String p = pendingShare.getAndSet(null);
            return p == null ? "" : p;
        }

        @JavascriptInterface
        public void setLanguage(String lang) {
            Lang.set(MainActivity.this, lang);
        }

        @JavascriptInterface
        public void setAutoScan(boolean on) {
            ScanWorker.schedule(MainActivity.this, on);
        }

        @JavascriptInterface
        public void checkUpdate() {
            updater.check();
        }

        @JavascriptInterface
        public void installUpdate() {
            updater.downloadAndInstall();
        }

        /** 角色模型：下載、取消、刪除；結果用 model 事件通知 */
        @JavascriptInterface
        public void downloadModel() {
            models.download();
        }

        @JavascriptInterface
        public void cancelModel() {
            models.cancel();
        }

        @JavascriptInterface
        public void deleteModel() {
            models.delete();
        }

        /** 檔案搬移後通知系統相簿更新 */
        @JavascriptInterface
        public void mediaScan(String json) {
            try {
                JSONArray a = new JSONArray(json);
                String[] paths = new String[a.length()];
                for (int i = 0; i < paths.length; i++) paths[i] = a.getString(i);
                MediaScannerConnection.scanFile(getApplicationContext(), paths, null, null);
            } catch (Exception ignored) {
            }
        }
    }
}
