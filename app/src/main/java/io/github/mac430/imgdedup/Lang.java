package io.github.mac430.imgdedup;

import android.content.Context;
import android.content.SharedPreferences;

import java.util.Locale;

/** App 外殼自己的少量文字（啟動畫面、通知），語言跟網頁設定同步。 */
final class Lang {
    private static final String PREFS = "imgdedup";

    private Lang() {
    }

    static void set(Context c, String lang) {
        prefs(c).edit().putString("lang", lang).apply();
    }

    static String get(Context c) {
        String saved = prefs(c).getString("lang", null);
        if (saved != null) return saved;
        Locale l = Locale.getDefault();
        if ("zh".equals(l.getLanguage())) {
            return "CN".equals(l.getCountry()) || "SG".equals(l.getCountry())
                    || "Hans".equals(l.getScript()) ? "zh-Hans" : "zh-Hant";
        }
        return "en";
    }

    static String text(Context c, String key) {
        String lang = get(c);
        int i = "en".equals(lang) ? 2 : "zh-Hans".equals(lang) ? 1 : 0;
        switch (key) {
            case "starting": return new String[]{"正在啟動…", "正在启动…", "Starting…"}[i];
            case "startingHint": return new String[]{"第一次開啟需要幾秒鐘", "第一次打开需要几秒钟", "The first launch takes a few seconds"}[i];
            case "startFailed": return new String[]{"啟動失敗", "启动失败", "Failed to start"}[i];
            case "channel": return new String[]{"掃描進度", "扫描进度", "Scan progress"}[i];
            case "scanning": return new String[]{"正在處理圖片", "正在处理图片", "Processing images"}[i];
            case "scanningHint": return new String[]{"可以先切到其他 App，完成後回來查看結果",
                    "可以先切到其他 App，完成后回来查看结果",
                    "You can switch to other apps and come back when it finishes"}[i];
            case "modelTitle": return new String[]{"角色辨識模型", "角色识别模型", "Character model"}[i];
            case "resultsChannel": return new String[]{"背景掃描結果", "后台扫描结果", "Background scan results"}[i];
            case "bgDone": return new String[]{"背景掃描完成", "后台扫描完成", "Background scan finished"}[i];
            case "bgFound": return new String[]{"找到 {n} 組重複或相似的圖片，點一下查看",
                    "找到 {n} 组重复或相似的图片，点一下查看", "Found {n} groups of duplicate or similar images. Tap to review."}[i];
            default: return key;
        }
    }

    private static SharedPreferences prefs(Context c) {
        return c.getApplicationContext().getSharedPreferences(PREFS, Context.MODE_PRIVATE);
    }
}
