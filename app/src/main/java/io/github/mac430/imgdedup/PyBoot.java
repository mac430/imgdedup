package io.github.mac430.imgdedup;

import android.content.Context;
import android.content.pm.PackageManager;

import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;

import java.io.File;

/** 啟動 Python 並取得 imgdedup 模組（介面與背景掃描共用） */
final class PyBoot {
    private PyBoot() {
    }

    static synchronized PyObject module(Context c) {
        Context app = c.getApplicationContext();
        Thumbs.init(app);
        Upscaler.init(app);
        Lpips.init(app);
        Ccip.init(app);
        if (!Python.isStarted()) Python.start(new AndroidPlatform(app));
        return Python.getInstance().getModule("imgdedup");
    }

    static String dbPath(Context c) {
        return new File(c.getFilesDir(), "imgdedup.db").getPath();
    }

    static String version(Context c) {
        try {
            return c.getPackageManager().getPackageInfo(c.getPackageName(), 0).versionName;
        } catch (PackageManager.NameNotFoundException e) {
            return "?";
        }
    }
}
