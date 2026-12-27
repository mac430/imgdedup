package io.github.mac430.imgdedup;

import android.Manifest;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Build;

import androidx.annotation.NonNull;
import androidx.core.app.NotificationCompat;
import androidx.core.content.ContextCompat;
import androidx.work.Constraints;
import androidx.work.ExistingPeriodicWorkPolicy;
import androidx.work.PeriodicWorkRequest;
import androidx.work.WorkManager;
import androidx.work.Worker;
import androidx.work.WorkerParameters;

import org.json.JSONObject;

import java.util.concurrent.TimeUnit;

/** 充電時的背景掃描：每 6 小時最多一次，只在充電且電量充足時執行。 */
public class ScanWorker extends Worker {
    private static final String NAME = "autoScan";
    private static final String CHANNEL = "results";

    public ScanWorker(@NonNull Context context, @NonNull WorkerParameters params) {
        super(context, params);
    }

    static void schedule(Context c, boolean on) {
        WorkManager wm = WorkManager.getInstance(c.getApplicationContext());
        if (!on) {
            wm.cancelUniqueWork(NAME);
            return;
        }
        Constraints cs = new Constraints.Builder()
                .setRequiresCharging(true)
                .setRequiresBatteryNotLow(true)
                .build();
        PeriodicWorkRequest req = new PeriodicWorkRequest.Builder(ScanWorker.class, 6, TimeUnit.HOURS)
                .setConstraints(cs)
                .build();
        wm.enqueueUniquePeriodicWork(NAME, ExistingPeriodicWorkPolicy.UPDATE, req);
    }

    @NonNull
    @Override
    public Result doWork() {
        Context c = getApplicationContext();
        try {
            String r = PyBoot.module(c).callAttr("android_background_scan", PyBoot.dbPath(c), PyBoot.version(c)).toString();
            JSONObject j = new JSONObject(r);
            int groups = j.optInt("groups", 0);
            if (groups > 0 && !isStopped()) notifyDone(c, groups);
            return Result.success();
        } catch (Throwable t) {
            return Result.failure();
        }
    }

    @Override
    public void onStopped() {
        try {
            PyBoot.module(getApplicationContext()).callAttr("android_cancel_background");
        } catch (Throwable ignored) {
        }
    }

    private static void notifyDone(Context c, int groups) {
        if (Build.VERSION.SDK_INT >= 33 && ContextCompat.checkSelfPermission(c, Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED) return;
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        if (Build.VERSION.SDK_INT >= 26) {
            nm.createNotificationChannel(new NotificationChannel(CHANNEL, Lang.text(c, "resultsChannel"),
                    NotificationManager.IMPORTANCE_DEFAULT));
        }
        PendingIntent open = PendingIntent.getActivity(c, 1, new Intent(c, MainActivity.class),
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        nm.notify(2, new NotificationCompat.Builder(c, CHANNEL)
                .setSmallIcon(R.drawable.ic_stat_scan)
                .setContentTitle(Lang.text(c, "bgDone"))
                .setContentText(Lang.text(c, "bgFound").replace("{n}", String.valueOf(groups)))
                .setAutoCancel(true)
                .setOnlyAlertOnce(true)
                .setContentIntent(open)
                .build());
    }
}
