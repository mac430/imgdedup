package io.github.mac430.imgdedup;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;

import androidx.core.app.NotificationCompat;
import androidx.core.app.ServiceCompat;
import androidx.core.content.ContextCompat;

/** 掃描期間的前景服務：讓 App 切到背景時不會被系統中斷。 */
public class ScanService extends Service {
    private static final String CHANNEL = "scan";
    private static final long LOCK_MS = 10 * 60 * 1000L;
    private static boolean wanted, foreground;      // 都只在主執行緒讀寫
    private final Handler main = new Handler(Looper.getMainLooper());
    private PowerManager.WakeLock lock;
    private Thread watcher;

    static void start(Context c) {
        wanted = true;
        ContextCompat.startForegroundService(c, new Intent(c, ScanService.class));
    }

    /** 服務還沒真正進入前景就停掉它，系統會讓 App 閃退；這時只做記號，等它啟動後自己結束 */
    static void stop(Context c) {
        wanted = false;
        if (foreground) c.stopService(new Intent(c, ScanService.class));
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        NotificationManager nm = getSystemService(NotificationManager.class);
        if (Build.VERSION.SDK_INT >= 26) {
            nm.createNotificationChannel(new NotificationChannel(CHANNEL, Lang.text(this, "channel"),
                    NotificationManager.IMPORTANCE_LOW));
        }
        PendingIntent open = PendingIntent.getActivity(this, 0,
                new Intent(this, MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Notification n = new NotificationCompat.Builder(this, CHANNEL)
                .setSmallIcon(R.drawable.ic_stat_scan)
                .setContentTitle(Lang.text(this, "scanning"))
                .setContentText(Lang.text(this, "scanningHint"))
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setContentIntent(open)
                .build();
        try {
            ServiceCompat.startForeground(this, 1, n,
                    Build.VERSION.SDK_INT >= 29 ? ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC : 0);
        } catch (RuntimeException e) {       // Android 15 起每天有時數上限，用完就不給啟動
            stopSelf();
            return START_NOT_STICKY;
        }
        foreground = true;
        if (!wanted) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (lock == null) {
            PowerManager pm = getSystemService(PowerManager.class);
            lock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "imgdedup:scan");
            lock.setReferenceCounted(false);
        }
        lock.acquire(LOCK_MS);
        if (watcher == null) {
            watcher = new Thread(this::watch, "imgdedup-watch");
            watcher.start();
        }
        return START_NOT_STICKY;
    }

    /** 自己確認工作還在不在：畫面被滑掉之後沒有網頁會來通知結束，通知和喚醒鎖不能一直留著。
     *  工作還在就續約喚醒鎖，時間再長也不會中途睡著 */
    private void watch() {
        int idle = 0;
        try {
            while (idle < 2) {
                Thread.sleep(3000);
                boolean working = PyBoot.module(this).callAttr("android_working").toBoolean();
                idle = working ? 0 : idle + 1;
                if (working) main.post(() -> {
                    if (lock != null) lock.acquire(LOCK_MS);
                });
            }
        } catch (InterruptedException e) {
            return;
        } catch (Throwable ignored) {
            // 問不到狀態就當作已經結束
        }
        main.post(this::stopSelf);
    }

    @Override
    public void onTimeout(int startId, int fgsType) {
        stopSelf();
    }

    @Override
    public void onDestroy() {
        foreground = false;
        if (watcher != null) watcher.interrupt();
        watcher = null;
        if (lock != null && lock.isHeld()) lock.release();
        lock = null;
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
