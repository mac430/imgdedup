#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""imgdedup：重複 / 相似圖片清理工具（本機網頁介面）

需要：Python 3.9 以上、Pillow、numpy
用法：python imgdedup.py             開啟網頁後選資料夾
      python imgdedup.py 資料夾路徑   啟動後直接掃描
Android app 版會由 App 外殼呼叫 start_server()。

比對流程（刻意寫得簡單，方便日後改寫成 Rust）：
  1. SHA-256        找出完全相同的檔案
  2. 64-bit pHash   快速找候選（演算法同 ImageHash 套件的 phash，BSD-2-Clause）
  3. 分區像素比對    把候選分成「同一張圖」「差分/局部不同」「整體相似」
刪除只會把檔案移到「掃描資料夾/_dedup_trash」，可還原。
"""
import argparse
import hashlib
import importlib.util
import io
import itertools
import json
import mimetypes
import os
import secrets
import shutil
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import webbrowser
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

try:
    import numpy as np
    from PIL import Image, ImageFilter, ImageOps
except ImportError as e:
    sys.exit(f"套件載入失敗：{e.__cause__ or e}\n\n"
             "電腦請執行：py -m pip install Pillow numpy\n"
             "Termux 請執行：pkg upgrade -y && pkg install -y python-numpy python-pillow")

__version__ = "1.0.0"
VERSION = __version__          # App 版會換成 APK 的版本號碼
RELEASES_URL = "https://github.com/mac430/imgdedup/releases/latest"

Image.MAX_IMAGE_PIXELS = 200_000_000


class UserError(Exception):
    """給使用者看的錯誤：只帶代碼與參數，文字由網頁依語言翻譯"""
    def __init__(self, code, **args):
        super().__init__(code)
        self.code, self.args_ = code, args
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS

EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif"}
try:  # 選用：安裝 pillow-heif 後支援 HEIC
    from pillow_heif import register_heif_opener
    register_heif_opener()
    EXTS |= {".heic", ".heif"}
except ImportError:
    pass

TRASH = "_dedup_trash"
CACHE_VERSION = 3   # 2：加入 8 個方向的雜湊（旋轉／鏡像）；3：可能有透明區的圖不再用系統縮圖
SIG = 384          # 精細比對時縮放到 SIG x SIG
BLOCK = 8          # 每個分區的邊長
# 判定門檻（0~255 的像素差）。寧可判成「差分」讓人看，也不要誤判成同一張。
SAME_MEAN = 6.0    # 全圖平均差
SAME_PEAK = 19.0   # 差異最大的分區
OUTLIER_PEAK = 8.0   # 小範圍修改：最大分區超過此值，
OUTLIER_RATIO = 2.0  # 且明顯高於其他分區（第 99 百分位的幾倍），就視為局部不同
CHANGED = 18.0     # 分區平均差超過此值視為「有改過」
VARIANT_AREA = 0.40
VARIANT_MEAN = 30.0
SIMILAR_MEAN = 35.0
SIMILAR_HAMMING = 6
ASPECT_TOL = 0.03
LOW_RES = 720          # 短邊小於此值視為低解析度，建議超解析度
MAX_UPSCALE_PIXELS = 36_000_000

DEFAULT_SETTINGS = {
    "lang": None, "threshold": 10, "keepResults": True, "excludes": [], "keepRule": "resolution",
    "preferDirs": [], "trashAutoClean": True, "thumb": "m", "rotation": True, "trashRoots": [],
    "autoScan": False, "lastRoot": None, "aiDiff": True,
    "sortBy": "save", "filterKind": "all", "filterDir": "", "charLevel": "normal",
}
SORTS = ("save", "size", "newest", "oldest", "folder")
KINDS = ("exact", "same", "variant", "similar", "rotated")
DIR_SETTLE_NS = 2_500_000_000
THUMB_SIZE = 512       # 向系統要的縮圖大小（Android 相簿已產生的縮圖）
THUMBS = None          # Android 版：Java 的 Thumbs 類別；電腦／Termux 版為 None
_APP = None            # 同一個程序只有一個 App（前景介面與背景掃描共用）
IS_ANDROID = False

# ── AI 判斷差分（deepghs/imgutils 的動漫 LPIPS 模型，MIT）──
# 上游建議：差異值 < 0.45 代表同一組差分（已用上游範例重現相同數值）。
# 實測：這個模型對小範圍修改不敏感（0.001~0.008），縮小的低畫質版反而有 0.1~0.3，
# 所以「同一張 vs 差分」仍交給像素比對；AI 只用來找像素比對漏掉的差分
AI_DIFF_MAX = 0.45
AI_EXTRA_HAMMING = 14  # 開啟 AI 時，指紋差距再放寬這麼多，讓 AI 檢查像素比對看不到的差分
AI_EXTRA_TOPK = 3      # 放寬範圍內每張圖只看最接近的幾張，手機上才跑得動
LPIPS_SIZE = 400

# ── 找同一個角色（deepghs 的 CCIP 模型，OpenRAIL 授權，由使用者的裝置直接向原作者下載）──
# 上游的差異值 = (1 - 餘弦相似度) / 2（已用上游 12 張範例核對，誤差 < 1e-6）；
# 上游門檻 0.178475（F1 最高點）。這裡用平均連結分群，避免一張接一張把不同角色串在一起
CCIP_SIZE, CCIP_DIM = 384, 768
CCIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CCIP_STD = (0.26862954, 0.26130258, 0.27577711)
CHAR_LEVELS = {"strict": 0.14, "normal": 0.178475, "loose": 0.22}
STAT_KEYS = ("scans", "scanned", "trashed", "trashedBytes", "deleted", "deletedBytes", "restored", "upscaled")
TRASH_DAYS = 30


# ───────────────────────── 影像分析 ─────────────────────────

def upright(im):
    """依 EXIF 轉正；EXIF 壞掉的圖照原樣用"""
    try:
        return ImageOps.exif_transpose(im)
    except Exception:
        return im


def orientation_of(im):
    try:
        return im.getexif().get(0x0112, 1) or 1
    except Exception:
        return 1


def has_alpha(im):
    return im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info


def to_8bit(im):
    """16／32 位元灰階 → 8 位元。直接 convert 會把大於 255 的值全部變成白色"""
    if im.mode.startswith("I;16"):
        return Image.fromarray((np.asarray(im) >> 8).astype(np.uint8))
    if im.mode in ("I", "F"):
        a = np.nan_to_num(np.asarray(im, dtype=np.float64))
        top = a.max() if a.size else 0
        a = a * 255 if im.mode == "F" and top <= 1 else a / 256 if 255 < top <= 65535 else a * 255 / top if top > 65535 else a
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))
    return im


def load_rgb(source, target):
    """讀圖 → 依 EXIF 轉正、透明處補白、轉 RGB。回傳 (圖, 原寬, 原高, 是否動圖, 是否有透明區域)"""
    im = Image.open(source)
    w, h = im.size
    orientation = orientation_of(im)
    animated = bool(getattr(im, "is_animated", False))
    if im.format == "JPEG":
        im.draft("RGB", (target, target))   # 大幅加快大張 JPEG 解碼
    im = upright(im)
    if orientation in (5, 6, 7, 8):
        w, h = h, w
    im = to_8bit(im)
    alpha = False
    if has_alpha(im):
        im = im.convert("RGBA")
        alpha = im.getchannel("A").getextrema()[0] < 250
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    return im.convert("RGB"), w, h, animated, alpha


_k = np.arange(8)[:, None]
_n = np.arange(32)[None, :]
_DCT = 2 * np.cos(np.pi * _k * (2 * _n + 1) / 64)


def orient(a, t):
    """8 種方向：0~3 旋轉 0/90/180/270 度，4~7 先左右鏡像再旋轉"""
    if t >= 4:
        a = a[:, ::-1]
    return np.rot90(a, t % 4)


def _hash(px):
    low = _DCT @ px @ _DCT.T
    bits = (low > np.median(low)).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def phash(img):
    """回傳 (64-bit 雜湊, 是否幾乎全單色)"""
    px = np.asarray(img.convert("L").resize((32, 32), LANCZOS), dtype=np.float64)
    return _hash(px), bool(px.std() < 4)


def phash8(img):
    """8 個方向的雜湊（16 字元 × 8），以及是否幾乎全單色"""
    px = np.asarray(img.convert("L").resize((32, 32), LANCZOS), dtype=np.float64)
    return "".join(f"{_hash(np.ascontiguousarray(orient(px, t))):016x}" for t in range(8)), bool(px.std() < 4)


def thumb_image(thumbs, path, w, h):
    """向 Android 要系統縮圖（已轉成白底 RGB）。拿不到或比例不對就回傳 None"""
    try:
        data = thumbs.get(path, THUMB_SIZE)
    except Exception:
        return None
    if data is None:
        return None
    b = bytes(data)
    if len(b) < 9:
        return None
    tw, th = struct.unpack(">ii", b[:8])
    if tw <= 0 or th <= 0 or len(b) != 9 + tw * th * 3:
        return None
    if abs((tw / th) / (w / h) - 1) > 0.05:      # 方向或裁切不一致，改用原圖
        return None
    return Image.frombytes("RGB", (tw, th), b[9:]), b[8] == 1


def analyze(path, thumbs=None):
    """算指紋。不讀整個檔案算 SHA-256（只有大小相同的檔案之後才需要）"""
    if thumbs is not None:
        try:
            with Image.open(path) as im:          # 只讀檔頭
                w, h = im.size
                orientation = orientation_of(im)
                animated = bool(getattr(im, "is_animated", False))
                alpha = has_alpha(im)              # 系統縮圖是 JPEG，透明處會變黑，指紋就不準了
            if orientation == 1 and not animated and not alpha:
                got = thumb_image(thumbs, path, w, h)
                if got:
                    img, alpha = got
                    ph8, flat = phash8(img)
                    return {"sha": None, "phash": ph8[:16], "ph8": ph8, "w": w, "h": h,
                            "flat": int(flat), "animated": 0, "alpha": int(alpha)}
        except Exception:
            pass
    img, w, h, animated, alpha = load_rgb(path, SIG)
    ph8, flat = phash8(img)
    return {"sha": None, "phash": ph8[:16], "ph8": ph8, "w": w, "h": h,
            "flat": int(flat), "animated": int(animated), "alpha": int(alpha)}


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def signature(path):
    img = load_rgb(path, SIG)[0].resize((SIG, SIG), LANCZOS)
    return np.asarray(img.filter(ImageFilter.GaussianBlur(0.8)), dtype=np.uint8)


def compare(a, b, hamming):
    """回傳 'same' / 'variant' / 'similar' / None"""
    d = np.abs(a.astype(np.int16) - b).max(axis=2)
    n = SIG // BLOCK
    blocks = d.reshape(n, BLOCK, n, BLOCK).mean(axis=(1, 3))
    mean, peak = blocks.mean(), blocks.max()
    outlier = peak >= OUTLIER_PEAK and peak >= OUTLIER_RATIO * max(np.percentile(blocks, 99), 1.0)
    if mean < SAME_MEAN and peak < SAME_PEAK and not outlier:
        return "same"
    if mean < VARIANT_MEAN and (blocks > CHANGED).mean() <= VARIANT_AREA:
        return "variant"
    if mean < SIMILAR_MEAN and hamming <= SIMILAR_HAMMING:
        return "similar"
    return None


_M1, _M2, _M4 = np.uint64(0x5555555555555555), np.uint64(0x3333333333333333), np.uint64(0x0F0F0F0F0F0F0F0F)
_H01, _S1, _S2, _S4, _S56 = np.uint64(0x0101010101010101), np.uint64(1), np.uint64(2), np.uint64(4), np.uint64(56)


def popcount_swar(x):
    """位元計數（任意維度）。給沒有 np.bitwise_count 的舊版 numpy（例如 Android 版）使用"""
    x = x - ((x >> _S1) & _M1)
    x = (x & _M2) + ((x >> _S2) & _M2)
    x = (x + (x >> _S4)) & _M4
    return ((x * _H01) >> _S56).astype(np.int16)


if hasattr(np, "bitwise_count"):
    def popcount(x):
        return np.bitwise_count(x).astype(np.int16)
else:
    popcount = popcount_swar


# ───────────────────────── 掃描與分組 ─────────────────────────

def open_db(path):
    db = sqlite3.connect(path, timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, size INT, mtime INT,"
               " ver INT, sha TEXT, phash TEXT, w INT, h INT, flat INT, animated INT, alpha INT)")
    db.execute("CREATE TABLE IF NOT EXISTS ignored(a TEXT, b TEXT, PRIMARY KEY(a, b))")
    db.execute("CREATE TABLE IF NOT EXISTS settings(k TEXT PRIMARY KEY, v TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS results(k TEXT PRIMARY KEY, v TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS dirs(path TEXT PRIMARY KEY, mtime INT, data TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS ai_pairs(a TEXT, b TEXT, d REAL, PRIMARY KEY(a, b))")
    db.execute("CREATE TABLE IF NOT EXISTS ccip(path TEXT PRIMARY KEY, size INT, mtime INT, feat BLOB)")
    if "ph8" not in [r[1] for r in db.execute("PRAGMA table_info(files)")]:
        db.execute("ALTER TABLE files ADD COLUMN ph8 TEXT")
    return db


def lpips_input(path):
    """LPIPS 的輸入：400×400、雙線性縮放、白底 RGB（跟 imgutils 的前處理相同）"""
    img = load_rgb(path, LPIPS_SIZE)[0]
    return img.resize((LPIPS_SIZE, LPIPS_SIZE), Image.BILINEAR).tobytes()


def content_key(f):
    """代表檔案內容的代號：有 SHA 就用 SHA，否則用路徑＋大小＋修改時間（只用路徑的話，檔案改過會拿到舊結果）"""
    return f["sha"] if f["sha"] and not f["sha"].startswith("u:") else f"u:{f['path']}|{f['size']}|{f['mtime']}"


class OrtLpips:
    """電腦版：有安裝 onnxruntime 而且找得到模型檔時使用"""

    def __init__(self, folder):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.log_severity_level = 3
        self.feat = ort.InferenceSession(os.path.join(folder, "lpips_feature.onnx"), opt)
        self.diff = ort.InferenceSession(os.path.join(folder, "lpips_diff.onnx"), opt)
        self.cache, self.lock = OrderedDict(), threading.Lock()

    def _features(self, f):
        key = content_key(f)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        x = np.frombuffer(lpips_input(f["path"]), np.uint8).reshape(LPIPS_SIZE, LPIPS_SIZE, 3)
        x = (x.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
        feats = self.feat.run([f"feat_{i}" for i in range(5)], {"input": x})
        with self.lock:
            self.cache[key] = feats
            while len(self.cache) > 8:
                self.cache.popitem(last=False)
        return feats

    def distance(self, a, b):
        fa, fb = self._features(a), self._features(b)
        out = self.diff.run(["output"], {**{f"feat_x_{i}": fa[i] for i in range(5)},
                                         **{f"feat_y_{i}": fb[i] for i in range(5)}})[0]
        return float(np.asarray(out).ravel()[0])


class JavaLpips:
    """Android 版：由 Java 的 ONNX Runtime 執行，特徵快取在 Java 端"""

    def __init__(self, cls):
        self.cls = cls

    def distance(self, a, b):
        def rgb(f):               # Java 端已有特徵就不用再解碼圖片
            return None if self.cls.cached(content_key(f)) else lpips_input(f["path"])
        d = self.cls.distance(content_key(a), rgb(a), content_key(b), rgb(b))
        return None if d < 0 else float(d)


class PairCache:
    """AI 差異值依兩張圖的內容代號存進資料庫，重新掃描時不用再算"""

    def __init__(self, inner, db_path):
        self.inner, self.db_path, self.new, self.lock = inner, db_path, {}, threading.Lock()
        db = open_db(db_path)
        self.known = {(a, b): d for a, b, d in db.execute("SELECT a,b,d FROM ai_pairs")}
        db.close()

    def distance(self, a, b):
        key = tuple(sorted((content_key(a), content_key(b))))
        with self.lock:
            if key in self.known:
                return self.known[key]
        d = self.inner.distance(a, b)
        if d is not None:
            with self.lock:
                self.known[key] = self.new[key] = d
        return d

    def flush(self):
        with self.lock:
            rows, self.new = [(*k, d) for k, d in self.new.items()], {}
        if rows:
            db = open_db(self.db_path)
            db.executemany("INSERT OR REPLACE INTO ai_pairs(a,b,d) VALUES(?,?,?)", rows)
            db.commit()
            db.close()


def load_ai():
    try:
        from java import jclass   # Chaquopy
        cls = jclass("io.github.mac430.imgdedup.Lpips")
        return JavaLpips(cls) if cls.available() else None
    except Exception:
        pass
    folder = os.environ.get("IMGDEDUP_LPIPS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "lpips")
    try:
        return OrtLpips(folder) if os.path.isfile(os.path.join(folder, "lpips_diff.onnx")) else None
    except Exception:
        return None


def ccip_input(path):
    """CCIP 的輸入：384×384、雙線性縮放、白底 RGB（跟 imgutils 的前處理相同）"""
    img = load_rgb(path, CCIP_SIZE)[0]
    return img.resize((CCIP_SIZE, CCIP_SIZE), Image.BILINEAR).tobytes()


class OrtCcip:
    """電腦版：有安裝 onnxruntime 而且找得到模型檔時使用"""

    def __init__(self, model):
        self.model, self.session = model, None

    def ready(self):
        return os.path.isfile(self.model)

    def open(self):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.log_severity_level = 3
        self.session = ort.InferenceSession(self.model, opt)

    def close(self):
        self.session = None

    def feature(self, rgb):
        x = np.frombuffer(rgb, np.uint8).reshape(CCIP_SIZE, CCIP_SIZE, 3).astype(np.float32) / 255
        x = (x - np.array(CCIP_MEAN, np.float32)) / np.array(CCIP_STD, np.float32)
        return self.session.run(["output"], {"input": x.transpose(2, 0, 1)[None]})[0][0]


class JavaCcip:
    """Android 版：由 Java 的 ONNX Runtime 執行"""

    def __init__(self, cls):
        self.cls = cls

    def ready(self):
        return bool(self.cls.ready())

    def open(self):
        if not self.cls.open():
            raise UserError("charModel")

    def close(self):
        self.cls.close()

    def feature(self, rgb):
        out = self.cls.feature(rgb)
        if out is None:
            raise UserError("charModel")
        return np.frombuffer(bytes(out), "<f4")


def load_ccip():
    try:
        from java import jclass   # Chaquopy
        return JavaCcip(jclass("io.github.mac430.imgdedup.Ccip"))
    except Exception:
        pass
    try:
        if importlib.util.find_spec("onnxruntime") is None:
            return None
    except (ImportError, ValueError):
        return None
    folder = os.environ.get("IMGDEDUP_CCIP") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "models", "ccip")
    return OrtCcip(os.path.join(folder, "model_feat.onnx"))


def cluster_features(feats, limit, cancel=None):
    """平均連結的階層式分群：兩群之間「平均差異」不超過 limit 才合併。回傳每群的索引

    特徵先正規化，群的平均向量內積就是兩群所有配對的平均餘弦相似度，所以不必存整個 n×n 矩陣。
    平均連結有「合併後不會變得更像」的性質：最像的對象都不夠像的群，之後也不可能再合併，可以提早排除。
    """
    feats = np.asarray(feats, np.float32).reshape(-1, CCIP_DIM)
    feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    need = 1 - 2 * limit
    sums, count = feats.copy(), np.ones(len(feats), np.float32)
    members, done = [[i] for i in range(len(feats))], []
    while len(members) > 1:
        if cancel is not None and cancel.is_set():
            break
        k = len(members)
        mean = sums / count[:, None]
        best, arg = np.empty(k, np.float32), np.empty(k, np.int64)
        for s0 in range(0, k, 512):
            e0 = min(k, s0 + 512)
            m = mean[s0:e0] @ mean.T
            m[np.arange(e0 - s0), np.arange(s0, e0)] = -2
            arg[s0:e0] = m.argmax(1)
            best[s0:e0] = m[np.arange(e0 - s0), arg[s0:e0]]
        alive = best >= need
        idx = np.arange(k)
        left = idx[alive & (arg[arg] == idx) & (idx < arg)]     # 互為最像的一對，可以同時合併
        if alive.any() and not len(left):                        # 浮點誤差造成沒有互為最像：合併最像的那對
            i = int(best.argmax())
            lo, hi = sorted((i, int(arg[i])))
            left, arg[lo] = np.array([lo]), hi
        gone = np.zeros(k, bool)
        for i in left.tolist():
            j = int(arg[i])
            sums[i] += sums[j]
            count[i] += count[j]
            members[i] += members[j]
            gone[j] = True
            alive[i] = True
        done += [members[i] for i in idx[~alive & ~gone].tolist()]
        keep = alive & ~gone
        sums, count = sums[keep], count[keep]
        members = [members[i] for i in idx[keep].tolist()]
        if not len(left):
            break
    return done + members


def is_under(path, folders):
    return any(path == d or path.startswith(d.rstrip(os.sep) + os.sep) for d in folders)


def skip_dir(base, name, excludes):
    return (name.startswith(".") or name == TRASH
            or (name in ("data", "obb") and os.path.basename(base) == "Android")
            or is_under(os.path.realpath(os.path.join(base, name)), excludes))


def encodable(path):
    """檔名編碼異常（不是 UTF-8）的路徑存不進資料庫"""
    try:
        path.encode("utf-8")
        return True
    except UnicodeEncodeError:
        return False


def walk_images(root, excludes=(), cache=None, fresh=None):
    """列出圖片。cache：{資料夾: (mtime, 子資料夾, 檔案)}；資料夾修改時間沒變就直接用上次的清單，
    不必重新讀資料夾和每個檔案的資訊。新讀到的資料夾放進 fresh"""
    seen = set()
    excludes = [os.path.realpath(d) for d in excludes]
    cache = cache or {}
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            dm = os.stat(d).st_mtime_ns
        except OSError:
            continue
        c = cache.get(d)
        if c and c[0] == dm:
            subdirs, entries = c[1], c[2]
        else:
            subdirs, entries = [], []
            try:
                with os.scandir(d) as it:
                    for e in it:
                        try:
                            if e.is_symlink():
                                continue
                            if e.is_dir():
                                subdirs.append(e.name)
                            elif not e.name.startswith(".") and os.path.splitext(e.name)[1].lower() in EXTS:
                                st = e.stat()
                                entries.append([e.name, st.st_size, st.st_mtime_ns, st.st_dev, st.st_ino])
                        except OSError:
                            continue
            except OSError:
                continue
            # 剛剛才變動的資料夾先不記：有些記憶卡的時間只精確到 2 秒，馬上又加進來的檔案會看不到
            if fresh is not None and time.time_ns() - dm > DIR_SETTLE_NS:
                fresh[d] = (dm, subdirs, entries)
        stack += [os.path.join(d, n) for n in sorted(subdirs, reverse=True) if not skip_dir(d, n, excludes)]
        for name, size, mtime, dev, ino in entries:
            if ino:                                # 同一實體檔（硬連結）只算一次
                if (dev, ino) in seen:
                    continue
                seen.add((dev, ino))
            yield os.path.join(d, name), size, mtime


def load_dir_cache(db, root):
    rows = db.execute("SELECT path, mtime, data FROM dirs WHERE path=? OR (path>=? AND path<?)",
                      (root, root.rstrip(os.sep) + os.sep, root.rstrip(os.sep) + chr(ord(os.sep) + 1))).fetchall()
    out = {}
    for path, mtime, data in rows:
        try:
            sub, ent = json.loads(data)
            out[path] = (mtime, sub, ent)
        except ValueError:
            pass
    return out


class RowWriter:
    """把結果分批寫進資料庫，每批立刻提交。
    交易開著不放的話，掃描期間其他功能（例如改設定）會等到逾時，出現 database is locked"""

    def __init__(self, db, sql):
        self.db, self.sql, self.rows, self.last = db, sql, [], time.monotonic()

    def add(self, row):
        self.rows.append(row)
        if len(self.rows) >= 200 or time.monotonic() - self.last > 2:
            self.flush()

    def flush(self):
        if self.rows:
            self.db.executemany(self.sql, self.rows)
            self.db.commit()
        self.rows, self.last = [], time.monotonic()


def resolve_sha(files, db_path, workers, progress=None, cancel=None):
    """只有大小相同的檔案才可能完全相同，只對它們讀檔算 SHA-256；其他用路徑當代號"""
    counts = Counter(f["size"] for f in files)
    need = [f for f in files if counts[f["size"]] > 1 and (not f["sha"] or f["sha"].startswith("u:"))]
    if need:
        db = open_db(db_path)

        def work(f):
            if cancel is not None and cancel.is_set():
                return f, None
            try:
                return f, file_sha(f["path"])
            except OSError:
                return f, None
        out = RowWriter(db, "UPDATE files SET sha=? WHERE path=? AND size=? AND mtime=?")
        try:
            with ThreadPoolExecutor(workers) as pool:
                for i, (f, sha) in enumerate(pool.map(work, need)):
                    if sha:
                        f["sha"] = sha
                        out.add((sha, f["path"], f["size"], f["mtime"]))
                    if progress:
                        progress("hash", i + 1, len(need))
            out.flush()
        finally:
            db.close()
    for f in files:
        if not f["sha"]:
            f["sha"] = "u:" + f["path"]


def collect(root, db_path, progress, cancel, workers, excludes=(), thumbs=None):
    db = open_db(db_path)
    try:
        files, errors = _collect(db, root, progress, cancel, workers, excludes, thumbs)
    finally:
        db.close()
    if not cancel.is_set():
        resolve_sha(files, db_path, workers, progress, cancel)
    return files, errors


def _collect(db, root, progress, cancel, workers, excludes, thumbs):
    progress("list", 0, 0)
    fresh = {}
    found = list(walk_images(root, excludes, load_dir_cache(db, root), fresh))
    db.executemany("INSERT OR REPLACE INTO dirs VALUES(?,?,?)",
                   [(d, mtime, json.dumps([sub, ent])) for d, (mtime, sub, ent) in fresh.items() if encodable(d)])
    db.commit()
    if thumbs is not None:
        try:
            thumbs.prepare()                    # 先建立「路徑 → 相簿編號」對照表
        except Exception:
            thumbs = None
    files, errors, todo = [], [], []
    cols = ("sha", "phash", "w", "h", "flat", "animated", "alpha", "ph8")
    for p, size, mtime in found:
        if not encodable(p):
            errors.append({"rel": os.path.relpath(p, root).encode("utf-8", "replace").decode(),
                           "error": "", "code": "badName"})
            continue
        base = {"path": p, "rel": os.path.relpath(p, root), "size": size, "mtime": mtime}
        row = db.execute("SELECT ver,sha,phash,w,h,flat,animated,alpha,ph8 FROM files WHERE path=? AND size=?"
                         " AND mtime=?", (p, size, mtime)).fetchone()
        # 第 2 版的 JPEG 結果仍然正確（不會有透明區），不必全部重新分析
        if row and (row[0] == CACHE_VERSION or row[0] == 2 and p.lower().endswith((".jpg", ".jpeg", ".jfif"))):
            files.append({**base, **dict(zip(cols, row[1:]))})
        else:
            todo.append((base, row[1] if row else None))        # 內容沒變，算過的 SHA-256 可以沿用

    def work(item):
        base, sha = item
        if cancel.is_set():
            return base, None, None
        try:
            return base, {**analyze(base["path"], thumbs), "sha": sha}, None
        except Exception as e:  # 壞檔不該讓整次掃描中斷
            return base, None, f"{type(e).__name__}: {e}"

    total = len(files) + len(todo)
    done = len(files)
    progress("analyze", done, total)
    out = RowWriter(db, "INSERT OR REPLACE INTO files(path,size,mtime,ver,sha,phash,w,h,flat,animated,alpha,ph8)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)")
    with ThreadPoolExecutor(workers) as pool:
        for base, info, err in pool.map(work, todo):
            done += 1
            if info:
                files.append({**base, **info})
                out.add((base["path"], base["size"], base["mtime"], CACHE_VERSION, *(info[c] for c in cols)))
            elif err:
                errors.append({"rel": base["rel"], "error": err})
            progress("analyze", done, total)
    out.flush()
    return files, errors


def forget_edited_dirs(files, db_path):
    """直接改寫內容的檔案不會改變資料夾的修改時間，所以會沿用舊清單。
    群組裡有這種檔案時，清掉那些資料夾的紀錄並回傳 True，讓呼叫端重新掃描"""
    dirs = set()
    for f in files:
        try:
            st = os.stat(f["path"])
        except OSError:
            continue
        if (st.st_size, st.st_mtime_ns) != (f["size"], f["mtime"]):
            dirs.add(os.path.dirname(f["path"]))
    if dirs:
        db = open_db(db_path)
        db.executemany("DELETE FROM dirs WHERE path=?", [(d,) for d in dirs])
        db.commit()
        db.close()
    return bool(dirs)


class SigCache:
    def __init__(self, limit=240):
        self.limit, self.data, self.lock = limit, OrderedDict(), threading.Lock()

    def get(self, path):
        with self.lock:
            if path in self.data:
                self.data.move_to_end(path)
                return self.data[path]
        try:
            s = signature(path)
        except Exception:
            s = None
        with self.lock:
            self.data[path] = s
            while len(self.data) > self.limit:
                self.data.popitem(last=False)
        return s


def quality_key(f, rule="resolution", prefer=()):
    """愈前面愈值得保留。偏好資料夾優先，其次依規則，最後檔名短、路徑字母序。
    分享進來、不在掃描資料夾裡的圖片永遠排最後：它可能只是暫存檔，不能拿它當「保留」而建議刪掉真正的檔案"""
    pref = 0 if prefer and is_under(f["path"], prefer) else 1
    res, size, mtime = -f["w"] * f["h"], -f["size"], f["mtime"]
    primary = {"resolution": (res, size, mtime), "size": (size, res, mtime),
               "oldest": (mtime, res, size), "newest": (-mtime, res, size)}.get(rule, (res, size, mtime))
    return (bool(f.get("external")), pref, *primary, len(os.path.basename(f["path"])), f["path"])


def is_safe(f):
    """可放心刪除（會被「勾選建議項」選到）"""
    return f["kind"] in ("exact", "same") and not f.get("external")


def build_groups(files, threshold, ignored, progress=None, cancel=None, workers=4,
                 keep=("resolution", ()), rotation=True, ai=None):
    rule, prefer = keep[0], [os.path.realpath(d) for d in keep[1]]
    by_sha = {}
    for f in sorted(files, key=lambda f: quality_key(f, rule, prefer)):
        by_sha.setdefault(f["sha"], []).append(f)
    reps = [v[0] for v in by_sha.values()]          # 已依保留規則排序
    elig = [f for f in reps if not f["flat"] and not f["animated"]]
    hashes = np.array([int(f["phash"], 16) for f in elig], dtype=np.uint64)
    if rotation:
        h8 = np.array([[int((f.get("ph8") or f["phash"] * 8)[k * 16:(k + 1) * 16], 16) for k in range(8)]
                       for f in elig], dtype=np.uint64).reshape(len(elig), 8)
    free = np.ones(len(elig), dtype=bool)
    cache = SigCache()
    clusters, used = [], set()

    def blocked(a, b):
        return tuple(sorted((a["sha"], b["sha"]))) in ignored

    def relation(a, b, t=0):
        """t：把 a 轉成哪個方向後才像 b"""
        if blocked(a, b):
            return None
        aw, ah = (a["h"], a["w"]) if t % 2 else (a["w"], a["h"])
        if abs(aw * b["h"] / (ah * b["w"]) - 1) > ASPECT_TOL:
            return None
        sa, sb = cache.get(a["path"]), cache.get(b["path"])
        if sa is None or sb is None:
            return None
        if t:
            sa = np.ascontiguousarray(orient(sa, t))
        ha = int((a.get("ph8") or a["phash"] * 8)[t * 16:(t + 1) * 16], 16)
        hamming = bin(ha ^ int(b["phash"], 16)).count("1")
        if hamming > user_threshold:      # 放寬範圍的候選只交給 AI 判斷
            if ai is None or t:
                return None
            kind = None
        else:
            kind = compare(sa, sb, hamming)
            if kind and t:
                return "rotated"      # 旋轉或鏡像過，請使用者自己確認
        if ai is not None and not t and kind in (None, "similar"):
            try:
                d = ai.distance(a, b)
            except Exception:
                d = None
            if d is not None and d <= AI_DIFF_MAX:
                kind = "variant"              # AI 找到像素比對漏掉的差分
        if kind is None:
            return None
        if kind == "same" and a["alpha"] != b["alpha"]:
            return "variant"      # 一張去背、一張有底色，不建議自動刪
        return kind

    # 先分批用矩陣運算找出每張圖的候選（比一張一張比快十倍以上）
    user_threshold = threshold
    n = len(elig)
    if ai is not None:
        ratio = np.array([f["w"] / max(1, f["h"]) for f in elig])
    cand = [None] * n
    chunk = max(1, min(256, 2_000_000 // max(n, 1)))
    for s0 in range(0, n, chunk):
        if cancel is not None and cancel.is_set():
            break
        e0 = min(n, s0 + chunk)
        if rotation:
            dmin = popcount(h8[s0:e0, 0, None] ^ hashes[None, :])
            tbest = np.zeros(dmin.shape, dtype=np.int8)
            for t in range(1, 8):                                        # 逐一方向取最小值
                d = popcount(h8[s0:e0, t, None] ^ hashes[None, :])
                better = d < dmin
                dmin = np.where(better, d, dmin)
                tbest[better] = t
        else:
            dmin, tbest = popcount(hashes[s0:e0, None] ^ hashes[None, :]), None
        if ai is not None:   # 放寬範圍只看正常方向、長寬比一樣、最接近的幾張
            d0 = popcount(hashes[s0:e0, None] ^ hashes[None, :]) if rotation else dmin
            wide = (d0 > threshold) & (d0 <= threshold + AI_EXTRA_HAMMING) & \
                   (np.abs(ratio[s0:e0, None] / ratio[None, :] - 1) <= ASPECT_TOL)
        for r in range(e0 - s0):
            idx = np.nonzero(dmin[r] <= threshold)[0]
            ts = tbest[r, idx] if rotation else np.zeros(len(idx), dtype=np.int64)
            if ai is not None:
                ext = np.nonzero(wide[r])[0]
                ext = ext[~np.isin(ext, idx)]
                if len(ext) > AI_EXTRA_TOPK:
                    ext = ext[np.argsort(d0[r, ext], kind="stable")[:AI_EXTRA_TOPK]]
                idx, ts = np.concatenate([idx, ext]), np.concatenate([ts, np.zeros(len(ext), dtype=ts.dtype)])
            cand[s0 + r] = (idx, ts)
        if progress:
            progress("compare", e0 // 2, n)

    with ThreadPoolExecutor(workers) as pool:
        for i, head in enumerate(elig):
            if cancel is not None and cancel.is_set():
                break
            if progress and (i % 50 == 0 or i == n - 1):
                progress("compare", n // 2 + (i + 1) // 2, n)
            if not free[i]:
                continue
            free[i] = False
            idx, tsel = cand[i]
            keep_mask = free[idx]
            near, near_t = idx[keep_mask], tsel[keep_mask]
            best_t = dict(zip(near.tolist(), near_t.tolist()))
            if not len(near):
                continue
            list(pool.map(lambda f: cache.get(f["path"]), [head] + [elig[j] for j in near]))
            members = [(head, "keep", None)]
            for j in near:
                t = int(best_t[j])
                kind = relation(head, elig[j], t)
                if kind is None and t:
                    kind = relation(head, elig[j], 0)   # 雜湊方向判斷不準時，退回正常方向再試一次
                if kind:
                    free[j] = False
                    members.append((elig[j], kind, head))
            if len(members) == 1:
                continue
            # 群組內再找一次：差分本身的低畫質版，要指向那張差分而不是主圖
            versions, final = [head], [members[0]]
            for f, kind, ref in members[1:]:
                if kind == "rotated":
                    final.append((f, kind, ref))
                    continue
                dup = next((v for v in versions if relation(v, f) == "same"), None)
                if dup is not None:
                    final.append((f, "same", dup))
                else:
                    versions.append(f)
                    final.append((f, "similar" if kind == "same" else kind, head))
            clusters.append(final)
            used.update(f["sha"] for f, _, _ in final)

    clusters += [[(v[0], "keep", None)] for s, v in by_sha.items() if s not in used and len(v) > 1]

    groups = []
    for cluster in clusters:
        out = []
        for f, kind, ref in cluster:
            out.append({**f, "kind": kind, "ref": ref["path"] if ref else None})
            out += [{**c, "kind": "exact", "ref": f["path"]} for c in by_sha[f["sha"]][1:]]
        groups.append(out)
    groups.sort(key=lambda g: -sum(f["size"] for f in g if is_safe(f)))
    if hasattr(ai, "flush"):
        ai.flush()
    return groups


# ───────────────────────── 應用程式狀態 ─────────────────────────

def _java_upscaler():
    """Android app 內才有原生超解析度；電腦或 Termux 版回傳 None"""
    try:
        from java import jclass   # Chaquopy 提供
        up = jclass("io.github.mac430.imgdedup.Upscaler")
        return up if up.available() else None
    except Exception:
        return None


class App:
    FILE_KEYS = ("path", "rel", "size", "mtime", "sha", "phash", "ph8", "w", "h", "flat", "animated", "alpha",
                 "kind", "ref", "external")

    def __init__(self, db_path, workers):
        self.db_path, self.workers = db_path, workers
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.root, self.threshold = None, 10
        self.scanning, self.phase, self.done, self.total = False, "", 0, 0
        self.groups, self.errors, self.by_id, self.message = OrderedDict(), [], {}, ""
        self.message_args = {}
        self._ids = itertools.count(1)
        self.upscaler = _java_upscaler()
        self.job = None            # 超解析度工作狀態
        self.job_cancel = threading.Event()
        self.ready = threading.Event()
        self.ccip = load_ccip()
        self.char = {"running": False, "phase": "", "done": 0, "total": 0, "message": "", "args": {}, "root": None,
                     "eta": None}
        self.char_groups, self.char_by_id = [], {}
        self.char_cancel = threading.Event()
        self._ai = False           # 尚未載入；None 表示這個環境沒有 AI 模型
        self.rev = 0               # 每次換一批群組就加一，網頁據此知道畫面上的清單已經作廢
        self.background = False    # 正在執行充電時的背景掃描
        self._trash_cache = (None, 0.0, (0, 0))
        self.last_active = 0.0     # 最後一次有人操作介面的時間（背景掃描會避開）
        open_db(db_path).close()
        threading.Thread(target=self._startup, daemon=True).start()

    # ── 設定與統計 ──
    def _db(self, work):
        """開資料庫 → 執行 → 一定會關閉（發生錯誤也不會留下開著的連線）"""
        db = open_db(self.db_path)
        try:
            out = work(db)
            db.commit()
            return out
        finally:
            db.close()

    def _read(self, table, key, default):
        row = self._db(lambda db: db.execute(f"SELECT v FROM {table} WHERE k=?", (key,)).fetchone())
        try:
            return json.loads(row[0]) if row else default
        except ValueError:
            return default

    def _write(self, table, key, value):
        if value is None:
            self._db(lambda db: db.execute(f"DELETE FROM {table} WHERE k=?", (key,)))
        else:
            text = json.dumps(value, ensure_ascii=False)
            self._db(lambda db: db.execute(f"INSERT OR REPLACE INTO {table} VALUES(?, ?)", (key, text)))

    def settings(self):
        out = dict(DEFAULT_SETTINGS)
        for k, v in self._db(lambda db: db.execute("SELECT k, v FROM settings").fetchall()):
            if k in out:
                try:
                    out[k] = json.loads(v)
                except ValueError:
                    out[k] = v          # 舊版直接存字串（lang）
        return out

    def get_lang(self):
        return self.settings()["lang"]

    def set_settings(self, patch):
        checks = {
            "lang": lambda v: v in ("zh-Hant", "zh-Hans", "en"),
            "threshold": lambda v: v in (6, 10, 14),
            "keepResults": lambda v: isinstance(v, bool),
            "excludes": lambda v: isinstance(v, list) and len(v) <= 200 and all(isinstance(x, str) for x in v),
            "keepRule": lambda v: v in ("resolution", "size", "oldest", "newest"),
            "preferDirs": lambda v: isinstance(v, list) and len(v) <= 200 and all(isinstance(x, str) for x in v),
            "trashAutoClean": lambda v: isinstance(v, bool),
            "thumb": lambda v: v in ("s", "m", "l"),
            "rotation": lambda v: isinstance(v, bool),
            "autoScan": lambda v: isinstance(v, bool),
            "aiDiff": lambda v: isinstance(v, bool),
            "sortBy": lambda v: v in SORTS,
            "filterKind": lambda v: v == "all" or v in KINDS,
            "filterDir": lambda v: isinstance(v, str) and len(v) < 4096,
            "charLevel": lambda v: v in CHAR_LEVELS,
        }
        for k, v in patch.items():
            if k not in checks or not checks[k](v):
                raise UserError("generic", detail=f"{k}={v!r}")
        patch = dict(patch)
        if patch.get("autoScan") is True:
            patch["keepResults"] = True      # 背景掃描的結果要保存，打開 App 才看得到
        if patch.get("keepResults") is False:
            patch["autoScan"] = False
        for k, v in patch.items():
            if k in ("excludes", "preferDirs"):
                v = sorted({os.path.realpath(os.path.expanduser(x)) for x in v})
            self._write("settings", k, v)
        if patch.get("keepResults") is False:
            self._write("results", "last", None)
            self._write("results", "chars", None)
        elif patch.get("keepResults") is True:
            with self.lock:
                self.save_results()
                self.save_chars()
        return self.settings()

    def stats(self):
        st = self._read("settings", "stats", {})
        return {k: int(st.get(k, 0)) for k in STAT_KEYS}

    def add_stats(self, **inc):
        with self.lock:
            st = self.stats()
            for k, v in inc.items():
                st[k] = st.get(k, 0) + int(v)
            self._write("settings", "stats", st)

    def clear_cache(self):
        with self.lock:
            if self.scanning or self.char["running"]:
                raise UserError("busy")
            def clear(db):
                # 標記過「不是重複」的圖片要留著 SHA-256，否則清除後那些標記會對不起來
                db.execute("DELETE FROM files WHERE sha IS NULL OR sha NOT IN"
                           " (SELECT a FROM ignored UNION SELECT b FROM ignored)")
                db.execute("UPDATE files SET ver=0")
                db.execute("DELETE FROM ccip")
                db.execute("DELETE FROM dirs")
                db.commit()
                db.execute("VACUUM")
            self._db(clear)
        return {}

    def reset_stats(self):
        self._write("settings", "stats", None)
        return {}

    def ignored(self):
        return set(self._db(lambda db: db.execute("SELECT a,b FROM ignored").fetchall()))

    def get_ai(self):
        if self._ai is False:
            ai = load_ai()
            self._ai = PairCache(ai, self.db_path) if ai else None
        return self._ai

    def _group_opts(self):
        cfg = self.settings()
        return {"keep": (cfg["keepRule"], cfg["preferDirs"]), "rotation": cfg["rotation"],
                "ai": self.get_ai() if cfg["aiDiff"] else None}

    def add_group(self, files):
        ids = {}
        for f in files:
            f["id"] = f.get("id") or next(self._ids)
            ids[f["path"]] = f["id"]
            self.by_id[f["id"]] = f
        for f in files:
            f["ref_id"] = ids.get(f["ref"])
        self.groups[next(self._ids)] = files

    # ── 啟動：自動清理回收區、載入上次結果 ──
    def _startup(self):
        try:
            cfg = self.settings()
            if cfg["trashAutoClean"]:
                for root in cfg["trashRoots"]:
                    self.purge_trash(root)
            if cfg["keepResults"]:
                self.load_chars()
                self.load_results()
        except Exception:
            pass
        finally:
            self.ready.set()

    def save_results(self):
        if not self.root or self.scanning and self.message != "done" or not self.settings()["keepResults"]:
            return                  # 掃描中還沒有結果：不要用空的清單蓋掉上次的
        data = {"root": self.root, "threshold": self.threshold, "time": int(time.time()),
                "message": self.message, "messageArgs": self.message_args,
                "groups": [[{k: f.get(k) for k in self.FILE_KEYS} for f in g] for g in self.groups.values()]}
        self._write("results", "last", data)

    def load_results(self):
        data = self._read("results", "last", None)
        if not data or self.root:
            return
        with self.lock:
            if self.scanning or self.root:
                return
            self.scanning, self.phase, self.done, self.total = True, "load", 0, 0
        try:
            opts, ignored = self._group_opts(), self.ignored()
            groups = []
            for g in data["groups"]:
                alive = []
                for f in g:
                    try:
                        st = os.stat(f["path"])
                        if (st.st_size, st.st_mtime_ns) == (f["size"], f["mtime"]):
                            alive.append(f)
                    except OSError:
                        pass
                paths = {f["path"] for f in alive}
                if len(alive) == len(g):
                    groups.append(alive)
                elif len(alive) > 1 and all(f["ref"] is None or f["ref"] in paths for f in alive):
                    groups.append(alive)
                elif len(alive) > 1:
                    groups += build_groups(alive, data["threshold"], ignored, workers=self.workers, **opts)
            with self.lock:
                self.root, self.threshold = data["root"], data["threshold"]
                self.rev += 1
                for g in groups:
                    self.add_group(g)
                self.message, self.message_args = "loaded", {"time": data["time"], **data.get("messageArgs", {})}
        finally:
            self.scanning = False

    # ── 掃描 ──
    def start_scan(self, root, threshold):
        root, threshold = os.path.realpath(os.path.expanduser(root)), int(threshold)
        if not os.path.isdir(root):
            raise UserError("noFolder")
        if TRASH in root.split(os.sep):
            raise UserError("isTrash")
        with self.lock:
            if self.scanning or (self.job and self.job["running"]) or self.char["running"]:
                raise UserError("busy")
            self.scanning, self.root, self.threshold = True, root, max(0, min(threshold, 20))
            self.rev += 1
            self.groups, self.errors, self.by_id, self.message = OrderedDict(), [], {}, ""
            self.message_args = {}
            self.cancel.clear()
        threading.Thread(target=self._scan, daemon=True).start()

    def _progress(self, phase, done, total):
        self.phase, self.done, self.total = phase, done, total

    def _scan(self):
        try:
            self._write("settings", "lastRoot", self.root)
            cfg = self.settings()
            if cfg["trashAutoClean"]:
                self.purge_trash(self.root)
            files, errors, groups = self._collect_groups(cfg)
            with self.lock:
                self.errors = errors
                if self.cancel.is_set():
                    self.message, self.message_args = "cancelled", {}
                else:
                    for g in groups:
                        self.add_group(g)
                    self.message, self.message_args = "done", {"files": len(files)}
                    self.save_results()
            if not self.cancel.is_set():
                self.add_stats(scans=1, scanned=len(files))
        except Exception as e:
            self.message, self.message_args = "failed", {"error": f"{type(e).__name__}: {e}"}
        finally:
            self.scanning = False

    def _collect_groups(self, cfg, extra=None):
        """收集圖片並分組。extra(files)：分組前補上要找的圖片"""
        for attempt in range(2):
            files, errors = collect(self.root, self.db_path, self._progress, self.cancel, self.workers,
                                    cfg["excludes"], THUMBS)
            if extra is not None and not self.cancel.is_set():
                extra(files)
            groups = [] if self.cancel.is_set() else build_groups(
                files, self.threshold, self.ignored(), self._progress, self.cancel, self.workers,
                **self._group_opts())
            if self.cancel.is_set() or not forget_edited_dirs((f for g in groups for f in g), self.db_path):
                break
        return files, errors, groups

    # ── 排序與篩選 ──
    def view_groups(self):
        """依設定排序、篩選後的群組 [(gid, files)]。呼叫時要持有 self.lock"""
        cfg = self.settings()
        kind, folder = cfg["filterKind"], cfg["filterDir"]
        items = list(self.groups.items())
        if folder and not any(self._in_dir(f, folder) for _, g in items for f in g):
            folder = ""                       # 換了資料夾或已經清空：不要讓畫面空白又找不到原因
        if kind != "all":
            items = [x for x in items if any(f["kind"] == kind for f in x[1])]
        if folder:
            items = [x for x in items if any(self._in_dir(f, folder) for f in x[1])]
        keys = {"save": lambda g: (-sum(f["size"] for f in g if is_safe(f)),),
                "size": lambda g: (-sum(f["size"] for f in g),),
                "newest": lambda g: (-max(f["mtime"] for f in g),),
                "oldest": lambda g: (min(f["mtime"] for f in g),),
                "folder": lambda g: (os.path.dirname(g[0]["rel"]).lower(), g[0]["rel"].lower())}
        key = keys[cfg["sortBy"]]
        items.sort(key=lambda x: key(x[1]))
        return items, kind, folder

    @staticmethod
    def _in_dir(f, folder):
        d = os.path.dirname(f["rel"])
        return d == folder or d.startswith(folder + os.sep) or (folder == "." and not d)

    def group_dirs(self):
        """群組裡出現過的資料夾與組數，給篩選選單用（"." 是最上層）"""
        with self.lock:
            n = Counter()
            for g in self.groups.values():
                seen = set()
                for f in g:
                    d = os.path.dirname(f["rel"])
                    if not d:
                        seen.add(".")
                    while d:
                        seen.add(d)
                        d = os.path.dirname(d)
                n.update(seen)
        top = sorted(n, key=lambda d: (-n[d], d))[:300]
        return [{"path": d, "groups": n[d]} for d in sorted(top, key=lambda d: (d != ".", d.lower()))]

    # ── 找同一個角色 ──
    def start_chars(self, root):
        root = os.path.realpath(os.path.expanduser(root))
        if self.ccip is None or not self.ccip.ready():
            raise UserError("charModel")
        if not os.path.isdir(root):
            raise UserError("noFolder")
        if TRASH in root.split(os.sep):
            raise UserError("isTrash")
        with self.lock:
            if self.scanning or (self.job and self.job["running"]) or self.char["running"]:
                raise UserError("busy")
            self.char = {"running": True, "phase": "list", "done": 0, "total": 0, "message": "", "args": {},
                         "root": root, "eta": None}
            self.char_groups, self.char_by_id = [], {}
            self.char_cancel.clear()
        threading.Thread(target=self._scan_chars, args=(root,), daemon=True).start()
        return {}

    def _char_progress(self, phase, done, total):
        self.char.update(phase=phase, done=done, total=total)

    def _scan_chars(self, root):
        try:
            cfg = self.settings()
            files, _ = collect(root, self.db_path, self._char_progress, self.char_cancel, self.workers,
                               cfg["excludes"], THUMBS)
            same = {}
            for f in files:
                if not f["flat"]:
                    same.setdefault(f["sha"], []).append(f)
            reps = [v[0] for v in same.values()]
            feats, failed = self._char_features(reps)
            have = [f for f in reps if f["path"] in feats]
            clusters = [] if self.char_cancel.is_set() or not have else self._cluster(
                np.stack([feats[f["path"]] for f in have]), CHAR_LEVELS[cfg["charLevel"]])
            groups = [[x for i in c for x in same[have[i]["sha"]]] for c in clusters if len(c) > 1]
            with self.lock:
                if self.char_cancel.is_set():
                    self.char.update(message="cancelled", args={})
                else:
                    self._set_chars(groups)
                    self.char.update(message="done", args={
                        "files": len(files), "rest": len(have) - sum(len(c) for c in clusters if len(c) > 1),
                        "failed": failed})
                    self.save_chars()
        except UserError as e:
            self.char.update(message="failed", args={"code": e.code})
        except Exception as e:
            self.char.update(message="failed", args={"error": f"{type(e).__name__}: {e}"})
        finally:
            self.char["running"] = False

    def _cluster(self, feats, limit):
        self._char_progress("group", 0, 0)
        return cluster_features(feats, limit, self.char_cancel)

    def _char_features(self, reps):
        """取得每張圖的角色特徵：有快取就用快取，沒有才跑模型。中途取消也會留下已經算好的"""
        out, todo, failed = {}, [], 0
        db = open_db(self.db_path)
        try:
            known = {p: (size, mtime, blob) for p, size, mtime, blob in db.execute("SELECT * FROM ccip")}
            for f in reps:
                hit = known.get(f["path"])
                if hit and hit[:2] == (f["size"], f["mtime"]) and len(hit[2]) == CCIP_DIM * 2:
                    out[f["path"]] = np.frombuffer(hit[2], "<f2").astype(np.float32)
                else:
                    todo.append(f)
            del known
            done = total0 = len(out)
            self._char_progress("char", done, len(reps))
            if not todo or self.char_cancel.is_set():
                return out, failed

            def decode(f):
                if self.char_cancel.is_set():
                    return None
                try:
                    return ccip_input(f["path"])
                except Exception:
                    return None

            self.ccip.open()
            start = time.monotonic()
            with ThreadPoolExecutor(2) as pool:
                for s0 in range(0, len(todo), 8):              # 一次只先解碼幾張，避免占太多記憶體
                    if self.char_cancel.is_set():
                        break
                    part = todo[s0:s0 + 8]
                    for f, rgb in zip(part, pool.map(decode, part)):
                        if self.char_cancel.is_set():
                            break
                        done += 1
                        if rgb is None:
                            failed += 1
                        else:
                            v = np.asarray(self.ccip.feature(rgb), np.float32)
                            v = v / max(float(np.linalg.norm(v)), 1e-12)
                            out[f["path"]] = v
                            db.execute("INSERT OR REPLACE INTO ccip VALUES(?,?,?,?)",
                                       (f["path"], f["size"], f["mtime"], v.astype("<f2").tobytes()))
                            db.commit()      # 立刻提交，算下一張的時候才不會鎖住資料庫
                        if done - total0 >= 5:
                            self.char["eta"] = int((time.monotonic() - start) / (done - total0) * (len(reps) - done))
                        self._char_progress("char", done, len(reps))
            return out, failed
        finally:
            self.char["eta"] = None
            db.commit()
            db.close()
            self.ccip.close()                                  # 模型約占 200 MB 記憶體，用完就釋放

    CHAR_KEYS = ("path", "rel", "size", "mtime", "w", "h")

    def _set_chars(self, groups):
        self.char_groups, self.char_by_id = [], {}
        for g in sorted(groups, key=lambda g: -len(g)):
            items = [{**{k: f[k] for k in self.CHAR_KEYS}, "id": next(self._ids)} for f in g]
            self.char_groups.append(items)
            self.char_by_id.update((f["id"], f) for f in items)

    def save_chars(self):
        if not self.char["root"] or self.char["running"] and self.char["message"] != "done" \
                or not self.settings()["keepResults"]:
            return
        self._write("results", "chars", {
            "root": self.char["root"], "time": int(time.time()), "args": self.char["args"],
            "groups": [[[f[k] for k in self.CHAR_KEYS] for f in g] for g in self.char_groups]})

    def load_chars(self):
        data = self._read("results", "chars", None)
        if not data:
            return
        groups = [[dict(zip(self.CHAR_KEYS, f)) for f in g] for g in data["groups"]]
        with self.lock:
            if self.char["running"] or self.char["root"]:
                return
            self._set_chars(groups)
            self.char.update(root=data["root"], message="done", args=data["args"])

    def char_page(self, offset, limit, preview):
        """一頁角色群組；已經被刪除或移走的圖片不列出"""
        with self.lock:
            out = []
            for n, g in enumerate(self.char_groups[offset:offset + limit], offset):
                alive = [f for f in g if os.path.exists(f["path"])]
                out.append({"index": n, "count": len(alive), "files": self._char_view(alive[:preview])})
            return {"total": len(self.char_groups), "groups": out}

    def char_group(self, index):
        with self.lock:
            if not 0 <= index < len(self.char_groups):
                raise UserError("notFound")
            return {"files": self._char_view([f for f in self.char_groups[index] if os.path.exists(f["path"])])}

    @staticmethod
    def _char_view(files):
        return [{k: f[k] for k in ("id", "rel", "size", "w", "h")} for f in files]

    def state(self):
        with self.lock:
            sug = [f for g in self.groups.values() for f in g if is_safe(f)]
            trash, trash_bytes = self._trash_info()
            job = dict(self.job) if self.job else None
            if job:
                job["results"] = job["results"][-50:]
            return {"version": VERSION, "releases": RELEASES_URL, "root": self.root, "scanning": self.scanning,
                    "rev": self.rev,
                    "phase": self.phase, "done": self.done, "total": self.total, "message": self.message,
                    "messageArgs": self.message_args, "settings": self.settings(), "stats": self.stats(),
                    "groups": len(self.groups), "suggested": len(sug),
                    "suggestedBytes": sum(f["size"] for f in sug),
                    "errors": self.errors[:30], "errorCount": len(self.errors),
                    "char": {**self.char, "groups": len(self.char_groups),
                             "model": None if self.ccip is None else self.ccip.ready()},
                    "trash": trash, "trashBytes": trash_bytes, "canUpscale": self.upscaler is not None,
                    "android": IS_ANDROID, "canAi": self.get_ai() is not None,
                    "gpu": bool(self.upscaler and self.upscaler.gpu()), "job": job}

    # ── 回收區 ──
    def _size(self, item):
        try:
            return os.path.getsize(os.path.join(self.root, TRASH, item["trash"]))
        except OSError:
            return 0

    def _trash_info(self):
        """回收區的檔案數與容量。網頁每 0.7 秒問一次，紀錄檔沒變就用上次算好的"""
        try:
            st = os.stat(os.path.join(self.root or "", TRASH, "manifest.jsonl"))
        except OSError:
            return 0, 0
        key, now = (self.root, st.st_size, st.st_mtime_ns), time.monotonic()
        if self._trash_cache[0] != key or now - self._trash_cache[1] > 10:
            items = self.read_manifest()
            self._trash_cache = (key, now, (len(items), sum(self._size(x) for x in items)))
        return self._trash_cache[2]

    def trash_dir(self, root=None):
        d = os.path.join(root or self.root, TRASH)
        if os.path.islink(d):
            raise UserError("trashLink")
        return d

    def read_manifest(self, root=None):
        """回收區的紀錄（只含檔案還在的）。壞掉的行跳過，不能因為一行壞掉就全部還原不了；
        紀錄檔存在卻讀不到時丟出 OSError，免得呼叫端拿空清單去覆蓋它"""
        root = root or self.root
        if not root:
            return []
        trash, out = os.path.join(root, TRASH), []
        try:
            with open(os.path.join(trash, "manifest.jsonl"), encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except FileNotFoundError:
            return []
        for line in lines:
            try:
                x = json.loads(line)
                if isinstance(x["orig"], str) and os.path.lexists(os.path.join(trash, x["trash"])):
                    out.append(x)
            except (ValueError, KeyError, TypeError):
                continue
        return out

    @staticmethod
    def _write_manifest(trash, items):
        """先寫到暫存檔再換掉，中途當掉也不會弄丟紀錄"""
        path = os.path.join(trash, "manifest.jsonl")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in items)
            f.flush()
            os.fsync(f.fileno())
        os.replace(path + ".tmp", path)

    def purge_trash(self, root, days=TRASH_DAYS):
        """刪除回收區中放超過 days 天的批次；回傳刪除的檔案數"""
        with self.lock:
            return self._purge_trash(root, days)

    def _purge_trash(self, root, days):
        try:
            trash = self.trash_dir(root)
        except UserError:
            return 0
        if not os.path.isdir(trash):
            return 0
        limit = time.time() - days * 86400
        count = size = 0
        for name in os.listdir(trash):
            d = os.path.join(trash, name)
            try:
                when = time.mktime(time.strptime(name[:15], "%Y%m%d-%H%M%S"))
            except ValueError:
                continue
            if when >= limit or not os.path.isdir(d) or os.path.islink(d):
                continue
            for b, _, names in os.walk(d):
                for n in names:
                    p = os.path.join(b, n)
                    try:
                        n_bytes = os.path.getsize(p)
                        os.remove(p)
                    except OSError:
                        continue                  # 刪不掉的不算，紀錄也會留著，之後仍可還原
                    count, size = count + 1, size + n_bytes
            shutil.rmtree(d, ignore_errors=True)
        if count:
            self._write_manifest(trash, self.read_manifest(root))
            self.add_stats(deleted=count, deletedBytes=size)
        return count

    def _remember_trash_root(self):
        roots = self.settings()["trashRoots"]
        if self.root not in roots:
            self._write("settings", "trashRoots", (roots + [self.root])[-50:])

    def move_to_trash(self, ids, force):
        with self.lock:
            if self.scanning:
                raise UserError("busy")
            ids = {int(i) for i in ids}
            ids = {i for i in ids if i in self.by_id and not self.by_id[i].get("external")}
            if not ids:
                return {"moved": 0, "failed": [], "changed": [], "lowRes": []}
            # 沒勾選的那幾張如果已經不在了（被別的 App 刪掉），或只是分享進來的暫存檔，也算「一張都不留」
            wiped = [g for g in self.groups.values() if any(f["id"] in ids for f in g) and not any(
                f["id"] not in ids and not f.get("external") and os.path.exists(f["path"]) for f in g)]
            if wiped and not force:
                return {"needConfirm": len(wiped)}
            touched = [g for g in self.groups.values() if any(f["id"] in ids for f in g)]
            trash = self.trash_dir()
            changed = []
            os.makedirs(trash, exist_ok=True)
            open(os.path.join(trash, ".nomedia"), "a").close()   # Android 相簿不顯示回收區
            self._remember_trash_root()
            batch = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
            moved, failed, size = set(), [], 0
            with open(os.path.join(trash, "manifest.jsonl"), "a+", encoding="utf-8", errors="replace") as log:
                log.seek(0)
                old = log.read()
                if old and not old.endswith("\n"):
                    log.write("\n")                  # 上次寫到一半就中斷：不要接在壞掉的那行後面
                for i in ids:
                    f = self.by_id[i]
                    try:
                        st = os.stat(f["path"])
                        if (st.st_size, st.st_mtime_ns) != (f["size"], f["mtime"]):
                            raise UserError("modified")
                        dest_rel = os.path.join(batch, f["rel"])
                        dest = os.path.join(trash, dest_rel)
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        if os.path.lexists(dest):
                            raise FileExistsError(f"{dest_rel} already exists")     # 絕不覆蓋回收區裡的檔案
                        # 先記錄再搬移：中途當掉也還原得回來
                        log.write(json.dumps({"orig": f["rel"], "trash": dest_rel}, ensure_ascii=False) + "\n")
                        log.flush()
                        os.rename(f["path"], dest)
                        moved.add(i)
                        size += f["size"]
                        changed += [f["path"], dest]
                    except UserError as e:
                        failed.append({"rel": f["rel"], "error": "", "code": e.code})
                    except OSError as e:
                        failed.append({"rel": f["rel"], "error": str(e)})
            # 被處理過的群組中留下來、但解析度偏低的圖片 → 建議超解析度
            low = [{"id": f["id"], "rel": f["rel"], "w": f["w"], "h": f["h"]}
                   for g in touched for f in g
                   if f["id"] not in moved and not f.get("external") and min(f["w"], f["h"]) < LOW_RES and not f["animated"]]
            self._drop(moved)
            self.save_results()
        if moved:
            self.add_stats(trashed=len(moved), trashedBytes=size)
        return {"moved": len(moved), "failed": failed, "changed": changed, "lowRes": low}

    def _drop(self, ids):
        ignored, opts = self.ignored(), self._group_opts()
        for gid, g in list(self.groups.items()):
            if not any(f["id"] in ids for f in g):
                continue
            rest = [f for f in g if f["id"] not in ids]
            paths = {f["path"] for f in rest}
            if len(rest) > 1 and all(f["ref"] is None or f["ref"] in paths for f in rest):
                self.groups[gid] = rest              # 對照圖都還在，不必重新比對
                continue
            del self.groups[gid]
            if len(rest) > 1:
                for sub in build_groups(rest, self.threshold, ignored, workers=self.workers, **opts):
                    self.add_group(sub)
        for i in ids:
            self.by_id.pop(i, None)

    def ignore_group(self, gid):
        with self.lock:
            g = self.groups.get(int(gid))
            if g is None:
                return {}
            # 還沒算過 SHA-256 的先補算並存起來：只用路徑當代號的話，之後檔案一算出 SHA，標記就失效了
            known = []
            for f in g:
                if f["sha"].startswith("u:"):
                    try:
                        f["sha"] = file_sha(f["path"])
                        known.append((f["sha"], f["path"], f["size"], f["mtime"]))
                    except OSError:
                        pass
            shas = sorted({f["sha"] for f in g})

            def save(db):
                db.executemany("UPDATE files SET sha=? WHERE path=? AND size=? AND mtime=?", known)
                db.executemany("INSERT OR IGNORE INTO ignored VALUES(?,?)", itertools.combinations(shas, 2))
            self._db(save)
            del self.groups[int(gid)]
            for sha in shas:                         # 完全相同的副本仍然要列出
                same = [f for f in g if f["sha"] == sha]
                if len(same) > 1:
                    for sub in build_groups(same, self.threshold, set(), workers=self.workers, **self._group_opts()):
                        self.add_group(sub)
            self.save_results()
            return {}

    def restore(self):
        with self.lock:
            if self.scanning or not self.root:
                raise UserError("notReady")
            trash, left, count, changed = self.trash_dir(), [], 0, []
            root = os.path.realpath(self.root)
            for item in self.read_manifest():
                src = os.path.realpath(os.path.join(trash, item["trash"]))
                dst = os.path.realpath(os.path.join(root, item["orig"]))
                if not (src.startswith(os.path.join(trash, "")) and dst.startswith(os.path.join(root, ""))):
                    continue                          # 紀錄被竄改，忽略
                if not os.path.exists(src):
                    continue
                if os.path.lexists(dst):
                    left.append(item)                 # 原位置已有同名檔，不覆蓋
                    continue
                try:
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    os.rename(src, dst)
                except OSError:
                    left.append(item)                 # 這個搬不回去就留著，其他的繼續還原
                    continue
                count += 1
                changed += [src, dst]
            if os.path.isdir(trash):
                self._write_manifest(trash, left)
        if count:
            self.add_stats(restored=count)
        return {"restored": count, "skipped": len(left), "changed": changed}

    def empty_trash(self):
        with self.lock:
            if self.scanning or not self.root:
                raise UserError("notReady")
            d = self.trash_dir()
            changed = [os.path.join(b, n) for b, _, names in os.walk(d) for n in names]
            files = [p for p in changed if os.path.dirname(p) != d]      # 不算紀錄檔和 .nomedia
            size = sum(os.path.getsize(p) for p in files if os.path.isfile(p))
            if os.path.isdir(d):
                shutil.rmtree(d)
        if files:
            self.add_stats(deleted=len(files), deletedBytes=size)
        return {"changed": changed}

    # ── 分享進來的圖片：在資料夾裡找相似圖 ──
    def find_similar(self, target, root):
        target = os.path.realpath(target)
        if not os.path.isfile(target):
            raise UserError("noFile")
        root = os.path.realpath(root)
        if not os.path.isdir(root):
            raise UserError("noFolder")
        with self.lock:
            if self.scanning or (self.job and self.job["running"]) or self.char["running"]:
                raise UserError("busy")
            self.scanning, self.root, self.threshold = True, root, 14
            self.rev += 1
            self.groups, self.errors, self.by_id, self.message = OrderedDict(), [], {}, ""
            self.message_args = {}
            self.cancel.clear()

        def run():
            try:
                cfg = self.settings()
                inside = is_under(target, [root]) and TRASH not in target.split(os.sep)

                def add_target(files):
                    if any(f["path"] == target for f in files):
                        return
                    st = os.stat(target)
                    files.append({"path": target, "size": st.st_size, "mtime": st.st_mtime_ns,
                                  "rel": os.path.relpath(target, root) if inside else os.path.basename(target),
                                  "external": not inside, **analyze(target)})
                    resolve_sha(files, self.db_path, self.workers)
                files, errors, groups = self._collect_groups(cfg, add_target)
                hit = [g for g in groups if any(f["path"] == target for f in g)]
                with self.lock:
                    self.errors = errors
                    if self.cancel.is_set():
                        self.message, self.message_args = "cancelled", {}
                    else:
                        for g in hit:
                            self.add_group(g)
                        self.message_args = {"name": os.path.basename(target), "n": sum(len(g) - 1 for g in hit)}
                        self.message = "shareDone" if hit else "shareNone"
            except Exception as e:
                self.message, self.message_args = "failed", {"error": f"{type(e).__name__}: {e}"}
            finally:
                self.scanning = False

        threading.Thread(target=run, daemon=True).start()
        return {}

    # ── 超解析度 ──
    def start_upscale(self, ids, model, scale, denoise):
        if self.upscaler is None:
            raise UserError("noUpscale")
        if model not in ("realcugan", "waifu2x") or scale not in (2, 4) or denoise not in ("off", "low", "high"):
            raise UserError("generic", detail="bad options")
        with self.lock:
            if self.scanning or (self.job and self.job["running"]) or self.char["running"]:
                raise UserError("busy")
            items = [dict(self.by_id[int(i)]) for i in ids if int(i) in self.by_id]
            if not items:
                raise UserError("notFound")
            self.job = {"running": True, "done": 0, "total": len(items), "current": "", "results": [],
                        "ok": 0, "failed": 0}
            self.job_cancel.clear()
        threading.Thread(target=self._upscale, args=(items, model, scale, denoise), daemon=True).start()
        return {}

    def _upscale(self, items, model, scale, denoise):
        noise = {"off": -1, "low": 1, "high": 3}[denoise]
        job, changed = self.job, []
        try:
            for f in items:
                if self.job_cancel.is_set():
                    break
                job["current"] = f["rel"]
                try:
                    out = upscale_file(self.upscaler, f["path"], model, scale, noise)
                except UserError as e:
                    job["results"].append({"rel": f["rel"], "code": e.code})
                    job["failed"] += 1
                except Exception as e:
                    job["results"].append({"rel": f["rel"], "code": "generic", "detail": f"{type(e).__name__}: {e}"})
                    job["failed"] += 1
                else:
                    changed.append(out)
                    job["results"].append({"rel": f["rel"], "out": os.path.basename(out)})
                    job["ok"] += 1
                job["done"] += 1
            if job["ok"]:
                self.add_stats(upscaled=job["ok"])
        finally:
            job.update(changed=changed, current="", running=False)


def upscale_file(up, path, model, scale, noise):
    """讀圖 → 原生超解析度（RGB）→ 透明度用 LANCZOS 放大 → 存成新檔，原檔不動"""
    with Image.open(path) as src:
        if src.size[0] * src.size[1] * scale * scale > MAX_UPSCALE_PIXELS:
            raise UserError("tooLarge")
        icc = src.info.get("icc_profile") if src.mode in ("RGB", "RGBA", "P") else None
        im = to_8bit(upright(src))
        w, h = im.size
        alpha = None
        if has_alpha(im):
            im = im.convert("RGBA")
            if im.getchannel("A").getextrema()[0] < 250:
                alpha = im.getchannel("A")
        rgb = im.convert("RGB")
    res = up.upscale(rgb.tobytes(), w, h, model, scale, noise)
    if res is None:
        raise UserError("upscaleFailed")
    out = Image.frombytes("RGB", (w * scale, h * scale), bytes(res))
    if alpha is not None:
        out.putalpha(alpha.resize(out.size, LANCZOS))
    stem, ext = os.path.splitext(path)
    ext = ext.lower()
    if alpha is not None or ext not in (".jpg", ".jpeg", ".jfif"):
        ext = ".png"
    dest = f"{stem}_{model}{scale}x{ext}"
    n = 2
    while os.path.exists(dest):
        dest = f"{stem}_{model}{scale}x_{n}{ext}"
        n += 1
    try:
        if ext == ".png":
            out.save(dest, "PNG", optimize=False, compress_level=6, icc_profile=icc)
        else:
            out.save(dest, "JPEG", quality=95, subsampling=0, icc_profile=icc)
    except BaseException:
        try:
            os.remove(dest)             # 空間不足之類的失敗：不要留下壞掉的半張圖
        except OSError:
            pass
        raise
    return dest


def _listable(path):
    try:
        with os.scandir(path):
            return True
    except OSError:
        return False


def list_dirs(path):
    if path == "::drives" and os.name == "nt":
        drives = [f"{c}:\\" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.exists(f"{c}:\\")]
        return {"path": "", "parent": None, "dirs": [{"name": d, "path": d} for d in drives]}
    if not path:
        android = "/storage/emulated/0"
        path = android if os.access(android, os.R_OK) else os.path.expanduser("~")
    path = os.path.abspath(os.path.expanduser(path))
    try:
        with os.scandir(path) as it:
            dirs = sorted((e for e in it if e.is_dir() and not e.name.startswith(".") and e.name != TRASH),
                          key=lambda e: e.name.lower())
    except OSError:
        raise UserError("cannotOpen")
    parent = os.path.dirname(path)
    if parent == path:
        parent = "::drives" if os.name == "nt" else None
    elif not _listable(parent):
        parent = None      # 例如 Android 的 /storage/emulated 不允許讀取，就不顯示「上一層」
    return {"path": path, "parent": parent, "dirs": [{"name": e.name, "path": e.path} for e in dirs]}


def shortcuts():
    """常用資料夾捷徑（只列出存在的）"""
    phone = "/storage/emulated/0"
    if os.access(phone, os.R_OK):
        items = [("pictures", "Pictures"), ("camera", "DCIM"), ("download", "Download"),
                 ("screenshots", "Pictures/Screenshots"), ("screenshots", "DCIM/Screenshots"), ("all", "")]
        base = phone
    else:
        base = os.path.expanduser("~")
        items = [("pictures", "Pictures"), ("download", "Downloads"), ("desktop", "Desktop"), ("home", "")]
    out, seen = [], set()
    for name, rel in items:
        path = os.path.join(base, rel) if rel else base
        if os.path.isdir(path) and name not in seen:
            seen.add(name)
            out.append({"name": name, "path": path})
    return out


# ───────────────────────── 網頁介面 ─────────────────────────

PAGE = r"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>imgdedup</title><style>
:root{--bg:#f3f4f7;--card:#fff;--fg:#1c1c1e;--dim:#6b6b72;--line:#e2e2e8;--acc:#2563eb;--acc2:#e8eefc;--bad:#dc2626;--chip:#e8eefc;--shade:#0006;--cell:150px}
@media(prefers-color-scheme:dark){:root{--bg:#0f0f12;--card:#1b1b21;--fg:#ececf0;--dim:#9a9aa3;--line:#2e2e36;--acc:#60a5fa;--acc2:#1e2a40;--bad:#f87171;--chip:#1e2a40;--shade:#000a}}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Noto Sans TC","Noto Sans SC",sans-serif}
button,input,select{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 14px}
button{cursor:pointer;touch-action:manipulation}button:disabled{opacity:.45}
.primary{background:var(--acc);border-color:var(--acc);color:#fff}.danger{background:var(--bad);border-color:var(--bad);color:#fff}
.small{padding:4px 10px;font-size:13px}
header{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:4px;padding:8px 8px 8px 14px;background:var(--bg);border-bottom:1px solid var(--line)}
header h1{flex:1;font-size:19px;margin:0;font-weight:650}
.icon{border:0;background:none;font-size:22px;line-height:1;padding:8px 10px;border-radius:50%}
main{padding:12px 12px 140px;max-width:1100px;margin:0 auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px;margin-bottom:12px}
.card h3{margin:0 0 8px;font-size:15px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.end{justify-content:flex-end}
.dim{color:var(--dim);font-size:13px;word-break:break-all}.label{font-size:13px;color:var(--dim);margin-bottom:4px}
#path{flex:1;min-width:0;width:100%}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin:10px 0 2px}.chip{border:0;border-radius:999px;background:var(--chip);padding:5px 13px;font-size:14px}
.dirs{max-height:300px;overflow:auto;margin-top:8px;border:1px solid var(--line);border-radius:10px}
.dirs button{display:block;width:100%;text-align:left;border:0;border-bottom:1px solid var(--line);border-radius:0;padding:10px 12px}
.dirs button:last-child{border-bottom:0}
progress{width:100%;height:8px;accent-color:var(--acc)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(var(--cell),1fr));gap:10px;margin-top:10px}
.item{border:2px solid var(--line);border-radius:12px;overflow:hidden;background:var(--card)}.item.on{border-color:var(--bad)}
.item img{width:100%;height:var(--cell);object-fit:contain;background:#8882;display:block;cursor:zoom-in}
.item label{display:block;padding:6px 8px;cursor:pointer}.item input{width:19px;height:19px;vertical-align:middle;margin:0 4px 0 0}
.tag{display:inline-block;font-size:12px;border-radius:6px;padding:0 6px;color:#fff}
.keep{background:#16a34a}.exact{background:#dc2626}.same{background:#ea580c}.variant{background:#7c3aed}.similar{background:#64748b}.rotated{background:#0d9488}.shared{background:#0369a1}
.legend{display:flex;flex-wrap:wrap;gap:6px 12px;font-size:13px;color:var(--dim);margin-top:8px}
#bar{position:fixed;left:0;right:0;bottom:0;z-index:4;background:var(--card);border-top:1px solid var(--line);padding:10px 12px calc(10px + env(safe-area-inset-bottom))}
#bar .row{max-width:1100px;margin:0 auto}#bar .grow{flex:1}
.overlay{position:fixed;inset:0;z-index:9;display:flex;align-items:center;justify-content:center;background:var(--shade);padding:20px}
.box{background:var(--card);border-radius:16px;padding:18px;max-width:440px;width:100%;box-shadow:0 10px 40px #0005;max-height:90vh;display:flex;flex-direction:column}
#dlgMsg{white-space:pre-line;margin-bottom:16px;overflow:auto}
/* 分段按鈕 */
.seg{display:flex;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:var(--card)}
.seg button{flex:1;border:0;border-radius:0;padding:8px 10px;font-size:14px;white-space:nowrap}
.seg button+button{border-left:1px solid var(--line)}
.seg button.on{background:var(--acc);color:#fff}
.segHint{font-size:13px;color:var(--dim);margin-top:6px}
/* 開關 */
.switch{position:relative;width:46px;height:28px;flex:none;border:0;padding:0;border-radius:999px;background:var(--line)}
.switch::after{content:"";position:absolute;top:3px;left:3px;width:22px;height:22px;border-radius:50%;background:#fff;transition:left .15s;box-shadow:0 1px 3px #0004}
.switch.on{background:var(--acc)}.switch.on::after{left:21px}
.set{display:flex;align-items:center;gap:12px;padding:10px 0}.set+.set{border-top:1px solid var(--line)}
.set .txt{flex:1;min-width:0}.set .txt div:first-child{font-size:15px}
/* 選項卡片 */
.opts{display:grid;gap:8px}.opt{text-align:left;border-radius:12px;padding:10px 12px;display:flex;gap:10px;align-items:flex-start}
.opt .dot{width:18px;height:18px;border-radius:50%;border:2px solid var(--line);flex:none;margin-top:2px}
.opt.on{border-color:var(--acc);background:var(--acc2)}.opt.on .dot{border:5px solid var(--acc)}
.folders{display:grid;gap:6px;margin-top:6px}.folder{display:flex;align-items:center;gap:8px;background:var(--bg);border-radius:10px;padding:6px 6px 6px 12px}
.folder span{flex:1;min-width:0;font-size:13px;word-break:break-all}.folder button{border:0;background:none;font-size:18px;padding:2px 8px}
/* 統計 */
.stats{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.stat{background:var(--bg);border-radius:12px;padding:10px 12px}.stat b{display:block;font-size:20px}.stat span{font-size:12px;color:var(--dim)}
/* 預覽 */
#view{position:fixed;inset:0;background:#000;color:#fff;display:flex;flex-direction:column;z-index:8}
#view .row{padding:10px;justify-content:center}
#view button{background:#262629;color:#fff;border-color:#3a3a3f}#vinfo{font-size:13px;text-align:center;white-space:pre-line}
#vsingle{flex:1;min-height:0;object-fit:contain;width:100%}
#vcmpBox{flex:1;min-height:0;position:relative;overflow:hidden;touch-action:none;user-select:none}
#vcmpBox img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none}
#vline{position:absolute;top:0;bottom:0;width:2px;background:#fff;transform:translateX(-1px);pointer-events:none}
#vknob{position:absolute;bottom:22px;width:48px;height:48px;border-radius:50%;background:#fff;color:#111;transform:translateX(-24px);display:flex;align-items:center;justify-content:center;font-size:18px;pointer-events:none;box-shadow:0 2px 8px #0008}
.pill{position:absolute;top:12px;left:50%;transform:translateX(-50%);display:flex;background:#000a;border-radius:999px;overflow:hidden;font-size:14px;pointer-events:none}
.pill span{padding:6px 16px}.pill span+span{border-left:1px solid #fff4}
/* 超解析度 */
.uplist{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:8px;margin-top:8px}
.upitem{border:2px solid var(--line);border-radius:10px;overflow:hidden}.upitem.on{border-color:var(--acc)}
.upitem img{width:100%;height:100px;object-fit:contain;background:#8882;display:block}
.upitem label{display:block;padding:4px 6px;font-size:12px}
.result{font-size:13px;padding:4px 0;border-top:1px solid var(--line)}
.chip.on{background:var(--acc);color:#fff}
.faces{display:grid;grid-template-columns:repeat(auto-fill,minmax(80px,1fr));gap:6px;margin-top:10px}
.faces img{width:100%;aspect-ratio:1;object-fit:cover;object-position:50% 20%;border-radius:8px;background:#8882;display:block;cursor:zoom-in}
.opt>div{min-width:0;word-break:break-word}
.empty{text-align:center;color:var(--dim);padding:28px 8px}
[hidden]{display:none!important}
</style></head><body>
<header><button class="icon" id="back" hidden>←</button><h1 id="title"></h1><button class="icon" id="info" hidden aria-label="info">ⓘ︎</button><button class="icon" id="gear">⚙︎</button></header>
<main>
<div class="seg" id="modes" style="margin-bottom:12px"><button data-v="home" data-t="modeDup"></button><button data-v="chars" data-t="modeChar"></button></div>
<section id="home">
<div class="card" id="perm" hidden><b data-t="permTitle"></b>
<p class="dim" style="margin:6px 0 12px" data-t="permText"></p>
<button class="primary" id="permBtn" data-t="permBtn"></button></div>
<div class="card" id="pick"><div class="label" data-t="folder"></div>
<div class="row"><input id="path" autocomplete="off"><button id="browse" data-t="browse"></button></div>
<div class="chips" id="chips"></div><div class="dirs" id="dirs" hidden></div>
<div class="label" style="margin-top:14px" data-t="range"></div>
<div class="seg" id="thSeg"><button data-v="6" data-t="strict"></button><button data-v="10" data-t="normal"></button><button data-v="14" data-t="loose"></button></div>
<div class="segHint" id="thHint"></div>
<div class="row end" style="margin-top:12px"><button id="cancel" hidden data-t="cancel"></button><button id="scan" class="primary" data-t="scan"></button></div></div>
<div class="card" id="status" hidden><div id="msg" style="white-space:pre-line"></div><progress id="prog" hidden></progress>
<div class="legend" id="legend" hidden><span><span class="tag keep" data-t="k_keep"></span> <span data-t="lg_keep"></span></span><span><span class="tag exact" data-t="k_exact"></span><span class="tag same" data-t="k_same"></span> <span data-t="lg_safe"></span></span><span><span class="tag variant" data-t="k_variantShort"></span><span class="tag similar" data-t="k_similar"></span><span class="tag rotated" data-t="k_rotated"></span> <span data-t="lg_check"></span></span></div>
<details id="errs" hidden style="margin-top:6px"><summary class="dim"></summary><div class="dim"></div></details>
<div class="row" id="trashRow" hidden style="margin-top:10px"><span id="trashN" style="flex:1"></span><button id="restore" data-t="restore"></button><button id="empty" class="danger" data-t="empty"></button></div></div>
<div class="chips" id="filters" hidden style="margin:0 0 12px"><button class="chip" id="fSort"></button><button class="chip" id="fKind"></button><button class="chip" id="fDir"></button><button class="chip" id="fClear" data-t="fClear"></button></div>
<div id="groups"></div>
<div class="row" id="pager" hidden style="justify-content:center"><button id="prev" data-t="prev"></button><span id="pageN" class="dim"></span><button id="next" data-t="next"></button></div>
</section>

<section id="chars" hidden>
<div class="card" id="cModel" hidden><h3 data-t="cModelTitle"></h3><div class="dim" id="cModelText" style="white-space:pre-line;word-break:normal"></div>
<div class="dim" id="cModelMsg" style="margin-top:8px;white-space:pre-line"></div><progress id="cModelProg" hidden max="100" value="0" style="margin-top:8px"></progress>
<div class="row end" style="margin-top:12px"><button id="cModelStop" hidden data-t="cancel"></button><button id="cModelGet" class="primary" data-t="cModelGet"></button></div></div>
<div class="card" id="cPick" hidden><div class="dim" style="word-break:normal" data-t="cIntro"></div>
<div class="label" style="margin-top:12px" data-t="cFolder"></div>
<div class="row"><span id="cPath" style="flex:1;min-width:0;word-break:break-all"></span><button id="cBrowse" class="small" data-t="cChange"></button></div>
<div class="label" style="margin-top:14px" data-t="cLevel"></div>
<div class="seg" id="cLevel"><button data-v="strict" data-t="strict"></button><button data-v="normal" data-t="normal"></button><button data-v="loose" data-t="loose"></button></div>
<div class="segHint" id="cLevelHint"></div>
<div id="cMsg" style="margin-top:12px;white-space:pre-line" hidden></div><progress id="cProg" hidden style="margin-top:8px"></progress>
<div class="row end" style="margin-top:12px"><button id="cStop" hidden data-t="cancel"></button><button id="cStart" class="primary" data-t="cStart"></button></div></div>
<div id="cGroups"></div>
<div class="row" id="cPager" hidden style="justify-content:center"><button id="cPrev" data-t="prev"></button><span id="cPageN" class="dim"></span><button id="cNext" data-t="next"></button></div>
<div class="row" id="cDelRow" hidden style="justify-content:center;margin-top:16px"><button class="small" id="cModelDel" data-t="cModelDel"></button></div>
</section>

<section id="settings" hidden>
<div class="card"><div class="row"><h3 style="flex:1" data-t="statsTitle"></h3><button class="small" id="statsReset" data-t="reset"></button></div>
<div class="stats" id="stats"></div></div>
<div class="card"><h3 data-t="general"></h3>
<div class="set"><div class="txt"><div data-t="language"></div></div></div>
<div class="seg" id="langs"><button data-lang="zh-Hant">繁體中文</button><button data-lang="zh-Hans">简体中文</button><button data-lang="en">English</button></div>
<div class="set" style="border:0;margin-top:6px"><div class="txt"><div data-t="thumbSize"></div></div></div>
<div class="seg" id="thumbSeg"><button data-v="s" data-t="thumbS"></button><button data-v="m" data-t="thumbM"></button><button data-v="l" data-t="thumbL"></button></div></div>
<div class="card"><h3 data-t="scanSettings"></h3>
<div class="set"><div class="txt"><div data-t="rotation"></div><div class="dim" data-t="rotationHint"></div></div><button class="switch" id="swRotation"></button></div>
<div class="set" id="aiRow" hidden><div class="txt"><div data-t="aiDiff"></div><div class="dim" data-t="aiDiffHint"></div></div><button class="switch" id="swAi"></button></div>
<div class="set" id="autoRow" hidden><div class="txt"><div data-t="autoScan"></div><div class="dim" data-t="autoScanHint"></div></div><button class="switch" id="swAuto"></button></div>
<div class="set" style="display:block"><div class="row"><div class="txt" style="flex:1"><div data-t="excludes"></div><div class="dim" data-t="excludesHint"></div></div><button class="small" id="addExclude" data-t="add"></button></div>
<div class="folders" id="excludeList"></div></div>
<div class="set"><div class="txt"><div data-t="cacheTitle"></div><div class="dim" data-t="cacheHint"></div></div><button class="small" id="clearCache" data-t="clearCache"></button></div></div>
<div class="card"><h3 data-t="keepTitle"></h3><div class="opts" id="ruleOpts"></div>
<div class="set" style="display:block;margin-top:8px"><div class="row"><div class="txt" style="flex:1"><div data-t="prefer"></div><div class="dim" data-t="preferHint"></div></div><button class="small" id="addPrefer" data-t="add"></button></div>
<div class="folders" id="preferList"></div></div></div>
<div class="card"><h3 data-t="dataTitle"></h3>
<div class="set"><div class="txt"><div data-t="keepResults"></div><div class="dim" data-t="keepResultsHint"></div></div><button class="switch" id="swKeep"></button></div>
<div class="set"><div class="txt"><div data-t="autoClean"></div><div class="dim" data-t="autoCleanHint"></div></div><button class="switch" id="swClean"></button></div></div>
</section>

<section id="about" hidden>
<div class="card"><h3 data-t="appName"></h3>
<div class="set"><div class="txt"><div data-t="version"></div></div><b id="ver">—</b></div>
<div class="row" style="margin-top:4px"><button id="upd" class="primary" data-t="checkUpdate"></button><button id="inst" class="primary" hidden data-t="install"></button></div>
<div class="dim" id="updMsg" style="margin-top:8px;white-space:pre-line"></div><progress id="updProg" hidden max="100" value="0" style="margin-top:8px"></progress></div>
</section>

<section id="upscale" hidden>
<div class="card"><div class="dim" data-t="upIntro"></div>
<div class="label" style="margin-top:12px" data-t="upModel"></div>
<div class="seg" id="upModel"><button data-v="realcugan">Real-CUGAN</button><button data-v="waifu2x">waifu2x</button></div>
<div class="segHint" id="upModelHint"></div>
<div class="label" style="margin-top:12px" data-t="upScale"></div>
<div class="seg" id="upScale"><button data-v="2">2×</button><button data-v="4">4×</button></div>
<div class="label" style="margin-top:12px" data-t="upDenoise"></div>
<div class="seg" id="upDenoise"><button data-v="off" data-t="dnOff"></button><button data-v="low" data-t="dnLow"></button><button data-v="high" data-t="dnHigh"></button></div>
<div class="dim" id="upDevice" style="margin-top:10px"></div></div>
<div class="card"><div class="row"><b style="flex:1" id="upCount"></b><button class="small" id="upAll" data-t="selectAll"></button></div><div class="uplist" id="upList"></div></div>
<div class="card" id="upJob" hidden><div id="upMsg"></div><progress id="upProg" max="100" value="0" style="margin-top:8px"></progress><div class="dim" id="upCur"></div><div id="upResults" style="margin-top:8px"></div></div>
<div class="row end"><button id="upCancel" hidden data-t="cancel"></button><button id="upStart" class="primary" data-t="upStart"></button></div>
</section>
</main>
<div id="bar" hidden><div class="row"><button id="suggest" data-t="suggest"></button><button id="clear" data-t="clear"></button><span class="grow"></span>
<button id="trash" class="danger" disabled data-t="toTrash"></button></div><div class="dim" id="sel" style="max-width:1100px;margin:4px auto 0"></div></div>
<div id="view" hidden><div class="row" id="vinfo"></div><img id="vsingle" alt="">
<div id="vcmpBox" hidden><img id="vA" alt=""><img id="vB" alt=""><div id="vline"></div><div id="vknob">‹ ›</div><div class="pill"><span data-t="thisOne"></span><span data-t="refOne"></span></div></div>
<div class="row"><button id="vcmp" data-t="vcmp"></button><button id="vslide" data-t="vslide"></button><button id="vsel" data-t="vsel"></button><button id="vup" hidden data-t="vup"></button><button id="vclose" data-t="close"></button></div></div>
<div id="fp" class="overlay" hidden><div class="box"><b data-t="pickFolder"></b><div class="dim" id="fpPath" style="margin:6px 0"></div><div class="dirs" id="fpDirs" style="flex:1;max-height:50vh"></div>
<div class="row end" style="margin-top:12px"><button id="fpNo" data-t="cancel"></button><button id="fpYes" class="primary" data-t="chooseThis"></button></div></div></div>
<div id="menu" class="overlay" hidden><div class="box"><b id="menuTitle" style="margin-bottom:10px"></b><div class="opts" id="menuOpts" style="overflow:auto"></div>
<div class="row end" style="margin-top:12px"><button id="menuNo" data-t="cancel"></button></div></div></div>
<div id="dlg" class="overlay" hidden><div class="box"><div id="dlgMsg"></div><div class="row end"><button id="dlgNo"></button><button id="dlgYes" class="primary"></button></div></div></div>
<script>
const I18N={
'zh-Hant':{modeDup:'重複圖片',modeChar:'同一角色',s_title:'排序方式',s_save:'可省空間',s_saveHint:'可放心刪除的容量最多的排前面',s_size:'檔案大小',s_sizeHint:'整組容量最大的排前面',s_newest:'最新',s_newestHint:'最近加入或修改的排前面',s_oldest:'最舊',s_oldestHint:'最早的排前面',s_folder:'資料夾',s_folderHint:'依資料夾和檔名排列',f_kind:'類型',f_dir:'資料夾',f_all:'全部',f_root:'最上層',f_groups:'{n} 組',fClear:'清除篩選',noMatch:'沒有符合篩選條件的群組',filtered:'顯示 {n} / {all} 組',cModelTitle:'下載角色辨識模型',cModelText:'第一次使用需要下載 AI 模型（約 143 MB），建議使用 Wi-Fi。下載後辨識都在手機上進行，圖片不會上傳。\n模型是 deepghs 的 CCIP，直接從 HuggingFace 下載，採用 OpenRAIL 授權（含使用限制）。',cModelPc:'電腦版請先下載 deepghs/ccip_onnx 的 model_feat.onnx，放進 models/ccip 資料夾（詳見 README）。',cModelNone:'這個環境沒有安裝 onnxruntime，無法使用這個功能（詳見 README）。',cModelGet:'下載模型',cModelDel:'刪除角色模型（釋放 143 MB）',askModelDel:'刪除角色辨識模型？\n已經整理好的結果會留著，下次要用時再重新下載。',md_verifying:'下載完成，正在核對檔案…',md_error:'模型下載失敗：{m}',md_bg:'可以關螢幕或切到別的 App，下載會繼續',cIntro:'把同一個動漫角色的圖片排在一起，方便整理收藏；不會刪除或移動任何檔案。適合單人圖，多人合照和沒有角色的圖可能分不準。',cFolder:'要整理的資料夾',cChange:'更換',cLevel:'分組寬鬆度',cl_strict:'很確定是同一角色才放一起，同一角色可能拆成好幾組',cl_normal:'建議設定',cl_loose:'同一角色比較不會被拆開，但可能混進長得像的角色',cStart:'開始整理',ph_char:'辨識角色',ph_group:'分組中',c_eta:'約剩 {e}',c_first:'第一次需要比較久，可以關螢幕讓它跑；中途取消也會保留進度。',t_hour:'{h} 小時 {m} 分',c_done:'整理完成：共 {files} 張圖片，找到 {groups} 個角色群組',c_rest:'{n} 張沒有找到相同角色',c_failed:'{n} 張讀不了（已略過）',c_cancelled:'已取消。辨識過的圖片有記錄，下次會接著做。',c_error:'整理失敗：{error}',c_none:'沒有找到同一角色的圖片，可以改用「寬鬆」再試一次',cGroupN:'角色 {n}・{c} 張',cAll:'顯示全部 {n} 張',cLess:'收合',e_charModel:'角色模型無法使用，請重新下載',ue_badFile:'檔案不完整或內容不符，請重新下載',ue_inUse:'模型正在使用中，請先停止整理',trashClean:'回收區的檔案超過 30 天會自動永久刪除，那時才會真正釋放空間。',trashManual:'要到回收區按「永久刪除」後才會真正釋放空間。',
 appName:'重複圖片清理',settings:'設定',permTitle:'需要檔案存取權限',permText:'為了讀取手機裡的圖片並把重複的移到回收區，請在系統設定中允許「所有檔案存取權」。',permBtn:'前往授權',
 folder:'要掃描的資料夾',pathPh:'選擇或輸入資料夾路徑',browse:'瀏覽',range:'相似範圍',strict:'嚴格',normal:'標準',loose:'寬鬆',cancel:'取消',scan:'開始掃描',ok:'確定',
 th_6:'只列出幾乎一模一樣的圖片，最不容易誤判',th_10:'建議設定：重複、低畫質版與明顯的差分都會列出',th_14:'連構圖相近的圖片也列出，需要自己多檢查',
 k_keep:'建議保留',k_exact:'完全相同',k_same:'同圖低畫質',k_variant:'差分／局部不同',k_variantShort:'差分',k_similar:'整體相似',k_rotated:'旋轉／鏡像',k_shared:'分享的圖片',lg_keep:'依保留規則選出',lg_safe:'可放心刪',lg_check:'請自己確認',
 restore:'全部還原',empty:'永久刪除',prev:'上一頁',next:'下一頁',language:'語言',version:'版本號碼',checkUpdate:'檢查更新',install:'下載並安裝',
 suggest:'勾選建議項',clear:'清除',toTrash:'移到回收區',vcmp:'切換對照圖',vslide:'疊圖比對',vsingle:'單張檢視',vsel:'勾選 / 取消',vup:'超解析度',close:'關閉',thisOne:'這張',refOne:'對照',
 sc_pictures:'圖片',sc_camera:'相機',sc_download:'下載',sc_screenshots:'截圖',sc_all:'全部檔案',sc_desktop:'桌面',sc_home:'家目錄',
 up:'⬆ 上一層',noSub:'這裡沒有子資料夾',selNone:'尚未勾選',selN:'已勾選 {n} 個，共 {size}',compare:'【對照圖】',checked:'✔ 已勾選',refN:'對照 {n}・',
 noDup:'🎉 沒有找到重複或相似的圖片',groupN:'第 {n} 組・{c} 張',notDup:'這組不是重複',
 ph_list:'列出檔案',ph_analyze:'分析圖片',ph_compare:'比對相似圖片',ph_load:'載入上次的結果',
 m_done:'掃描完成：共 {files} 張圖片，找到 {groups} 組',m_loaded:'已載入上次的掃描結果（{date}），找到 {groups} 組',m_cancelled:'已取消（分析過的圖片有記錄，下次會更快）',m_failed:'掃描失敗：{error}',
 m_shareDone:'找到 {n} 張與「{name}」重複或相似的圖片',m_shareNone:'沒有找到與「{name}」相似的圖片',safe:'可放心清理：{n} 個，{size}',
 errsN:'{n} 個檔案讀不了（已略過）',trashN:'回收區：{n} 個檔案',
 needFolder:'請先選擇要掃描的資料夾',noSafe:'沒有可放心刪除的項目，差分和相似圖請自己判斷',
 askTrash:'將刪除 {n} 張圖片，共 {size}。\n會先移到回收區，之後可以全部還原。',askWhole:'注意：有 {n} 組「整組都被勾選」，移走後那幾組一張都不留。\n確定嗎？',stillMove:'仍要移走',
 failedN:'{n} 個檔案沒有移動：',restored:'已還原 {n} 個檔案。',restSkip:'{n} 個因原位置有同名檔而留在回收區。',rescan:'請重新掃描以更新清單。',
 askEmpty:'將永久刪除回收區的 {n} 個檔案，釋放 {size}。\n這個動作無法復原！',
 lowResAsk:'保留下來的圖片中，有 {n} 張解析度很低（例如 {ex}）。\n要進入超解析度模式放大嗎？',goUpscale:'前往超解析度',later:'稍後',
 u_checking:'正在檢查…',u_latest:'目前已是最新版本（{v}）',u_available:'有新版本 {v}（目前 {c}）',u_downloading:'下載中… {p}%',u_dlDetail:'{d} / {t}・{s}',u_eta:'約剩 {e}',u_measuring:'計算速度中…',u_paused_network:'等待網路連線，恢復後會自動繼續',u_paused_wifi:'等待 Wi-Fi 連線，連上後會自動繼續',u_paused_retry:'連線中斷，馬上自動重試',u_paused_other:'下載暫停中，稍後會自動繼續',u_bgHint:'可以關螢幕或切到別的 App，下載會繼續；完成後回到這裡就會開始安裝',t_min:'{m} 分 {s} 秒',t_sec:'{s} 秒',u_installing:'下載完成，請在系統視窗中按「安裝」',
 u_needPermission:'請允許本 App「安裝未知應用程式」，回來後再按一次「下載並安裝」',u_error:'更新失敗：{m}',u_browser:'已在新分頁開啟下載頁面',
 ue_network:'無法連線，請檢查網路',ue_timeout:'連線逾時，請稍後再試',ue_noRelease:'目前還沒有發布任何版本',ue_http:'伺服器回應錯誤（{d}）',ue_notThisApp:'下載的檔案不是這個 App 的安裝檔',
 ue_notNewer:'下載的版本沒有比較新',ue_redirect:'下載網址異常',ue_storage:'無法儲存安裝檔，請確認手機空間是否足夠',ue_cancelled:'下載已取消',ue_unknown:'發生未知錯誤（{d}）',
 e_noFolder:'找不到這個資料夾',e_isTrash:'不能掃描回收區',e_busy:'目前有工作正在進行，請稍候',e_trashLink:'回收區是捷徑，為安全起見停止操作',e_modified:'掃描後檔案已被修改，請重新掃描',
 e_notReady:'請先選擇資料夾並等掃描完成',e_badUrl:'網址不正確，請重新開啟 App',e_notFound:'找不到項目，請重新掃描',e_badName:'檔名編碼異常，請先重新命名',e_cannotOpen:'沒有權限打開這個資料夾',
 e_noFile:'找不到分享的圖片',e_noUpscale:'這個版本無法使用超解析度',e_tooLarge:'圖片太大，放大後會超過 3600 萬像素，請改用 2×',e_upscaleFailed:'放大失敗（可能是記憶體不足，請改用 2× 再試）',
 e_generic:'發生錯誤：{detail}',e_net:'無法連線到程式核心，請重新開啟 App',
 statsTitle:'清理統計',reset:'重設',st_scans:'掃描次數',st_scanned:'掃描過的圖片',st_trashed:'移到回收區',st_deleted:'永久刪除',st_restored:'已還原',st_upscaled:'超解析度',askResetStats:'把清理統計歸零？',
 general:'一般',thumbSize:'縮圖大小',thumbS:'小',thumbM:'中',thumbL:'大',scanSettings:'掃描',
 rotation:'偵測旋轉／鏡像的重複圖',rotationHint:'找出被轉向或左右翻轉的同一張圖，掃描會稍微慢一點',
 excludes:'排除的資料夾',excludesHint:'這些資料夾（含子資料夾）不會被掃描',add:'新增',noneYet:'尚未設定',remove:'移除',
 keepTitle:'保留規則',prefer:'優先保留的資料夾',preferHint:'同一組裡，放在這些資料夾的圖片會優先保留',
 r_resolution:'解析度最高',r_resolutionHint:'畫質最好的那張（建議）',r_size:'檔案最大',r_sizeHint:'通常壓縮最少',
 r_oldest:'最早的',r_oldestHint:'保留最先存在的那張；可能保留到畫質較差的版本',r_newest:'最新的',r_newestHint:'保留最近修改的那張；可能保留到畫質較差的版本',
 dataTitle:'結果與回收區',keepResults:'保留掃描結果',keepResultsHint:'重開 App 後自動載入上次的結果，不用重新掃描',
 autoClean:'回收區自動清空',autoCleanHint:'移到回收區超過 30 天的檔案會自動永久刪除',about:'關於',
 pickFolder:'選擇資料夾',chooseThis:'選擇這個資料夾',ruleChanged:'保留規則已更新，重新掃描後生效',
 upTitle:'超解析度',upIntro:'放大並修復低畫質圖片。結果另存成新檔（檔名加上模型與倍率），原圖不會被修改。',upModel:'模型',upScale:'倍率',upDenoise:'去噪',
 um_realcugan:'動漫圖效果通常較好（建議）',um_waifu2x:'較保守，線條較柔和',dnOff:'關',dnLow:'低',dnHigh:'高',
 upGpu:'使用手機 GPU 加速',upCpu:'這台裝置無法使用 GPU，會用 CPU 處理（較慢）',upCount:'已選 {n} / {t} 張',selectAll:'全選',upStart:'開始放大',
 upRunning:'處理中… {d} / {t}',upDone:'完成：成功 {ok} 張，失敗 {f} 張',upNone:'請至少選一張圖片',upOk:'✔ {name} → {out}',ph_hash:'比對檔案內容',aiDiff:'AI 判斷差分',aiDiffHint:'用動漫專用的 AI 模型，找出像素比對漏掉的差分（換表情、換姿勢、加字）；第一次掃描會比較慢，裁切過的圖不會判斷',autoScan:'充電時自動在背景掃描',autoScanHint:'只在充電且電量充足時執行，最多每 6 小時一次，掃描上次選的資料夾；下次打開 App 就能直接看到結果',cacheTitle:'掃描快取',cacheHint:'結果怪怪的（例如檔案改過卻沒重新分析）時可以清除；下次掃描會重新分析全部圖片',clearCache:'清除',askClearCache:'清除掃描快取？\n下次掃描會重新分析所有圖片，需要比較久。',cacheCleared:'已清除掃描快取'},
'zh-Hans':{modeDup:'重复图片',modeChar:'同一角色',s_title:'排序方式',s_save:'可省空间',s_saveHint:'可放心删除的容量最多的排前面',s_size:'文件大小',s_sizeHint:'整组容量最大的排前面',s_newest:'最新',s_newestHint:'最近加入或修改的排前面',s_oldest:'最旧',s_oldestHint:'最早的排前面',s_folder:'文件夹',s_folderHint:'按文件夹和文件名排列',f_kind:'类型',f_dir:'文件夹',f_all:'全部',f_root:'最上层',f_groups:'{n} 组',fClear:'清除筛选',noMatch:'没有符合筛选条件的群组',filtered:'显示 {n} / {all} 组',cModelTitle:'下载角色识别模型',cModelText:'第一次使用需要下载 AI 模型（约 143 MB），建议使用 Wi-Fi。下载后识别都在手机上进行，图片不会上传。\n模型是 deepghs 的 CCIP，直接从 HuggingFace 下载，采用 OpenRAIL 许可（含使用限制）。',cModelPc:'电脑版请先下载 deepghs/ccip_onnx 的 model_feat.onnx，放进 models/ccip 文件夹（详见 README）。',cModelNone:'这个环境没有安装 onnxruntime，无法使用这个功能（详见 README）。',cModelGet:'下载模型',cModelDel:'删除角色模型（释放 143 MB）',askModelDel:'删除角色识别模型？\n已经整理好的结果会留着，下次要用时再重新下载。',md_verifying:'下载完成，正在核对文件…',md_error:'模型下载失败：{m}',md_bg:'可以关屏幕或切到别的 App，下载会继续',cIntro:'把同一个动漫角色的图片排在一起，方便整理收藏；不会删除或移动任何文件。适合单人图，多人合照和没有角色的图可能分不准。',cFolder:'要整理的文件夹',cChange:'更换',cLevel:'分组宽松度',cl_strict:'很确定是同一角色才放一起，同一角色可能拆成好几组',cl_normal:'推荐设置',cl_loose:'同一角色比较不会被拆开，但可能混进长得像的角色',cStart:'开始整理',ph_char:'识别角色',ph_group:'分组中',c_eta:'约剩 {e}',c_first:'第一次需要比较久，可以关屏幕让它跑；中途取消也会保留进度。',t_hour:'{h} 小时 {m} 分',c_done:'整理完成：共 {files} 张图片，找到 {groups} 个角色群组',c_rest:'{n} 张没有找到相同角色',c_failed:'{n} 张无法读取（已跳过）',c_cancelled:'已取消。识别过的图片有记录，下次会接着做。',c_error:'整理失败：{error}',c_none:'没有找到同一角色的图片，可以改用“宽松”再试一次',cGroupN:'角色 {n}・{c} 张',cAll:'显示全部 {n} 张',cLess:'收起',e_charModel:'角色模型无法使用，请重新下载',ue_badFile:'文件不完整或内容不符，请重新下载',ue_inUse:'模型正在使用中，请先停止整理',trashClean:'回收区的文件超过 30 天会自动永久删除，那时才会真正释放空间。',trashManual:'要到回收区点“永久删除”后才会真正释放空间。',
 appName:'重复图片清理',settings:'设置',permTitle:'需要文件访问权限',permText:'为了读取手机里的图片并把重复的移到回收区，请在系统设置中允许“所有文件访问权限”。',permBtn:'前往授权',
 folder:'要扫描的文件夹',pathPh:'选择或输入文件夹路径',browse:'浏览',range:'相似范围',strict:'严格',normal:'标准',loose:'宽松',cancel:'取消',scan:'开始扫描',ok:'确定',
 th_6:'只列出几乎一模一样的图片，最不容易误判',th_10:'推荐设置：重复、低画质版与明显的差分都会列出',th_14:'连构图相近的图片也列出，需要自己多检查',
 k_keep:'建议保留',k_exact:'完全相同',k_same:'同图低画质',k_variant:'差分／局部不同',k_variantShort:'差分',k_similar:'整体相似',k_rotated:'旋转／镜像',k_shared:'分享的图片',lg_keep:'按保留规则选出',lg_safe:'可放心删',lg_check:'请自己确认',
 restore:'全部还原',empty:'永久删除',prev:'上一页',next:'下一页',language:'语言',version:'版本号',checkUpdate:'检查更新',install:'下载并安装',
 suggest:'勾选建议项',clear:'清除',toTrash:'移到回收区',vcmp:'切换对照图',vslide:'叠图比对',vsingle:'单张查看',vsel:'勾选 / 取消',vup:'超分辨率',close:'关闭',thisOne:'这张',refOne:'对照',
 sc_pictures:'图片',sc_camera:'相机',sc_download:'下载',sc_screenshots:'截图',sc_all:'全部文件',sc_desktop:'桌面',sc_home:'主目录',
 up:'⬆ 上一级',noSub:'这里没有子文件夹',selNone:'尚未勾选',selN:'已勾选 {n} 个，共 {size}',compare:'【对照图】',checked:'✔ 已勾选',refN:'对照 {n}・',
 noDup:'🎉 没有找到重复或相似的图片',groupN:'第 {n} 组・{c} 张',notDup:'这组不是重复',
 ph_list:'列出文件',ph_analyze:'分析图片',ph_compare:'比对相似图片',ph_load:'载入上次的结果',
 m_done:'扫描完成：共 {files} 张图片，找到 {groups} 组',m_loaded:'已载入上次的扫描结果（{date}），找到 {groups} 组',m_cancelled:'已取消（分析过的图片有记录，下次会更快）',m_failed:'扫描失败：{error}',
 m_shareDone:'找到 {n} 张与“{name}”重复或相似的图片',m_shareNone:'没有找到与“{name}”相似的图片',safe:'可放心清理：{n} 个，{size}',
 errsN:'{n} 个文件无法读取（已跳过）',trashN:'回收区：{n} 个文件',
 needFolder:'请先选择要扫描的文件夹',noSafe:'没有可放心删除的项目，差分和相似图请自己判断',
 askTrash:'将删除 {n} 张图片，共 {size}。\n会先移到回收区，之后可以全部还原。',askWhole:'注意：有 {n} 组“整组都被勾选”，移走后那几组一张都不留。\n确定吗？',stillMove:'仍要移走',
 failedN:'{n} 个文件没有移动：',restored:'已还原 {n} 个文件。',restSkip:'{n} 个因原位置有同名文件而留在回收区。',rescan:'请重新扫描以更新列表。',
 askEmpty:'将永久删除回收区的 {n} 个文件，释放 {size}。\n此操作无法撤销！',
 lowResAsk:'保留下来的图片中，有 {n} 张分辨率很低（例如 {ex}）。\n要进入超分辨率模式放大吗？',goUpscale:'前往超分辨率',later:'稍后',
 u_checking:'正在检查…',u_latest:'当前已是最新版本（{v}）',u_available:'有新版本 {v}（当前 {c}）',u_downloading:'下载中… {p}%',u_dlDetail:'{d} / {t}・{s}',u_eta:'约剩 {e}',u_measuring:'正在计算速度…',u_paused_network:'等待网络连接，恢复后会自动继续',u_paused_wifi:'等待 Wi-Fi 连接，连上后会自动继续',u_paused_retry:'连接中断，马上自动重试',u_paused_other:'下载已暂停，稍后会自动继续',u_bgHint:'可以关屏幕或切到别的 App，下载会继续；完成后回到这里就会开始安装',t_min:'{m} 分 {s} 秒',t_sec:'{s} 秒',u_installing:'下载完成，请在系统窗口中点击“安装”',
 u_needPermission:'请允许本 App“安装未知应用”，返回后再点一次“下载并安装”',u_error:'更新失败：{m}',u_browser:'已在新标签页打开下载页面',
 ue_network:'无法连接，请检查网络',ue_timeout:'连接超时，请稍后再试',ue_noRelease:'目前还没有发布任何版本',ue_http:'服务器返回错误（{d}）',ue_notThisApp:'下载的文件不是本 App 的安装包',
 ue_notNewer:'下载的版本并不更新',ue_redirect:'下载地址异常',ue_storage:'无法保存安装包，请确认手机空间是否足够',ue_cancelled:'下载已取消',ue_unknown:'发生未知错误（{d}）',
 e_noFolder:'找不到这个文件夹',e_isTrash:'不能扫描回收区',e_busy:'目前有任务正在进行，请稍候',e_trashLink:'回收区是快捷方式，为安全起见停止操作',e_modified:'扫描后文件已被修改，请重新扫描',
 e_notReady:'请先选择文件夹并等扫描完成',e_badUrl:'网址不正确，请重新打开 App',e_notFound:'找不到项目，请重新扫描',e_badName:'文件名编码异常，请先重命名',e_cannotOpen:'没有权限打开这个文件夹',
 e_noFile:'找不到分享的图片',e_noUpscale:'这个版本无法使用超分辨率',e_tooLarge:'图片太大，放大后会超过 3600 万像素，请改用 2×',e_upscaleFailed:'放大失败（可能是内存不足，请改用 2× 再试）',
 e_generic:'发生错误：{detail}',e_net:'无法连接到程序核心，请重新打开 App',
 statsTitle:'清理统计',reset:'重置',st_scans:'扫描次数',st_scanned:'扫描过的图片',st_trashed:'移到回收区',st_deleted:'永久删除',st_restored:'已还原',st_upscaled:'超分辨率',askResetStats:'把清理统计归零？',
 general:'通用',thumbSize:'缩略图大小',thumbS:'小',thumbM:'中',thumbL:'大',scanSettings:'扫描',
 rotation:'检测旋转／镜像的重复图',rotationHint:'找出被转向或左右翻转的同一张图，扫描会稍微慢一点',
 excludes:'排除的文件夹',excludesHint:'这些文件夹（含子文件夹）不会被扫描',add:'添加',noneYet:'尚未设置',remove:'移除',
 keepTitle:'保留规则',prefer:'优先保留的文件夹',preferHint:'同一组里，放在这些文件夹的图片会优先保留',
 r_resolution:'分辨率最高',r_resolutionHint:'画质最好的那张（推荐）',r_size:'文件最大',r_sizeHint:'通常压缩最少',
 r_oldest:'最早的',r_oldestHint:'保留最先存在的那张；可能保留到画质较差的版本',r_newest:'最新的',r_newestHint:'保留最近修改的那张；可能保留到画质较差的版本',
 dataTitle:'结果与回收区',keepResults:'保留扫描结果',keepResultsHint:'重新打开 App 后自动载入上次的结果，不用重新扫描',
 autoClean:'回收区自动清空',autoCleanHint:'移到回收区超过 30 天的文件会自动永久删除',about:'关于',
 pickFolder:'选择文件夹',chooseThis:'选择这个文件夹',ruleChanged:'保留规则已更新，重新扫描后生效',
 upTitle:'超分辨率',upIntro:'放大并修复低画质图片。结果另存为新文件（文件名加上模型与倍率），原图不会被修改。',upModel:'模型',upScale:'倍率',upDenoise:'降噪',
 um_realcugan:'动漫图效果通常较好（推荐）',um_waifu2x:'较保守，线条较柔和',dnOff:'关',dnLow:'低',dnHigh:'高',
 upGpu:'使用手机 GPU 加速',upCpu:'这台设备无法使用 GPU，会用 CPU 处理（较慢）',upCount:'已选 {n} / {t} 张',selectAll:'全选',upStart:'开始放大',
 upRunning:'处理中… {d} / {t}',upDone:'完成：成功 {ok} 张，失败 {f} 张',upNone:'请至少选一张图片',upOk:'✔ {name} → {out}',ph_hash:'比对文件内容',aiDiff:'AI 判断差分',aiDiffHint:'用动漫专用的 AI 模型，找出像素比对漏掉的差分（换表情、换姿势、加字）；第一次扫描会比较慢，裁切过的图不会判断',autoScan:'充电时自动在后台扫描',autoScanHint:'只在充电且电量充足时执行，最多每 6 小时一次，扫描上次选的文件夹；下次打开 App 就能直接看到结果',cacheTitle:'扫描缓存',cacheHint:'结果不对劲（例如文件改过却没重新分析）时可以清除；下次扫描会重新分析全部图片',clearCache:'清除',askClearCache:'清除扫描缓存？\n下次扫描会重新分析所有图片，需要比较久。',cacheCleared:'已清除扫描缓存'},
'en':{modeDup:'Duplicates',modeChar:'Same character',s_title:'Sort by',s_save:'Space to free',s_saveHint:'Groups with the most safely removable data first',s_size:'File size',s_sizeHint:'Largest groups first',s_newest:'Newest',s_newestHint:'Most recently added or changed first',s_oldest:'Oldest',s_oldestHint:'Earliest first',s_folder:'Folder',s_folderHint:'By folder and file name',f_kind:'Type',f_dir:'Folder',f_all:'All',f_root:'Top level',f_groups:'{n} groups',fClear:'Clear filters',noMatch:'No groups match the filters',filtered:'Showing {n} of {all} groups',cModelTitle:'Download the character model',cModelText:'The first use needs an AI model (about 143 MB). Wi-Fi is recommended. Everything then runs on your phone and no images are uploaded.\nThe model is CCIP by deepghs, downloaded directly from HuggingFace under an OpenRAIL license (with use restrictions).',cModelPc:'On a computer, download model_feat.onnx from deepghs/ccip_onnx and put it in the models/ccip folder (see the README).',cModelNone:'onnxruntime is not installed, so this feature is unavailable (see the README).',cModelGet:'Download model',cModelDel:'Delete character model (frees 143 MB)',askModelDel:'Delete the character model?\nExisting results are kept. You can download it again later.',md_verifying:'Downloaded, checking the file…',md_error:'Model download failed: {m}',md_bg:'You can turn off the screen or switch apps; the download continues',cIntro:'Puts images of the same anime character together to help you organize your collection. No files are deleted or moved. Works best with one character per image; group pictures and images without characters may be grouped wrongly.',cFolder:'Folder to organize',cChange:'Change',cLevel:'Grouping',cl_strict:'Only groups images that are clearly the same character; one character may be split into several groups',cl_normal:'Recommended',cl_loose:'Splits characters less often, but may mix in similar-looking ones',cStart:'Start',ph_char:'Recognizing characters',ph_group:'Grouping',c_eta:'about {e} left',c_first:'The first run takes a while. You can turn off the screen; progress is kept even if you cancel.',t_hour:'{h} h {m} min',c_done:'Done: {files} images, {groups} character groups',c_rest:'{n} images had no match',c_failed:'{n} images could not be read (skipped)',c_cancelled:'Cancelled. Recognized images are remembered, so the next run continues from here.',c_error:'Failed: {error}',c_none:'No matching characters found. Try "Loose".',cGroupN:'Character {n} · {c} images',cAll:'Show all {n}',cLess:'Show less',e_charModel:'The character model is unavailable. Please download it again',ue_badFile:'The file is incomplete or does not match. Please download it again',ue_inUse:'The model is in use. Stop the current run first',trashClean:'Files are deleted permanently after 30 days in the trash; space is freed then.',trashManual:'Space is freed only after you use "Delete permanently" in the trash.',
 appName:'Duplicate Image Cleaner',settings:'Settings',permTitle:'File access needed',permText:'To read your images and move duplicates to the trash folder, please allow "All files access" in system settings.',permBtn:'Grant access',
 folder:'Folder to scan',pathPh:'Choose or type a folder path',browse:'Browse',range:'Similarity',strict:'Strict',normal:'Normal',loose:'Loose',cancel:'Cancel',scan:'Start scan',ok:'OK',
 th_6:'Only near-identical images; fewest false matches',th_10:'Recommended: duplicates, lower-quality copies and clear variants',th_14:'Also lists images with similar composition; review carefully',
 k_keep:'Keep',k_exact:'Identical',k_same:'Lower-quality copy',k_variant:'Variant / partial edit',k_variantShort:'Variant',k_similar:'Similar',k_rotated:'Rotated / mirrored',k_shared:'Shared image',lg_keep:'chosen by keep rule',lg_safe:'safe to delete',lg_check:'check yourself',
 restore:'Restore all',empty:'Delete forever',prev:'Previous',next:'Next',language:'Language',version:'Version',checkUpdate:'Check for updates',install:'Download & install',
 suggest:'Select suggested',clear:'Clear',toTrash:'Move to trash',vcmp:'Show reference',vslide:'Overlay compare',vsingle:'Single view',vsel:'Select / unselect',vup:'Upscale',close:'Close',thisOne:'This',refOne:'Reference',
 sc_pictures:'Pictures',sc_camera:'Camera',sc_download:'Downloads',sc_screenshots:'Screenshots',sc_all:'All files',sc_desktop:'Desktop',sc_home:'Home',
 up:'⬆ Up one level',noSub:'No subfolders here',selNone:'Nothing selected',selN:'{n} selected, {size}',compare:'[Reference] ',checked:'✔ Selected',refN:'vs {n} · ',
 noDup:'🎉 No duplicate or similar images found',groupN:'Group {n} · {c} images',notDup:'Not duplicates',
 ph_list:'Listing files',ph_analyze:'Analyzing images',ph_compare:'Comparing images',ph_load:'Loading last results',
 m_done:'Scan complete: {files} images, {groups} groups found',m_loaded:'Loaded the last scan results ({date}), {groups} groups',m_cancelled:'Cancelled (analyzed images are cached, next scan will be faster)',m_failed:'Scan failed: {error}',
 m_shareDone:'Found {n} images duplicating or similar to "{name}"',m_shareNone:'No images similar to "{name}" were found',safe:'Safe to clean: {n} files, {size}',
 errsN:'{n} files could not be read (skipped)',trashN:'Trash: {n} files',
 needFolder:'Please choose a folder to scan first',noSafe:'Nothing is safe to delete automatically; please review variants and similar images yourself',
 askTrash:'Delete {n} images, {size} in total?\nThey go to the trash folder first, and you can restore them.',askWhole:'Warning: in {n} groups every image is selected, so nothing will be left in those groups.\nContinue?',stillMove:'Move anyway',
 failedN:'{n} files were not moved:',restored:'Restored {n} files.',restSkip:'{n} stayed in the trash because a file with the same name already exists.',rescan:'Please scan again to refresh the list.',
 askEmpty:'Permanently delete {n} files in the trash and free {size}?\nThis cannot be undone!',
 lowResAsk:'{n} of the images you kept have a low resolution (e.g. {ex}).\nOpen super-resolution to upscale them?',goUpscale:'Open super-resolution',later:'Later',
 u_checking:'Checking…',u_latest:'You have the latest version ({v})',u_available:'New version {v} available (current {c})',u_downloading:'Downloading… {p}%',u_dlDetail:'{d} / {t} · {s}',u_eta:'about {e} left',u_measuring:'Measuring speed…',u_paused_network:'Waiting for a network connection; it will resume automatically',u_paused_wifi:'Waiting for Wi-Fi; it will resume automatically',u_paused_retry:'Connection lost, retrying shortly',u_paused_other:'Download paused; it will resume automatically',u_bgHint:'You can turn off the screen or switch apps; the download continues. Come back here when it finishes to install.',t_min:'{m} min {s} s',t_sec:'{s} s',u_installing:'Downloaded. Tap "Install" in the system dialog.',
 u_needPermission:'Please allow this app to "install unknown apps", then come back and tap "Download & install" again',u_error:'Update failed: {m}',u_browser:'Opened the download page in a new tab',
 ue_network:'No connection, please check your network',ue_timeout:'Connection timed out, please try again later',ue_noRelease:'No version has been released yet',ue_http:'Server error ({d})',ue_notThisApp:'The downloaded file is not an installer for this app',
 ue_notNewer:'The downloaded version is not newer',ue_redirect:'Unexpected download address',ue_storage:'Could not save the installer. Check that your phone has enough free space',ue_cancelled:'Download cancelled',ue_unknown:'Unknown error ({d})',
 e_noFolder:'Folder not found',e_isTrash:'The trash folder cannot be scanned',e_busy:'Another task is running, please wait',e_trashLink:'The trash folder is a link; stopped for safety',e_modified:'The file changed after scanning; please scan again',
 e_notReady:'Choose a folder and wait for the scan to finish first',e_badUrl:'Invalid address, please reopen the app',e_notFound:'Item not found, please scan again',e_badName:'Invalid file name encoding; please rename the file',e_cannotOpen:'No permission to open this folder',
 e_noFile:'The shared image could not be found',e_noUpscale:'Super-resolution is not available in this version',e_tooLarge:'Image too large: the result would exceed 36 megapixels; try 2×',e_upscaleFailed:'Upscaling failed (possibly out of memory; try 2×)',
 e_generic:'Error: {detail}',e_net:'Cannot reach the app core, please reopen the app',
 statsTitle:'Cleanup stats',reset:'Reset',st_scans:'Scans',st_scanned:'Images scanned',st_trashed:'Moved to trash',st_deleted:'Deleted forever',st_restored:'Restored',st_upscaled:'Upscaled',askResetStats:'Reset the cleanup stats to zero?',
 general:'General',thumbSize:'Thumbnail size',thumbS:'Small',thumbM:'Medium',thumbL:'Large',scanSettings:'Scanning',
 rotation:'Detect rotated / mirrored duplicates',rotationHint:'Finds the same image turned or flipped; scanning is slightly slower',
 excludes:'Excluded folders',excludesHint:'These folders (and their subfolders) are never scanned',add:'Add',noneYet:'None yet',remove:'Remove',
 keepTitle:'Keep rule',prefer:'Preferred folders',preferHint:'Within a group, images in these folders are kept first',
 r_resolution:'Highest resolution',r_resolutionHint:'The best-quality image (recommended)',r_size:'Largest file',r_sizeHint:'Usually the least compressed',
 r_oldest:'Oldest',r_oldestHint:'Keeps the earliest file; may keep a lower-quality copy',r_newest:'Newest',r_newestHint:'Keeps the most recently modified file; may keep a lower-quality copy',
 dataTitle:'Results & trash',keepResults:'Keep scan results',keepResultsHint:'Reload the last results when the app reopens, without scanning again',
 autoClean:'Auto-empty trash',autoCleanHint:'Files in the trash for more than 30 days are deleted permanently',about:'About',
 pickFolder:'Choose a folder',chooseThis:'Choose this folder',ruleChanged:'Keep rule updated; it applies from the next scan',
 upTitle:'Super-resolution',upIntro:'Upscale and clean up low-quality images. Results are saved as new files (model and scale added to the name); originals are not changed.',upModel:'Model',upScale:'Scale',upDenoise:'Denoise',
 um_realcugan:'Usually better for anime art (recommended)',um_waifu2x:'More conservative, softer lines',dnOff:'Off',dnLow:'Low',dnHigh:'High',
 upGpu:'Using the phone GPU',upCpu:'GPU not available on this device; using the CPU (slower)',upCount:'{n} / {t} selected',selectAll:'Select all',upStart:'Start',
 upRunning:'Working… {d} / {t}',upDone:'Done: {ok} succeeded, {f} failed',upNone:'Please select at least one image',upOk:'✔ {name} → {out}',ph_hash:'Comparing file contents',aiDiff:'AI variant check',aiDiffHint:'An anime-specific AI model finds variants that pixel comparison misses (new expression, pose or text). The first scan is slower; cropped images are not detected.',autoScan:'Scan in the background while charging',autoScanHint:'Runs only while charging with enough battery, at most every 6 hours, on the last scanned folder; results are ready the next time you open the app',cacheTitle:'Scan cache',cacheHint:'Clear it if results look wrong (e.g. an edited file was not re-analyzed); the next scan re-analyzes every image',clearCache:'Clear',askClearCache:'Clear the scan cache?\nThe next scan will re-analyze every image and take longer.',cacheCleared:'Scan cache cleared'}};
const T=new URLSearchParams(location.search).get('t'),$=s=>document.querySelector(s),PER=20,APP=window.ImgdedupApp||null;
const KIND={keep:'k_keep',exact:'k_exact',same:'k_same',variant:'k_variant',similar:'k_similar',rotated:'k_rotated'};
const RULES=['resolution','size','oldest','newest'],CELL={s:'104px',m:'150px',l:'220px'};
let L='zh-Hant',langLoaded=false,sel=new Map(),page=0,total=0,timer=null,files=new Map(),view=null,last=false,busy=false,releases='',dlgResolve=null,
 stateCache={},lastUpd=null,chipData=[],cfg={},upItems=[],upSel=new Set(),upOpt={model:'realcugan',scale:2,denoise:'low'},jobWasRunning=false,fpResolve=null,fpPath='',menuResolve=null,groupInfo={},cPage=0,cTotal=0,cLast=false,cDir='',lastModel=null,rev=null,pollFails=0,shareWait='';
function detectLang(){const n=(navigator.language||'').toLowerCase();if(n.startsWith('zh'))return /cn|sg|hans/.test(n)?'zh-Hans':'zh-Hant';return n?'en':'zh-Hant'}
function t(k,a){let s=(I18N[L]&&I18N[L][k])||I18N['zh-Hant'][k]||k;if(a)for(const x in a)s=s.split('{'+x+'}').join(a[x]);return s}
const mb=n=>n>=1073741824?(n/1073741824).toFixed(2)+' GB':(n/1048576).toFixed(n<10485760?2:1)+' MB';
class AppError extends Error{constructor(code,args){super(code);this.code=code;this.args=args||{}}}
async function api(u,body){let r;try{r=await fetch(u,{method:body?'POST':'GET',headers:{'X-Token':T,'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined})}catch(e){throw new AppError('net')}
 let j={};try{j=await r.json()}catch(e){}if(!r.ok)throw new AppError(j.code||'generic',j.args||{detail:r.status});return j}
function errText(e){return e instanceof AppError?t('e_'+e.code,e.args):t('e_generic',{detail:e.message})}
function ask(msg,o={}){return new Promise(r=>{if(dlgResolve)dlgResolve(false);dlgResolve=r;$('#dlgMsg').textContent=msg;const y=$('#dlgYes');y.textContent=o.ok||t('ok');y.className=o.danger?'danger':'primary';
 $('#dlgNo').textContent=o.cancel||t('cancel');$('#dlgNo').hidden=o.cancel===null;$('#dlg').hidden=false})}
const tell=m=>ask(m,{cancel:null});
function closeDlg(v){$('#dlg').hidden=true;const r=dlgResolve;dlgResolve=null;if(r)r(v)}
const run=fn=>async(...a)=>{try{await fn(...a)}catch(e){tell(errText(e))}};
function el(tag,props,...kids){const e=Object.assign(document.createElement(tag),props||{});e.append(...kids);return e}
const src=(kind,id)=>`/${kind}?id=${id}&t=${T}`;
const scanMedia=list=>{if(APP&&list&&list.length)try{APP.mediaScan(JSON.stringify(list))}catch(e){}};
function segPaint(box,val){for(const b of box.querySelectorAll('button'))b.classList.toggle('on',(b.dataset.v||b.dataset.lang)===String(val))}
function fmtDate(sec){try{return new Date(sec*1000).toLocaleString(L==='en'?'en':L==='zh-Hans'?'zh-CN':'zh-TW',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit'})}catch(e){return ''}}
// ── 頁面切換 ──
let current='home',homeTab='home';
function show(name){current=name;for(const s of ['home','chars','settings','upscale','about'])$('#'+s).hidden=s!==name;const top=name==='home'||name==='chars';if(top)homeTab=name;$('#gear').hidden=!top;$('#back').hidden=top;$('#modes').hidden=!top;segPaint($('#modes'),name);
 $('#info').hidden=name!=='settings';
 $('#title').textContent=top?t('appName'):name==='settings'?t('settings'):name==='about'?t('about'):t('upTitle');
 $('#bar').hidden=name!=='home'||!stateCache.groups||stateCache.scanning;scrollTo(0,0);if(name==='settings')paintSettings();if(name==='upscale')paintUpscale();if(name==='chars')paintChars()}
// ── 語言 ──
function applyLang(){document.documentElement.lang=L;for(const e of document.querySelectorAll('[data-t]'))e.textContent=t(e.dataset.t);
 $('#path').placeholder=t('pathPh');document.title=t('appName');show(current);segPaint($('#langs'),L);
 paintChips();paintSel();paintThreshold();if(lastUpd)paintUpdate(lastUpd);if(stateCache.version)paintState(stateCache);if(files.size)run(loadGroups)();if(cTotal)run(loadChars)();if(view&&!$('#view').hidden)paintView()}
async function setLang(l){L=l;applyLang();if(APP)try{APP.setLanguage(l)}catch(e){}await saveSetting({lang:l})}
async function saveSetting(patch){const prev=!!cfg.autoScan;cfg=await api('/api/settings',patch);stateCache.settings=cfg;applyCfg();
 if(APP&&APP.setAutoScan&&prev!==!!cfg.autoScan)try{APP.setAutoScan(!!cfg.autoScan)}catch(e){}}
function applyCfg(){document.documentElement.style.setProperty('--cell',CELL[cfg.thumb]||CELL.m);paintThreshold();if(current==='settings')paintSettings()}
// ── 相似範圍 ──
function paintThreshold(){const v=cfg.threshold||10;segPaint($('#thSeg'),v);$('#thHint').textContent=t('th_'+v)}
// ── 資料夾 ──
async function browse(p){const d=await api('/api/ls?path='+encodeURIComponent(p));if(d.path)$('#path').value=d.path;const box=$('#dirs');box.hidden=false;box.replaceChildren();
 if(d.parent)box.append(el('button',{textContent:t('up'),onclick:run(()=>browse(d.parent))}));
 for(const x of d.dirs)box.append(el('button',{textContent:'📁 '+x.name,onclick:run(()=>browse(x.path))}));
 if(!d.dirs.length)box.append(el('div',{className:'empty',textContent:t('noSub')}))}
function paintChips(){$('#chips').replaceChildren(...chipData.map(x=>el('button',{className:'chip',textContent:t('sc_'+x.name),onclick:run(()=>browse(x.path))})))}
async function loadChips(){chipData=await api('/api/shortcuts');paintChips()}
// 通用資料夾選擇視窗
async function fpGo(p){const d=await api('/api/ls?path='+encodeURIComponent(p));fpPath=d.path;$('#fpPath').textContent=d.path;const box=$('#fpDirs');box.replaceChildren();
 if(d.parent)box.append(el('button',{textContent:t('up'),onclick:run(()=>fpGo(d.parent))}));
 for(const x of d.dirs)box.append(el('button',{textContent:'📁 '+x.name,onclick:run(()=>fpGo(x.path))}));
 if(!d.dirs.length)box.append(el('div',{className:'empty',textContent:t('noSub')}))}
function pickFolder(start){return new Promise(async r=>{fpResolve=r;$('#fp').hidden=false;try{await fpGo(start||'')}catch(e){await fpGo('')}})}
// 選單視窗：傳回選到的值，取消則為 undefined
function choose(title,list,cur){return new Promise(r=>{if(menuResolve)menuResolve();menuResolve=r;$('#menuTitle').textContent=title;
 $('#menuOpts').replaceChildren(...list.map(x=>el('button',{className:'opt'+(x.v===cur?' on':''),onclick:()=>closeMenu(x.v)},el('span',{className:'dot'}),
  el('div',null,el('div',{textContent:x.name}),...(x.hint?[el('div',{className:'dim',textContent:x.hint})]:[])))));$('#menu').hidden=false;
 const on=$('#menuOpts .on');if(on)on.scrollIntoView({block:'nearest'})})}
function closeMenu(v){$('#menu').hidden=true;const r=menuResolve;menuResolve=null;if(r)r(v)}
function closeFp(v){$('#fp').hidden=true;const r=fpResolve;fpResolve=null;if(r)r(v)}
// ── 勾選與檢視 ──
function paintSel(){let n=0;for(const s of sel.values())n+=s;$('#sel').textContent=sel.size?t('selN',{n:sel.size,size:mb(n)}):t('selNone');$('#trash').disabled=!sel.size;
 for(const c of document.querySelectorAll('.item')){const on=sel.has(+c.dataset.id);c.classList.toggle('on',on);c.querySelector('input').checked=on}}
const kindOf=f=>f.external?'k_shared':KIND[f.kind];
function toggle(f,on){if(f.external)return;if(on===undefined)on=!sel.has(f.id);on?sel.set(f.id,f.size):sel.delete(f.id);paintSel()}
function openView(f){view={f,alt:false,slide:false,x:50};$('#view').hidden=false;paintView()}
function paintView(){const ref=files.get(view.f.partner),f=view.alt&&ref?ref:view.f;
 $('#vinfo').textContent=view.slide&&ref?`${t('thisOne')}：${view.f.w}×${view.f.h}　${t('refOne')}：${ref.w}×${ref.h}\n${view.f.rel}`
  :`${view.alt?t('compare'):''}${f.char?'':t(kindOf(f))+'　'}${f.w}×${f.h}　${mb(f.size)}${sel.has(f.id)?'　'+t('checked'):''}\n${f.rel}`;
 $('#vsingle').hidden=view.slide;$('#vcmpBox').hidden=!view.slide;
 if(view.slide&&ref){$('#vA').src=src('full',view.f.id);$('#vB').src=src('full',ref.id);paintSlide()}else $('#vsingle').src=src('full',f.id);
 $('#vcmp').hidden=!ref||view.slide;$('#vslide').hidden=!ref;$('#vslide').textContent=view.slide?t('vsingle'):t('vslide');
 $('#vup').hidden=!stateCache.canUpscale||view.slide||!!f.char||!!f.external;$('#vsel').hidden=!!f.char||!!f.external}
function paintSlide(){const x=view.x;$('#vB').style.clipPath=`inset(0 0 0 ${x}%)`;$('#vline').style.left=x+'%';$('#vknob').style.left=x+'%'}
function slideAt(e){const r=$('#vcmpBox').getBoundingClientRect();view.x=Math.max(0,Math.min(100,(e.clientX-r.left)/r.width*100));paintSlide()}
{const box=$('#vcmpBox');let drag=false;box.addEventListener('pointerdown',e=>{drag=true;box.setPointerCapture(e.pointerId);slideAt(e)});
 box.addEventListener('pointermove',e=>{if(drag)slideAt(e)});box.addEventListener('pointerup',()=>drag=false);box.addEventListener('pointercancel',()=>drag=false)}
async function loadGroups(){const d=await api(`/api/groups?offset=${page*PER}&limit=${PER}`);total=d.total;groupInfo=d;paintFilters();
 if(page&&page*PER>=total){page=Math.max(0,Math.ceil(total/PER)-1);return loadGroups()}
 files=new Map();const box=$('#groups');box.replaceChildren();
 if(!total&&['done','loaded'].includes(stateCache.message))box.append(el('div',{className:'card empty',textContent:t(d.all?'noMatch':'noDup')}));
 d.groups.forEach((g,i)=>{const grid=el('div',{className:'grid'});const pos=new Map(g.files.map((f,k)=>[f.id,k+1]));
  g.files.forEach((f,k)=>{f.partner=f.ref_id||(g.files.find(x=>x.ref_id===f.id)||{}).id;files.set(f.id,f);const cb=el('input',{type:'checkbox',disabled:!!f.external,onchange:e=>toggle(f,e.target.checked)});
   const ref=f.ref_id&&pos.has(f.ref_id)?t('refN',{n:pos.get(f.ref_id)}):'';
   const card=el('div',{className:'item'},el('img',{src:src('thumb',f.id),loading:'lazy',onclick:()=>openView(f)}),
    el('label',null,cb,`${k+1}. `,el('span',{className:'tag '+(f.external?'shared':f.kind),textContent:t(kindOf(f))}),el('div',{className:'dim',textContent:`${ref}${f.w}×${f.h}・${mb(f.size)}`}),el('div',{className:'dim',textContent:f.rel})));
   card.dataset.id=f.id;grid.append(card)});
  box.append(el('div',{className:'card'},el('div',{className:'row'},el('b',{textContent:t('groupN',{n:page*PER+i+1,c:g.files.length}),style:'flex:1'}),
   el('button',{textContent:t('notDup'),className:'small',hidden:g.files.every(f=>f.kind==='keep'||f.kind==='exact'),onclick:run(async()=>{await api('/api/ignore',{gid:g.gid});for(const f of g.files)sel.delete(f.id);await refresh()})})),grid))});
 $('#pager').hidden=total<=PER;$('#pageN').textContent=`${page+1} / ${Math.max(1,Math.ceil(total/PER))}`;$('#prev').disabled=!page;$('#next').disabled=(page+1)*PER>=total;paintSel()}
// ── 排序與篩選 ──
function dirName(d){return d==='.'?t('f_root'):d}
function paintFilters(){const g=groupInfo,k=g.kind||'all',d=g.dir||'';$('#filters').hidden=!g.all||!!stateCache.scanning;
 $('#fSort').textContent='⇅ '+t('s_'+(cfg.sortBy||'save'));
 $('#fKind').textContent=t('f_kind')+(k==='all'?'':'：'+t(KIND[k]))+' ▾';$('#fKind').classList.toggle('on',k!=='all');
 $('#fDir').textContent=t('f_dir')+(d?'：'+dirName(d):'')+' ▾';$('#fDir').classList.toggle('on',!!d);
 $('#fClear').hidden=k==='all'&&!d;$('#fClear').textContent=t('fClear')+'（'+t('filtered',{n:g.total,all:g.all})+'）'}
// 篩選改變時清掉勾選，避免刪到現在看不見的圖片；只改排序則保留
async function setView(patch){if('filterKind' in patch||'filterDir' in patch)sel.clear();page=0;await saveSetting(patch);await loadGroups()}
// ── 找同一個角色 ──
function fmtLong(sec){return sec>=3600?t('t_hour',{h:Math.floor(sec/3600),m:Math.floor(sec%3600/60)}):fmtDur(sec)}
function charDir(){return cDir||(stateCache.char&&stateCache.char.root)||$('#path').value.trim()||stateCache.root||''}
function paintChars(){const c=stateCache.char;if(!c)return;const has=c.model===true;
 $('#cModel').hidden=has;$('#cPick').hidden=!has;$('#cDelRow').hidden=!has||c.running||!(APP&&APP.deleteModel);paintModel();
 $('#cPath').textContent=charDir()||t('noneYet');segPaint($('#cLevel'),cfg.charLevel||'normal');$('#cLevelHint').textContent=t('cl_'+(cfg.charLevel||'normal'));
 for(const b of [...document.querySelectorAll('#cLevel button'),$('#cBrowse')])b.disabled=c.running;
 $('#cStart').hidden=c.running;$('#cStop').hidden=!c.running;$('#cProg').hidden=!c.running;
 if(c.total){$('#cProg').max=c.total;$('#cProg').value=c.done}else $('#cProg').removeAttribute('value');
 const a=c.args||{};let m='';
 if(c.running)m=`${t('ph_'+c.phase)}… ${c.total?c.done+' / '+c.total:''}`+(c.eta!=null&&c.phase==='char'?'・'+t('c_eta',{e:fmtLong(c.eta)}):'')+(c.phase==='char'||c.phase==='analyze'?'\n'+t('c_first'):'');
 else if(c.message==='done')m=(c.groups?t('c_done',{files:a.files,groups:c.groups}):t('c_none'))+(a.rest?'\n'+t('c_rest',{n:a.rest}):'')+(a.failed?'\n'+t('c_failed',{n:a.failed}):'');
 else if(c.message==='cancelled')m=t('c_cancelled');else if(c.message==='failed')m=t('c_error',{error:a.code?t('e_'+a.code):a.error});
 $('#cMsg').textContent=m;$('#cMsg').hidden=!m}
function paintModel(){const c=stateCache.char||{},d=lastModel||{state:'idle'},app=!!(APP&&APP.downloadModel),dl=d.state==='downloading',busy=dl||d.state==='verifying';
 $('#cModelText').textContent=app?t('cModelText'):t(c.model===null?'cModelNone':'cModelPc');$('#cModelGet').hidden=!app||busy;$('#cModelStop').hidden=!dl;
 $('#cModelProg').hidden=!busy;if(dl)$('#cModelProg').value=d.percent||0;else $('#cModelProg').removeAttribute('value');
 $('#cModelMsg').textContent=dl?dlText(d)+'\n'+t('md_bg'):d.state==='verifying'?t('md_verifying'):d.state==='error'?t('md_error',{m:t('ue_'+(d.code||'unknown'),{d:d.detail||''})}):''}
async function onModel(d){lastModel=d;if(d.state==='error'&&d.code==='inUse')tell(t('ue_inUse'));if(d.state==='ready'||d.state==='idle')await poll();if(current==='chars')paintChars()}
function faceImg(f){return el('img',{src:src('thumb',f.id),loading:'lazy',alt:f.rel,onclick:()=>{files.set(f.id,f);openView(f)}})}
async function loadChars(){const d=await api(`/api/chars?offset=${cPage*PER}&limit=${PER}`);cTotal=d.total;
 if(cPage&&cPage*PER>=cTotal){cPage=Math.max(0,Math.ceil(cTotal/PER)-1);return loadChars()}
 $('#cGroups').replaceChildren(...d.groups.filter(g=>g.count).map(g=>{const grid=el('div',{className:'faces'},...g.files.map(f=>faceImg({...f,char:true})));
  const more=el('button',{className:'small',hidden:g.count<=g.files.length});let open=false;more.textContent=t('cAll',{n:g.count});
  more.onclick=run(async()=>{open=!open;const list=open?(await api('/api/chars/group?index='+g.index)).files:g.files;
   grid.replaceChildren(...list.map(f=>faceImg({...f,char:true})));more.textContent=open?t('cLess'):t('cAll',{n:g.count})});
  return el('div',{className:'card'},el('div',{className:'row'},el('b',{textContent:t('cGroupN',{n:g.index+1,c:g.count}),style:'flex:1'}),more),grid)}));
 $('#cPager').hidden=cTotal<=PER;$('#cPageN').textContent=`${cPage+1} / ${Math.max(1,Math.ceil(cTotal/PER))}`;$('#cPrev').disabled=!cPage;$('#cNext').disabled=(cPage+1)*PER>=cTotal}
async function startChars(){const p=charDir();if(!p)return tell(t('needFolder'));await api('/api/chars',{path:p});cPage=0;cLast=true;$('#cGroups').replaceChildren();$('#cPager').hidden=true;await tick()}
// ── 狀態 ──
function paintState(s){$('#ver').textContent=APP?APP.version():s.version;
 $('#status').hidden=!s.root;$('#cancel').hidden=!s.scanning||s.phase==='load';$('#scan').disabled=s.scanning;$('#prog').hidden=!s.scanning;
 const a=Object.assign({groups:s.groups},s.messageArgs||{});if(a.time)a.date=fmtDate(a.time);
 $('#msg').textContent=s.scanning?`${t('ph_'+s.phase)}… ${s.total?s.done+' / '+s.total:''}`:(s.message?t('m_'+s.message,a):'')+(s.suggested?'\n'+t('safe',{n:s.suggested,size:mb(s.suggestedBytes)}):'');
 $('#legend').hidden=s.scanning||!s.groups;
 if(s.total){$('#prog').max=s.total;$('#prog').value=s.done}else $('#prog').removeAttribute('value');
 $('#errs').hidden=!s.errorCount;$('#errs summary').textContent=t('errsN',{n:s.errorCount});$('#errs div').textContent=s.errors.map(e=>e.rel+'：'+(e.code?t('e_'+e.code):e.error)).join('；');
 $('#trashRow').hidden=s.scanning||!s.trash;$('#trashN').textContent=t('trashN',{n:s.trash});
 $('#bar').hidden=s.scanning||!s.groups||current!=='home';if(current==='settings')paintStats();if(current==='upscale')paintJob();if(current==='chars')paintChars()}
async function poll(){const s=await api('/api/state');stateCache=s;releases=s.releases;cfg=s.settings;
 if(!langLoaded){langLoaded=true;L=cfg.lang||detectLang();applyCfg();applyLang();if(APP)try{APP.setLanguage(L)}catch(e){}}
 if(rev!==null&&rev!==s.rev){sel.clear();page=0;last=true;$('#view').hidden=true}rev=s.rev;   // 清單已換過一批（例如背景掃描），畫面上的舊編號作廢
 if(s.root&&!$('#path').value)$('#path').value=s.root;paintState(s);
 const working=s.scanning||!!(s.job&&s.job.running)||s.char.running;
 if(APP&&working!==busy){busy=working;try{APP.setBusy(busy)}catch(e){}}
 if(s.job&&!s.job.running&&jobWasRunning){jobWasRunning=false;scanMedia(s.job.changed)}
 if(s.job&&s.job.running)jobWasRunning=true;
 clearTimeout(timer);if(working)timer=setTimeout(tick,700);
 if(s.scanning)$('#filters').hidden=true;else if(last||!$('#groups').childElementCount)await loadGroups();last=s.scanning;
 if(!s.char.running&&(cLast||(s.char.groups&&!$('#cGroups').childElementCount)))await loadChars();cLast=s.char.running}
// 輪詢偶爾失敗（例如手機一時忙不過來）時再試幾次，否則進度會永遠停在那裡
async function tick(){try{await poll();pollFails=0}catch(e){if(++pollFails<6)timer=setTimeout(tick,1500);else{pollFails=0;tell(errText(e))}}}
async function refresh(){await poll();await loadGroups()}
function checkPerm(){if(!APP)return true;const ok=APP.hasStorage();$('#perm').hidden=ok;$('#pick').hidden=!ok;if(ok&&!chipData.length)run(loadChips)();return ok}
// ── 設定頁 ──
function paintStats(){const s=stateCache.stats||{};const cell=(k,v)=>el('div',{className:'stat'},el('b',{textContent:v}),el('span',{textContent:t(k)}));
 $('#stats').replaceChildren(cell('st_scans',s.scans||0),cell('st_scanned',s.scanned||0),cell('st_trashed',`${s.trashed||0}・${mb(s.trashedBytes||0)}`),
  cell('st_deleted',`${s.deleted||0}・${mb(s.deletedBytes||0)}`),cell('st_restored',s.restored||0),cell('st_upscaled',s.upscaled||0))}
function folderList(box,key){const list=cfg[key]||[];box.replaceChildren(...(list.length?list.map(p=>el('div',{className:'folder'},el('span',{textContent:p}),
  el('button',{textContent:'✕',title:t('remove'),onclick:run(()=>saveSetting({[key]:list.filter(x=>x!==p)}))}))):[el('div',{className:'dim',textContent:t('noneYet')})]))}
function paintSettings(){paintStats();segPaint($('#langs'),L);segPaint($('#thumbSeg'),cfg.thumb||'m');
 $('#swRotation').classList.toggle('on',!!cfg.rotation);$('#swAuto').classList.toggle('on',!!cfg.autoScan);$('#swAi').classList.toggle('on',!!cfg.aiDiff);$('#aiRow').hidden=!stateCache.canAi;$('#autoRow').hidden=!(APP&&APP.setAutoScan);$('#swKeep').classList.toggle('on',!!cfg.keepResults);$('#swClean').classList.toggle('on',!!cfg.trashAutoClean);
 folderList($('#excludeList'),'excludes');folderList($('#preferList'),'preferDirs');
 $('#ruleOpts').replaceChildren(...RULES.map(r=>el('button',{className:'opt'+(cfg.keepRule===r?' on':''),onclick:run(async()=>{await saveSetting({keepRule:r});if(stateCache.groups)tell(t('ruleChanged'))})},
  el('span',{className:'dot'}),el('div',null,el('div',{textContent:t('r_'+r)}),el('div',{className:'dim',textContent:t('r_'+r+'Hint')})))))}
async function addFolder(key){const p=await pickFolder($('#path').value||stateCache.root||'');if(p)await saveSetting({[key]:[...(cfg[key]||[]),p]})}
// ── 超解析度 ──
function openUpscale(items){upItems=items.map(x=>({id:x.id,rel:x.rel,w:x.w,h:x.h}));upSel=new Set(upItems.map(x=>x.id));show('upscale')}
function paintUpscale(){segPaint($('#upModel'),upOpt.model);segPaint($('#upScale'),upOpt.scale);segPaint($('#upDenoise'),upOpt.denoise);
 $('#upModelHint').textContent=t('um_'+upOpt.model);$('#upDevice').textContent=stateCache.gpu?t('upGpu'):t('upCpu');
 $('#upCount').textContent=t('upCount',{n:upSel.size,t:upItems.length});
 $('#upList').replaceChildren(...upItems.map(x=>{const cb=el('input',{type:'checkbox',checked:upSel.has(x.id),onchange:e=>{e.target.checked?upSel.add(x.id):upSel.delete(x.id);paintUpscale()}});
  return el('div',{className:'upitem'+(upSel.has(x.id)?' on':'')},el('img',{src:src('thumb',x.id),loading:'lazy'}),el('label',null,cb,`${x.w}×${x.h}`,el('div',{className:'dim',textContent:x.rel})))}));
 paintJob()}
function paintJob(){const j=stateCache.job;const running=!!(j&&j.running);$('#upStart').hidden=running;$('#upCancel').hidden=!running;
 $('#upJob').hidden=!j;if(!j)return;$('#upMsg').textContent=running?t('upRunning',{d:j.done,t:j.total}):t('upDone',{ok:j.ok,f:j.failed});
 $('#upProg').value=j.total?j.done/j.total*100:0;$('#upCur').textContent=j.current||'';
 $('#upResults').replaceChildren(...j.results.map(r=>el('div',{className:'result',textContent:r.out?t('upOk',{name:r.rel,out:r.out}):'✕ '+r.rel+'：'+t('e_'+r.code,{detail:r.detail||''})})))}
// ── 更新 ──
function fmtMB(b){return (b/1048576).toFixed(b>=104857600?0:1)+' MB'}
function fmtDur(sec){sec=Math.max(1,Math.round(sec));return sec>=60?t('t_min',{m:Math.floor(sec/60),s:sec%60}):t('t_sec',{s:sec})}
function dlText(d){let m=t('u_downloading',{p:d.percent||0});if(!(d.total>0))return m;
 const sp=d.paused?t('u_paused_'+(d.pauseReason||'other')):d.speed>=0?fmtMB(d.speed)+'/s':t('u_measuring');m+='\n'+t('u_dlDetail',{d:fmtMB(d.done),t:fmtMB(d.total),s:sp});
 return !d.paused&&d.speed>0?m+'\n'+t('u_eta',{e:fmtDur((d.total-d.done)/d.speed)}):m}
function paintUpdate(d){lastUpd=d;const p=$('#updProg');p.hidden=d.state!=='downloading';$('#upd').disabled=['checking','downloading'].includes(d.state);
 $('#inst').hidden=!['available','needPermission','error'].includes(d.state)||!d.canInstall;$('#inst').disabled=false;
 let m='';
 if(d.state==='checking')m=t('u_checking');else if(d.state==='latest')m=t('u_latest',{v:d.latest||''});
 else if(d.state==='available')m=t('u_available',{v:d.latest,c:d.current})+(d.notes?'\n'+d.notes:'');
 else if(d.state==='downloading'){m=dlText(d);p.value=d.percent||0;
  m+='\n'+t('u_bgHint')}
 else if(d.state==='installing')m=t('u_installing');else if(d.state==='needPermission')m=t('u_needPermission');
 else if(d.state==='error')m=t('u_error',{m:t('ue_'+(d.code||'unknown'),{d:d.detail||''})});
 $('#updMsg').textContent=m}
// ── 分享進來的圖片 ──
async function handleShare(path){if(!path)return;show('home');if(!checkPerm()){shareWait=path;return}const root=$('#path').value.trim()||stateCache.root||'/storage/emulated/0';
 $('#path').value=root;sel.clear();page=0;$('#groups').replaceChildren();last=true;await api('/api/share',{path,root});await tick()}
window.appEvent=(name,d)=>{if(name==='update')paintUpdate(d||{});if(name==='model')run(onModel)(d||{});if(name==='resume'){const ok=checkPerm();run(async()=>{await tick();if(ok&&shareWait){const p=shareWait;shareWait='';await handleShare(p)}})()}if(name==='share'&&langLoaded)run(takeShare)()};
// 分享的路徑只從 App 取一次（取走就清掉），不會重複處理
async function takeShare(){if(APP&&APP.takeShare)await handleShare(APP.takeShare())}
window.appBack=()=>{if(!$('#dlg').hidden){closeDlg(false);return true}if(!$('#menu').hidden){closeMenu();return true}if(!$('#fp').hidden){closeFp(null);return true}
 if(!$('#view').hidden){if(view&&view.slide){view.slide=false;paintView();return true}$('#view').hidden=true;return true}
 if(current!=='home'){show(current==='about'?'settings':current==='chars'||current==='upscale'?'home':homeTab);return true}if(!$('#dirs').hidden){$('#dirs').hidden=true;return true}return false};
// ── 按鈕 ──
$('#dlgYes').onclick=()=>closeDlg(true);$('#dlgNo').onclick=()=>closeDlg(false);
$('#fpYes').onclick=()=>closeFp(fpPath);$('#fpNo').onclick=()=>closeFp(null);
$('#gear').onclick=()=>show('settings');$('#info').onclick=()=>show('about');$('#back').onclick=()=>show(current==='about'?'settings':current==='upscale'?'home':homeTab);
for(const b of document.querySelectorAll('#modes button'))b.onclick=()=>show(b.dataset.v);
$('#menuNo').onclick=()=>closeMenu();
$('#fSort').onclick=run(async()=>{const v=await choose(t('s_title'),['save','size','newest','oldest','folder'].map(k=>({v:k,name:t('s_'+k),hint:t('s_'+k+'Hint')})),cfg.sortBy);if(v)await setView({sortBy:v})});
$('#fKind').onclick=run(async()=>{const v=await choose(t('f_kind'),['all','exact','same','variant','similar','rotated'].map(k=>({v:k,name:k==='all'?t('f_all'):t(KIND[k])})),groupInfo.kind);if(v)await setView({filterKind:v})});
$('#fDir').onclick=run(async()=>{const d=await api('/api/dirs');const v=await choose(t('f_dir'),[{v:'',name:t('f_all')},...d.dirs.map(x=>({v:x.path,name:dirName(x.path),hint:t('f_groups',{n:x.groups})}))],groupInfo.dir);if(v!==undefined)await setView({filterDir:v})});
$('#fClear').onclick=run(()=>setView({filterKind:'all',filterDir:''}));
$('#cBrowse').onclick=run(async()=>{const p=await pickFolder(charDir());if(p){cDir=p;paintChars()}});
for(const b of document.querySelectorAll('#cLevel button'))b.onclick=run(async()=>{if(b.dataset.v===cfg.charLevel)return;await saveSetting({charLevel:b.dataset.v});paintChars();
 const c=stateCache.char;if(c.message==='done'&&c.root===charDir())await startChars()});
$('#cStart').onclick=run(startChars);$('#cStop').onclick=run(()=>api('/api/chars/cancel',{}));
$('#cPrev').onclick=run(async()=>{cPage--;await loadChars();scrollTo(0,0)});$('#cNext').onclick=run(async()=>{cPage++;await loadChars();scrollTo(0,0)});
$('#cModelGet').onclick=()=>APP.downloadModel();$('#cModelStop').onclick=()=>APP.cancelModel();
$('#cModelDel').onclick=run(async()=>{if(await ask(t('askModelDel'),{ok:t('cModelDel'),danger:true}))APP.deleteModel()});
for(const b of document.querySelectorAll('#langs button'))b.onclick=run(()=>setLang(b.dataset.lang));
for(const b of document.querySelectorAll('#thSeg button'))b.onclick=run(()=>saveSetting({threshold:+b.dataset.v}));
for(const b of document.querySelectorAll('#thumbSeg button'))b.onclick=run(()=>saveSetting({thumb:b.dataset.v}));
$('#swRotation').onclick=run(()=>saveSetting({rotation:!cfg.rotation}));$('#swKeep').onclick=run(()=>saveSetting({keepResults:!cfg.keepResults}));
$('#swClean').onclick=run(()=>saveSetting({trashAutoClean:!cfg.trashAutoClean}));
$('#swAuto').onclick=run(()=>saveSetting({autoScan:!cfg.autoScan}));
$('#swAi').onclick=run(()=>saveSetting({aiDiff:!cfg.aiDiff}));
$('#clearCache').onclick=run(async()=>{if(!await ask(t('askClearCache'),{ok:t('clearCache'),danger:true}))return;await api('/api/cache/clear',{});tell(t('cacheCleared'))});
$('#addExclude').onclick=run(()=>addFolder('excludes'));$('#addPrefer').onclick=run(()=>addFolder('preferDirs'));
$('#statsReset').onclick=run(async()=>{if(await ask(t('askResetStats'),{ok:t('reset'),danger:true})){await api('/api/stats/reset',{});await poll()}});
for(const b of document.querySelectorAll('#upModel button'))b.onclick=()=>{upOpt.model=b.dataset.v;paintUpscale()};
for(const b of document.querySelectorAll('#upScale button'))b.onclick=()=>{upOpt.scale=+b.dataset.v;paintUpscale()};
for(const b of document.querySelectorAll('#upDenoise button'))b.onclick=()=>{upOpt.denoise=b.dataset.v;paintUpscale()};
$('#upAll').onclick=()=>{upSel=upSel.size===upItems.length?new Set():new Set(upItems.map(x=>x.id));paintUpscale()};
$('#upStart').onclick=run(async()=>{if(!upSel.size)return tell(t('upNone'));await api('/api/upscale',{ids:[...upSel],...upOpt});jobWasRunning=true;await tick()});
$('#upCancel').onclick=run(()=>api('/api/upscale/cancel',{}));
$('#permBtn').onclick=()=>APP&&APP.requestStorage();
$('#upd').onclick=()=>{if(APP)APP.checkUpdate();else{window.open(releases,'_blank');$('#updMsg').textContent=t('u_browser')}};
$('#inst').onclick=()=>{$('#inst').disabled=true;APP.installUpdate()};
$('#browse').onclick=run(()=>$('#dirs').hidden?browse($('#path').value):($('#dirs').hidden=true));
$('#scan').onclick=run(async()=>{if(!$('#path').value.trim())return tell(t('needFolder'));await api('/api/scan',{path:$('#path').value.trim(),threshold:cfg.threshold||10});
 sel.clear();page=0;$('#dirs').hidden=true;$('#groups').replaceChildren();$('#pager').hidden=true;last=true;await tick()});
$('#cancel').onclick=run(()=>api('/api/cancel',{}));
$('#suggest').onclick=run(async()=>{const d=await api('/api/suggested');for(const [id,s] of d.files)sel.set(id,s);paintSel();if(!d.files.length)tell(t('noSafe'))});
$('#clear').onclick=()=>{sel.clear();paintSel()};
$('#trash').onclick=run(async()=>{let bytes=0;for(const b of sel.values())bytes+=b;
 if(!await ask(t('askTrash',{n:sel.size,size:mb(bytes)})+'\n'+t(cfg.trashAutoClean?'trashClean':'trashManual'),{ok:t('toTrash'),danger:true}))return;const ids=[...sel.keys()];let r=await api('/api/trash',{ids});
 if(r.needConfirm){if(!await ask(t('askWhole',{n:r.needConfirm}),{ok:t('stillMove'),danger:true}))return;r=await api('/api/trash',{ids,force:true})}
 scanMedia(r.changed);sel.clear();await refresh();
 if(r.failed.length)await tell(t('failedN',{n:r.failed.length})+'\n'+r.failed.slice(0,8).map(f=>f.rel+'：'+(f.code?t('e_'+f.code):f.error)).join('\n'));
 if(stateCache.canUpscale&&r.lowRes&&r.lowRes.length){const x=r.lowRes[0];
  if(await ask(t('lowResAsk',{n:r.lowRes.length,ex:`${x.w}×${x.h}`}),{ok:t('goUpscale'),cancel:t('later')}))openUpscale(r.lowRes)}});
$('#restore').onclick=run(async()=>{const r=await api('/api/restore',{});scanMedia(r.changed);await poll();tell(t('restored',{n:r.restored})+(r.skipped?'\n'+t('restSkip',{n:r.skipped}):'')+'\n'+t('rescan'))});
$('#empty').onclick=run(async()=>{if(!await ask(t('askEmpty',{n:stateCache.trash,size:mb(stateCache.trashBytes||0)}),{ok:t('empty'),danger:true}))return;scanMedia((await api('/api/empty',{confirm:true})).changed);await poll()});
$('#prev').onclick=run(async()=>{page--;await loadGroups();scrollTo(0,0)});$('#next').onclick=run(async()=>{page++;await loadGroups();scrollTo(0,0)});
$('#vclose').onclick=()=>{$('#view').hidden=true};$('#vcmp').onclick=()=>{view.alt=!view.alt;paintView()};
$('#vslide').onclick=()=>{view.slide=!view.slide;view.alt=false;view.x=50;paintView()};
$('#vsel').onclick=()=>{const ref=files.get(view.f.partner);toggle(view.alt&&ref?ref:view.f);paintView()};
$('#vup').onclick=()=>{const ref=files.get(view.f.partner),f=view.alt&&ref?ref:view.f;$('#view').hidden=true;openUpscale([f])};
L=detectLang();applyLang();if(checkPerm()&&!APP)run(loadChips)();
run(async()=>{await poll();await takeShare()})();
</script></body></html>"""


def make_handler(app, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype="application/json; charset=utf-8", cache="no-store"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()      # ensure_ascii：怪檔名也能安全傳輸
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def allowed(self, query):
            port = self.server.server_address[1]
            host_ok = self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")
            given = self.headers.get("X-Token") or query.get("t", [""])[0]
            return host_ok and secrets.compare_digest(given.encode(), token.encode())

        def handle_request(self, post):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path == "/favicon.ico":
                return self.send(204, b"", "image/x-icon")
            if not self.allowed(q):
                return self.send(403, {"code": "badUrl"})
            app.last_active = time.time()
            try:
                p = url.path
                if post:
                    if self.headers.get("X-Token") is None:
                        return self.send(403, {"code": "badUrl"})
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if p == "/api/scan":
                        app.start_scan(body["path"], body.get("threshold", 10))
                        return self.send(200, {})
                    if p == "/api/cancel":
                        app.cancel.set()
                        return self.send(200, {})
                    if p == "/api/trash":
                        return self.send(200, app.move_to_trash(body["ids"], body.get("force") is True))
                    if p == "/api/ignore":
                        return self.send(200, app.ignore_group(body["gid"]))
                    if p == "/api/lang":
                        return self.send(200, app.set_settings({"lang": body.get("lang")}))
                    if p == "/api/settings":
                        return self.send(200, app.set_settings(body))
                    if p == "/api/cache/clear":
                        return self.send(200, app.clear_cache())
                    if p == "/api/stats/reset":
                        return self.send(200, app.reset_stats())
                    if p == "/api/upscale":
                        return self.send(200, app.start_upscale(body["ids"], body.get("model"),
                                                                body.get("scale"), body.get("denoise")))
                    if p == "/api/upscale/cancel":
                        app.job_cancel.set()
                        return self.send(200, {})
                    if p == "/api/share":
                        return self.send(200, app.find_similar(body["path"], body["root"]))
                    if p == "/api/chars":
                        return self.send(200, app.start_chars(body["path"]))
                    if p == "/api/chars/cancel":
                        app.char_cancel.set()
                        return self.send(200, {})
                    if p == "/api/restore":
                        return self.send(200, app.restore())
                    if p == "/api/empty" and body.get("confirm") is True:
                        return self.send(200, app.empty_trash())
                else:
                    if p == "/":
                        return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
                    if p == "/api/state":
                        return self.send(200, app.state())
                    if p == "/api/shortcuts":
                        return self.send(200, shortcuts())
                    if p == "/api/ls":
                        return self.send(200, list_dirs(q.get("path", [""])[0]))
                    if p == "/api/suggested":
                        with app.lock:                    # 有篩選時只勾選看得到的群組
                            out = [(f["id"], f["size"]) for _, g in app.view_groups()[0] for f in g if is_safe(f)]
                        return self.send(200, {"files": out})
                    if p == "/api/groups":
                        off, lim = int(q["offset"][0]), int(q["limit"][0])
                        keys = ("id", "ref_id", "kind", "rel", "w", "h", "size", "external")
                        with app.lock:
                            items, kind, folder = app.view_groups()
                            page = [{"gid": gid, "files": [{k: f.get(k) for k in keys} for f in g]}
                                    for gid, g in items[off:off + lim]]
                            return self.send(200, {"total": len(items), "all": len(app.groups), "groups": page,
                                                   "kind": kind, "dir": folder})
                    if p == "/api/dirs":
                        return self.send(200, {"dirs": app.group_dirs()})
                    if p == "/api/chars":
                        return self.send(200, app.char_page(int(q["offset"][0]), int(q["limit"][0]), 12))
                    if p == "/api/chars/group":
                        return self.send(200, app.char_group(int(q["index"][0])))
                    if p in ("/thumb", "/full"):
                        i = int(q["id"][0])
                        f = app.by_id.get(i) or app.char_by_id.get(i)
                        if not f:
                            return self.send(404, {"code": "notFound"})
                        ext = os.path.splitext(f["path"])[1].lower()
                        if p == "/full" and ext not in (".tif", ".tiff", ".heic", ".heif"):
                            with open(f["path"], "rb") as fh:
                                ctype = mimetypes.guess_type("x" + ext)[0] or "image/jpeg"
                                return self.send(200, fh.read(), ctype)
                        size = 360 if p == "/thumb" else 2000
                        img = load_rgb(f["path"], size)[0]
                        img.thumbnail((size, size))
                        buf = io.BytesIO()
                        img.save(buf, "JPEG", quality=85)
                        return self.send(200, buf.getvalue(), "image/jpeg", "private, max-age=600")
                return self.send(404, {"code": "notFound"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except UserError as e:
                self.send(400, {"code": e.code, "args": e.args_})
            except Exception as e:
                self.send(400, {"code": "generic", "args": {"detail": f"{type(e).__name__}: {e}"}})

        def do_GET(self):
            self.handle_request(False)

        def do_POST(self):
            self.handle_request(True)

    return Handler


def start_server(db_path, version=None, port=0, workers=None, app=None):
    """在背景執行緒啟動網頁伺服器，回傳完整網址（Android app 使用）"""
    global VERSION, _APP
    if version:
        VERSION = str(version)
    workers = workers or min(6, os.cpu_count() or 2)
    app = app or _APP or App(db_path, max(1, workers))
    _APP = app
    token = secrets.token_urlsafe(18)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app, token))
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, token))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name="imgdedup-http").start()
    return f"http://127.0.0.1:{server.server_address[1]}/?t={token}", app, server


def main():
    ap = argparse.ArgumentParser(description="重複 / 相似圖片清理工具")
    ap.add_argument("folder", nargs="?", help="啟動後直接掃描的資料夾")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--db", default=os.path.join(os.path.expanduser("~"), ".imgdedup.db"))
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 2))
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")     # 非中文的 Windows 主控台印不出中文時不要當掉

    url, app, server = start_server(args.db, port=args.port, workers=args.workers)
    if args.folder:
        app.start_scan(args.folder, 10)
    print(f"請用瀏覽器開啟：\n{url}\n按 Ctrl+C 結束", flush=True)
    if not args.no_browser:
        if shutil.which("termux-open-url"):
            subprocess.Popen(["termux-open-url", url])
        else:
            webbrowser.open(url)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()
        print("\n已結束")


def _java_thumbs():
    try:
        from java import jclass   # Chaquopy 提供
        t = jclass("io.github.mac430.imgdedup.Thumbs")
        return t if t.available() else None
    except Exception:
        return None


def _android_setup(db_path, version):
    global THUMBS, IS_ANDROID, VERSION, _APP
    IS_ANDROID = True
    if version:
        VERSION = str(version)
    if THUMBS is None:
        THUMBS = _java_thumbs()
    if _APP is None:
        _APP = App(db_path, min(6, os.cpu_count() or 2))
    return _APP


def android_start(db_path, version):
    """給 App 外殼呼叫：只回傳網址字串"""
    app = _android_setup(db_path, version)
    return start_server(db_path, version=version, app=app)[0]


def android_background_scan(db_path, version):
    """充電時的背景掃描（WorkManager 呼叫）。回傳 JSON 字串"""
    app = _android_setup(db_path, version)
    app.ready.wait(180)
    cfg = app.settings()
    root = cfg["lastRoot"]
    if not cfg["autoScan"] or not root or not os.path.isdir(root):
        return json.dumps({"skipped": "off"})
    if time.time() - app.last_active < 600:
        return json.dumps({"skipped": "inUse"})       # 有人正在用介面，不要打斷
    app.background = True
    try:
        app.start_scan(root, cfg["threshold"])
        while app.scanning:
            time.sleep(1)
    except UserError as e:
        return json.dumps({"skipped": e.code})
    finally:
        app.background = False
    with app.lock:
        message = app.message
        if message != "done" and not app.scanning:       # 被系統中斷：把上次的結果載回來，不要讓畫面變成空的
            app.root = None
        else:
            sug = sum(1 for g in app.groups.values() for f in g if is_safe(f))
            return json.dumps({"groups": len(app.groups), "suggested": sug, "message": message})
    app.load_results()
    with app.lock:
        app.root = app.root or root
    return json.dumps({"skipped": message})


def android_cancel_background():
    """系統要求停止背景掃描（例如拔掉充電線）。使用者自己按的掃描不受影響"""
    if _APP is not None and _APP.background:
        _APP.cancel.set()


def android_working():
    """前景服務用來判斷工作是否結束（網頁被關掉時沒有人會通知它）"""
    app = _APP
    return bool(app and (app.scanning or app.char["running"] or (app.job and app.job["running"])))


if __name__ == "__main__":
    main()
