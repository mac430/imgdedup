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
import io
import itertools
import json
import mimetypes
import os
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import webbrowser
from collections import OrderedDict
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
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS

EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif"}
try:  # 選用：安裝 pillow-heif 後支援 HEIC
    from pillow_heif import register_heif_opener
    register_heif_opener()
    EXTS |= {".heic", ".heif"}
except ImportError:
    pass

TRASH = "_dedup_trash"
CACHE_VERSION = 1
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


# ───────────────────────── 影像分析 ─────────────────────────

def load_rgb(source, target):
    """讀圖 → 依 EXIF 轉正、透明處補白、轉 RGB。回傳 (圖, 原寬, 原高, 是否動圖, 是否有透明區域)"""
    im = Image.open(source)
    w, h = im.size
    orientation = im.getexif().get(0x0112, 1)
    animated = bool(getattr(im, "is_animated", False))
    if im.format == "JPEG":
        im.draft("RGB", (target, target))   # 大幅加快大張 JPEG 解碼
    im = ImageOps.exif_transpose(im)
    if orientation in (5, 6, 7, 8):
        w, h = h, w
    if im.mode.startswith("I;16"):
        im = Image.fromarray((np.asarray(im) >> 8).astype(np.uint8))
    alpha = False
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        alpha = im.getchannel("A").getextrema()[0] < 250
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    return im.convert("RGB"), w, h, animated, alpha


_k = np.arange(8)[:, None]
_n = np.arange(32)[None, :]
_DCT = 2 * np.cos(np.pi * _k * (2 * _n + 1) / 64)


def phash(img):
    """回傳 (64-bit 雜湊, 是否幾乎全單色)"""
    px = np.asarray(img.convert("L").resize((32, 32), LANCZOS), dtype=np.float64)
    low = _DCT @ px @ _DCT.T
    bits = (low > np.median(low)).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big"), bool(px.std() < 4)


def analyze(path):
    with open(path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    img, w, h, animated, alpha = load_rgb(io.BytesIO(data), SIG)
    ph, flat = phash(img)
    return {"sha": sha, "phash": f"{ph:016x}", "w": w, "h": h,
            "flat": int(flat), "animated": int(animated), "alpha": int(alpha)}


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


if hasattr(np, "bitwise_count"):
    def popcount(x):
        return np.bitwise_count(x).astype(np.int16)
else:
    _TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.int16)

    def popcount(x):
        return _TABLE[x.view(np.uint8).reshape(-1, 8)].sum(axis=1)


# ───────────────────────── 掃描與分組 ─────────────────────────

def open_db(path):
    db = sqlite3.connect(path, timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, size INT, mtime INT,"
               " ver INT, sha TEXT, phash TEXT, w INT, h INT, flat INT, animated INT, alpha INT)")
    db.execute("CREATE TABLE IF NOT EXISTS ignored(a TEXT, b TEXT, PRIMARY KEY(a, b))")
    return db


def walk_images(root):
    seen = set()
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs
                   if not d.startswith(".") and d != TRASH
                   and not (d in ("data", "obb") and os.path.basename(base) == "Android")]
        for name in names:
            if name.startswith(".") or os.path.splitext(name)[1].lower() not in EXTS:
                continue
            p = os.path.join(base, name)
            if os.path.islink(p):
                continue
            try:
                st = os.stat(p)
            except OSError:
                continue
            if st.st_ino:                      # 同一實體檔（硬連結）只算一次
                key = (st.st_dev, st.st_ino)
                if key in seen:
                    continue
                seen.add(key)
            yield p, st


def collect(root, db_path, progress, cancel, workers):
    db = open_db(db_path)
    progress("列出檔案", 0, 0)
    found = list(walk_images(root))
    files, errors, todo = [], [], []
    cols = ("sha", "phash", "w", "h", "flat", "animated", "alpha")
    for p, st in found:
        try:
            p.encode("utf-8")
        except UnicodeEncodeError:
            errors.append({"rel": os.path.relpath(p, root).encode("utf-8", "replace").decode(),
                           "error": "檔名編碼異常，請先重新命名"})
            continue
        base = {"path": p, "rel": os.path.relpath(p, root), "size": st.st_size, "mtime": st.st_mtime_ns}
        row = db.execute("SELECT sha,phash,w,h,flat,animated,alpha FROM files WHERE path=? AND size=?"
                         " AND mtime=? AND ver=?", (p, st.st_size, st.st_mtime_ns, CACHE_VERSION)).fetchone()
        if row:
            files.append({**base, **dict(zip(cols, row))})
        else:
            todo.append(base)

    def work(base):
        if cancel.is_set():
            return base, None, None
        try:
            return base, analyze(base["path"]), None
        except Exception as e:  # 壞檔不該讓整次掃描中斷
            return base, None, f"{type(e).__name__}: {e}"

    total = len(found)
    done = len(files)
    progress("分析圖片", done, total)
    with ThreadPoolExecutor(workers) as pool:
        for base, info, err in pool.map(work, todo):
            done += 1
            if info:
                files.append({**base, **info})
                db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                           (base["path"], base["size"], base["mtime"], CACHE_VERSION,
                            *(info[c] for c in cols)))
                if done % 200 == 0:
                    db.commit()
            elif err:
                errors.append({"rel": base["rel"], "error": err})
            progress("分析圖片", done, total)
    db.commit()
    db.close()
    return files, errors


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


def quality_key(f):
    """愈前面愈值得保留：解析度高 → 檔案大 → 檔名短 → 時間舊"""
    return (-f["w"] * f["h"], -f["size"], len(os.path.basename(f["path"])), f["mtime"], f["path"])


def build_groups(files, threshold, ignored, progress=None, cancel=None, workers=4):
    by_sha = {}
    for f in sorted(files, key=quality_key):
        by_sha.setdefault(f["sha"], []).append(f)
    reps = [v[0] for v in by_sha.values()]          # 已依品質排序
    elig = [f for f in reps if not f["flat"] and not f["animated"]]
    hashes = np.array([int(f["phash"], 16) for f in elig], dtype=np.uint64)
    free = np.ones(len(elig), dtype=bool)
    cache = SigCache()
    clusters, used = [], set()

    def blocked(a, b):
        return tuple(sorted((a["sha"], b["sha"]))) in ignored

    def relation(a, b):
        if blocked(a, b):
            return None
        if abs(a["w"] * b["h"] / (a["h"] * b["w"]) - 1) > ASPECT_TOL:
            return None
        sa, sb = cache.get(a["path"]), cache.get(b["path"])
        if sa is None or sb is None:
            return None
        kind = compare(sa, sb, bin(int(a["phash"], 16) ^ int(b["phash"], 16)).count("1"))
        if kind == "same" and a["alpha"] != b["alpha"]:
            return "variant"      # 一張去背、一張有底色，不建議自動刪
        return kind

    with ThreadPoolExecutor(workers) as pool:
        for i, head in enumerate(elig):
            if cancel is not None and cancel.is_set():
                break
            if progress and (i % 50 == 0 or i == len(elig) - 1):
                progress("比對相似圖片", i + 1, len(elig))
            if not free[i]:
                continue
            free[i] = False
            near = np.nonzero((popcount(hashes ^ hashes[i]) <= threshold) & free)[0]
            if not len(near):
                continue
            list(pool.map(lambda f: cache.get(f["path"]), [head] + [elig[j] for j in near]))
            members = [(head, "keep", None)]
            for j in near:
                kind = relation(head, elig[j])
                if kind:
                    free[j] = False
                    members.append((elig[j], kind, head))
            if len(members) == 1:
                continue
            # 群組內再找一次：差分本身的低畫質版，要指向那張差分而不是主圖
            versions, final = [head], [members[0]]
            for f, kind, ref in members[1:]:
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
    groups.sort(key=lambda g: -sum(f["size"] for f in g if f["kind"] in ("exact", "same")))
    return groups


# ───────────────────────── 應用程式狀態 ─────────────────────────

class App:
    def __init__(self, db_path, workers):
        self.db_path, self.workers = db_path, workers
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.root, self.threshold = None, 10
        self.scanning, self.phase, self.done, self.total = False, "", 0, 0
        self.groups, self.errors, self.by_id, self.message = OrderedDict(), [], {}, ""
        self._ids = itertools.count(1)
        open_db(db_path).close()

    def ignored(self):
        db = open_db(self.db_path)
        rows = set(db.execute("SELECT a,b FROM ignored").fetchall())
        db.close()
        return rows

    def add_group(self, files):
        ids = {}
        for f in files:
            f["id"] = f.get("id") or next(self._ids)
            ids[f["path"]] = f["id"]
            self.by_id[f["id"]] = f
        for f in files:
            f["ref_id"] = ids.get(f["ref"])
        self.groups[next(self._ids)] = files

    def start_scan(self, root, threshold):
        root = os.path.realpath(os.path.expanduser(root))
        if not os.path.isdir(root):
            raise ValueError("找不到這個資料夾")
        if TRASH in root.split(os.sep):
            raise ValueError("不能掃描回收區")
        with self.lock:
            if self.scanning:
                raise ValueError("正在掃描中")
            self.scanning, self.root, self.threshold = True, root, max(0, min(int(threshold), 20))
            self.groups, self.errors, self.by_id, self.message = OrderedDict(), [], {}, ""
            self.cancel.clear()
        threading.Thread(target=self._scan, daemon=True).start()

    def _progress(self, phase, done, total):
        self.phase, self.done, self.total = phase, done, total

    def _scan(self):
        try:
            files, errors = collect(self.root, self.db_path, self._progress, self.cancel, self.workers)
            groups = [] if self.cancel.is_set() else build_groups(
                files, self.threshold, self.ignored(), self._progress, self.cancel, self.workers)
            with self.lock:
                self.errors = errors
                if self.cancel.is_set():
                    self.message = "已取消（分析過的圖片有記錄，下次會更快）"
                else:
                    for g in groups:
                        self.add_group(g)
                    self.message = f"掃描完成：共 {len(files)} 張圖片"
        except Exception as e:
            self.message = f"掃描失敗：{type(e).__name__}: {e}"
        finally:
            self.scanning = False

    def state(self):
        with self.lock:
            sug = [f for g in self.groups.values() for f in g if f["kind"] in ("exact", "same")]
            return {"version": VERSION, "releases": RELEASES_URL, "root": self.root, "scanning": self.scanning, "phase": self.phase,
                    "done": self.done, "total": self.total, "message": self.message,
                    "groups": len(self.groups), "suggested": len(sug),
                    "suggestedBytes": sum(f["size"] for f in sug),
                    "errors": self.errors[:30], "errorCount": len(self.errors),
                    "trash": len(self.read_manifest())}

    # ── 回收區 ──
    def trash_dir(self):
        d = os.path.join(self.root, TRASH)
        if os.path.islink(d):
            raise ValueError("回收區是捷徑，為安全起見停止操作")
        return d

    def read_manifest(self):
        if not self.root:
            return []
        try:
            with open(os.path.join(self.root, TRASH, "manifest.jsonl"), encoding="utf-8") as f:
                items = [json.loads(line) for line in f if line.strip()]
            trash = os.path.join(self.root, TRASH)
            return [x for x in items if os.path.exists(os.path.join(trash, x["trash"]))]
        except (OSError, ValueError, KeyError):
            return []

    def move_to_trash(self, ids, force):
        with self.lock:
            if self.scanning:
                raise ValueError("掃描中，請稍候")
            ids = {int(i) for i in ids if int(i) in self.by_id}
            wiped = [g for g in self.groups.values() if all(f["id"] in ids for f in g)]
            if wiped and not force:
                return {"needConfirm": len(wiped)}
            trash = self.trash_dir()
            changed = []
            os.makedirs(trash, exist_ok=True)
            open(os.path.join(trash, ".nomedia"), "a").close()   # Android 相簿不顯示回收區
            batch = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
            moved, failed = set(), []
            with open(os.path.join(trash, "manifest.jsonl"), "a", encoding="utf-8") as log:
                for i in ids:
                    f = self.by_id[i]
                    try:
                        st = os.stat(f["path"])
                        if (st.st_size, st.st_mtime_ns) != (f["size"], f["mtime"]):
                            raise OSError("掃描後檔案已被修改，請重新掃描")
                        dest_rel = os.path.join(batch, f["rel"])
                        dest = os.path.join(trash, dest_rel)
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        # 先記錄再搬移：中途當掉也還原得回來
                        log.write(json.dumps({"orig": f["rel"], "trash": dest_rel}, ensure_ascii=False) + "\n")
                        log.flush()
                        os.rename(f["path"], dest)
                        moved.add(i)
                        changed += [f["path"], dest]
                    except OSError as e:
                        failed.append({"rel": f["rel"], "error": str(e)})
            self._drop(moved)
            return {"moved": len(moved), "failed": failed, "changed": changed}

    def _drop(self, ids):
        ignored = self.ignored()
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
                for sub in build_groups(rest, self.threshold, ignored, workers=self.workers):
                    self.add_group(sub)
        for i in ids:
            self.by_id.pop(i, None)

    def ignore_group(self, gid):
        with self.lock:
            g = self.groups.pop(int(gid), None)
            if g is None:
                return {}
            shas = sorted({f["sha"] for f in g})
            db = open_db(self.db_path)
            db.executemany("INSERT OR IGNORE INTO ignored VALUES(?,?)", itertools.combinations(shas, 2))
            db.commit()
            db.close()
            for sha in shas:                         # 完全相同的副本仍然要列出
                same = [f for f in g if f["sha"] == sha]
                if len(same) > 1:
                    for sub in build_groups(same, self.threshold, set(), workers=self.workers):
                        self.add_group(sub)
            return {}

    def restore(self):
        with self.lock:
            if self.scanning or not self.root:
                raise ValueError("請先選擇資料夾並等掃描完成")
            trash, left, count, changed = self.trash_dir(), [], 0, []
            root = os.path.realpath(self.root)
            for item in self.read_manifest():
                src = os.path.realpath(os.path.join(trash, item["trash"]))
                dst = os.path.realpath(os.path.join(root, item["orig"]))
                if not (src.startswith(os.path.join(trash, "")) and dst.startswith(os.path.join(root, ""))):
                    continue                          # 紀錄被竄改，忽略
                if not os.path.exists(src):
                    continue
                if os.path.exists(dst):
                    left.append(item)                 # 原位置已有同名檔，不覆蓋
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.rename(src, dst)
                count += 1
                changed += [src, dst]
            with open(os.path.join(trash, "manifest.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in left)
            return {"restored": count, "skipped": len(left), "changed": changed}

    def empty_trash(self):
        with self.lock:
            if self.scanning or not self.root:
                raise ValueError("請先選擇資料夾並等掃描完成")
            d = self.trash_dir()
            changed = [os.path.join(b, n) for b, _, names in os.walk(d) for n in names]
            if os.path.isdir(d):
                shutil.rmtree(d)
            return {"changed": changed}


def list_dirs(path):
    if path == "::drives" and os.name == "nt":
        drives = [f"{c}:\\" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.exists(f"{c}:\\")]
        return {"path": "", "parent": None, "dirs": [{"name": d, "path": d} for d in drives]}
    if not path:
        android = "/storage/emulated/0"
        path = android if os.access(android, os.R_OK) else os.path.expanduser("~")
    path = os.path.abspath(os.path.expanduser(path))
    with os.scandir(path) as it:
        dirs = sorted((e for e in it if e.is_dir() and not e.name.startswith(".") and e.name != TRASH),
                      key=lambda e: e.name.lower())
    parent = os.path.dirname(path)
    if parent == path:
        parent = "::drives" if os.name == "nt" else None
    return {"path": path, "parent": parent, "dirs": [{"name": e.name, "path": e.path} for e in dirs]}


def shortcuts():
    """常用資料夾捷徑（只列出存在的）"""
    phone = "/storage/emulated/0"
    if os.access(phone, os.R_OK):
        items = [("圖片", "Pictures"), ("相機", "DCIM"), ("下載", "Download"),
                 ("截圖", "Pictures/Screenshots"), ("截圖", "DCIM/Screenshots"), ("全部檔案", "")]
        base = phone
    else:
        base = os.path.expanduser("~")
        items = [("圖片", "Pictures"), ("下載", "Downloads"), ("桌面", "Desktop"), ("家目錄", "")]
    out, seen = [], set()
    for name, rel in items:
        path = os.path.join(base, rel) if rel else base
        if os.path.isdir(path) and name not in seen:
            seen.add(name)
            out.append({"name": name, "path": path})
    return out


# ───────────────────────── 網頁介面 ─────────────────────────

PAGE = r"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>重複圖片清理</title><style>
:root{--bg:#f3f4f7;--card:#fff;--fg:#1c1c1e;--dim:#6b6b72;--line:#e2e2e8;--acc:#2563eb;--bad:#dc2626;--chip:#e8eefc;--shade:#0006}
@media(prefers-color-scheme:dark){:root{--bg:#0f0f12;--card:#1b1b21;--fg:#ececf0;--dim:#9a9aa3;--line:#2e2e36;--acc:#60a5fa;--bad:#f87171;--chip:#1e2a40;--shade:#000a}}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Noto Sans TC",sans-serif}
button,input,select{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 14px}
button{cursor:pointer;touch-action:manipulation}button:disabled{opacity:.45}
.primary{background:var(--acc);border-color:var(--acc);color:#fff}.danger{background:var(--bad);border-color:var(--bad);color:#fff}
header{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:4px;padding:8px 8px 8px 14px;background:var(--bg);border-bottom:1px solid var(--line)}
header h1{flex:1;font-size:19px;margin:0;font-weight:650}
.icon{border:0;background:none;font-size:22px;line-height:1;padding:8px 10px;border-radius:50%}
main{padding:12px 12px 140px;max-width:1100px;margin:0 auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px;margin-bottom:12px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.end{justify-content:flex-end}
.dim{color:var(--dim);font-size:13px;word-break:break-all}.label{font-size:13px;color:var(--dim);margin-bottom:4px}
#path{flex:1;min-width:0;width:100%}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin:10px 0 2px}.chip{border:0;border-radius:999px;background:var(--chip);padding:5px 13px;font-size:14px}
#dirs{max-height:300px;overflow:auto;margin-top:8px;border:1px solid var(--line);border-radius:10px}
#dirs button{display:block;width:100%;text-align:left;border:0;border-bottom:1px solid var(--line);border-radius:0;padding:10px 12px}
#dirs button:last-child{border-bottom:0}
progress{width:100%;height:8px;accent-color:var(--acc)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin-top:10px}
.item{border:2px solid var(--line);border-radius:12px;overflow:hidden;background:var(--card)}.item.on{border-color:var(--bad)}
.item img{width:100%;height:150px;object-fit:contain;background:#8882;display:block;cursor:zoom-in}
.item label{display:block;padding:6px 8px;cursor:pointer}.item input{width:19px;height:19px;vertical-align:middle;margin:0 4px 0 0}
.tag{display:inline-block;font-size:12px;border-radius:6px;padding:0 6px;color:#fff}
.keep{background:#16a34a}.exact{background:#dc2626}.same{background:#ea580c}.variant{background:#7c3aed}.similar{background:#64748b}
.legend{display:flex;flex-wrap:wrap;gap:6px 12px;font-size:13px;color:var(--dim);margin-top:8px}
#bar{position:fixed;left:0;right:0;bottom:0;z-index:4;background:var(--card);border-top:1px solid var(--line);padding:10px 12px calc(10px + env(safe-area-inset-bottom))}
#bar .row{max-width:1100px;margin:0 auto}#bar .grow{flex:1}
.overlay{position:fixed;inset:0;z-index:9;display:flex;align-items:center;justify-content:center;background:var(--shade);padding:20px}
.box{background:var(--card);border-radius:16px;padding:18px;max-width:420px;width:100%;box-shadow:0 10px 40px #0005}
#dlgMsg{white-space:pre-line;margin-bottom:16px;max-height:60vh;overflow:auto}
#view{position:fixed;inset:0;background:#000;color:#fff;display:flex;flex-direction:column;z-index:8}
#view img{flex:1;min-height:0;object-fit:contain;width:100%}#view .row{padding:10px;justify-content:center}
#view button{background:#262629;color:#fff;border-color:#3a3a3f}#vinfo{font-size:13px;text-align:center}
.kv{display:flex;justify-content:space-between;align-items:center;padding:6px 0}
.empty{text-align:center;color:var(--dim);padding:28px 8px}
[hidden]{display:none!important}
</style></head><body>
<header><button class="icon" id="back" hidden aria-label="返回">←</button><h1 id="title">重複圖片清理</h1>
<button class="icon" id="gear" aria-label="設定">⚙︎</button></header>
<main>
<section id="home">
<div class="card" id="perm" hidden><b>需要檔案存取權限</b>
<p class="dim" style="margin:6px 0 12px">為了讀取手機裡的圖片並把重複的移到回收區，請在系統設定中允許「所有檔案存取權」。</p>
<button class="primary" id="permBtn">前往授權</button></div>
<div class="card" id="pick"><div class="label">要掃描的資料夾</div>
<div class="row"><input id="path" placeholder="選擇或輸入資料夾路徑" autocomplete="off"><button id="browse">瀏覽</button></div>
<div class="chips" id="chips"></div><div id="dirs" hidden></div>
<div class="row" style="margin-top:12px"><label class="row" style="gap:6px">相似範圍 <select id="th"><option value="6">嚴格</option><option value="10" selected>標準</option><option value="14">寬鬆</option></select></label>
<span style="flex:1"></span><button id="cancel" hidden>取消</button><button id="scan" class="primary">開始掃描</button></div></div>
<div class="card" id="status" hidden><div id="msg"></div><progress id="prog" hidden></progress>
<div class="legend" id="legend" hidden><span><span class="tag keep">建議保留</span> 畫質最好的一張</span><span><span class="tag exact">完全相同</span><span class="tag same">同圖低畫質</span> 可放心刪</span><span><span class="tag variant">差分</span><span class="tag similar">相似</span> 請自己確認</span></div>
<details id="errs" hidden style="margin-top:6px"><summary class="dim"></summary><div class="dim"></div></details>
<div class="row" id="trashRow" hidden style="margin-top:10px"><span id="trashN" style="flex:1"></span><button id="restore">全部還原</button><button id="empty" class="danger">永久刪除</button></div></div>
<div id="groups"></div>
<div class="row" id="pager" hidden style="justify-content:center"><button id="prev">上一頁</button><span id="pageN" class="dim"></span><button id="next">下一頁</button></div>
</section>
<section id="settings" hidden>
<div class="card"><div class="kv"><span>版本號碼</span><b id="ver">—</b></div>
<div class="row" style="margin-top:12px"><button id="upd" class="primary">檢查更新</button><button id="inst" class="primary" hidden>下載並安裝</button></div>
<div class="dim" id="updMsg" style="margin-top:8px;white-space:pre-line"></div><progress id="updProg" hidden max="100" value="0" style="margin-top:8px"></progress></div>
</section>
</main>
<div id="bar" hidden><div class="row"><button id="suggest">勾選建議項</button><button id="clear">清除</button><span class="grow"></span>
<button id="trash" class="danger" disabled>移到回收區</button></div><div class="dim" id="sel" style="max-width:1100px;margin:4px auto 0"></div></div>
<div id="view" hidden><div class="row" id="vinfo"></div><img id="vimg" alt=""><div class="row"><button id="vcmp">切換對照圖</button><button id="vsel">勾選 / 取消</button><button id="vclose">關閉</button></div></div>
<div id="dlg" class="overlay" hidden><div class="box"><div id="dlgMsg"></div><div class="row end"><button id="dlgNo">取消</button><button id="dlgYes" class="primary">確定</button></div></div></div>
<script>
const T=new URLSearchParams(location.search).get('t'),$=s=>document.querySelector(s),PER=20,APP=window.ImgdedupApp||null;
const NAMES={keep:'建議保留',exact:'完全相同',same:'同圖低畫質',variant:'差分／局部不同',similar:'整體相似'};
let sel=new Map(),page=0,total=0,timer=null,files=new Map(),view=null,last=false,busy=false,releases='',dlgResolve=null,stateCache={};
const mb=n=>(n/1048576).toFixed(n<10485760?2:1)+' MB';
async function api(u,body){const r=await fetch(u,{method:body?'POST':'GET',headers:{'X-Token':T,'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined});
 const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
function ask(msg,o={}){return new Promise(r=>{if(dlgResolve)dlgResolve(false);dlgResolve=r;$('#dlgMsg').textContent=msg;const y=$('#dlgYes');y.textContent=o.ok||'確定';y.className=o.danger?'danger':'primary';
 $('#dlgNo').textContent=o.cancel||'取消';$('#dlgNo').hidden=o.cancel===null;$('#dlg').hidden=false})}
const tell=m=>ask(m,{cancel:null});
function closeDlg(v){$('#dlg').hidden=true;const r=dlgResolve;dlgResolve=null;if(r)r(v)}
const run=fn=>async(...a)=>{try{await fn(...a)}catch(e){tell(e.message)}};
function el(tag,props,...kids){const e=Object.assign(document.createElement(tag),props||{});e.append(...kids);return e}
const src=(kind,id)=>`/${kind}?id=${id}&t=${T}`;
const scanMedia=r=>{if(APP&&r&&r.changed&&r.changed.length)try{APP.mediaScan(JSON.stringify(r.changed))}catch(e){}};
// ── 資料夾 ──
async function browse(p){const d=await api('/api/ls?path='+encodeURIComponent(p));if(d.path)$('#path').value=d.path;const box=$('#dirs');box.hidden=false;box.replaceChildren();
 if(d.parent)box.append(el('button',{textContent:'⬆ 上一層',onclick:run(()=>browse(d.parent))}));
 for(const x of d.dirs)box.append(el('button',{textContent:'📁 '+x.name,onclick:run(()=>browse(x.path))}));
 if(!d.dirs.length)box.append(el('div',{className:'empty',textContent:'這裡沒有子資料夾'}))}
async function loadChips(){const c=await api('/api/shortcuts');$('#chips').replaceChildren(...c.map(x=>el('button',{className:'chip',textContent:x.name,onclick:run(()=>browse(x.path))})))}
// ── 勾選與檢視 ──
function paintSel(){let n=0;for(const s of sel.values())n+=s;$('#sel').textContent=sel.size?`已勾選 ${sel.size} 個，共 ${mb(n)}`:'尚未勾選';$('#trash').disabled=!sel.size;
 for(const c of document.querySelectorAll('.item')){const on=sel.has(+c.dataset.id);c.classList.toggle('on',on);c.querySelector('input').checked=on}}
function toggle(f,on){if(on===undefined)on=!sel.has(f.id);on?sel.set(f.id,f.size):sel.delete(f.id);paintSel()}
function openView(f){view={f,alt:false};$('#view').hidden=false;paintView()}
function paintView(){const f=view.alt?files.get(view.f.ref_id):view.f;$('#vimg').src=src('full',f.id);
 $('#vinfo').textContent=`${view.alt?'【對照圖】':''}${NAMES[f.kind]}　${f.w}×${f.h}　${mb(f.size)}${sel.has(f.id)?'　✔ 已勾選':''}\n${f.rel}`;
 $('#vcmp').hidden=!files.has(view.f.ref_id)}
async function loadGroups(){const d=await api(`/api/groups?offset=${page*PER}&limit=${PER}`);total=d.total;
 if(page&&page*PER>=total){page=Math.max(0,Math.ceil(total/PER)-1);return loadGroups()}
 files=new Map();const box=$('#groups');box.replaceChildren();
 if(!total&&stateCache.message&&stateCache.message.startsWith('掃描完成'))box.append(el('div',{className:'card empty',textContent:'🎉 沒有找到重複或相似的圖片'}));
 d.groups.forEach((g,i)=>{const grid=el('div',{className:'grid'});const pos=new Map(g.files.map((f,k)=>[f.id,k+1]));
  g.files.forEach((f,k)=>{files.set(f.id,f);const cb=el('input',{type:'checkbox',onchange:e=>toggle(f,e.target.checked)});
   const ref=f.ref_id&&pos.has(f.ref_id)?`對照 ${pos.get(f.ref_id)}・`:'';
   const card=el('div',{className:'item'},el('img',{src:src('thumb',f.id),loading:'lazy',onclick:()=>openView(f)}),
    el('label',null,cb,`${k+1}. `,el('span',{className:'tag '+f.kind,textContent:NAMES[f.kind]}),el('div',{className:'dim',textContent:`${ref}${f.w}×${f.h}・${mb(f.size)}`}),el('div',{className:'dim',textContent:f.rel})));
   card.dataset.id=f.id;grid.append(card)});
  box.append(el('div',{className:'card'},el('div',{className:'row'},el('b',{textContent:`第 ${page*PER+i+1} 組・${g.files.length} 張`,style:'flex:1'}),
   el('button',{textContent:'這組不是重複',hidden:g.files.every(f=>f.kind==='keep'||f.kind==='exact'),onclick:run(async()=>{await api('/api/ignore',{gid:g.gid});for(const f of g.files)sel.delete(f.id);await refresh()})})),grid))});
 $('#pager').hidden=total<=PER;$('#pageN').textContent=`${page+1} / ${Math.max(1,Math.ceil(total/PER))}`;$('#prev').disabled=!page;$('#next').disabled=(page+1)*PER>=total;paintSel()}
// ── 狀態 ──
async function poll(){const s=await api('/api/state');stateCache=s;releases=s.releases;$('#ver').textContent=APP?APP.version():s.version;
 if(s.root&&!$('#path').value)$('#path').value=s.root;
 $('#status').hidden=!s.root;$('#cancel').hidden=!s.scanning;$('#scan').disabled=s.scanning;$('#prog').hidden=!s.scanning;
 const found=s.message.startsWith('掃描完成')?`，找到 ${s.groups} 組`:'';
 $('#msg').textContent=s.scanning?`${s.phase}… ${s.total?s.done+' / '+s.total:''}`:`${s.message}${found}${s.suggested?`\n可放心清理：${s.suggested} 個，${mb(s.suggestedBytes)}`:''}`;
 $('#msg').style.whiteSpace='pre-line';$('#legend').hidden=s.scanning||!s.groups;
 if(s.total){$('#prog').max=s.total;$('#prog').value=s.done}else $('#prog').removeAttribute('value');
 $('#errs').hidden=!s.errorCount;$('#errs summary').textContent=`${s.errorCount} 個檔案讀不了（已略過）`;$('#errs div').textContent=s.errors.map(e=>e.rel+'：'+e.error).join('；');
 $('#trashRow').hidden=s.scanning||!s.trash;$('#trashN').textContent=`回收區：${s.trash} 個檔案`;
 $('#bar').hidden=s.scanning||!s.groups||!$('#settings').hidden;
 if(APP&&s.scanning!==busy){busy=s.scanning;try{APP.setBusy(busy)}catch(e){}}
 clearTimeout(timer);if(s.scanning)timer=setTimeout(run(poll),700);else if(last||!$('#groups').childElementCount)await loadGroups();last=s.scanning}
async function refresh(){await poll();await loadGroups()}
function checkPerm(){if(!APP)return true;const ok=APP.hasStorage();$('#perm').hidden=ok;$('#pick').hidden=!ok;if(ok&&!$('#chips').childElementCount)run(loadChips)();return ok}
// ── 設定與更新 ──
function showSettings(on){$('#home').hidden=on;$('#settings').hidden=!on;$('#gear').hidden=on;$('#back').hidden=!on;$('#title').textContent=on?'設定':'重複圖片清理';
 $('#bar').hidden=on||!stateCache.groups||stateCache.scanning;scrollTo(0,0)}
function paintUpdate(d){const m=$('#updMsg'),p=$('#updProg');p.hidden=d.state!=='downloading';$('#upd').disabled=['checking','downloading'].includes(d.state);
 $('#inst').hidden=!['available','needPermission','error'].includes(d.state)||!d.canInstall;$('#inst').disabled=false;
 const t={checking:'正在檢查…',latest:`目前已是最新版本（${d.latest||''}）`,available:`有新版本 ${d.latest}（目前 ${d.current}）${d.notes?'\n'+d.notes:''}`,
  downloading:`下載中… ${d.percent||0}%`,installing:'下載完成，請在系統視窗中按「安裝」',
  needPermission:'請允許本 App「安裝未知應用程式」，回來後再按一次「下載並安裝」',error:'更新失敗：'+(d.message||'')}[d.state]||'';
 m.textContent=t;if(d.state==='downloading')p.value=d.percent||0}
window.appEvent=(name,d)=>{if(name==='update')paintUpdate(d||{});if(name==='resume'){checkPerm();run(poll)()}};
window.appBack=()=>{if(!$('#dlg').hidden){closeDlg(false);return true}if(!$('#view').hidden){$('#view').hidden=true;return true}
 if(!$('#settings').hidden){showSettings(false);return true}if(!$('#dirs').hidden){$('#dirs').hidden=true;return true}return false};
// ── 按鈕 ──
$('#dlgYes').onclick=()=>closeDlg(true);$('#dlgNo').onclick=()=>closeDlg(false);
$('#gear').onclick=()=>showSettings(true);$('#back').onclick=()=>showSettings(false);
$('#permBtn').onclick=()=>APP&&APP.requestStorage();
$('#upd').onclick=()=>{if(APP)APP.checkUpdate();else{window.open(releases,'_blank');$('#updMsg').textContent='已在新分頁開啟下載頁面'}};
$('#inst').onclick=()=>{$('#inst').disabled=true;APP.installUpdate()};
$('#browse').onclick=run(()=>$('#dirs').hidden?browse($('#path').value):($('#dirs').hidden=true));
$('#scan').onclick=run(async()=>{if(!$('#path').value.trim())return tell('請先選擇要掃描的資料夾');await api('/api/scan',{path:$('#path').value.trim(),threshold:+$('#th').value});
 sel.clear();page=0;$('#dirs').hidden=true;$('#groups').replaceChildren();$('#pager').hidden=true;last=true;await poll()});
$('#cancel').onclick=run(()=>api('/api/cancel',{}));
$('#suggest').onclick=run(async()=>{const d=await api('/api/suggested');for(const [id,s] of d.files)sel.set(id,s);paintSel();if(!d.files.length)tell('沒有可放心刪除的項目，差分和相似圖請自己判斷')});
$('#clear').onclick=()=>{sel.clear();paintSel()};
$('#trash').onclick=run(async()=>{if(!await ask(`把 ${sel.size} 個檔案移到回收區？\n之後可以全部還原。`,{ok:'移到回收區',danger:true}))return;const ids=[...sel.keys()];let r=await api('/api/trash',{ids});
 if(r.needConfirm){if(!await ask(`注意：有 ${r.needConfirm} 組「整組都被勾選」，移走後那幾組一張都不留。\n確定嗎？`,{ok:'仍要移走',danger:true}))return;r=await api('/api/trash',{ids,force:true})}
 scanMedia(r);sel.clear();await refresh();if(r.failed.length)tell(`${r.failed.length} 個檔案沒有移動：\n`+r.failed.slice(0,8).map(f=>f.rel+'：'+f.error).join('\n'))});
$('#restore').onclick=run(async()=>{const r=await api('/api/restore',{});scanMedia(r);await poll();tell(`已還原 ${r.restored} 個檔案${r.skipped?`，${r.skipped} 個因原位置有同名檔而留在回收區`:''}。\n請重新掃描以更新清單。`)});
$('#empty').onclick=run(async()=>{if(!await ask('永久刪除回收區內所有檔案？\n這個動作無法復原！',{ok:'永久刪除',danger:true}))return;scanMedia(await api('/api/empty',{confirm:true}));await poll()});
$('#prev').onclick=run(async()=>{page--;await loadGroups();scrollTo(0,0)});$('#next').onclick=run(async()=>{page++;await loadGroups();scrollTo(0,0)});
$('#vclose').onclick=()=>$('#view').hidden=true;$('#vcmp').onclick=()=>{view.alt=!view.alt;paintView()};
$('#vsel').onclick=()=>{toggle(view.alt?files.get(view.f.ref_id):view.f);paintView()};
$('#vinfo').style.whiteSpace='pre-line';
if(checkPerm()&&!APP)run(loadChips)();run(poll)();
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
                return self.send(403, {"error": "網址不正確，請用程式顯示的完整網址開啟"})
            try:
                p = url.path
                if post:
                    if self.headers.get("X-Token") is None:
                        return self.send(403, {"error": "缺少權杖"})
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
                        with app.lock:
                            out = [(f["id"], f["size"]) for g in app.groups.values()
                                   for f in g if f["kind"] in ("exact", "same")]
                        return self.send(200, {"files": out})
                    if p == "/api/groups":
                        off, lim = int(q["offset"][0]), int(q["limit"][0])
                        keys = ("id", "ref_id", "kind", "rel", "w", "h", "size")
                        with app.lock:
                            page = [{"gid": gid, "files": [{k: f[k] for k in keys} for f in g]}
                                    for gid, g in itertools.islice(app.groups.items(), off, off + lim)]
                            return self.send(200, {"total": len(app.groups), "groups": page})
                    if p in ("/thumb", "/full"):
                        f = app.by_id.get(int(q["id"][0]))
                        if not f:
                            return self.send(404, {"error": "檔案不在清單中"})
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
                return self.send(404, {"error": "沒有這個功能"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                self.send(400, {"error": str(e)})

        def do_GET(self):
            self.handle_request(False)

        def do_POST(self):
            self.handle_request(True)

    return Handler


def start_server(db_path, version=None, port=0, workers=None):
    """在背景執行緒啟動網頁伺服器，回傳完整網址（Android app 使用）"""
    global VERSION
    if version:
        VERSION = str(version)
    workers = workers or min(6, os.cpu_count() or 2)
    app = App(db_path, max(1, workers))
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


def android_start(db_path, version):
    """給 App 外殼呼叫：只回傳網址字串"""
    return start_server(db_path, version=version)[0]


if __name__ == "__main__":
    main()
