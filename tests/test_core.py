"""核心比對邏輯的自動測試（不需要網路或測試圖檔）

執行：python tests/test_core.py
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app", "src", "main", "python"))
import imgdedup as m  # noqa: E402


def make_images(root):
    rng = np.random.default_rng(7)
    paths = {}
    for name in ("a", "b", "c"):
        small = rng.integers(0, 256, (9, 7, 3), dtype=np.uint8)
        im = Image.fromarray(small).resize((700, 900), Image.BICUBIC)
        p = os.path.join(root, f"{name}.png")
        im.save(p)
        paths[name] = im
    a = paths["a"]
    os.makedirs(os.path.join(root, "sub"))
    a.save(os.path.join(root, "sub", "a_copy.png"))                       # 完全相同
    a.resize((350, 450), Image.LANCZOS).save(os.path.join(root, "a_half.jpg"), quality=85)   # 縮圖
    a.save(os.path.join(root, "a_q40.jpg"), quality=40)                    # 重新壓縮
    v = a.copy()
    ImageDraw.Draw(v).ellipse([330, 300, 370, 330], fill=(250, 20, 40))     # 差分
    v.save(os.path.join(root, "a_variant.png"))
    Image.new("RGB", (400, 400), "white").save(os.path.join(root, "white.png"))
    with open(os.path.join(root, "broken.jpg"), "wb") as f:
        f.write(b"not an image")


def run(root, db):
    files, errors = m.collect(root, db, lambda *a: None, threading.Event(), 2)
    groups = m.build_groups(files, 10, set(), workers=2)
    return files, errors, groups


def check(groups):
    assert len(groups) == 1, [[f["rel"] for f in g] for g in groups]
    kinds = {os.path.basename(f["rel"]): f["kind"] for f in groups[0]}
    assert kinds["a.png"] == "keep", kinds
    assert kinds["a_copy.png"] == "exact", kinds
    assert kinds["a_half.jpg"] == "same", kinds
    assert kinds["a_q40.jpg"] == "same", kinds
    assert kinds["a_variant.png"] == "variant", kinds
    assert "b.png" not in kinds and "c.png" not in kinds


def check_dir_cache(root, db):
    """資料夾沒變就不重新讀；新增、刪除檔案要反映出來；只有大小相同的檔案才算 SHA-256"""
    for d in (root, os.path.join(root, "sub")):
        os.utime(d, (1_700_000_000, 1_700_000_000))        # 剛變動過的資料夾不會記住清單，先把時間往前調
    files, _, groups = run(root, db)
    shas = {os.path.basename(f["rel"]): f["sha"] for f in files}
    assert shas["a.png"] == shas["a_copy.png"] and not shas["a.png"].startswith("u:")
    assert shas["b.png"].startswith("u:"), "大小獨一無二的檔案不必算 SHA-256"

    real, calls = os.scandir, []

    def counting(path="."):
        calls.append(path)
        return real(path)
    os.scandir = counting
    try:
        run(root, db)
        assert not calls, f"資料夾沒變卻重新讀取：{calls}"
        time.sleep(0.05)
        Image.new("RGB", (64, 64), "red").save(os.path.join(root, "sub", "new.png"))
        os.remove(os.path.join(root, "c.png"))
        files, _, _ = run(root, db)
        names = {os.path.basename(f["rel"]) for f in files}
        assert "new.png" in names and "c.png" not in names, names
        assert calls == [os.path.join(root, "sub"), root] or set(calls) == {root, os.path.join(root, "sub")}, calls
    finally:
        os.scandir = real


class FakeAi:
    """假的 AI：只有 b.png 與 b_pose.png 判為同一組差分"""

    def __init__(self):
        self.calls = 0

    def distance(self, a, b):
        self.calls += 1
        names = {os.path.basename(a["path"]), os.path.basename(b["path"])}
        return 0.2 if names == {"b.png", "b_pose.png"} else 0.9


def check_ai(root, db):
    b = Image.open(os.path.join(root, "b.png")).convert("RGB")
    ImageDraw.Draw(b).rectangle([100, 100, 600, 500], fill=(30, 200, 90))   # 指紋差 18：像素比對抓不到
    b.save(os.path.join(root, "b_pose.png"))
    try:
        files, _ = m.collect(root, db, lambda *a: None, threading.Event(), 2)
        check(m.build_groups(files, 10, set(), workers=2))                      # 沒有 AI：結果不變
        fake = FakeAi()
        groups = m.build_groups(files, 10, set(), workers=2, ai=m.PairCache(fake, db))
        kinds = {os.path.basename(f["rel"]): f["kind"] for g in groups for f in g}
        assert kinds.get("b_pose.png") == "variant" and kinds.get("b.png") == "keep", kinds
        assert kinds["a_half.jpg"] == "same" and kinds["a_variant.png"] == "variant", kinds
        assert fake.calls > 0
        again = FakeAi()
        m.build_groups(files, 10, set(), workers=2, ai=m.PairCache(again, db))
        assert again.calls == 0, again.calls                                    # 第二次全部用快取
    finally:
        os.remove(os.path.join(root, "b_pose.png"))


def check_views(root, db):
    """排序、篩選與刪除"""
    app = m.App(db, 2)
    app.ready.wait(30)
    b = Image.open(os.path.join(root, "b.png")).convert("RGB")
    os.makedirs(os.path.join(root, "other", "deep"), exist_ok=True)
    b.save(os.path.join(root, "other", "deep", "b2.png"))
    b.save(os.path.join(root, "other", "b3.png"))
    old = os.path.join(root, "other", "b3.png")
    os.utime(old, (1000, 1000))
    app.start_scan(root, 10)
    while app.scanning:
        time.sleep(0.05)
    assert len(app.groups) == 2, app.message_args

    def view(**patch):
        app.set_settings(patch)
        with app.lock:
            return [g for _, g in app.view_groups()[0]]
    def has(g, name):
        return any(os.path.basename(f["rel"]) == name for f in g)
    assert has(view(sortBy="oldest")[0], "b3.png")
    assert has(view(sortBy="save")[0], "b3.png")                       # 兩份 PNG 副本最占空間
    assert has(view(sortBy="size")[0], "a.png")
    assert len(view(sortBy="folder")) == 2 and len(view(sortBy="newest")) == 2
    only = view(filterKind="variant")
    assert len(only) == 1 and has(only[0], "a_variant.png")
    assert view(filterKind="rotated") == []
    only = view(filterKind="all", filterDir="other")
    assert len(only) == 1 and has(only[0], "b2.png")                    # 子資料夾也算
    assert len(view(filterDir=".")) == 2 and len(view(filterDir="沒有這個")) == 2
    assert {d["path"]: d["groups"] for d in app.group_dirs()}[os.path.join("other", "deep")] == 1
    for bad in ({"sortBy": "x"}, {"filterKind": "x"}, {"charLevel": "x"}):
        try:
            app.set_settings(bad)
            raise AssertionError(bad)
        except m.UserError:
            pass
    ids = [f["id"] for g in view(filterDir="other") for f in g if f["kind"] == "exact"]
    size = sum(app.by_id[i]["size"] for i in ids)
    r = app.move_to_trash(ids, False)
    st = app.state()
    assert r["moved"] == len(ids) == st["trash"] and st["trashBytes"] == size, (r, st["trash"], st["trashBytes"])
    assert app.restore()["restored"] == len(ids)
    shutil.rmtree(os.path.join(root, "other"))


class FakeCcip:
    """假的角色模型：檔名第一個字母相同就是同一個角色"""

    def __init__(self):
        self.calls, self.opened = 0, 0

    def ready(self):
        return True

    def open(self):
        self.opened += 1

    def close(self):
        self.opened -= 1

    def feature(self, rgb):
        self.calls += 1
        small = Image.frombytes("RGB", (m.CCIP_SIZE,) * 2, rgb).resize((16, 16), Image.BOX)
        return np.asarray(small, np.float32).reshape(-1) - 128


def check_chars(root, db):
    app = m.App(db, 2)
    app.ready.wait(30)
    app.ccip = fake = FakeCcip()

    def go():
        app.start_chars(root)
        while app.char["running"]:
            time.sleep(0.02)
        assert app.char["message"] == "done", app.char
        return [sorted(os.path.basename(f["rel"]) for f in g) for g in app.char_groups]
    groups = go()
    assert groups == [["a.png", "a_copy.png", "a_half.jpg", "a_q40.jpg", "a_variant.png"]], groups
    calls = fake.calls
    assert calls and fake.opened == 0                                   # 用完有釋放模型
    assert go() == groups and fake.calls == calls                       # 第二次全部用快取
    again = m.App(db, 2)
    again.ready.wait(30)
    assert len(again.char_groups) == 1 and again.char["message"] == "done"     # 重開後載入
    page = again.char_page(0, 20, 3)
    assert page["total"] == 1 and page["groups"][0]["count"] == 5 and len(page["groups"][0]["files"]) == 3
    assert len(again.char_group(0)["files"]) == 5
    assert m.cluster_features(np.zeros((0, m.CCIP_DIM)), 0.1) == []


# ───────── 以前出過的問題 ─────────

def picture(seed, size=(700, 900)):
    small = np.random.default_rng(seed).integers(0, 256, (9, 7, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.BICUBIC)


class Box:
    """一個暫存的掃描資料夾和 App"""

    def __init__(self, tmp, name):
        self.dir = os.path.join(tmp, name)
        self.root = os.path.join(self.dir, "imgs")
        os.makedirs(self.root)
        self.app = self.reopen()

    def reopen(self):
        self.app = m.App(os.path.join(self.dir, "x.db"), 2)
        self.app.ready.wait(30)
        return self.app

    def path(self, *names):
        return os.path.join(self.root, *names)

    def wait(self):
        while self.app.scanning:
            time.sleep(0.02)
        return list(self.app.groups.values())

    def scan(self):
        self.app.start_scan(self.root, 10)
        return self.wait()

    def share(self, path):
        self.app.find_similar(path, self.root)
        return self.wait()

    def trash_files(self):
        return [n for _, _, names in os.walk(self.path(m.TRASH)) for n in names if n.endswith(("png", "jpg"))]


def check_share(tmp):
    """分享進來的暫存檔不能當成「保留」，也不能被移走或蓋掉同名檔"""
    box = Box(tmp, "share")
    im = picture(1)
    im.save(box.path("a_very_long_original_name.png"))
    os.makedirs(os.path.join(box.dir, "cache"))
    temp = os.path.join(box.dir, "cache", "s.png")
    im.save(temp)
    (g,) = box.share(temp)
    assert g[0]["path"].endswith("original_name.png") and g[0]["kind"] == "keep", g
    assert g[1]["external"] and not any(m.is_safe(f) for f in g)
    assert box.app.state()["suggested"] == 0
    assert box.app.move_to_trash([g[1]["id"]], True)["moved"] == 0 and os.path.exists(temp)
    assert box.app.move_to_trash([g[0]["id"]], False) == {"needConfirm": 1}, "剩下的只有暫存檔，等於一張都不留"

    im.save(box.path("s.png"))                               # 掃描資料夾裡有同名檔
    (g,) = box.share(temp)
    r = box.app.move_to_trash([f["id"] for f in g], True)
    assert r["moved"] == 2 and len(box.trash_files()) == 2 and os.path.exists(temp), r
    # 在掃描資料夾裡、但清單沒列出來的圖（被排除的資料夾）要記住正確的相對路徑
    os.makedirs(box.path("skip"))
    im.save(box.path("skip", "x.png"))
    im.save(box.path("y.png"))
    box.app.set_settings({"excludes": [box.path("skip")]})
    (g,) = box.share(box.path("skip", "x.png"))
    assert {f["rel"] for f in g} == {os.path.join("skip", "x.png"), "y.png"} and not any(f["external"] for f in g
                                                                                        if "external" in f)


def check_trash_log(tmp):
    """紀錄檔壞一行，其他檔案仍要能還原；上次寫到一半中斷也不會弄壞下一筆"""
    box = Box(tmp, "trash")
    for name in "abc":
        picture(2).save(box.path(name + ".png"))
    (g,) = box.scan()
    log = box.path(m.TRASH, "manifest.jsonl")
    box.app.move_to_trash([g[1]["id"]], False)
    with open(log, "a", encoding="utf-8") as f:
        f.write('{"orig": "half')
    box.app.move_to_trash([g[2]["id"]], False)
    assert len(box.app.read_manifest()) == 2 == box.app.state()["trash"]
    r = box.app.restore()
    assert r["restored"] == 2 and sorted(os.listdir(box.root))[-3:] == ["a.png", "b.png", "c.png"], r
    # 有一個搬不回去時，其他的照樣還原，搬不回去的留在紀錄裡
    (g,) = box.scan()
    box.app.move_to_trash([g[1]["id"], g[2]["id"]], False)
    real = os.rename

    def flaky(src, dst):
        if dst.endswith(g[1]["rel"]):
            raise PermissionError("busy")
        real(src, dst)
    os.rename = flaky
    try:
        r = box.app.restore()
    finally:
        os.rename = real
    assert (r["restored"], r["skipped"]) == (1, 1) and len(box.app.read_manifest()) == 1, r
    assert box.app.restore()["restored"] == 1
    # 過期清理
    (g,) = box.scan()
    box.app.move_to_trash([g[1]["id"]], False)
    assert box.app.purge_trash(box.root) == 0 and box.app.purge_trash(box.root, days=-1) == 1
    assert not box.app.read_manifest() and not box.trash_files()
    before = box.app.stats()["deletedBytes"]
    (g,) = box.scan()
    size = g[1]["size"]
    box.app.move_to_trash([g[1]["id"]], False)
    box.app.empty_trash()
    assert box.app.stats()["deletedBytes"] == before + size, "統計不能把紀錄檔算進去"


def check_last_copy(tmp):
    """保留的那張已經被別的 App 刪掉時，移走剩下的要先警告"""
    box = Box(tmp, "last")
    picture(3).save(box.path("a.png"))
    picture(3).save(box.path("b.png"))
    (g,) = box.scan()
    os.remove(g[0]["path"])
    assert box.app.move_to_trash([g[1]["id"]], False) == {"needConfirm": 1}


def check_edited(tmp):
    """直接改寫內容的檔案（資料夾時間不變），重新掃描後不能再說它是重複的"""
    box = Box(tmp, "edited")
    picture(4).save(box.path("a.png"))
    picture(4).save(box.path("b.png"))
    os.utime(box.root, (1_700_000_000, 1_700_000_000))
    assert len(box.scan()) == 1
    with open(box.path("b.png"), "r+b") as f:
        f.truncate(0)
        picture(5).save(f, "PNG")
    os.utime(box.root, (1_700_000_000, 1_700_000_000))
    assert box.scan() == []
    # AI 差異值也不能沿用舊內容的結果
    f = {"path": "p", "sha": "u:p", "size": 1, "mtime": 1}
    assert m.content_key(f) != m.content_key({**f, "mtime": 2}) and m.content_key({**f, "sha": "ab"}) == "ab"


def check_ignored(tmp):
    """標記「不是重複」後，之後加入大小相同的檔案、或清除快取，標記都要有效"""
    box = Box(tmp, "ignored")
    picture(6).save(box.path("a.png"))
    picture(6).save(box.path("b.jpg"), quality=60)
    assert len(box.scan()) == 1
    box.app.ignore_group(next(iter(box.app.groups)))
    Image.new("RGB", (9, 9)).save(box.path("c.png"))
    with open(box.path("c.png"), "ab") as f:
        f.write(b"\0" * (os.path.getsize(box.path("b.jpg")) - f.tell()))
    assert box.scan() == []
    box.app.clear_cache()
    assert box.scan() == []


def check_db_not_locked(tmp):
    """掃描（算 SHA-256）期間仍然可以改設定"""
    box = Box(tmp, "lock")
    for i in range(6):
        picture(7).save(box.path(f"{i}.png"))
    real = m.file_sha
    m.file_sha = lambda p: (time.sleep(0.4), real(p))[1]
    try:
        box.app.start_scan(box.root, 10)
        while box.app.phase != "hash":
            time.sleep(0.01)
        time.sleep(0.5)
        start = time.monotonic()
        box.app.set_settings({"thumb": "l"})
        took = time.monotonic() - start
        assert box.app.scanning and took < 0.3, took
        box.wait()
    finally:
        m.file_sha = real


def check_bad_names(tmp):
    """檔名編碼異常的資料夾不能讓整次掃描失敗"""
    if os.name == "nt" or sys.platform == "darwin":
        return
    box = Box(tmp, "names")
    os.makedirs(os.path.join(os.fsencode(box.root), b"\xff\xfe"))
    picture(8).save(box.path("a.png"))
    box.scan()
    assert box.app.message == "done", box.app.message_args


def check_formats(tmp):
    """16 位元灰階、透明圖、壞掉的 EXIF"""
    p = os.path.join(tmp, "g16.png")
    a = np.tile(np.linspace(0, 65535, 300, dtype=np.uint16), (200, 1))
    Image.fromarray(a).save(p)
    px = np.asarray(m.load_rgb(p, 384)[0])
    assert px[0, 0, 0] == 0 and 120 < px[0, 150, 0] < 135 and px[0, -1, 0] == 255, px[0, ::50, 0]
    deep = np.asarray(m.to_8bit(Image.fromarray(a.astype(np.int32))))
    assert 120 < deep[0, 150] < 135 and m.to_8bit(Image.new("L", (2, 2), 9)).getpixel((0, 0)) == 9

    class Up:
        def upscale(self, rgb, w, h, model, scale, noise):
            return Image.frombytes("RGB", (w, h), rgb).resize((w * scale, h * scale)).tobytes()
    out = m.upscale_file(Up(), p, "waifu2x", 2, 1)
    with Image.open(out) as im:
        assert im.size == (600, 400) and 120 < im.getpixel((300, 10))[0] < 135
    # 存檔失敗不能留下半張圖
    real = Image.Image.save

    def broken(self, dest, *a, **k):
        with open(dest, "wb") as f:
            f.write(b"half")
        raise OSError("No space left on device")
    Image.Image.save = broken
    try:
        m.upscale_file(Up(), p, "realcugan", 2, 1)
        raise AssertionError("應該要失敗")
    except OSError:
        pass
    finally:
        Image.Image.save = real
    assert not [n for n in os.listdir(tmp) if "realcugan" in n]

    # 可能透明的圖不用系統縮圖（縮圖是 JPEG，透明處會變黑）
    class Thumbs:
        calls = 0

        def get(self, path, size):
            Thumbs.calls += 1
    rgba, rgb = os.path.join(tmp, "t.png"), os.path.join(tmp, "o.png")
    Image.new("RGBA", (300, 300), (9, 200, 30, 0)).save(rgba)
    picture(9).save(rgb)
    assert m.analyze(rgba, Thumbs())["alpha"] == 1 and Thumbs.calls == 0
    m.analyze(rgb, Thumbs())
    assert Thumbs.calls == 1


def check_background(tmp):
    """背景掃描被系統中斷時，上次的結果要載回來；網頁要知道清單換過了"""
    box = Box(tmp, "bg")
    picture(10).save(box.path("a.png"))
    picture(10).save(box.path("b.png"))
    box.scan()
    box.app.set_settings({"autoScan": True})
    saved = m._APP
    m._APP = box.app
    m.android_cancel_background()                      # 不是背景掃描：不能取消使用者自己的掃描
    assert not box.app.cancel.is_set() and not m.android_working()
    db, real = box.app.db_path, m.collect
    try:
        rev = box.app.rev
        out = json.loads(m.android_background_scan(db, "9"))
        assert out["groups"] == 1 and box.app.rev > rev, out

        def interrupted(*a, **k):
            assert m.android_working()
            m.android_cancel_background()
            return real(*a, **k)
        m.collect = interrupted
        out = json.loads(m.android_background_scan(db, "9"))
        assert out == {"skipped": "cancelled"} and len(box.app.groups) == 1 and box.app.message == "loaded", out
    finally:
        m.collect, m._APP = real, saved
        m.IS_ANDROID = False


def main():
    tmp = tempfile.mkdtemp()
    try:
        root = os.path.join(tmp, "imgs")
        os.makedirs(root)
        make_images(root)
        files, errors, groups = run(root, os.path.join(tmp, "a.db"))
        assert len(files) == 8 and len(errors) == 1, (len(files), errors)
        check(groups)
        # 模擬 Android 版較舊的 numpy（沒有 bitwise_count）
        saved = m.popcount
        x = np.array([0, 1, 2**64 - 1, 0x0F0F], dtype=np.uint64)
        assert m.popcount_swar(x).tolist() == [0, 1, 64, 8]
        m.popcount = m.popcount_swar
        try:
            check(run(root, os.path.join(tmp, "b.db"))[2])
        finally:
            m.popcount = saved
        check_dir_cache(root, os.path.join(tmp, "c.db"))
        check_ai(root, os.path.join(tmp, "d.db"))
        check_views(root, os.path.join(tmp, "e.db"))
        check_chars(root, os.path.join(tmp, "f.db"))
        for check_more in (check_share, check_trash_log, check_last_copy, check_edited, check_ignored,
                           check_db_not_locked, check_bad_names, check_formats, check_background):
            check_more(tmp)
        print("全部測試通過")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
