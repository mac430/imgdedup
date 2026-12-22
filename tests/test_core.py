"""核心比對邏輯的自動測試（不需要網路或測試圖檔）

執行：python tests/test_core.py
"""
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
        print("全部測試通過")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
