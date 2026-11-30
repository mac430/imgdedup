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
        print("全部測試通過")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
