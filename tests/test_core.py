"""核心比對邏輯的自動測試（不需要網路或測試圖檔）

執行：python tests/test_core.py
"""
import os
import shutil
import sys
import tempfile
import threading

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
        table = np.array([bin(i).count("1") for i in range(256)], dtype=np.int16)
        m.popcount = lambda x: table[x.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        try:
            check(run(root, os.path.join(tmp, "b.db"))[2])
        finally:
            m.popcount = saved
        print("全部測試通過")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
