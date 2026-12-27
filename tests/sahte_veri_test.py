"""NYU .mat dosyası olmadan boru hattını sınamak için aynı yapıda küçük bir sahte .mat üretir.

  python tests/sahte_veri_test.py   ->  veri/sahte.mat
"""
from pathlib import Path

import h5py
import numpy as np

N, H, W = 6, 480, 640
Path("veri").mkdir(exist_ok=True)
rng = np.random.default_rng(0)
sahneler = ["kitchen_0001a", "kitchen_0001b", "bedroom_0002", "office_0003", "bathroom_0004", "living_room_0005"]
with h5py.File("veri/sahte.mat", "w") as f:
    img = np.zeros((N, 3, W, H), np.uint8)
    dep = np.zeros((N, W, H), np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    for i in range(N):
        for c in range(3):  # renkli, dokulu bir sahne
            img[i, c] = (127 + 100 * np.sin(xx / (20 + 7 * c + i) + yy / 31)).T.astype(np.uint8)
        dep[i] = (1.0 + 8.0 * xx / W + rng.uniform(0, 0.2, (H, W))).T  # soldan sağa uzaklaşan
    f["images"] = img
    f["depths"] = dep
    g = f.create_group("#refs#")
    refs = f.create_dataset("scenes", (1, N), dtype=h5py.ref_dtype)
    for i, s in enumerate(sahneler):
        ds = g.create_dataset(f"s{i}", data=np.array([[ord(ch)] for ch in s], np.uint16))
        refs[0, i] = ds.ref
print("veri/sahte.mat yazıldı")
