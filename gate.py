"""Build the non-leaf filter and measure it. Run after ft.py."""
import glob, json, random, numpy as np, skimage, sklearn.datasets
from PIL import Image
from model import run, similarity

def feats(files):
    out = []
    for i in range(0, len(files), 32):
        out.append(run([Image.open(f).convert("RGB") for f in files[i:i+32]])[1])
    return np.vstack(out)

def ok(f):
    try: Image.open(f).convert("RGB"); return True
    except Exception: return False

random.seed(1)
bank = [f for d in sorted(glob.glob("../d/raw/color/*")) for f in random.sample(sorted(glob.glob(d + "/*")), 30)]
field = sorted(filter(ok, glob.glob("../doc/train/*/*")))
random.shuffle(field)
bank = feats(bank + field[300:1100])
threshold = float(np.percentile(similarity(feats(field[:300]), bank), 5))  # keeps about 95% of leaves

other = [getattr(skimage.data, n)() for n in "astronaut brick camera cat chelsea clock coffee coins grass gravel horse moon page rocket text hubble_deep_field immunohistochemistry retina".split()]
other += list(sklearn.datasets.load_sample_images().images)
other = [Image.fromarray((a.astype(np.uint8) * 255) if a.dtype == bool else a.astype(np.uint8)).convert("RGB") for a in other]
leaves = sorted(filter(ok, glob.glob("../doc/test/*/*")))
rejected = int((similarity(run(other)[1], bank) < threshold).sum())
res = json.load(open("results.json"))
res.update(non_leaf_rejected=f"{rejected}/{len(other)}", field_leaves_accepted=round(float((similarity(feats(leaves), bank) >= threshold).mean()), 3))
print(res)
json.dump(res, open("results.json", "w"))
np.savez_compressed("gate.npz", bank=bank.astype(np.float16), threshold=threshold)
