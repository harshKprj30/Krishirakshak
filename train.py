import glob, json, os, random, joblib, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from model import embed

PV, DOC = "../d/raw/color", "../doc"
names = """Apple Scab Leaf=Apple___Apple_scab
Apple leaf=Apple___healthy
Apple rust leaf=Apple___Cedar_apple_rust
Bell_pepper leaf=Pepper,_bell___healthy
Bell_pepper leaf spot=Pepper,_bell___Bacterial_spot
Blueberry leaf=Blueberry___healthy
Cherry leaf=Cherry_(including_sour)___healthy
Corn Gray leaf spot=Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot
Corn leaf blight=Corn_(maize)___Northern_Leaf_Blight
Corn rust leaf=Corn_(maize)___Common_rust_
Peach leaf=Peach___healthy
Potato leaf early blight=Potato___Early_blight
Potato leaf late blight=Potato___Late_blight
Raspberry leaf=Raspberry___healthy
Soyabean leaf=Soybean___healthy
Squash Powdery mildew leaf=Squash___Powdery_mildew
Strawberry leaf=Strawberry___healthy
Tomato Early blight leaf=Tomato___Early_blight
Tomato Septoria leaf spot=Tomato___Septoria_leaf_spot
Tomato leaf=Tomato___healthy
Tomato leaf bacterial spot=Tomato___Bacterial_spot
Tomato leaf late blight=Tomato___Late_blight
Tomato leaf mosaic virus=Tomato___Tomato_mosaic_virus
Tomato leaf yellow virus=Tomato___Tomato_Yellow_Leaf_Curl_Virus
Tomato mold leaf=Tomato___Leaf_Mold
Tomato two spotted spider mites leaf=Tomato___Spider_mites Two-spotted_spider_mite
grape leaf=Grape___healthy
grape leaf black rot=Grape___Black_rot"""
names = dict(l.split("=") for l in names.splitlines())

def data(pairs):
    X, y, fs, ls = [], [], [], []
    for f, l in pairs:
        try: from PIL import Image; Image.open(f).convert("RGB")
        except Exception: continue
        fs.append(f); ls.append(l)
    for i in range(0, len(fs), 64): X.append(embed(fs[i:i+64]))
    return np.vstack(X), np.array(ls)

def doc(split):
    return [(f, names[os.path.basename(os.path.dirname(f))]) for f in sorted(glob.glob(f"{DOC}/{split}/*/*")) if os.path.basename(os.path.dirname(f)) in names]

random.seed(42)
lab_tr, lab_te = [], []
for d in sorted(os.listdir(PV)):
    f = sorted(glob.glob(f"{PV}/{d}/*")); random.shuffle(f)
    lab_te += [(x, d) for x in f[:30]]
    lab_tr += [(x, d) for x in f[30:180]]
Xa, ya = data(lab_tr); Xf, yf = data(doc("train"))
m = LogisticRegression(max_iter=3000, C=0.1)
m.fit(np.vstack([Xa, Xf]), np.r_[ya, yf], sample_weight=np.r_[np.ones(len(ya)), np.full(len(yf), 3)])
res = {"classes": len(m.classes_), "train_images": len(ya) + len(yf)}
for n, pairs in [("lab", lab_te), ("field", doc("test"))]:
    X, y = data(pairs); p = m.predict(X)
    res[n] = {"n": len(y), "accuracy": round(accuracy_score(y, p), 3), "macro_f1": round(f1_score(y, p, average="macro", labels=np.unique(y)), 3)}
print(res)
joblib.dump(m, "model.joblib"); json.dump(res, open("results.json", "w"))
