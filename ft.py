"""Fine-tune EfficientNet-B0. Data: ../d (PlantVillage), ../doc (PlantDoc)."""
import ast, glob, json, os, random, numpy as np, timm, torch
from PIL import Image
from torchvision import transforms as T

# PlantDoc folder = PlantVillage class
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
PV, DOC = "../d/raw/color", "../doc"
classes = sorted(os.listdir(PV)); idx = {c: i for i, c in enumerate(classes)}
random.seed(42); torch.manual_seed(42)

def load(pairs):
    out = []
    for f, c in pairs:
        try: im = Image.open(f).convert("RGB")
        except Exception: continue
        im.thumbnail((288, 288)); out.append((im, idx[c]))
    return out

def doc(split):
    return [(f, names[os.path.basename(os.path.dirname(f))]) for f in sorted(glob.glob(f"{DOC}/{split}/*/*")) if os.path.basename(os.path.dirname(f)) in names]

lab_tr, lab_te = [], []
for c in classes:
    f = sorted(glob.glob(f"{PV}/{c}/*")); random.shuffle(f)
    lab_te += [(x, c) for x in f[:30]]; lab_tr += [(x, c) for x in f[30:80]]
field = doc("train"); random.shuffle(field); n = len(field) // 8
val, field = load(field[:n]), load(field[n:])
train = load(lab_tr) + field * 3

norm = [T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])]
aug = T.Compose([T.RandomResizedCrop(224, (0.5, 1)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(25), T.ColorJitter(.3, .3, .3)] + norm)
clean = T.Compose([T.Resize(236), T.CenterCrop(224)] + norm)

class DS(torch.utils.data.Dataset):
    def __init__(s, d, t): s.d, s.t = d, t
    def __len__(s): return len(s.d)
    def __getitem__(s, i): return s.t(s.d[i][0]), s.d[i][1]

def loader(d, t, shuffle=False):
    return torch.utils.data.DataLoader(DS(d, t), 32, shuffle=shuffle, num_workers=os.cpu_count())

@torch.no_grad()
def acc(d):
    net.eval()
    return sum((net(x).argmax(1) == y).sum().item() for x, y in loader(d, clean)) / len(d)

net = timm.create_model("efficientnet_b0", num_classes=1000)
net.load_state_dict(torch.load("weights.pth", map_location="cpu", weights_only=True))
net.reset_classifier(len(classes))
EPOCHS = 5
frozen = [net.conv_stem, net.bn1] + list(net.blocks[:4])
for m in frozen: m.requires_grad_(False)
opt = torch.optim.AdamW([{"params": [p for k, p in net.named_parameters() if not k.startswith("classifier")], "lr": 3e-4},
                         {"params": net.classifier.parameters(), "lr": 3e-3}], weight_decay=0.02)
tl = loader(train, aug, True)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, [3e-4, 3e-3], total_steps=EPOCHS * len(tl))
best = 0
for e in range(EPOCHS):
    net.train()
    for m in frozen: m.eval()
    for x, y in tl:
        loss = torch.nn.functional.cross_entropy(net(x), y, label_smoothing=0.1)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    v = acc(val); print(e, round(v, 3), flush=True)
    if v > best: best = v; torch.save(net.state_dict(), "leaf.pth")

net.load_state_dict(torch.load("leaf.pth", weights_only=True))
res = {"classes": len(classes), "lab_accuracy": round(acc(load(lab_te)), 3), "field_accuracy": round(acc(load(doc("test"))), 3)}
print(res); json.dump(res, open("results.json", "w")); json.dump(classes, open("classes.json", "w"))
