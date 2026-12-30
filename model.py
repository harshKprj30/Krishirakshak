import json
from pathlib import Path
import numpy as np, timm, torch
from PIL import Image, ImageOps
from torchvision import transforms as T

BASE = Path(__file__).parent
CLASSES = json.loads((BASE / "classes.json").read_text())
net = timm.create_model("efficientnet_b0", num_classes=len(CLASSES))
net.load_state_dict(torch.load(BASE / "leaf.pth", map_location="cpu", weights_only=True))
net.eval()
tf = T.Compose([T.Resize(236), T.CenterCrop(224), T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])

@torch.no_grad()
def run(images):
    """Return class probabilities and unit-length features."""
    f = net.forward_head(net.forward_features(torch.stack([tf(i) for i in images])), pre_logits=True)
    return net.classifier(f).softmax(1).numpy(), torch.nn.functional.normalize(f).numpy()

def similarity(feats, bank):
    """Mean cosine similarity to the 5 closest training leaves."""
    return np.sort(feats @ bank.T, axis=1)[:, -5:].mean(1)

def predict(file):
    im = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    p, f = run([im])
    gate = np.load(BASE / "gate.npz")
    if similarity(f, gate["bank"])[0] < gate["threshold"]:
        return None, None
    i = p[0].argmax()
    return CLASSES[i], float(p[0][i])
