from pathlib import Path
import timm, torch
from PIL import Image
from timm.data import create_transform

WEIGHTS = Path(__file__).with_name("weights.pth")

net = timm.create_model("efficientnet_b0", num_classes=1000)
net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
net.reset_classifier(0)
net.eval()
tf = create_transform(input_size=224, crop_pct=0.95)

@torch.no_grad()
def embed(files):
    return net(torch.stack([tf(Image.open(f).convert("RGB")) for f in files])).numpy()
