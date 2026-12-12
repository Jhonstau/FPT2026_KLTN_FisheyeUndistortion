"""SingleNet lens baseline (Bogdan et al., CVMP 2018), classification outputs: the report's SingleNet baseline.

Checkpoints: models/SingleNet/SingleNet_seed<seed>.pt, seeds 1, 2, 3 (training code src/undistortion/train/train_SingleNet.py).
Following the authors' Keras code: Inception-V3 (ImageNet) at 299 x 299, 8 x 8 x 2048 feature map flattened
(131072 values, no pooling), one linear head per parameter, 61 bins for each of k1-k4 and 46 bins for f, evenly
spaced between the training-set minimum and maximum; the prediction is the value of the most likely bin.
Outputs are the Kannala-Brandt k1-k4 + f (not the paper's unified-sphere f + xi); fx = fy = f and cx = cy = 320 in
every label of the dataset. A regression head (one sigmoid output per parameter) is also supported.

Input: 299 x 299 RGB, plain resize (bilinear), mean = std = 0.5.

    from undistortion.singlenet import load_singlenet, predict
    model = load_singlenet("models/SingleNet/SingleNet_seed1.pt")
    params = predict(model, "image.jpg")    # {"k1": ..., "fx": ..., "cx": ...}
"""
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
OUT_COLS = ["k1", "k2", "k3", "k4", "fx"]
N_BINS = [61, 61, 61, 61, 46]
BACKBONE = "inception_v3.tv_in1k"
IMG_SIZE = 299
MEAN = STD = (0.5, 0.5, 0.5)
CENTRE = 320.0

# Training-set label min / max of the 5 outputs (THE dataset, norm_stats.json); also stored in the checkpoints.
LABEL_MIN = np.array([-0.019999787211418152, -0.07999996840953827, 3.562906059073612e-08,
                      -0.0017999454867094755, 137.7340087890625], np.float32)
LABEL_MAX = np.array([0.013999762013554573, 0.011499940417706966, 0.019999979063868523,
                      0.0009998844470828772, 310.43115234375], np.float32)


class SingleNet(nn.Module):
    """head="regression": one Linear(131072, 1) + sigmoid per parameter, output (N, 5) in [0, 1].
    head="classification": one Linear(131072, n_bins) per parameter, output (N, 61*4 + 46) concatenated logits
    (the softmax is inside the cross-entropy during training)."""

    def __init__(self, head="classification", n_bins=N_BINS, backbone=BACKBONE, img_size=IMG_SIZE, pretrained=False):
        super().__init__()
        assert head in ("regression", "classification")
        self.head_type = head
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="")
        with torch.no_grad():
            fdim = self.backbone.forward_features(torch.zeros(1, 3, img_size, img_size)).flatten(1).shape[1]
        sizes = [1] * len(OUT_COLS) if head == "regression" else list(n_bins)
        self.heads = nn.ModuleList([nn.Linear(fdim, n) for n in sizes])
        self.edges = np.cumsum([0] + sizes)

    def forward(self, x):
        z = self.backbone.forward_features(x).flatten(1)
        if self.head_type == "regression":
            return torch.cat([torch.sigmoid(h(z)) for h in self.heads], 1)
        return torch.cat([h(z) for h in self.heads], 1)


def decode(model, out, lo=LABEL_MIN, hi=LABEL_MAX):
    """Network output -> (N, 8) array in real units [k1, k2, k3, k4, fx, fy, cx, cy].
    Regression: min-max scaling undone. Classification: value of the most likely bin (bins evenly spaced
    from min to max)."""
    out = out.detach().float().cpu().numpy()
    if model.head_type == "regression":
        v = out * (hi - lo) + lo
    else:
        n = np.diff(model.edges)
        v = np.stack([np.linspace(lo[j], hi[j], n[j], dtype=np.float32)[out[:, a:b].argmax(1)]
                      for j, (a, b) in enumerate(zip(model.edges[:-1], model.edges[1:]))], 1)
    c = np.full_like(v[:, :1], CENTRE)
    return np.concatenate([v[:, :4], v[:, 4:5], v[:, 4:5], c, c], 1)


def load_singlenet(ckpt_path, device="cpu"):
    """Builds the right head from the checkpoint ("head" key present only in the classification run)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    head = ck.get("head", "regression")
    model = SingleNet(head=head, n_bins=ck.get("n_bins", N_BINS), backbone=ck.get("model_name", BACKBONE))
    model.load_state_dict(ck["model"])
    model.label_min = np.asarray(ck.get("label_min", LABEL_MIN), np.float32)
    model.label_max = np.asarray(ck.get("label_max", LABEL_MAX), np.float32)
    return model.to(device).eval()


preprocess = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
                                 transforms.Normalize(MEAN, STD)])


@torch.no_grad()
def predict(model, image):
    """image: path or PIL image -> dict of the 8 lens parameters in real units."""
    img = Image.open(image) if not isinstance(image, Image.Image) else image
    x = preprocess(img.convert("RGB"))[None].to(next(model.parameters()).device)
    lo, hi = getattr(model, "label_min", LABEL_MIN), getattr(model, "label_max", LABEL_MAX)
    return dict(zip(LABEL_COLS, decode(model, model(x), lo, hi)[0].tolist()))


if __name__ == "__main__":
    for h in ("regression", "classification"):
        m = SingleNet(head=h)
        y = m(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE))
        print(f"SingleNet ({h}): {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters,",
              "output", tuple(y.shape))
