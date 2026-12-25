"""DINOv2 disease classifier: 8-bit layers, heads and a predictor.

The Kaggle notebook inlines this file, so training and prediction use the same code.
Predict: python dino_model.py paddy_dino_model.pt leaf.jpg
"""
import numpy as np
import torch


class QuantLinear(torch.nn.Module):
    """Linear layer with integer weights and 8-bit inputs, r = S(q - Z), after Jacob et al. 2018.

    Weights: symmetric, one scale per output row, stored as int8. Inputs: affine 8-bit, range taken
    per photo so a prediction never depends on the other photos in its batch. The multiply itself runs
    in floating point: this measures the accuracy of 8-bit and shrinks the file, it is not faster.
    """
    def __init__(self, lin, wbits=8, abits=8):
        super().__init__()
        top = 2 ** (wbits - 1) - 1
        w = lin.weight.detach().float()
        scale = w.abs().amax(1, keepdim=True).clamp(min=1e-8) / top
        self.register_buffer("w_int", torch.round(w / scale).clamp(-top, top).to(torch.int8))
        self.register_buffer("scale", scale)
        self.register_buffer("bias", None if lin.bias is None else lin.bias.detach().clone())
        self.levels = 2 ** abits - 1

    def forward(self, x):
        f = x.float()
        dims = tuple(range(1, f.ndim))
        lo = f.amin(dims, keepdim=True).clamp(max=0)      # the range always contains an exact zero
        hi = f.amax(dims, keepdim=True).clamp(min=0)
        s = ((hi - lo) / self.levels).clamp(min=1e-8)
        z = torch.round(-lo / s)
        f = (torch.clamp(torch.round(f / s) + z, 0, self.levels) - z) * s
        w = (self.w_int.float() * self.scale).to(x.dtype)
        return torch.nn.functional.linear(f.to(x.dtype), w, self.bias)


def quantize_linears(model, wbits=8, abits=8):
    """Replace every Linear layer in place. Patch embedding and LayerNorm stay in float."""
    n = 0
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(mod, name, QuantLinear(child, wbits, abits)); n += 1
    return n


class MLP(torch.nn.Module):
    def __init__(self, d, n, hidden=1024, drop=0.3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(d), torch.nn.Linear(d, hidden), torch.nn.GELU(),
            torch.nn.Dropout(drop), torch.nn.Linear(hidden, n))

    def forward(self, x):
        return self.net(x)


def make_head(kind, d, n):
    return torch.nn.Sequential(torch.nn.LayerNorm(d), torch.nn.Linear(d, n)) if kind == "linear" else MLP(d, n)


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def features(model, pixels, dev, dtype):
    """uint8 photos (N,H,W,3) -> CLS token next to the mean patch token."""
    x = ((pixels.astype(np.float32) / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2)
    with torch.no_grad():
        o = model(pixel_values=torch.from_numpy(x).to(dev, dtype)).last_hidden_state
        return torch.cat([o[:, 0], o[:, 1:].mean(1)], dim=1).float()


class Predictor:
    def __init__(self, path, device="cpu"):
        from transformers import AutoModel
        self.p = torch.load(path, map_location="cpu", weights_only=True)
        self.dev = device
        self.backbone = AutoModel.from_pretrained(self.p["backbone"]).float().eval()
        if self.p["wbits"]:
            quantize_linears(self.backbone, self.p["wbits"], 8)
        self.backbone.to(device)
        self.head = make_head(self.p["head"], self.p["dim"], len(self.p["classes"]))
        self.head.load_state_dict(self.p["state"]); self.head.eval().to(device)

    def __call__(self, image):
        from PIL import Image
        s = self.p["size"]
        px = np.asarray(image.convert("RGB").resize((s, s), Image.BICUBIC))[None]
        with torch.no_grad():
            z = self.head(features(self.backbone, px, self.dev, torch.float32))[0]
        prob = torch.softmax(z / self.p["temperature"], 0).cpu().numpy()
        k = int(prob.argmax())
        return dict(label=self.p["classes"][k], confidence=float(prob[k]), sure=bool(prob[k] >= self.p["threshold"]))
