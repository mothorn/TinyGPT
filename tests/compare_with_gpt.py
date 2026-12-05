import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import urllib.request

import numpy as np
import torch

COMMIT = "52201428ed7b46804849dea0b3ccf0de9df1a5c3"
GPT_PY = f"https://raw.githubusercontent.com/karpathy/ng-video-lecture/{COMMIT}/gpt.py"
GPT_PY_SHA256 = "3fb0b9134f2d38c63ad1cc1f6a653809cef5932e6186b2f01bb13e65981e5c0f"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = dict(batch_size=4, block_size=8, n_embd=32, n_head=4, n_layer=2, dropout=0.0, device="cpu")
TIME, STEPS, LR = 6, 3, 1e-3


def upstream():
    src = urllib.request.urlopen(GPT_PY).read()
    if hashlib.sha256(src).hexdigest() != GPT_PY_SHA256:
        sys.exit("gpt.py does not match the pinned commit")
    src = src.decode()
    ns = {"__name__": "gpt"}
    os.chdir(ROOT)
    exec(src[: src.index("model = GPTLanguageModel()")], ns)
    ns.update(SIZES)
    return ns


def main():
    gpt = upstream()
    torch.manual_seed(0)
    model = gpt["GPTLanguageModel"]()
    x, y = gpt["get_batch"]("train")
    x, y = x[:, :TIME].contiguous(), y[:, :TIME].contiguous()
    params = list(model.parameters())

    with tempfile.TemporaryDirectory() as tmp:
        inp, out = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.bin")
        with open(inp, "wb") as f:
            s = SIZES
            f.write(struct.pack("<8i", gpt["vocab_size"], s["batch_size"], s["block_size"], TIME, s["n_embd"], s["n_head"], s["n_layer"], STEPS))
            f.write(struct.pack("<f", LR))
            for t in (x, y):
                f.write(t.numpy().astype("<i4").tobytes())
            for p in params:
                f.write(struct.pack(f"<{p.dim() + 1}i", p.dim(), *p.shape))
                f.write(p.detach().numpy().astype("<f4").tobytes())
        subprocess.run(["dotnet", "run", "-c", "Release", "--project", os.path.join(ROOT, "TinyGPT"), "--", "--compare", inp, out], check=True)
        got = np.fromfile(out, dtype="<f4")

    initial = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    pos = 0

    def take(n):
        nonlocal pos
        pos += n
        return got[pos - n : pos]

    def error(a, b):
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))

    loss_err = logits_err = grad_err = 0.0
    for step in range(STEPS):
        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        loss_err = max(loss_err, abs(float(take(1)[0]) - loss.item()))
        if step == 0:
            logits_err = error(take(logits.numel()), logits.detach().numpy().ravel())
            grad_err = max(error(take(p.numel()), p.grad.numpy().ravel()) for p in params)
        optimizer.step()
    # Adam divides by sqrt(v), so weights whose gradient is near 1e-8 amplify float rounding: compare whole updates per tensor.
    update_err = max(error(take(p.numel()) - p0.numpy().ravel(), (p.detach() - p0).numpy().ravel()) for p, p0 in zip(params, initial))
    if pos != got.size:
        sys.exit(f"read {pos} of {got.size} values")

    checks = [
        ("loss, max absolute error", loss_err, 1e-5),
        ("logits, relative error", logits_err, 1e-5),
        ("gradients, worst tensor's relative error", grad_err, 1e-5),
        (f"updates after {STEPS} AdamW steps, worst tensor's relative error", update_err, 1e-3),
    ]
    for name, err, limit in checks:
        print(f"{name}: {err:.1e} (limit {limit:.0e})")
    ok = all(err < limit for _, err, limit in checks)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
