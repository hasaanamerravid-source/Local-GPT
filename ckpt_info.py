import os
import sys

import torch

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt_lm.pt")
if not os.path.exists(path):
    print(f"no checkpoint at {path}")
    sys.exit(1)

ckpt = torch.load(path, map_location="cpu", weights_only=False)
print("resume step :", ckpt["step"])
print("tokens seen :", format(ckpt["tokens"], ","))
print("reason      :", ckpt.get("reason"))
print("best_val    :", ckpt.get("best_val"))
print("total_time  :", round(ckpt.get("total_time", 0), 1), "s")