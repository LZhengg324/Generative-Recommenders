import torch
import dill

ckpt = torch.load(
    "./ckpts/ml-1m-l200/HSTU-b8-h2-dqk25-dv25-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2025-10-17_ep100",
)
model = 

print(ckpt)