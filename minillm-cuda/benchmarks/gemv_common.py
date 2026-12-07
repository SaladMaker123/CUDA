import math

import torch
import torch.nn.functional as F

from minillm.extension import (
    gemv_v0,
    gemv_v1,
    gemv_v2,
    gemv_v3,
    gemv_v4,
    gemv_v5,
    gemv_v6,
    gemv_v7,
    gemv_v8,
    gemv_final,
    gemv_cublas,
)


VERSIONS = {
    "v0": gemv_v0,
    "v1": gemv_v1,
    "v2": gemv_v2,
    "v3": gemv_v3,
    "v4": gemv_v4,
    "v5": gemv_v5,
    "v6": gemv_v6,
    "v7": gemv_v7,
    "v8": gemv_v8,
    "final": gemv_final,
}


def gemv_torch(W, X):
    return F.linear(X, W)


REFERENCES = {
    "torch": gemv_torch,
    "cublas": gemv_cublas,
}


CASES = [
    (128, 896),
    (896, 896),
    (4864, 896),
    (896, 4864),
    (151936, 896),
    (4096, 4096),
    (11008, 4096),
    (4096, 11008),
    (32, 16384),
    (513, 897),
]


def configure():
    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def make_inputs(N, K):
    W = torch.randn(
        N, K,
        device="cuda",
        dtype=torch.float16,
    )

    W.mul_(1.0 / math.sqrt(max(K, 1)))

    X = torch.randn(
        K,
        device="cuda",
        dtype=torch.float16,
    )

    return W, X
