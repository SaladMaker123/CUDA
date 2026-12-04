from pathlib import Path
from functools import lru_cache
from torch.utils.cpp_extension import load

ROOT_DIR = Path(__file__).resolve().parents[2]

REFERENCE_DIR = (
    ROOT_DIR / "operators/softmax/reference/oneflow"
)


@lru_cache(maxsize=1)
def get_oneflow_extension():
    return load(
        name="minillm_oneflow_softmax",
        sources=[
            str(REFERENCE_DIR / "oneflow_bindings.cpp"),
            str(REFERENCE_DIR / "oneflow_wrapper.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
        ],
        with_cuda=True,
        verbose=True,
    )


def softmax_oneflow(X):
    return get_oneflow_extension().softmax(X)
