#include <torch/extension.h>

torch::Tensor softmaxOneFlow(
    torch::Tensor X
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def(
        "softmax",
        &softmaxOneFlow,
        "OneFlow FP16 Softmax"
    );
}
