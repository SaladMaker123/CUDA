#include <ATen/ATen.h>

#include <cstdint>
#include <utility>

// V1
std::pair<at::Tensor, at::Tensor> ropeV1(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor Cos,
    at::Tensor Sin
);

// V3 configurable block size
std::pair<at::Tensor, at::Tensor>
ropeV3WithBlockSize(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor Cos,
    at::Tensor Sin,
    int blockSize
);

// Block sizes
constexpr int BLOCK_SIZE_32  = 32;
constexpr int BLOCK_SIZE_64  = 64;
constexpr int BLOCK_SIZE_128 = 128;
constexpr int BLOCK_SIZE_256 = 256;

// Final dispatch
std::pair<at::Tensor, at::Tensor> ropeFinal(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor Cos,
    at::Tensor Sin
)
{
    // STEP 1: FP32 and invalid dimension fallback
    if(Q.scalar_type() != at::kHalf ||
       Q.dim() != 3 ||
       K.dim() != 3)
    {
        return ropeV3WithBlockSize(
            Q, K, Cos, Sin, BLOCK_SIZE_256
        );
    }

    int64_t T  = Q.size(0);
    int64_t Hq = Q.size(1);
    int64_t Hk = K.size(1);
    int64_t D  = Q.size(2);

    // STEP 2: Unsupported specialization fallback
    if(Hq != 14 ||
       Hk != 2 ||
       (D != 64 && D != 128))
    {
        return ropeV3WithBlockSize(
            Q, K, Cos, Sin, BLOCK_SIZE_256
        );
    }

    int blockSize = BLOCK_SIZE_32;

    // STEP 3: D = 64
    if(D == 64)
    {
        if(T <= 128)
        {
            return ropeV1(Q, K, Cos, Sin);
        }

        if(T <= 192)
        {
            blockSize = BLOCK_SIZE_64;
        }
        else
        {
            blockSize = BLOCK_SIZE_32;
        }
    }

    // STEP 4: D = 128
    else
    {
        if(T <= 160)
        {
            blockSize = BLOCK_SIZE_32;
        }
        else if(T <= 224)
        {
            blockSize = BLOCK_SIZE_128;
        }
        else if(T <= 512)
        {
            blockSize = BLOCK_SIZE_256;
        }
        else if(T <= 1536)
        {
            blockSize = BLOCK_SIZE_32;
        }
        else
        {
            blockSize = BLOCK_SIZE_256;
        }
    }

    // STEP 5: Launch V3
    return ropeV3WithBlockSize(
        Q, K, Cos, Sin, blockSize
    );
}