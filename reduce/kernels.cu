#include <torch/extension.h>
#include <cuda_runtime.h>

#include"tree_reduce.cu"
#include"butterfly_reduce.cu"

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("butterfly_reduce", &butterfly_reduce,
          "Warp butterfly all-reduce with shfl_xor");
    m.def("tree_reduce", &tree_reduce,
          "Warp tree reduce with shfl_down");
}
