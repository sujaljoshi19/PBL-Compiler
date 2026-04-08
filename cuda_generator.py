"""
cuda_generator.py — Phase 7: Complete CUDA code generation.

Assembles a valid ``.cu`` file from the kernel info produced by
``transformer.py``, including:
  • CUDA kernel definition
  • Host-side memory allocation (cudaMalloc / cudaMemcpy)
  • Kernel launch with <<<grid, block>>>
  • Result copy-back and cleanup
"""

from __future__ import annotations

import textwrap

from transformer import KernelInfo


# ───────────────────────────────────────────
#  Templates
# ───────────────────────────────────────────

_HEADER = """\
/*
 * Auto-generated CUDA code
 * Produced by the C-to-CUDA mini compiler
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
"""

_KERNEL_TEMPLATE = """\
__global__ void {kernel_name}(const float *{a}, const float *{b}, float *{c}, int {n})
{{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < {n} && col < {n}) {{
        float sum = 0.0f;
        for (int {k} = 0; {k} < {n}; {k}++) {{
            sum += {a}[row * {n} + {k}] * {b}[{k} * {n} + col];
        }}
        {c}[row * {n} + col] = sum;
    }}
}}
"""

_HOST_TEMPLATE = """\
/*
 * Helper: initialise a matrix with random values
 */
void init_matrix(float *mat, int n)
{{
    for (int i = 0; i < n * n; i++)
        mat[i] = (float)(rand() % 10);
}}

/*
 * Helper: print a matrix (for small sizes)
 */
void print_matrix(const float *mat, int n)
{{
    for (int i = 0; i < n; i++) {{
        for (int j = 0; j < n; j++)
            printf("%8.2f ", mat[i * n + j]);
        printf("\\n");
    }}
}}

int main(void)
{{
    const int {n} = {size_val};
    const int bytes = {n} * {n} * sizeof(float);

    /* ── Host allocation ── */
    float *h_{a} = (float *)malloc(bytes);
    float *h_{b} = (float *)malloc(bytes);
    float *h_{c} = (float *)malloc(bytes);

    init_matrix(h_{a}, {n});
    init_matrix(h_{b}, {n});
    memset(h_{c}, 0, bytes);

    /* ── Device allocation ── */
    float *d_{a}, *d_{b}, *d_{c};
    cudaMalloc((void **)&d_{a}, bytes);
    cudaMalloc((void **)&d_{b}, bytes);
    cudaMalloc((void **)&d_{c}, bytes);

    cudaMemcpy(d_{a}, h_{a}, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_{b}, h_{b}, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_{c}, h_{c}, bytes, cudaMemcpyHostToDevice);

    /* ── Kernel launch ── */
    dim3 blockDim(16, 16);
    dim3 gridDim(({n} + blockDim.x - 1) / blockDim.x,
                 ({n} + blockDim.y - 1) / blockDim.y);

    printf("Launching kernel: grid(%d, %d), block(%d, %d)\\n",
           gridDim.x, gridDim.y, blockDim.x, blockDim.y);

    {kernel_name}<<<gridDim, blockDim>>>(d_{a}, d_{b}, d_{c}, {n});
    cudaDeviceSynchronize();

    /* ── Copy result back ── */
    cudaMemcpy(h_{c}, d_{c}, bytes, cudaMemcpyDeviceToHost);

    /* ── Print result (for small matrices) ── */
    if ({n} <= 8) {{
        printf("\\nMatrix {a}:\\n");
        print_matrix(h_{a}, {n});
        printf("\\nMatrix {b}:\\n");
        print_matrix(h_{b}, {n});
        printf("\\nResult {c} = {a} x {b}:\\n");
        print_matrix(h_{c}, {n});
    }} else {{
        printf("\\nMatrix size %d x %d — skipping print.\\n", {n}, {n});
        printf("First element of {c}: %.2f\\n", h_{c}[0]);
    }}

    /* ── Cleanup ── */
    cudaFree(d_{a});
    cudaFree(d_{b});
    cudaFree(d_{c});
    free(h_{a});
    free(h_{b});
    free(h_{c});

    return 0;
}}
"""


# ───────────────────────────────────────────
#  Code-generation function
# ───────────────────────────────────────────

def generate_cuda(kernel_info: KernelInfo, output_path: str = "output.cu") -> str:
    """
    Produce a complete ``.cu`` file and write it to *output_path*.

    Parameters
    ----------
    kernel_info : KernelInfo
        Transformation result from ``transformer.transform()``.
    output_path : str
        Where to write the generated file (default ``output.cu``).

    Returns
    -------
    str
        The full CUDA source text.
    """
    # Determine a concrete matrix size for the demo main()
    try:
        size_val = int(kernel_info.size_var)
    except ValueError:
        size_val = 4   # sensible small default for demonstration

    fmt = dict(
        kernel_name=kernel_info.kernel_name,
        a=kernel_info.a_name,
        b=kernel_info.b_name,
        c=kernel_info.c_name,
        k=kernel_info.inner_var,
        n=kernel_info.size_var if kernel_info.size_var.isidentifier() else "N",
        size_val=size_val,
    )

    code = _HEADER + "\n"
    code += _KERNEL_TEMPLATE.format(**fmt) + "\n"
    code += _HOST_TEMPLATE.format(**fmt)

    with open(output_path, "w") as f:
        f.write(code)

    return code


# ───────────────────────────────────────────
#  CPU fallback generator
# ───────────────────────────────────────────

def generate_cpu_fallback(source_path: str, output_path: str = "output.cu") -> str:
    """
    Copy the original C source verbatim to *output_path* with an
    informational comment header.
    """
    with open(source_path, "r") as f:
        original = f.read()

    code = (
        "/*\n"
        " * CPU fallback — loop not suitable for GPU execution.\n"
        " * Original source preserved unchanged.\n"
        " */\n\n"
        + original
    )

    with open(output_path, "w") as f:
        f.write(code)

    return code
