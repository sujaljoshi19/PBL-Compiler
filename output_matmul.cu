/*
 * Auto-generated CUDA code
 * Produced by the C-to-CUDA mini compiler
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

__global__ void matmul_kernel(const float *A, const float *B, float *C, int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

/*
 * Helper: initialise a matrix with random values
 */
void init_matrix(float *mat, int n)
{
    for (int i = 0; i < n * n; i++)
        mat[i] = (float)(rand() % 10);
}

/*
 * Helper: print a matrix (for small sizes)
 */
void print_matrix(const float *mat, int n)
{
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            printf("%8.2f ", mat[i * n + j]);
        printf("\n");
    }
}

int main(void)
{
    const int N = 4;
    const int bytes = N * N * sizeof(float);

    /* ── Host allocation ── */
    float *h_A = (float *)malloc(bytes);
    float *h_B = (float *)malloc(bytes);
    float *h_C = (float *)malloc(bytes);

    init_matrix(h_A, N);
    init_matrix(h_B, N);
    memset(h_C, 0, bytes);

    /* ── Device allocation ── */
    float *d_A, *d_B, *d_C;
    cudaMalloc((void **)&d_A, bytes);
    cudaMalloc((void **)&d_B, bytes);
    cudaMalloc((void **)&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, bytes, cudaMemcpyHostToDevice);

    /* ── Kernel launch ── */
    dim3 blockDim(16, 16);
    dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
                 (N + blockDim.y - 1) / blockDim.y);

    printf("Launching kernel: grid(%d, %d), block(%d, %d)\n",
           gridDim.x, gridDim.y, blockDim.x, blockDim.y);

    matmul_kernel<<<gridDim, blockDim>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    /* ── Copy result back ── */
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    /* ── Print result (for small matrices) ── */
    if (N <= 8) {
        printf("\nMatrix A:\n");
        print_matrix(h_A, N);
        printf("\nMatrix B:\n");
        print_matrix(h_B, N);
        printf("\nResult C = A x B:\n");
        print_matrix(h_C, N);
    } else {
        printf("\nMatrix size %d x %d — skipping print.\n", N, N);
        printf("First element of C: %.2f\n", h_C[0]);
    }

    /* ── Cleanup ── */
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}
