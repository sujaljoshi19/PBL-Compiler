/*
 * test_matmul.c — Matrix multiplication (should be converted to CUDA)
 */

void matmul(float A[4][4], float B[4][4], float C[4][4], int N)
{
    int i, j, k;
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            for (k = 0; k < N; k++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}
