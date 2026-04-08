/*
 * CPU fallback — loop not suitable for GPU execution.
 * Original source preserved unchanged.
 */

/*
 * test_simple.c — Single-level loop with no nesting (no transformation)
 */

void simple_add(float A[100], float B[100], float C[100], int N)
{
    int i;
    for (i = 0; i < N; i++) {
        C[i] = A[i] + B[i];
    }
}
