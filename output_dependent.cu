/*
 * CPU fallback — loop not suitable for GPU execution.
 * Original source preserved unchanged.
 */

/*
 * test_dependent.c — Loop with carried dependency (should NOT be converted)
 */

void dependent_loop(float A[100], int N)
{
    int i;
    for (i = 1; i < N; i++) {
        A[i] = A[i - 1] + 1;
    }
}
