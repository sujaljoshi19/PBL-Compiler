int main() {
    int A[4][4], B[4][4], C[4][4];
    int i, j, k;

    for(i = 0; i < 4; i++) {
        for(j = 0; j < 4; j++) {
            C[i][j] = 0;
        }
    }

    for(i = 0; i < 4; i++) {
        for(j = 0; j < 4; j++) {
            for(k = 0; k < 4; k++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }

    return 0;
}