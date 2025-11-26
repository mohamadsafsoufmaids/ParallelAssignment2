#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define IMG_W 640
#define IMG_H 480
#define MAX_N 255

typedef struct {
    double re;
    double im;
} Cplx;

static int compute_pixel(double cx, double cy) {
    double zx = 0.0;
    double zy = 0.0;
    double zx2, zy2, mag;
    int n = 0;

    do {
        zx2 = zx * zx;
        zy2 = zy * zy;
        zy = 2.0 * zx * zy + cy;
        zx = zx2 - zy2 + cx;
        mag = zx2 + zy2;
        n++;
    } while (n < MAX_N && mag < 4.0);

    return n;
}

static void compute_row(int row_idx, int *row_data) {
    double cy = (row_idx - IMG_H / 2.0) * 4.0 / IMG_H;
    for (int col = 0; col < IMG_W; col++) {
        double cx = (col - IMG_W / 2.0) * 4.0 / IMG_W;
        row_data[col] = compute_pixel(cx, cy);
    }
}

static void write_pgm(const char *path, int img[IMG_H][IMG_W]) {
    FILE *fp = fopen(path, "wb");
    fprintf(fp, "P2\n%d %d\n255\n", IMG_W, IMG_H);
    for (int row = 0; row < IMG_H; row++) {
        for (int col = 0; col < IMG_W; col++) {
            fprintf(fp, "%d ", img[row][col]);
        }
        fprintf(fp, "\n");
    }
    fclose(fp);
}

static void build_distribution(int rank, int nprocs, int base, int rem,
                                int **counts, int **offsets) {
    if (rank != 0) return;
    
    *counts = malloc(sizeof(int) * nprocs);
    *offsets = malloc(sizeof(int) * nprocs);

    for (int p = 0; p < nprocs; p++) {
        int rows = base + (p < rem ? 1 : 0);
        (*counts)[p] = rows * IMG_W;
    }

    (*offsets)[0] = 0;
    for (int p = 1; p < nprocs; p++) {
        (*offsets)[p] = (*offsets)[p - 1] + (*counts)[p - 1];
    }
}

static void process_rows(int start, int count, int *buffer) {
    for (int i = 0; i < count; i++) {
        compute_row(start + i, &buffer[i * IMG_W]);
    }
}

static void collect_image(int *buffer, int count, int rank,
                          int (*img)[IMG_W], int *counts, int *offsets) {
    MPI_Gatherv(buffer, count * IMG_W, MPI_INT,
                rank == 0 ? &img[0][0] : NULL,
                counts, offsets, MPI_INT, 0, MPI_COMM_WORLD);
}

static void finalize_output(int rank, double elapsed, int (*img)[IMG_W],
                            int *counts, int *offsets) {
    if (rank != 0) return;
    
    printf("[STATIC] Execution time: %.6f seconds\n", elapsed);
    write_pgm("mandelbrot_static.pgm", img);
    free(img);
    free(counts);
    free(offsets);
}

int main(int argc, char **argv) {
    int rank, nprocs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    int (*img)[IMG_W] = NULL;
    if (rank == 0) {
        img = malloc(sizeof(int) * IMG_W * IMG_H);
        if (img == NULL) {
            fprintf(stderr, "Rank %d error: allocation failed\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    double t_start = MPI_Wtime();

    int base = IMG_H / nprocs;
    int rem = IMG_H % nprocs;
    int my_count = base + (rank < rem ? 1 : 0);
    int my_start = rank * base + (rank < rem ? rank : rem);

    int *buffer = malloc(sizeof(int) * my_count * IMG_W);
    if (buffer == NULL) {
        fprintf(stderr, "Rank %d error: allocation failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    process_rows(my_start, my_count, buffer);

    int *counts = NULL;
    int *offsets = NULL;
    build_distribution(rank, nprocs, base, rem, &counts, &offsets);

    collect_image(buffer, my_count, rank, img, counts, offsets);

    double t_end = MPI_Wtime();
    double local_time = t_end - t_start;
    double max_time;
    MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    finalize_output(rank, max_time, img, counts, offsets);

    free(buffer);
    MPI_Finalize();
    return 0;
}
