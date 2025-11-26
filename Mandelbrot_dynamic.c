#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define IMG_W 640
#define IMG_H 480
#define MAX_N 255

#define ROOT 0
#define TAG_TASK 1
#define TAG_DATA 2
#define TAG_EXIT 3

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

static void assign_task(int row_idx, int dest) {
    MPI_Send(&row_idx, 1, MPI_INT, dest, TAG_TASK, MPI_COMM_WORLD);
}

static void signal_exit(int dest) {
    int sig = -1;
    MPI_Send(&sig, 1, MPI_INT, dest, TAG_EXIT, MPI_COMM_WORLD);
}

static void receive_data(int *row_data, int *row_idx, MPI_Status *status) {
    MPI_Recv(row_data, IMG_W, MPI_INT, MPI_ANY_SOURCE, TAG_DATA, MPI_COMM_WORLD, status);
    MPI_Recv(row_idx, 1, MPI_INT, status->MPI_SOURCE, TAG_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

static void insert_row(int (*img)[IMG_W], int row_idx, int *row_data) {
    for (int col = 0; col < IMG_W; col++) {
        img[row_idx][col] = row_data[col];
    }
}

static void master_loop(int nprocs, int (*img)[IMG_W]) {
    int next_row = 0;
    int done_count = 0;
    int row_idx;
    int row_data[IMG_W];
    MPI_Status status;

    for (int w = 1; w < nprocs && next_row < IMG_H; w++) {
        assign_task(next_row, w);
        next_row++;
    }

    while (done_count < IMG_H) {
        receive_data(row_data, &row_idx, &status);
        insert_row(img, row_idx, row_data);
        done_count++;

        if (next_row < IMG_H) {
            assign_task(next_row, status.MPI_SOURCE);
            next_row++;
        } else {
            signal_exit(status.MPI_SOURCE);
        }
    }
}

static void send_data(int *row_data, int row_idx) {
    MPI_Send(row_data, IMG_W, MPI_INT, ROOT, TAG_DATA, MPI_COMM_WORLD);
    MPI_Send(&row_idx, 1, MPI_INT, ROOT, TAG_DATA, MPI_COMM_WORLD);
}

static void worker_loop(void) {
    int row_idx;
    int row_data[IMG_W];
    MPI_Status status;

    while (1) {
        MPI_Recv(&row_idx, 1, MPI_INT, ROOT, MPI_ANY_TAG, MPI_COMM_WORLD, &status);

        if (status.MPI_TAG == TAG_EXIT) {
            break;
        }

        compute_row(row_idx, row_data);
        send_data(row_data, row_idx);
    }
}

int main(int argc, char **argv) {
    int rank, nprocs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    double t_start = MPI_Wtime();

    if (rank == ROOT) {
        int (*img)[IMG_W] = malloc(sizeof(int) * IMG_W * IMG_H);
        if (img == NULL) {
            fprintf(stderr, "Root error: allocation failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        master_loop(nprocs, img);

        double t_end = MPI_Wtime();
        printf("[DYNAMIC] Execution time: %.6f seconds\n", t_end - t_start);
        write_pgm("mandelbrot_dynamic.pgm", img);
        free(img);

    } else {
        worker_loop();
    }

    MPI_Finalize();
    return 0;
}
