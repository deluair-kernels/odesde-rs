#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double rhs(double t, double y) {
    return -1000.0 * (y - cos(t)) - sin(t);
}

static double now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(void) {
    const double h = 1.0 / 8192, gamma = 1.0 - 1.0 / sqrt(2.0);
    const double jac = -1000.0, d = 1.0 - h * gamma * jac;
    volatile double initial = 1.0;
    for (int run = -1; run < 9; ++run) {
        const double start = now();
        double y = initial, checksum = 0.0;
        for (int i = 0; i < 131072; ++i) {
            const double t = i * h;
            const double k1 = h * rhs(t, y) / d;
            const double k2 = (h * rhs(t + h, y + k1) - 2.0 * h * gamma * jac * k1) / d;
            y += 0.5 * (k1 + k2);
            checksum += y;
        }
        const double elapsed = now() - start;
        printf("%.17g %.17g %.17g\n", elapsed, y, checksum);
    }
    return 0;
}
