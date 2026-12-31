#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double rhs(double y, double s, double c) {
    return -1000.0 * (y - c) - s;
}

static double now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void scalar(void) {
    const double h = 1.0 / 8192, gamma = 1.0 - sqrt(0.5);
    const double jac = -1000.0, d = 1.0 - h * gamma * jac;
    volatile double initial = 1.0;
    for (int run = -1; run < 9; ++run) {
        const double start = now();
        double y = initial, checksum = 0.0;
        double s = 0.0, c = 1.0;
        for (int i = 0; i < 131072; ++i) {
            const double t = i * h;
            const double sn = sin(t + h), cn = cos(t + h);
            const double k1 = h * rhs(y, s, c) / d;
            const double k2 = (h * rhs(y + k1, sn, cn) - 2.0 * h * gamma * jac * k1) / d;
            y += 0.5 * (k1 + k2);
            s = sn;
            c = cn;
            checksum += y;
        }
        const double elapsed = now() - start;
        printf("%.17g %.17g %.17g\n", elapsed, y, checksum);
    }
}

static void heat(void) {
    const double h = 1.0 / 32768, gamma = 1.0 - sqrt(0.5);
    double factors[128], state[128];
    for (int k = 1; k <= 128; ++k) {
        const double r = -(k * k), d = 1.0 - h * gamma * r;
        const double k1 = h * r / d;
        const double k2 = (h * (r * (1.0 + k1)) - 2.0 * h * gamma * r * k1) / d;
        factors[k - 1] = 1.0 + 0.5 * (k1 + k2);
    }
    for (int run = -1; run < 9; ++run) {
        for (int k = 1; k <= 128; ++k) state[k - 1] = 1.0 / (k * k);
        const double start = now();
        double checksum = 0.0;
        for (int i = 0; i < 1024; ++i) {
            double sum = 0.0;
            for (int j = 0; j < 128; ++j) state[j] *= factors[j];
            for (int j = 0; j < 128; ++j) sum += state[j];
            checksum += sum;
        }
        printf("%.17g %.17g %.17g\n", now() - start, state[0], checksum);
    }
}

int main(void) {
    scalar();
    heat();
    return 0;
}
