// E7b: re-check two unverified E7 explanations without hardware counters (perf is blocked here).
//  (1) Is the row-order sum limited by the serial add chain rather than memory?
//      -> compare 1 accumulator with 8 independent accumulators on the same row-order read.
//  (2) Is the column-order slowdown a cache-capacity effect?
//      -> sweep N. One column pass touches N cache lines (N * 64 B). It fits L1d (48 KiB) up to N = 768,
//         and L2 (1 MiB) up to N = 16384. If the cause is capacity, col/row should step up near those sizes.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <vector>

using clk = std::chrono::steady_clock;

double row1(const float* m, size_t n) { double s = 0; for (size_t k = 0; k < n * n; ++k) s += m[k]; return s; }
double row8(const float* m, size_t n) {
    double a[8] = {0};                              // 8 independent chains the CPU can overlap
    size_t k = 0, t = n * n;
    for (; k + 8 <= t; k += 8) for (int u = 0; u < 8; ++u) a[u] += m[k + u];
    double s = 0; for (int u = 0; u < 8; ++u) s += a[u]; for (; k < t; ++k) s += m[k];
    return s;
}
double col1(const float* m, size_t n) { double s = 0; for (size_t j = 0; j < n; ++j) for (size_t i = 0; i < n; ++i) s += m[i * n + j]; return s; }

template <class F> double med_ns_per_elem(F f, const float* m, size_t n, double& out) {
    std::vector<double> t; int reps = n <= 2048 ? 15 : 5;
    for (int r = 0; r < reps; ++r) {
        asm volatile("" : : "r"(m) : "memory");   // the compiler must assume m changed: no caching of results across reps
        auto a = clk::now(); out = f(m, n); asm volatile("" : : "g"(out) : "memory"); auto b = clk::now();
        t.push_back(std::chrono::duration<double, std::nano>(b - a).count() / (double(n) * n)); }
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}

int main() {
    std::printf("{\"exp\":\"e7b\",\"rows\":[");
    size_t ns[] = {256, 512, 768, 1024, 2048, 4096, 8192, 16384};
    for (int i = 0; i < 8; ++i) {
        size_t n = ns[i];
        auto m = std::make_unique<float[]>(n * n);
        for (size_t k = 0; k < n * n; ++k) m[k] = float(k % 7) * 0.5f;
        double a, b, c;
        double r1 = med_ns_per_elem(row1, m.get(), n, a), r8 = med_ns_per_elem(row8, m.get(), n, b), c1 = med_ns_per_elem(col1, m.get(), n, c);
        std::printf("%s{\"n\":%zu,\"matrix_bytes\":%zu,\"col_pass_lines_bytes\":%zu,\"row1_ns\":%.4f,\"row8_ns\":%.4f,\"col1_ns\":%.4f,"
                    "\"row8_gbps\":%.2f,\"col_over_row1\":%.2f,\"sums_equal\":%s}",
                    i ? "," : "", n, n * n * 4, n * 64, r1, r8, c1, 4.0 / r8, c1 / r1, (a == c && a == b) ? "true" : "false");
    }
    std::printf("]}\n");
}
