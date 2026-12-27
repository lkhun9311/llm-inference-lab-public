// E7: same data, same arithmetic, different memory order.
// A float matrix N x N is stored row by row (row-major), one contiguous block.
// Summing along rows reads consecutive addresses; summing along columns jumps N floats each step.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <vector>

constexpr int N = 4096;                 // 4096 * 4096 * 4 B = 64 MiB, far larger than any cache

double sum_rows(const float* m) {       // m[i*N + j], j moves fastest: stride 1
    double s = 0;
    for (int i = 0; i < N; ++i) {
        const float* row = m + static_cast<size_t>(i) * N;   // pointer to the start of row i
        for (int j = 0; j < N; ++j) s += row[j];
    }
    return s;
}

double sum_cols(const float* m) {       // i moves fastest: stride N floats = 16 KiB
    double s = 0;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) s += m[static_cast<size_t>(i) * N + j];
    return s;
}

template <class F>                       // a template: works for any callable F
double median_ms(F f, const float* m, double& out) {
    std::vector<double> t;
    for (int r = 0; r < 7; ++r) {
        auto a = std::chrono::steady_clock::now();
        out = f(m);
        auto b = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main() {
    auto m = std::make_unique<float[]>(static_cast<size_t>(N) * N);   // owns the memory; freed automatically
    for (size_t k = 0; k < static_cast<size_t>(N) * N; ++k) m[k] = static_cast<float>(k % 7) * 0.5f;
    double r1, r2;
    double row_ms = median_ms(sum_rows, m.get(), r1);
    double col_ms = median_ms(sum_cols, m.get(), r2);
    double bytes = static_cast<double>(N) * N * sizeof(float);
    std::printf("{\"exp\":\"e7\",\"n\":%d,\"bytes\":%.0f,\"reps\":7,\"row_ms\":%.3f,\"col_ms\":%.3f,"
                "\"row_gbps\":%.2f,\"col_gbps\":%.2f,\"same_result\":%s}\n",
                N, bytes, row_ms, col_ms, bytes / row_ms / 1e6, bytes / col_ms / 1e6, r1 == r2 ? "true" : "false");
}
