#include <cstdio>
#include <stdfloat>
int main() {
    std::printf("A cast-in-printf: %.12f %.12f %.12f\n", (double)0.1f16, (double)0.1bf16, (double)0.1f);
    double h = (double)0.1f16; std::printf("B via variable:   %.12f\n", h);
    std::float16_t v = 0.1f16; std::printf("C runtime value:  %.12f\n", (double)v);
    constexpr double k = static_cast<double>(0.1f16); std::printf("D constexpr:      %.12f\n", k);
}
