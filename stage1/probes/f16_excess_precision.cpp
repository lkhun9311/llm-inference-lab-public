#include <cstdio>
#include <stdfloat>
int main() {
    std::printf("E literal:            %.12f\n", (double)0.1f16);
    std::printf("F cast to f16 first:  %.12f\n", (double)(std::float16_t)0.1f16);
    std::printf("G sum literal+0:      %.12f\n", (double)(0.1f16 + 0.0f16));
    std::float16_t a = 0.1f16, b = 0.2f16;
    std::printf("H a+b direct:         %.12f\n", (double)(a + b));
    std::float16_t c = a + b;
    std::printf("I a+b stored:         %.12f\n", (double)c);
}
