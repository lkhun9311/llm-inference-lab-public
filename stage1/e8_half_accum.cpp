// E8: add 0.1 ten million times. The answer is 1,000,000.
// What you get depends on the type you ADD INTO (the accumulator), not only the input type.
#include <cmath>
#include <cstdio>
#include <stdfloat>

constexpr long N = 10'000'000;

template <class In, class Acc>
double run(In x) {
    Acc acc = static_cast<Acc>(0);
    for (long i = 0; i < N; ++i) acc = static_cast<Acc>(acc + static_cast<Acc>(x));
    return static_cast<double>(acc);
}

int main() {
    const double truth = 1'000'000.0;
    struct Row { const char* name; double v; } rows[] = {
        {"fp16 in, fp16 acc",  run<std::float16_t,  std::float16_t>(0.1f16)},
        {"bf16 in, bf16 acc",  run<std::bfloat16_t, std::bfloat16_t>(0.1bf16)},
        {"fp16 in, fp32 acc",  run<std::float16_t,  float>(0.1f16)},
        {"bf16 in, fp32 acc",  run<std::bfloat16_t, float>(0.1bf16)},
        {"fp32 in, fp32 acc",  run<float, float>(0.1f)},
        {"fp32 in, fp64 acc",  run<float, double>(0.1f)},
    };
    // the value each type actually stores for "0.1" (read back through volatile so nothing is folded)
    volatile std::float16_t h = 0.1f16; volatile std::bfloat16_t bh = 0.1bf16; volatile float f = 0.1f;
    std::printf("{\"exp\":\"e8\",\"n\":%ld,\"truth\":%.1f,\"input_fp16\":%.12f,\"input_bf16\":%.12f,\"input_fp32\":%.12f,\"rows\":[",
                N, truth, static_cast<double>(static_cast<float>(h)), static_cast<double>(static_cast<float>(bh)), static_cast<double>(f));
    for (int i = 0; i < 6; ++i)
        std::printf("%s{\"case\":\"%s\",\"sum\":%.6f,\"rel_err\":%.6e}", i ? "," : "", rows[i].name, rows[i].v,
                    std::fabs(rows[i].v - truth) / truth);
    std::printf("]}\n");
}
