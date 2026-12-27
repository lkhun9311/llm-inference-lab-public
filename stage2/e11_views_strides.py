"""E11: views share memory; .contiguous() copies. What do strides cost?
A 4096 x 4096 fp32 tensor and its transpose: data pointer, strides, is_contiguous; time of .contiguous();
time of summing each row (dim=1) on the original vs on the transposed view; matmul with a transposed operand."""
import json, statistics, time, torch
N = 4096
def med(f, reps=7):
    f(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)
x = torch.randn(N, N); xt = x.t()
out = {"exp": "e11", "torch": torch.__version__, "n": N,
       "x": {"stride": list(x.stride()), "contiguous": x.is_contiguous()},
       "xt": {"stride": list(xt.stride()), "contiguous": xt.is_contiguous(), "same_data_ptr": xt.data_ptr() == x.data_ptr()},
       "view_s": med(lambda: x.t()), "contiguous_copy_s": med(lambda: xt.contiguous()),
       "xt_contiguous_same_ptr": xt.contiguous().data_ptr() == x.data_ptr(),
       "rowsum_contiguous_s": med(lambda: x.sum(dim=1)), "rowsum_transposed_view_s": med(lambda: xt.sum(dim=1)),
       "matmul_contig_s": med(lambda: x @ x), "matmul_transposed_operand_s": med(lambda: x @ xt)}
print(json.dumps(out))
