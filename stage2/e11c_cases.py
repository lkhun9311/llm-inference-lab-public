# Non-square shapes so m, n, k read from registers can be checked against the
# expected column-major call: C(300x700) = A(300x500) @ B(500x700) -> m=700 n=300 k=500
import torch
a = torch.randn(300, 500); b = torch.randn(500, 700)
at = torch.randn(500, 300).t()   # 300x500 view, stride (1, 300)
bt = torch.randn(700, 500).t()   # 500x700 view, stride (1, 500)
print("CASE 1 a@b      expect transa=N transb=N m=700 n=300 k=500"); a @ b
print("CASE 2 a.t()@b  expect transb=T"); at @ b
print("CASE 3 a@b.t()  expect transa=T"); a @ bt
