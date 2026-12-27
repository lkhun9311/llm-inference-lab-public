# 18단계 학습 노트 — tensor parallel은 무엇을 나누고, 무엇을 더 내나

실험 코드: `stage18/`, 결과: `results/e35_tp_correctness.json`, `results/e36_allreduce.json`, `results/e37_tp_decode.json`, 테스트: `tests/test_tp.py`

## 1. 무엇을 공부하나

| 항목 | 핵심 질문 | 이 단계의 근거 |
|---|---|---|
| Megatron식 분할 | 어느 행렬을 열로, 어느 행렬을 행으로 나누면 블록마다 all-reduce 두 번으로 끝나나 | `stage18/tp.py`, E35 |
| GQA와 TP | KV head가 적은 모델은 TP 크기를 어떻게 제한하고, KV 캐시는 rank마다 얼마인가 | E35 (SmolLM2, TP = 3) |
| 정확성 | 합하는 순서가 바뀌면 logits와 토큰은 얼마나 달라지나 | E35 |
| all-reduce 비용 | 메시지 크기와 프로세스 수에 따라 지연과 대역폭은 어떻게 바뀌나 | E36 |
| TP의 손익 | decode 한 스텝에서 계산 감소와 통신 증가 중 어느 쪽이 이기나 | E37 |
| 엔진의 분할 | vLLM은 embedding과 출력 head까지 어떻게 나누나 | vLLM v0.27.1 코드, 실측 아님 |
| NCCL과 GPU 간 통신 | NVLink, PCIe에서 all-reduce 비용은 어떻게 다른가 | 18단계 이후(GPU 2장 이상) |

## 2. 개념과 원리

### 블록 하나의 분할
- attention: q, k, v 투영을 열 방향(column-parallel)으로 나눠 rank r이 head [r·H/P, (r+1)·H/P)만 갖는다. attention은 head끼리 독립이라 통신이 필요 없다. 출력 투영은 입력 열을 나눈 행 방향(row-parallel)이라 rank마다 부분합이 나오고, all-reduce 한 번으로 합친다.
- MLP: 첫 투영(GELU, 또는 SwiGLU의 gate와 up을 함께)을 열 방향으로 나누면 활성화 함수와 원소곱이 rank 안에서 끝난다. down 투영은 행 방향이고 all-reduce 한 번.
- 그래서 블록마다 all-reduce 두 번이다. 124M 모델(12층)은 decode 한 스텝에 24번이다.
- bias는 합친 뒤 한 번만 더한다. rank마다 더하면 P번 더해진다(테스트의 변이 확인에서 실패로 나타남). vLLM은 rank 0만 GEMM에 bias를 넣고 다른 rank는 넣지 않는다(`linear.py:1763`). 결과는 같다.
- GQA: q head를 나눌 때 같은 KV head를 쓰는 q head 묶음이 한 rank에 모여야 한다. P가 KV head 수를 나눠야 하므로 SmolLM2-135M(KV head 3)은 TP = 3만 된다. KV 캐시는 rank마다 1/P다.

### 결과
- E35: 124M 모델 TP = 1, 2, 4와 SmolLM2-135M TP = 3에서 greedy 64토큰이 세 프롬프트 모두 단일 프로세스와 같았다. prefill logits의 최대 차이는 4.6e-5~2.3e-4이고, 모든 위치에서 argmax가 같았다. rank당 블록 가중치는 1/P(124M: 340 → 170 → 85 MB), KV 캐시도 1/P였다.
- E36(한 PC 안의 gloo, loopback TCP): 256 B~16 KB 메시지는 크기와 거의 무관하게 2프로세스 53~56 µs, 4프로세스 127~143 µs, 8프로세스 377~471 µs였다(중앙값). 64 MiB에서는 각각 7.1, 2.3, 1.1 GB/s였다. 「지연 + 크기 × 대역폭」 직선 하나로는 맞지 않았다(최대 오차 51~79%).
- E37(124M, 전체 12 스레드): batch 1의 decode 한 스텝(반복 3회의 중앙값)은 4단계 단일 프로세스 20.2 ms, TP 코드의 TP = 1이 19.2 ms였다. TP 코드 자체가 통신 없이도 약 5% 빨랐으므로(원인은 확인하지 않음), 나눈 효과는 TP = 1과 비교해야 한다. 그 기준으로 TP = 2는 19.25 ms(같음), TP = 3은 18.8 ms(2% 빠름), TP = 4는 21.4 ms(12% 느림), TP = 6은 27.2 ms(42% 느림)였다. rank 0이 all-reduce 안에서 보낸 시간은 스텝의 15%(TP = 2)에서 47%(TP = 6)까지 늘었다. 이 시간에는 느린 rank를 기다린 시간도 들어 있다. batch 16에서는 TP = 1이 28.5 ms, 여러 프로세스로 나눈 TP = 2~6이 모두 그보다 느렸다(가장 가까운 TP = 3이 33.2 ms). 설정 순서는 고정했고, 측정 끝 무렵 다른 작업의 부하가 올라갔다(load 2.7 → 10.9). E37은 shard가 원래 가중치까지 붙잡고 있던 코드(마일스톤 검토에서 고침)로 쟀다. 계산량은 같지만 시간에 준 영향은 확인하지 않았다.

### 왜 빨라지지 않았나
- decode 메시지(토큰 하나에 768 float, 3 KB)는 지연에 묶인다. 24번 × 55 µs ≈ 1.3 ms가 TP = 2에서도 매 스텝 더해진다.
- 이 구현은 embedding과 출력 head(50257 × 768, 124M 중 38.6M, 31%)를 rank마다 통째로 들고 있다. 매개변수 비율로만 따지면, 통신이 0이어도 TP = 2의 상한은 약 1.5배다(시간 비율은 재지 않았다). vLLM은 둘 다 vocab 범위로 나눠(`VocabParallelEmbedding`, `ParallelLMHead`) embedding은 all-reduce, logits는 gather로 합친다.
- CPU에서는 rank마다 스레드가 줄어 각 rank의 행렬곱도 느려진다. GPU TP는 장치 수 자체가 늘어나므로 이 조건과 다르다.

## 3. 읽을거리

| 자료 | 무엇을 보나 |
|---|---|
| Shoeybi et al., Megatron-LM — https://arxiv.org/abs/1909.08053 | 3절 MLP와 attention의 열, 행 분할 |
| PyTorch distributed 문서 — https://pytorch.org/docs/stable/distributed.html | 백엔드(gloo, NCCL)와 collective |
| vLLM `vllm/model_executor/layers/linear.py` (v0.27.1) | `ColumnParallelLinear`, `RowParallelLinear`의 bias와 all-reduce |
| vLLM `vllm/model_executor/layers/vocab_parallel_embedding.py` (v0.27.1) | vocab 분할 embedding과 LM head |
| NCCL 문서, Collective Operations — https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html | GPU에서의 all-reduce |

## 4. 스스로 확인할 질문
1. 열 방향과 행 방향 분할을 반대로 놓으면 블록마다 통신이 몇 번 필요한가?
2. bias를 rank마다 더하면 어떤 값이 나오나? `tests/test_tp.py`가 이것을 잡는 이유는?
3. E36에서 64 MiB의 대역폭이 프로세스가 늘수록 줄었다. 한 PC 안의 loopback에서 무엇이 병목일까?
4. 출력 head를 vocab으로 나누면 E37의 TP = 2는 얼마나 빨라질까? 통신(gather)이 하나 늘어나는 것까지 넣어 예측해 보라.
