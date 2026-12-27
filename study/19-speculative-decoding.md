# 19단계 학습 노트 — speculative decoding은 언제 빨라지나

실험 코드: `stage19/`, 결과: `results/e32_greedy_equivalence.json`, `results/e33_sampling_distribution.json`, `results/e34_speedup.json`, 테스트: `tests/test_specdec.py`

## 1. 무엇을 공부하나

| 항목 | 핵심 질문 | 이 단계의 근거 |
|---|---|---|
| 검증 한 번에 여러 토큰 | draft k개를 target forward 한 번으로 어떻게 검증하고, KV 캐시는 거절 뒤 어떻게 되돌리나 | `stage19/specdec.py`, E32 |
| greedy 동등성 | greedy speculative 출력이 일반 greedy와 토큰 단위로 같은가 | E32 |
| 분포 보존 | rejection sampling이 target 분포를 정확히 지키는 이유와 조건(q의 정의) | 테스트, E33 |
| 비용 모델 | 수락률, draft 비용, 검증 비용으로 속도 향상을 예측할 수 있나 | E34 |
| proposer 선택 | 모델 없는 n-gram과 학습 안 한 self-draft 중 무엇이 이기나 | E32, E34 |
| 학습된 draft | EAGLE, Medusa, LayerSkip은 무엇을 학습시켜 수락률을 올리나 | 19단계 이후(GPU) |

## 2. 개념과 원리

### 한 스텝
- 캐시에는 마지막 토큰(pending)을 뺀 모든 토큰이 들어 있다.
- proposer가 d_1..d_k를 낸다. target은 [pending, d_1..d_k]를 forward 한 번에 넣고 분포 P_0..P_k를 얻는다. P_i는 d_1..d_i 뒤의 분포다.
- 왼쪽부터 수락한다. 처음 거절된 자리에서 대체 토큰 하나를 뽑고 끝낸다. k개를 모두 수락하면 P_k에서 bonus 토큰을 뽑는다.
- 그래서 target forward 한 번에 1~k+1개 토큰이 나온다. 거절된 토큰과 그 뒤의 캐시 항목은 `cache.len`을 되돌려 버린다(다음 쓰기가 덮어쓴다).

### 수락 규칙
- greedy: d_i가 argmax P_{i-1}과 같으면 수락한다. 출력은 일반 greedy와 같아야 한다.
- sampling: 확률 min(1, p(d)/q(d))로 수락하고, 거절하면 max(0, p − q)를 정규화한 분포에서 뽑는다. 이렇게 하면 나오는 토큰마다 정확히 p를 따른다.
- q는 그 draft를 실제로 만든 분포다. n-gram 조회와 argmax draft는 점질량(point mass)이므로 수락 확률은 p(d), 거절 뒤에는 p에서 d를 0으로 만든 분포를 정규화해 뽑는다.
- 테스트는 작은 분포에서 수락과 거절 분기를 모두 열거해 처음 세 토큰의 결합 분포가 p1 p2 p3와 1e-12 이내로 같은지 본다. 수락 뒤의 거절과 bonus까지 들어간다. 정규화를 빼거나 q를 무시하는 등 9가지로 코드를 고장 내면 모두 실패한다.

### 결과
- E32: GPT-2와 SmolLM2-135M, fp32, 프롬프트 4개, 128토큰, k = 1, 2, 4, 8의 64회 실행이 모두 일반 cached greedy와 토큰 단위로 같았다. target이 여러 토큰을 한 번에 보면 logits 마지막 비트가 달라질 수 있지만, 이 실행에서는 바뀐 토큰이 없었다.
- E33: 실제 모델에서 4,000회 실행한 첫 토큰과 둘째 토큰의 TV(총변동거리)가 p에서 직접 같은 수를 뽑았을 때의 잡음 p95 안에 있었다(네 값 0.040~0.050, 잡음 p95 0.051~0.069). 증명이 아니라 점검이다.
- E34의 핵심 측정(4 스레드, 문맥 96): target forward는 새 토큰 1개에 20.3 ms, 9개에 22.0 ms였다. 이 크기의 모델은 CPU에서 가중치 읽기와 고정 비용이 지배해, 토큰 9개 검증이 1개 decode와 거의 같은 값이다. 두 번의 실행 모두 2개, 4개가 1개보다 빨랐다(16.1, 17.6 ms). 원인은 확인하지 않았다.
- n-gram greedy는 모든 경우에 빨랐다(1.33~5.25배, k = 8에서 1.46~5.25배). 앞선 출력을 반복하는 생성일수록 크다. 작은 모델의 greedy 출력은 같은 문장을 되풀이하기 쉬워서, 이 배율은 실제 서비스 텍스트보다 유리한 조건의 값이다.
- self-draft(30층 중 앞 8층, 15층)는 모든 경우에 느렸다(0.17~0.89배). 검증한 draft 중 수락된 비율이 0~33%로 낮고, draft 한 토큰 비용이 7.7 ms, 11.4 ms로 target의 38%, 56%다. 고정 비용 때문에 층 수 비율(27%, 50%)보다 비싸다.
- 측정한 비용으로 만든 예측(스텝당 토큰 수 × 1토큰 비용 ÷ (draft 비용 + 스텝마다 실제 검증한 토큰 수의 비용 평균))은 측정값보다 n-gram 16건에서 1~11%, self-draft 32건에서 4~10% 높았다. 예측에 넣지 않은 Python 루프와 조회 비용만큼 측정이 느린 것으로 보인다(확인하지 않음).
- 논문의 식 (1 − a^(k+1)) / ((1 − a)(c k + 1))은 draft마다 같은 확률 a로 독립 수락되고, 검증 비용이 target 한 스텝이라고 둔다. a를 실제로 비교한 draft(첫 거절까지)에서 구하면 self-draft에서 측정값과 −8~+9% 차이였다. 제안한 draft 전체로 나누면 첫 거절 뒤 검증되지 않은 draft까지 세어 a가 작게 나온다.

### 왜 self-draft가 졌나
- 학습 없이 중간 층에서 바로 head를 붙이면 그 층의 표현이 다음 토큰을 잘 예측하지 못한다. LayerSkip은 layer dropout과 early-exit 손실로 이 부분을 학습시킨다.
- Medusa는 head 여러 개, EAGLE은 특징(feature) 수준의 작은 autoregressive draft를 학습시킨다. 모두 「draft 비용은 낮게, 수락률은 높게」를 학습으로 얻는다.
- 실측이 아닌 것: 학습된 draft와 GPU에서의 배율은 이 단계에서 재지 않았다. GPU에서는 decode가 메모리 대역폭에 묶이는 정도가 달라 검증 비용 곡선도 다르다.

## 3. 읽을거리

| 자료 | 무엇을 보나 |
|---|---|
| Leviathan et al., Fast Inference from Transformers via Speculative Decoding — https://arxiv.org/abs/2211.17192 | 2.3절 수락 규칙, 3.3절 속도 향상 식 |
| Chen et al., Accelerating Large Language Model Decoding with Speculative Sampling — https://arxiv.org/abs/2302.01318 | 같은 규칙의 다른 증명 |
| vLLM n-gram speculative decoding — https://docs.vllm.ai/en/latest/features/speculative_decoding/n_gram/ | 엔진에서 n-gram 설정 |
| Elhoushi et al., LayerSkip — https://arxiv.org/abs/2404.16710 | self-draft를 학습으로 쓸 만하게 만드는 법 |
| Cai et al., Medusa — https://arxiv.org/abs/2401.10774 | draft head 여러 개와 tree 검증 |
| Li et al., EAGLE — https://arxiv.org/abs/2401.15077 | feature 수준 draft |

## 4. 스스로 확인할 질문
1. n-gram 조회로 만든 draft를 sampling에서 쓸 때 q는 무엇이고, 거절 뒤에는 어떤 분포에서 뽑나?
2. 거절 뒤 KV 캐시에서 무엇을 남기고 무엇을 버리나? 캐시 길이를 되돌리지 않으면 E32의 어느 실행이 먼저 어긋나나?
3. E34에서 target 검증 비용이 토큰 수에 거의 무관했다. GPU에서 큰 배치를 돌릴 때도 그럴까?
4. self-draft의 수락률이 a, 비용 비율이 c일 때 k = 4에서 손익분기가 되려면 a가 얼마여야 하나? E34의 c로 계산해 보라.
