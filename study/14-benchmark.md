# 14단계 학습 노트 — LLM 서빙 벤치마크를 믿을 수 있게 만들기

실험 코드: `stage14/` · 결과: `results/e29_cpu_placement.json`, `results/e30_sweep.json`, `results/e31_tools.json` · 페이지: `pages/stage14.html`

## 1. 무엇을 공부하나

| 항목 | 핵심 질문 | 이 단계의 근거 |
|---|---|---|
| 지연 지표의 정의 | TTFT · TPOT · ITL · E2E는 각각 무엇을 재고, 같은 이름이 도구마다 같은 식인가 | E31 |
| 부하 모델 | closed loop(동시성 c)와 open loop(도착률)는 무엇이 다르고, 어느 쪽이 SLO 판정에 맞나 | E30 (closed loop) |
| 처리량과 goodput | 토큰/초와 「SLO를 지킨 요청의 토큰/초」는 언제 갈라지나 | 15단계 이후 |
| CPU 자원 제한 | cpuset과 CFS 할당량(quota)은 어떻게 다르고, 엔진은 어느 쪽을 보나 | E29 |
| 스레드 바인딩 | OpenMP 스레드 수가 받을 수 있는 CPU 시간보다 많으면 무슨 일이 생기나 | E29 |
| 비교 실험 설계 | 같은 요청 세트, 실행 순서 교대, 반복, 서버 카운터 교차 검증 | E30 · E31 |
| 공유 환경의 오염 | 다른 작업의 CPU 사용을 어떻게 감지하고, 감지 후 무엇을 하나 | E29–E31 |
| 도구 신뢰성 | 스트림 이벤트를 토큰으로 세는 규칙이 도구마다 다를 때 무엇을 믿나 | E31 |

## 2. 개념과 원리

### 지연 지표
- **TTFT**: 요청 전송부터 첫 토큰 도착까지. prefill과 대기열 시간이 들어간다.
- **TPOT**: (E2E − TTFT) / (출력 토큰 − 1). decode 한 스텝의 비용과, 같은 배치에 묶인 다른 요청 수가 정한다.
- **ITL**: 연속한 토큰 사이의 간격 하나하나. 128토큰 출력이면 127개. 스트림 이벤트 하나에 토큰이 여러 개 실리거나(speculative decoding), 이벤트를 건너뛰는 도구가 있으면 분포가 바뀐다.
- 원칙: 도구가 낸 요약값을 그대로 쓰지 말고, 요청별 배열에서 같은 식으로 다시 계산한다. 백분위수는 보간 방식(numpy 기본 linear)까지 고정한다.

### 부하 모델
- **closed loop**: 항상 c개가 진행 중. 서버가 느려지면 보내는 속도도 같이 줄어 대기열이 쌓이지 않는다. 엔진 내부 비교에 좋다.
- **open loop**: 정해진 도착률로 보낸다. 서버가 느려지면 대기열이 쌓이고 TTFT가 폭발한다. 실제 서비스의 SLO 판정에 맞다.
- goodput: SLO(TTFT, TPOT 상한)를 지킨 요청만 센 처리량. 같은 SLO에서 버틸 수 있는 최대 도착률로 비교한다.

### CPU 자원 제한
- `--cpuset-cpus`: 쓸 수 있는 CPU 번호. 프로세스는 `sched_getaffinity`로 본다.
- `--cpus`: CFS 대역폭 제어(cgroup v2 `cpu.max`). 주기(기본 100 ms)마다 할당량만큼만 실행하고 나머지는 멈춘다(throttle). 번호 목록에는 보이지 않는다.
- 결과(E29): vLLM은 cpuset 8개를 보고 OpenMP 스레드 7개를 띄웠고, 할당량 4에서 거의 모든 주기가 throttle됐다. 스레드를 4개로 맞추자 TPOT 40.1 → 24.4 ms(−39%).
- 지표: `cpu.stat`의 `nr_throttled / nr_periods`. `throttled_usec`는 CPU별 합이라 벽시계보다 클 수 있다.

### 비교 실험 설계
- 같은 요청: 2만 행 manifest(sha256 고정)에서 측정점마다 겹치지 않는 구간. 재시도도 같은 구간.
- 순서 효과: 엔진 순서를 반복마다 바꾸고(E30), 도구 순서는 라틴 방격(E31).
- 교차 검증: 서버의 요청 수 · 입력 · 출력 토큰 카운터가 클라이언트와 정확히 맞아야 통과. prefix 캐시 적중 0, 선점 0 확인.
- 고정하지 못한 차이는 결과와 함께 적는다(E30: 스레드 7 vs 8, KV 174,720 vs 65,536, SGLang `torch_native` attention).

### 공유 환경의 오염
- 감지: 서버 · 클라이언트 CPU 영역의 전체 사용량 − 우리 cgroup 사용량 = foreign CPU. 0.6을 넘으면 그 측정을 버리고 같은 구간으로 다시 잰다(최대 3회).
- 예방: 측정 전 60초 동안 조용해질 때까지 대기.
- 판정 구간: 오염과 처리량은 클라이언트가 잰 요청 구간(첫 전송 ~ 마지막 응답)에서 본다. 서버 지표로 본 활동 구간은 SGLang에서 실제 요청보다 최대 0.9초 늦게 시작해(E30 재실행) 요청 일부를 놓친다. 컨테이너와 호스트는 같은 CLOCK_MONOTONIC을 쓰므로 두 시각을 바로 비교할 수 있다. E29는 이 규칙보다 먼저 재었으므로 오염과 throttle을 서버 지표의 활동 구간으로 판정했다(`results/e29_cpu_placement.json`에 요청 구간 필드가 없다, 코드 리뷰 #7).
- 한계: 측정 도중 부하는 막지 못한다. 세 번 모두 버려진 점은 빈 칸으로 남긴다(E29 1개, 첫 E31 4개). E31은 위 판정 구간으로 다시 재서(12-05) 36/36점을 얻었다. 공유 PC에서는 다른 작업을 CPU 16-31로, 측정을 0-15로 나눈 것이 결정적이었다.

### 도구 신뢰성
- 두 엔진 모두 텍스트가 빈 토큰 이벤트를 보낸다. 서버 토큰 수(128) = 텍스트 이벤트 + 빈 이벤트로 확인했다.
- vllm bench와 직접 만든 타이머는 빈 이벤트를 토큰으로 세고, SGLang 도구는 건너뛴다. TTFT · TPOT는 일치하지만 ITL은 달라진다.
- 건너뛴 빈 토큰이 중간이면 간격 두 개가 합쳐질 뿐 TPOT는 그대로다. 첫 토큰이 비면 TTFT가 늘고 TPOT가 줄며 E2E는 그대로다. 마지막 토큰이 비면 TPOT와 E2E가 모두 짧아진다. 도구 출력만으로는 구분할 수 없다.
- 마지막 토큰은 빈 텍스트와 finish_reason을 함께 실어 올 수 있다. 이것이 토큰인지 끝 표시인지는 서버의 토큰 수와 맞춰 보고 정한다.
- 이 규칙은 이 버전, 이 스트리밍 방식, speculative decoding 끔에서만 확인했다. 다른 서버에서는 token id(`return_token_ids`)로 다시 확인한다.

## 3. 읽을거리

| 자료 | 무엇을 보나 |
|---|---|
| DistServe, arXiv:2401.09670 — https://arxiv.org/abs/2401.09670 | goodput 정의, SLO 기반 평가 |
| Linux CFS bandwidth control — https://docs.kernel.org/scheduler/sched-bwc.html | `cpu.max`, 주기와 할당량, throttle 통계 |
| vLLM 벤치마크 코드 — https://github.com/vllm-project/vllm/tree/main/vllm/benchmarks | `endpoint_request_func.py`의 스트림 처리, `serve.py`의 지표 정의 |
| SGLang 벤치마크 코드 — https://github.com/sgl-project/sglang/tree/main/python/sglang/benchmark | `serving.py`의 스트림 처리, `datasets/custom.py`의 섞기 |
| vLLM CPU 백엔드 — https://github.com/vllm-project/vllm/blob/main/vllm/utils/ompmultiprocessing.py | OpenMP 자동 바인딩과 예약 CPU |

## 4. 스스로 확인할 질문
1. `--cpus 4`와 `--cpuset-cpus 0-3`은 OpenMP 스레드 수에 각각 어떻게 영향을 주나?
2. closed loop c=8의 TPOT와 open loop 도착률 X의 TPOT를 비교하려면 무엇을 맞춰야 하나?
3. 도구 A와 B의 TPOT는 같은데 ITL p95가 다르다. 어디부터 확인하나?
4. 공유 PC에서 측정 하나가 버려졌다. 다른 요청 구간으로 다시 재면 안 되는 이유는?
