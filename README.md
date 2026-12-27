# llm-inference-lab

LLM 추론을 0단계부터 직접 실행하며 공부하는 저장소. 단계마다 코드 · 실측 결과 · 학습 페이지를 남긴다.

- 실행 환경: AMD Ryzen 9 9950X (16C/32T), RAM 59 GiB, NVIDIA GPU 없음, Ubuntu 26.04, Python 3.14.4 (GIL on)
- GPU가 필요한 단계(CUDA · Nsight · NCCL)는 원리와 정확도까지 이 PC에서 하고, 성능 실측은 GPU를 빌려 몰아서 한다.

## 진행 상황

| 단계 | 주제 | 코드 | 결과 | 학습 페이지 |
|---|---|---|---|---|
| 0-1 | Python 심화 — asyncio · GIL · 프로세스 분리 | [`stage0/`](stage0/) | [`results/`](results/) | [`pages/stage0.html`](pages/stage0.html) |
| 0-2 | 패키징 · Docker · Linux · Git — torch 설치 크기, 레이어 순서, fd 상한 | [`stage0/`](stage0/) e4–e6 · env · vllm_images | [`results/`](results/) | [`pages/stage0-2.html`](pages/stage0-2.html) |
| 1 | C++ 기초 — 메모리 순서 · 누적 타입 · CMake · pybind11과 GIL | [`stage1/`](stage1/) e7–e9 | [`results/`](results/) | [`pages/stage1.html`](pages/stage1.html) |
| 2 | PyTorch 텐서 — dtype · view와 stride · 추론 모드 · meta device | [`stage2/`](stage2/) e10–e13 | [`results/`](results/) | [`pages/stage2.html`](pages/stage2.html) |
| 3 | LLM 직접 구현 — GPT-2, Llama를 transformers와 맞추기(Llama는 bf16 비트 단위까지, GPT-2는 bf16에서 GELU 계산 차이로 logits가 최대 2.0 다름), 캐시 없는 생성 루프, 샘플링 | [`stage3/`](stage3/) e14–e16 | [`results/`](results/) | [`pages/stage3.html`](pages/stage3.html) |
| 4 | KV 캐시 직접 구현 — 정확성, prefill · decode, 배치 decode, GQA 복제 비용, 캐시 레이아웃(연속 · 이어붙이기 · 블록) | [`stage4/`](stage4/) e17–e20 | [`results/`](results/) | [`pages/stage4.html`](pages/stage4.html) |
| 13 | vLLM 서빙(CPU) — OpenAI 호환 API, greedy 반복성 · transformers 비교, seed와 배치, KV 예산 → 토큰 용량, prefix 캐싱 | [`stage13/`](stage13/) e25–e28 | [`results/`](results/) | [`pages/stage13.html`](pages/stage13.html) |
| 14 | 벤치마크(CPU) — CPU 할당량 vs 스레드 수, vLLM vs SGLang 동시성 sweep, 측정 도구 일치도 · 오염 감지 | [`stage14/`](stage14/) e29–e31 | [`results/`](results/) | [`pages/stage14.html`](pages/stage14.html) |
| 18 | tensor parallel(CPU, gloo) — Megatron식 열, 행 분할과 GQA, 단일 프로세스와의 일치, all-reduce 비용, decode 스텝 손익 | [`stage18/`](stage18/) e35–e37 | [`results/`](results/) | [`pages/stage18.html`](pages/stage18.html) |
| 19 | speculative decoding 직접 구현(CPU) — draft 검증과 KV 캐시 되돌리기, greedy 동등성, rejection sampling 분포 보존, n-gram vs self-draft 속도와 비용 모델 | [`stage19/`](stage19/) e32–e34 | [`results/`](results/) | [`pages/stage19.html`](pages/stage19.html) |

## 실행

| 스크립트 | 인자 | 출력(JSON 한 줄) |
|---|---|---|
| `python3 stage0/e1_async_streams.py 3` | 반복 횟수 | 순차 · 동시 각 반복값과 중앙값 |
| `python3 stage0/e2_gil.py 3` | 반복 횟수 | 워커 수별 스레드 · 프로세스 시간의 중앙값 |
| `python3 stage0/e3_blocked_loop.py 3 1 5 10` | 반복 횟수, 스레드 전환 간격(ms) 여러 개 | 방식별 최대 · 스트림별 최소 · p99 토큰 간격의 중앙값 |
| `python3 stage0/e4_torch_wheels.py` | 없음(cold · warm 각 1회) | 빌드별 설치 시간 · 겉보기 크기 · 실제 디스크 · 링크 수. 끝나면 `.venvs/e4` 삭제(`KEEP=1`이면 남김). 실행 중 최대 약 8GB 사용, 약 10분 |
| `python3 stage0/e5_docker_layers.py 3` | 다시 빌드 횟수 | Dockerfile별 다시 빌드 시간과 중앙값, Docker가 보고하는 크기 두 가지 |
| `python3 stage0/e6_fd_limit.py` | 없음 | 서버 fd 상한 1024 · 65536별 성공 · 실패(단계와 오류 종류) · 서버 accept 오류 수 |
| `./stage0/env_capture.sh` | 없음 | 이 PC의 CPU · 메모리 · Python · Docker · uv · 파일시스템 |
| `./stage0/vllm_images.sh` | 없음 | 로컬 vLLM 이미지의 digest · 레이어별 바이트 |
| `python3 stage0/e2b_gil_breakdown.py 5` | 반복 횟수 | E2 재확인: 작업 안쪽 시간 · 전송 오버헤드 · 놓인 CPU/코어 수 |
| `python3 stage0/e2c_per_core.py` | 없음 | E2 재확인: 같은 작업을 물리 코어마다 고정해 잰 시간 |
| `python3 stage0/e6b_fd_list.py` | 없음 | E6 재확인: 서버가 연결 전에 연 fd 목록 |
| `results/e4_split.json` | (수동 측정 기록) | E4 재확인: wheel 26개 내려받기 423.4s · 풀기 20.1s |
| `results/vllm_images_manifest.json` | (수동 측정 기록) | 레지스트리 압축 레이어 합 vs 로컬 inspect 크기 |
| `stage1/build/e7_stride` | 없음(CMake 빌드 후) | 행 · 열 방향 합의 7회 중앙값 ms · GB/s |
| `stage1/build/e7b_stride_sweep` | 없음 | E7 재확인: N별 행(누적 1개 · 8개) · 열 방향 원소당 ns |
| `stage1/build/e8_half_accum` | 없음 | 입력 · 누적 타입별 0.1 × 1,000만 합과 상대 오차 |
| `.venvs/lab/bin/python stage1/e8_rounding_trace.py` | 없음 | E8 재확인: 합의 크기별로 덧셈 한 번이 실제로 더하는 양 |
| `stage1/probes/f16_literal.cpp` | g++ -std=c++23 | E8 출력 버그 재현 |
| `stage1/probes/f16_excess_precision.cpp` | g++ -std=c++23, `-fexcess-precision=standard\|fast\|16` | E8 출력 원인: fp16 초과 정밀도와 캐스트 · 대입 |
| `.venvs/lab/bin/python stage2/e10_dtype_matmul.py` | 없음(약 6분) | fp32 · bf16 · fp16 행렬곱 시간 · GFLOP/s · fp64 대비 오차 |
| `.venvs/lab/bin/python stage2/e10_support.py` | 없음 | CPU 저정밀 명령 플래그와 oneDNN bf16/fp16 지원 |
| `.venvs/lab/bin/python stage2/e10b_fp16_path.py > results/e10b_fp16_path.json` | 약 1분 (gdb 필요) | fp16 행렬곱이 탄 경로: oneDNN 실행 기록, gdb 스택·명령 표본 |
| `.venvs/lab/bin/python stage2/e11_views_strides.py` | 없음 | view · contiguous 복사 · 전치 view 연산 시간 |
| `.venvs/lab/bin/python stage2/e11b_transpose_matmul_copy.py` | 없음 | 전치 피연산자 행렬곱에서 복사 op · 할당이 생기는지(프로파일러) |
| `bash stage2/e11c_sgemm_flags.sh` | gdb | MKL `sgemm_`에 넘어가는 transa · transb 플래그 |
| `.venvs/lab/bin/python stage2/e12_grad_modes.py` | 없음 | 큰 · 작은 MLP의 기본 · no_grad · inference_mode 호출당 µs |
| `.venvs/lab/bin/python stage2/e13_meta_device.py` | 없음 | Llama-2-7B 모양 파라미터 수와 dtype별 GiB |
| `run stage3/e14_match_hf.py > results/e14_match_hf.json` | 없음(약 15초) | GPT-2 · SmolLM2를 fp32 · bf16에서 transformers와 비교: logits 최대 차이, argmax, 32토큰 greedy, 모델 리비전 |
| `run stage3/e14b_bf16_divergence.py > results/e14b_bf16_divergence.json` | 없음 | bf16 greedy가 갈린 자리의 1 · 2위 logits, bf16 1 · 2위 동점 빈도 |
| `run stage3/e14c_gpt2_conv1d_layout.py > results/e14c_gpt2_conv1d_layout.json` | 없음 | bf16 GPT-2 차이의 원인: 가중치 배치 × gelu 2×2 |
| `run stage3/e15_generate_nocache.py > results/e15_generate_nocache.json` | 없음(약 75초) | 길이별 forward 시간(전체 · 마지막 logits), 240토큰 캐시 없는 생성 |
| `run stage3/e16_sampling.py > results/e16_sampling.json` | 없음(약 3분, 최대 RSS 3.3GiB) | 샘플러 분포 검사, temperature, top-k 동점, top-p 두 방식, 호출 비용, 시드와 배치 |
| `run stage3/e16b_multinomial_seeds.py > results/e16b_multinomial_seeds.json` | 없음 | E16 A의 multinomial TV를 시드 20개로 다시 |
| `run stage3/e16c_top_p_fp64.py > results/e16c_top_p_fp64.json` | 없음 | top-p 두 방식의 차이: fp32 vs fp64 |
| `run stage4/e17_kvcache_correctness.py > results/e17_kvcache_correctness.json` | 없음 | 캐시 생성 vs 캐시 없음 vs HF(use_cache): 토큰, prefill · 스텝별 logits |
| `run stage4/e17b_bf16_drift.py > results/e17b_bf16_drift.json` | 없음 | bf16 캐시 차이: 스텝별 증가, 층별 첫 차이, 1행 vs 20행 곱셈 |
| `run stage4/e18_prefill_decode.py > results/e18_prefill_decode.json` | 없음 | 길이별 prefill · decode · 캐시 없는 스텝, 240토큰 생성, 캐시 바이트(공식 vs 할당) |
| `run stage4/e19_batch_decode.py > results/e19_batch_decode.json` | 없음 | 배치 1–64 decode 토큰/초 (두 번 돌림: `_run2`) |
| `run stage4/e19b_gqa_repeat.py > results/e19b_gqa_repeat.json` | 없음 | GQA K·V 복제 vs 복제 없는 attention, 배치별 decode 시간 |
| `run stage4/e20_cache_layouts.py > results/e20_cache_layouts.json` | 없음 | 연속 · 이어붙이기 · 블록 캐시의 답 · 스텝 시간 · 64요청 메모리 |
| `bash stage13/serve.sh start Qwen/Qwen2.5-0.5B-Instruct --mem 8G --kv 2 --cpus 8` | 서버 | vLLM 0.27.1 CPU 컨테이너(digest 고정, 메모리 · CPU 상한, 시작마다 새 API 키). E25 · E26 전에 띄우고 끝나면 `serve.sh stop` |
| `MEM=4G run stage13/e25_api_basics.py > results/e25_api_basics.json` | 서버 실행 중 | KV 용량(/metrics vs 공식), greedy 3회 토큰 id, transformers와 토큰 id 비교(프롬프트 id 확인 후) |
| `MEM=2G run stage13/e26_seeds_batching.py > results/e26_seeds_batching.json` | 서버 실행 중 | seed 혼자 vs 다른 요청 7개가 도는 중(서버 지표로 확인), greedy · top-5 logprob 비교 |
| `MEM=12G run stage13/e27_kv_capacity.py > results/e27_kv_capacity.json` | 서버를 직접 띄우고 멈춤 | KV 1 · 2 · 3GiB의 토큰 용량(128토큰 블록 공식) · 유휴 메모리 |
| `MEM=10G run stage13/e28_prefix_caching.py > results/e28_prefix_caching.json` | 서버를 직접 띄우고 멈춤 | prefix 캐시 켬 · 끔 · 켬: TTFT, 적중 토큰(토큰 id로 계산한 기대값과 일치 검사) |
| `MEM=8G run stage14/e30a_manifest.py 20000 1415 > results/e30a_manifest.json` | N SEED (기록된 manifest: 20000 1415) | 요청 2만 행 manifest(입력 512 · 출력 128토큰) 생성과 sha256 |
| `MEM=14G run stage14/e29_cpu_placement.py > results/e29_cpu_placement.json` | 서버를 직접 띄우고 멈춤 | vLLM CPU 배치 A · C · B(할당량 · 스레드 수 · cpuset), c=1 · 4, 3회: TPOT · 처리량 · throttle |
| `MEM=14G run stage14/e30_sweep.py > results/e30_sweep.json` | 서버를 직접 띄우고 멈춤 | vLLM vs SGLang, c=1–32, 3회, 같은 요청 구간: TTFT · TPOT · 처리량, 서버 카운터 검증, 오염 감지 |
| `MEM=14G run stage14/e31_tools.py > results/e31_tools.json` | 서버를 직접 띄우고 멈춤 | vllm bench · SGLang 도구 · 직접 만든 타이머의 일치도(라틴 방격 순서), 빈 이벤트 · 합쳐진 간격 수 |

3단계: `VIRTUAL_ENV=.venvs/lab uv pip install transformers==5.23.0 safetensors`, 모델은 `openai-community/gpt2` · `HuggingFaceTB/SmolLM2-135M`을 `~/.cache/huggingface/hub`에 받아 둔다(스냅샷이 하나여야 한다). 위 표의 `run`은 메모리 상한 안에서 돌리는 함수다. 2026-11-14 E16 첫 버전이 37.4GiB를 잡아 데스크톱 세션이 내려간 뒤로 모든 실험을 상한 안에서 돌린다.

`run`은 아래처럼 메모리 상한(swap 0)만 걸어 돌린다. 표의 `MEM=4G`처럼 실험마다 상한을 바꾼다(기본 8G). 실험은 한 번에 하나씩, 낮은 CPU 우선순위로 돌렸고 결과의 `.err`에 실행 정보를 남겼다.

```bash
run() { systemd-run --user --scope -q -p MemoryMax=${MEM:-8G} -p MemorySwapMax=0 .venvs/lab/bin/python "$@"; }
```

2단계 torch 설치: `VIRTUAL_ENV=.venvs/lab uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1`. `--extra-index-url`로 PyPI를 함께 주면 CUDA 빌드(약 7GB)가 깔렸다(2026-11-14 관찰). uv는 `--extra-index-url`을 `--index-url`보다 먼저 검색한다(`uv help pip install`).
| `.venvs/lab/bin/python stage1/e8_crosscheck.py` | 없음 | numpy 차례대로 · 짝지어 합 교차 확인 |
| `.venvs/lab/bin/python stage1/e9_python_meets_cpp.py stage1/build` | 빌드 디렉터리 | Python · C++ · numpy 합 시간, GIL 쥠 · 놓음 스레드 4개 시간 |

1단계 빌드(저장소 루트에서). 시스템 Python에는 `Python.h`가 없어(설치에 sudo 필요) uv가 관리하는 Python을 쓴다.

```bash
uv venv --python-preference only-managed --python 3.14 .venvs/lab
VIRTUAL_ENV=.venvs/lab uv pip install cmake pybind11 numpy
PATH=$PWD/.venvs/lab/bin:$PATH cmake -S stage1 -B stage1/build \
  -DPython_EXECUTABLE=$PWD/.venvs/lab/bin/python \
  -Dpybind11_DIR=$(.venvs/lab/bin/python -m pybind11 --cmakedir)
PATH=$PWD/.venvs/lab/bin:$PATH cmake --build stage1/build -j 16
```


---

# LLM 추론 학습표: 직군 영역 + 프로그래밍 기초 통합판

두 직군의 차이:
- **Inference Engineer**: 모델을 안정적이고 저렴하게 "서비스로 운영"하는 쪽입니다(서빙, 배포, 스케일링, 모니터링).
- **Inference Optimization Engineer**: 엔진과 GPU 내부로 들어가 "더 빠르게 만드는" 쪽입니다(커널, 양자화, 프로파일링, 엔진 코드 수정).

회사마다 경계는 겹칩니다. "주 활동 직군" 열은 일반적인 채용 공고 기준입니다.

"이 PC" 열은 위 실행 환경에서 할 수 있는 범위입니다(2026-11-13 검토).
- ✅ 이 PC에서 끝까지 가능
- ◐ 일부만 가능: 원리 학습과 CPU 대체 실습까지. CUDA 커널 실행 · CUDA Graph · NCCL 같은 GPU 동작의 정확도와 성능은 이 PC로 검증할 수 없어 GPU 대여가 필요
- ❌ GPU가 필요함

| 단계 | 영역 | 학습 주제 | 핵심 내용 | 언어·도구 | vLLM / SGLang 연결 | 주 활동 직군 | 이 PC |
|---|---|---|---|---|---|---|---|
| 0 | 기초 체력 | Python 심화 + 개발 환경 | asyncio, multiprocessing, typing, 패키징 / Linux, Git, Docker | Python, Bash, Docker | 두 엔진 모두 Python 비중이 높고 비동기 서버 구조 | 공통 | ✅ |
| 1 | 기초 체력 | C++ 기초 | 포인터, 메모리, 템플릿 기초, CMake 빌드 | C++ | CUDA 커널과 엔진의 C++ 확장 코드 읽기용 | 최적화 | ✅ |
| 2 | PyTorch | 텐서와 모델 구성 | Tensor, dtype(FP32/FP16/BF16), device, `nn.Module`, `torch.inference_mode` | PyTorch | 엔진의 모델 구현 파일이 모두 PyTorch 기반 | 공통 | ✅ |
| 3 | PyTorch | LLM을 직접 구현 | GPT-2/Llama 구조를 처음부터 구현, 생성 루프, 샘플링 | PyTorch (nanoGPT 참고) | 엔진 `models/` 디렉터리 코드가 읽히기 시작함 | 공통 | ✅ |
| 4 | 추론 원리 | KV Cache 직접 구현 | KV Cache 유무에 따른 속도 차이, Prefill/Decode 분리 | PyTorch | PagedAttention, RadixAttention 이해의 전제 | 공통 | ✅ |
| 5 | GPU 이해 | GPU 아키텍처 | SM, warp, 스레드 계층, 메모리 계층(HBM, shared memory, register) | NVIDIA 문서, 강의 | 엔진 옵션과 성능 특성의 근본 원인 | 최적화 | ◐ |
| 6 | GPU 이해 | 성능 모델링 | Roofline 모델, Arithmetic Intensity, memory-bound vs compute-bound | 계산 실습 | Decode가 왜 memory-bound인지 설명 가능해야 함 | 최적화 (서빙도 개념은 필수) | ◐ |
| 7 | GPU 프로그래밍 | CUDA 기초 | kernel, grid/block/thread, vector add, reduction, memory coalescing | CUDA C++ | 엔진 `csrc/` 디렉터리의 커널 읽기 | 최적화 | ◐ |
| 8 | GPU 프로그래밍 | CUDA 중급 | Shared memory tiling, matmul 최적화 단계별 구현, Tensor Core 개념 | CUDA C++ | GEMM·Attention 커널 이해의 기반 | 최적화 | ❌ |
| 9 | GPU 프로그래밍 | Triton | vector add → softmax → matmul → fused kernel 순으로 작성 | Triton (Python) | 두 엔진 모두 일부 커널을 Triton으로 작성 | 최적화 | ◐ |
| 10 | GPU 프로그래밍 | torch.compile·커스텀 연산자 | torch.compile, CUDA Graph, PyTorch custom op 등록 | PyTorch, C++/CUDA | 엔진이 CUDA Graph로 decode 오버헤드를 줄이는 원리 | 최적화 | ◐ |
| 11 | 프로파일링 | 병목 찾기 | torch.profiler, Nsight Systems(전체 흐름), Nsight Compute(커널 단위) | Nsight, PyTorch Profiler | 엔진 실행을 프로파일링해 시간 분포 분석 | 최적화 (서빙은 기초 수준) | ◐ |
| 12 | 핵심 커널 | Attention 최적화 | FlashAttention 원리(tiling, online softmax), Paged KV 접근 방식 | 논문 + Triton/CUDA 예제 | 엔진의 attention backend 선택 옵션 | 최적화 | ◐ |
| 13 | 엔진 활용 | vLLM·SGLang 서빙 | 설치, OpenAI 호환 API, 샘플링 파라미터, 메모리 옵션, prefix caching | vLLM, SGLang | 이전 학습표 1~6단계 내용 | 서빙 | ✅ / ◐ |
| 14 | 엔진 활용 | 벤치마크 | TTFT, TPOT, throughput, p50/p95, 동시성별 측정 | 엔진 내장 벤치마크 도구 | 같은 모델로 두 엔진 비교 리포트 작성 | 공통 | ✅ |
| 15 | 서빙 인프라 | 배포·운영 | Kubernetes, 오토스케일링, 로드밸런싱, Prometheus/Grafana 모니터링 | K8s, Helm, Prometheus | 엔진의 metrics 엔드포인트, router 구성 | 서빙 | ✅ |
| 16 | 서빙 인프라 | 비용·용량 설계 | 모델 크기별 GPU 메모리 계산, 동시 사용자 대비 GPU 수 산정, 멀티 LoRA | 스프레드시트, 벤치마크 결과 | 엔진 설정값과 비용의 연결 | 서빙 | ✅ |
| 17 | 모델 경량화 | 양자화 | FP8, INT8, INT4(AWQ/GPTQ) 원리와 품질 평가, 양자화 GEMM 커널 | PyTorch, 양자화 도구 | `--quantization` 옵션 사용(서빙) / 커널 구현 분석(최적화) | 공통 (깊이는 최적화) | ◐ |
| 18 | 분산 추론 | 멀티 GPU | Tensor/Pipeline/Expert Parallelism, NCCL 통신, all-reduce 비용 | PyTorch Distributed, NCCL | TP·DP 옵션 사용과 통신 병목 분석 | 공통 (깊이는 최적화) | ◐ |
| 19 | 고급 기법 | 최신 최적화 | Speculative Decoding, Prefill-Decode 분리(disaggregation), KV Cache offloading | 논문 + 엔진 문서 | 두 엔진의 해당 기능 실행 및 효과 측정 | 최적화 | ◐ |
| 20 | 엔진 내부 | 소스 코드 분석·기여 | 스케줄러, 메모리 매니저, 모델 러너 흐름 / 이슈 해결, 새 모델 추가, 커널 개선 PR | Python, CUDA, Triton | GitHub 이슈의 `good first issue`부터 시작 | 최적화 (서빙 쪽도 큰 강점) | ◐ |
| 21 | 심화 (선택) | 고성능 커널 라이브러리 | CUTLASS, CuTe, FlashInfer 구조 | C++ 템플릿, CUDA | 엔진이 내부적으로 사용하는 커널 백엔드 | 최적화 (시니어 레벨) | ◐ |

이 PC에서 ◐인 단계의 CPU 대체 실습(GPU 동작 자체를 검증하지는 못한다):

| 단계 | 대안 |
|---|---|
| 7 | 커널 작성과 nvcc 컴파일까지(실행 · 정확도 검증은 GPU 필요) |
| 9 | `TRITON_INTERPRET=1`로 정확도 검증 |
| 10 | CPU `torch.compile`(CUDA Graph는 GPU 필요) |
| 11 | torch.profiler(CPU)와 Nsight Systems CPU 추적 |
| 12 | FlashAttention을 직접 구현하고 수치가 맞는지 검증 |
| 13 | vLLM CPU 백엔드로 0.5B–1.5B 모델. SGLang CPU 지원은 미확인 |
| 17 | CPU INT8 |
| 18 | `torch.distributed` gloo 백엔드로 TP · all-reduce 동작 이해(NCCL과 GPU 간 통신은 GPU 2장 이상 필요) |
| 19 | speculative decoding 직접 구현 |
| 20 | Python · CPU 백엔드 · 문서 쪽 PR |

## 채용 공고에서 자주 요구하는 역량

**Inference Engineer** 공고는 대체로 다음을 요구합니다. 표에서는 0, 2~4, 13~18단계가 핵심입니다.
- Python 숙련도
- vLLM·SGLang·TensorRT-LLM 같은 서빙 엔진 운영 경험
- Kubernetes와 클라우드 GPU 인프라
- 지연시간과 처리량 벤치마킹
- 비용 최적화 경험

GPU 프로그래밍은 "있으면 우대" 수준인 경우가 많습니다.

**Inference Optimization Engineer** 공고는 다음을 요구하고, 오픈소스 엔진 기여 이력을 강하게 우대합니다. 표에서는 1, 5~12, 17~21단계가 핵심입니다.
- CUDA 또는 Triton 커널 작성 경험
- PyTorch 내부 구조 이해
- Nsight 기반 프로파일링
- GPU 아키텍처와 roofline 분석 능력
- 양자화와 attention 최적화 경험

## 학습 순서

처음 3개월 정도는 0~4단계와 13~14단계를 병행합니다. PyTorch로 LLM을 직접 구현하면서 동시에 vLLM·SGLang을 띄워 봅니다. 이 시점에 서빙 쪽과 최적화 쪽 중 어디가 더 재미있는지 감이 옵니다.
- 서빙 쪽이면 15~16단계로 깊게 들어갑니다.
- 최적화 쪽이면 5~12단계로 깊게 들어갑니다.

어느 쪽이든 마지막에는 20단계의 오픈소스 기여가 포트폴리오로서 가장 강력합니다. 공부한 내용을 엔진 코드와 계속 연결 지어 봅니다.

추천 자료:
- PyTorch: Andrej Karpathy의 nanoGPT와 강의
- CUDA: 『Programming Massively Parallel Processors』 교재와 GPU MODE 커뮤니티 강의
- Triton: 공식 튜토리얼(vector add부터 fused attention까지)
