# The vLLM benchmark client: the pinned vLLM CPU image (stage13/serve.sh) plus pandas, which `vllm bench serve
# --dataset-name custom` imports (vllm[bench] extra; the CPU image ships without it). Nothing else changes.
# build: docker build -f stage14/bench.Dockerfile -t llmlab/vllm-bench:0.27.1-pandas2.2.3 stage14
FROM vllm/vllm-openai-cpu@sha256:0314b8a7594a3fc54e8a0c3ca1ba0c9257302bfb546abfb49a2d6107d2d0767f
RUN /root/.local/bin/uv pip install --python /opt/venv/bin/python --no-cache "pandas==2.2.3" \
 && /opt/venv/bin/python -c "import pandas, numpy; print(pandas.__version__, numpy.__version__)"
