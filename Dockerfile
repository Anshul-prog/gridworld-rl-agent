FROM python:3.11-slim

WORKDIR /app

# CPU-only torch first - the same trick .github/workflows/ci.yml's `test`
# job uses, so pip's resolver sees torch>=2.1.0 already satisfied and
# skips the much larger default CUDA-enabled wheel.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY envs/ envs/
COPY agents/ agents/
COPY training/ training/
COPY evaluation/ evaluation/
COPY scripts/ scripts/
COPY utils/ utils/
RUN pip install --no-cache-dir -e ".[dev]"

COPY models/dqn_policy.onnx models/dqn_best.pt models/
COPY logs/baselines.json logs/

EXPOSE 8000

CMD ["uvicorn", "scripts.serve:app", "--host", "0.0.0.0", "--port", "8000"]
