FROM python:3.13-slim

# --- runtime environment ----------------------------------------------------
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    # Torch defaults to one thread per visible core. With several workers each
    # spawning a full pool they contend and throughput drops below a single
    # worker's. Set explicitly; raise alongside the container's CPU limit.
    OMP_NUM_THREADS=2

WORKDIR /srv

# Dependencies first, so editing application code doesn't reinstall torch.
COPY requirements.txt .

# The CPU wheel index is the single most important line in this file. A plain
# `pip install torch` pulls the CUDA build and drags in ~2 GB of nvidia-*
# libraries that a CPU-only service never loads.
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Bake the embedding model into the image. Without this, every cold start
# downloads ~90 MB from huggingface.co — slow, and a startup dependency on a
# third party that fails outright in an air-gapped or egress-restricted network.
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('all-MiniLM-L6-v2')"

# Set *after* the download, not in the ENV block above. Offline mode applies to
# build steps too, so declaring it earlier blocks the very download that makes
# running offline possible — which is exactly how the first build of this image
# failed.
ENV HF_HUB_OFFLINE=1

COPY app/ /srv/app/

# Run as a non-root user. Created after the installs so the layers above stay
# cacheable, and given ownership of HF_HOME so the model is readable.
RUN useradd --create-home --uid 10001 app \
    && chown -R app:app /opt/hf /srv
USER app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
