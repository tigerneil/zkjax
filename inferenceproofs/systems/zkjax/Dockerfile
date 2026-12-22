# Hardened non-root adapter container for OpenLabAIVerification/inference-proofs.
FROM python:3.12-slim

ARG ZKJAX_COMMIT=be0d39d88df99359f8f2cc1dc247941c8638b6be
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JAX_PLATFORMS=cpu \
    IPROOFS_ZKJAX_UPSTREAM=${ZKJAX_COMMIT}

RUN groupadd -g 10001 iproofs && useradd -m -u 10001 -g 10001 iproofs

WORKDIR /opt/zkjax-adapter
COPY . /opt/zkjax-src
RUN pip install --no-cache-dir /opt/zkjax-src \
    && cp /opt/zkjax-src/inferenceproofs/systems/zkjax/entrypoint /opt/zkjax-adapter/entrypoint \
    && cp /opt/zkjax-src/inferenceproofs/systems/zkjax/mutate_reply.py /opt/zkjax-adapter/mutate_reply.py \
    && chmod +x /opt/zkjax-adapter/entrypoint \
    && rm -rf /opt/zkjax-src

USER 10001
ENTRYPOINT ["/opt/zkjax-adapter/entrypoint"]
