ARG BASE_IMAGE=glm53-runtime-base:20260909-validated
ARG GLM52_IMAGE=glm52-atom:mi308x-patched-20260828

FROM ${GLM52_IMAGE} AS compatible_glm52_aiter

FROM ${BASE_IMAGE}

ARG ATOM_COMMIT=a2c368c587a94dd093c5260e6cda44d3761c292f

COPY --from=compatible_glm52_aiter /app/aiter-test /opt/aiter-glm52
COPY --from=compatible_glm52_aiter /app/ATOM /opt/ATOM-glm52
COPY --from=compatible_glm52_aiter /opt/venv /opt/venv-glm52
COPY atom-glm53-mm-mtp.tar.gz /tmp/atom-glm53-mm-mtp.tar.gz
COPY atom-source.tar.gz /tmp/atom-source.tar.gz

RUN set -eux; \
    rm -rf /opt/ATOM-opt; \
    mkdir -p /opt/ATOM-opt; \
    tar -xzf /tmp/atom-glm53-mm-mtp.tar.gz -C /opt/ATOM-opt; \
    mkdir -p /opt/ATOM-unified; \
    tar -xzf /tmp/atom-source.tar.gz -C /opt/ATOM-unified --strip-components=1; \
    printf '%s\n' "${ATOM_COMMIT}" > /opt/ATOM-unified/.atom_commit; \
    python -m compileall -q /opt/ATOM-opt/atom; \
    python -m compileall -q /opt/ATOM-unified/atom; \
    test -f /opt/ATOM-opt/atom/models/glm5_next_vl.py; \
    test -f /opt/ATOM-opt/atom/models/glm5_next_mtp.py; \
    test -f /opt/ATOM-opt/atom/model_ops/glm5_next/speculative.py; \
    grep -q 'Glm5NextMultimodalModel' /opt/ATOM-opt/atom/model_engine/model_runner.py; \
    grep -q '"GlmMoeDsaForCausalLM"' /opt/ATOM-unified/atom/model_engine/model_runner.py; \
    grep -q '"Glm5NextForConditionalGeneration"' /opt/ATOM-unified/atom/model_engine/model_runner.py; \
    test -f /opt/ATOM-unified/atom/models/glm5_next_mtp.py; \
    rm /tmp/atom-glm53-mm-mtp.tar.gz /tmp/atom-source.tar.gz

ENV PYTHONPATH=/opt/ATOM-unified
WORKDIR /opt/ATOM-unified

LABEL org.opencontainers.image.title="ATOM unified GLM-5.2 and GLM-5.3-Flash runtime" \
      org.opencontainers.image.description="One ATOM runtime supporting GLM-5.2 and GLM-5.3-Flash with MTP" \
      org.opencontainers.image.base.name="glm53-runtime-base:20260909-validated" \
      org.opencontainers.image.revision="${ATOM_COMMIT}" \
      ai.atom.models="GLM-5.2-FP8,GLM-5.3-Flash" \
      ai.aiter.source.revision="f4e7c7509a915e83f1c5c3520b3315af7eb73e7c" \
      ai.aiter.glm52.revision="2a7c1b1de1709f37bb962a9bea7b4649b4accfae" \
      ai.atom.glm52.revision="b6b5a2242d941672cc0b23f4b03222a6f8a6d4bc+local-patches" \
      ai.atom.glm53.runtime="/opt/ATOM-opt" \
      ai.atom.glm53.multimodal="true" \
      ai.atom.glm53.source.sha256="dba8f8c04043db4508da2ba8f032a675b959a3ef4cf1d8071493a2eb9be3be4e" \
      ai.python.glm52.prefix="/opt/venv-glm52" \
      ai.python.glm53.prefix="/opt/venv" \
      ai.transformers.glm52.version="5.12.1" \
      ai.transformers.glm53.version="5.16.1" \
      ai.atom.mtp="true"

CMD ["/bin/bash"]
