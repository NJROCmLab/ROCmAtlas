FROM docker.io/rocmatlas/rocm_vllm@sha256:2a78db4a505b9838275f36a5ce4a20ac730d976735bb2330ba113723699b8e6f

COPY abstract_parser.patch stable_indexer.patch stable_topk.hip /tmp/

RUN set -eu; \
    parser=/usr/local/lib/python3.12/dist-packages/vllm/parser/abstract_parser.py; \
    test "$(sha256sum "$parser" | cut -d ' ' -f 1)" = cdb468dda85cbc5826179d892f4003d24c0663a6f7bfb3155c54639cc222bbac; \
    patch --batch --fuzz=0 -p1 -d /usr/local/lib/python3.12/dist-packages < /tmp/abstract_parser.patch; \
    python3 -m py_compile "$parser"; \
    indexer=/usr/local/lib/python3.12/dist-packages/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py; \
    test "$(sha256sum "$indexer" | cut -d ' ' -f 1)" = eb88c468d78fbee494ca50912f2d5656c502f5d4d25cf3f96d8b9e7de256f9bb; \
    patch --batch --fuzz=0 -p1 -d /usr/local/lib/python3.12/dist-packages < /tmp/stable_indexer.patch; \
    python3 -m py_compile "$parser" "$indexer"; \
    PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=4 TORCH_EXTENSIONS_DIR=/tmp/stable-topk-build \
      python3 -c 'import shutil; from torch.utils.cpp_extension import load; module = load(name="dsv41_stable_topk", sources=["/tmp/stable_topk.hip"], verbose=True, extra_cuda_cflags=["-O3"]); shutil.copy2(module.__file__, "/usr/local/lib/python3.12/dist-packages/dsv41_stable_topk.so")'; \
    python3 -c 'import torch, dsv41_stable_topk; assert hasattr(dsv41_stable_topk, "stable_top_k_per_row_prefill")'; \
    rm -rf /tmp/abstract_parser.patch /tmp/stable_indexer.patch /tmp/stable_topk.hip /tmp/stable-topk-build
