FROM docker.io/rocmatlas/rocm_vllm@sha256:2a78db4a505b9838275f36a5ce4a20ac730d976735bb2330ba113723699b8e6f

COPY abstract_parser.patch /tmp/abstract_parser.patch

RUN set -eu; \
    parser=/usr/local/lib/python3.12/dist-packages/vllm/parser/abstract_parser.py; \
    test "$(sha256sum "$parser" | cut -d ' ' -f 1)" = cdb468dda85cbc5826179d892f4003d24c0663a6f7bfb3155c54639cc222bbac; \
    patch --batch --fuzz=0 -p1 -d /usr/local/lib/python3.12/dist-packages < /tmp/abstract_parser.patch; \
    python3 -m py_compile "$parser"; \
    rm /tmp/abstract_parser.patch
