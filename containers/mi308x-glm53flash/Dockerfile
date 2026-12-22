FROM docker.io/rocmatlas/rocm_atom@sha256:017215f25033decb67f8d3c834368f8158c830564b4e8da1c98abc80ce538a65
WORKDIR /opt/ATOM-opt
COPY atom.patch /tmp/atom.patch
RUN patch --batch --fuzz=0 -p1 < /tmp/atom.patch && rm /tmp/atom.patch
