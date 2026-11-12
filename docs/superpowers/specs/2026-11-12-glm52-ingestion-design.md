# GLM-5.2 Evidence Ingestion

## User Scope

Inspect existing GLM-5.2 deployment and complete test evidence on node3 and
upload it as ROCmAtlas's first model. Author English documentation, retaining
unchanged historical source bytes for provenance. Do not run new GPU tests.

## Organization and Approach

Use `Instinct/mi308x/glm-5.2/` with separate `native-atom-fp8-tp8/` and
`vllm-atom-fp8-tp8/` recipes. A single mixed recipe would obscure the distinct
server implementations, precision/cache settings and benchmark contracts;
best-point-only documentation would omit the requested full results.

Each method includes its recoverable raw evidence, source paths and SHA256
manifest, exact known identities, deployment guidance and explicit gaps. The
native recipe also provides a portable CPU-only result normalizer. Update root,
Instinct and hardware indexes to link to the model.

## Boundaries

Historical validation is not current-host reproduction. Distinguish actual input
length from configured model limit, image IDs from registry digests, source
labels from verified source HEADs, and metadata hashes from full weight hashes.
Keep failed, incomplete and proposal-only cases. Do not merge different request
counts, seed/rate/warmup settings, decimal/binary lengths, or engine methods.

Omit model weights, multi-gigabyte image archives, histories/cache contents,
raw Docker inspection/environment dumps, unrelated GLM-5 and GLM-5.3 results.
List inaccessible originals and excluded other-host reports explicitly. Do not
claim a self-contained source rebuild or comprehensive quality acceptance.
