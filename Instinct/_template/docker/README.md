# Container Assets

Add Dockerfiles, build scripts, or container configuration only when needed.
Document the base image tag and digest, pinned dependencies or source commits,
build arguments, build command, and launch command in the recipe README.

Record required GPU device access, mounts, runtime options, and topology-related
settings. For offline workflows, document image export/import commands, artifact
location, and checksum. Keep image archives outside Git.
