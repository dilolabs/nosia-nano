FROM rust:1.100.0-slim-bookworm@sha256:bb875b0f8ce726053e259034848c471840e96bfe591fd52556178ae9a05e6126 AS rust
WORKDIR /build
COPY Cargo.toml Cargo.lock ./
RUN test "$(uname -m)" = aarch64 && mkdir src && touch src/main.rs && cargo fetch --locked

FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS build
WORKDIR /build
# Dereference the SONAME links; the base image already supplies libcudart.
RUN mkdir /libs && cp -L /usr/local/cuda/lib64/libcublas.so.13 /usr/local/cuda/lib64/libcublasLt.so.13 /libs/
COPY --from=rust /usr/local/rustup/toolchains/1.100.0-aarch64-unknown-linux-gnu/ /opt/rust/
COPY --from=rust /usr/local/cargo/registry/ /cargo/registry/
ENV PATH="/opt/rust/bin:${PATH}" CARGO_HOME=/cargo CUDA_HOME=/usr/local/cuda
COPY Cargo.toml Cargo.lock build.rs ./
COPY cuda/engine.cu cuda/*.cuh cuda/
COPY src/*.rs src/
ARG PROFILE=512k
RUN --network=none case "$PROFILE" in \
      270k) set -- ;; \
      512k) set -- --features long-context ;; \
      1m-experimental) set -- --features paged-context ;; \
      *) echo 'PROFILE must be 270k, 512k or 1m-experimental' >&2; exit 1 ;; \
    esac && cargo build --frozen --release "$@"

# Hosted ARM64 CI compiles CUDA with nvcc and runs CPU tests without
# mounting a GPU, a model directory or any credentials.
FROM build AS cpu-tests
COPY test_sessions.py ./
COPY tests/startup.rs tests/
RUN --network=none cargo test --frozen && cargo test --frozen --features long-context
# Only the VMM profile links the driver directly. Allow the loader to find
# the toolkit stub in this test stage; the runtime uses the NVIDIA driver.
RUN --network=none mkdir /test-driver && \
    ln -s "$CUDA_HOME/lib64/stubs/libcuda.so" /test-driver/libcuda.so.1 && \
    LD_LIBRARY_PATH="/test-driver:${LD_LIBRARY_PATH}" cargo test --frozen --features paged-context

FROM nvidia/cuda:13.0.2-base-ubuntu24.04@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701
ARG PROFILE=512k
LABEL org.opencontainers.image.title="Nosia Nano ${PROFILE}" \
      org.opencontainers.image.version="10.2.0" \
      org.opencontainers.image.source="https://github.com/dilolabs/nosia-nano"
COPY --from=build /libs/ /usr/local/cuda/targets/sbsa-linux/lib/
COPY --from=build /usr/share/doc/libcublas-13-0/copyright /usr/share/doc/libcublas-13-0/
COPY --from=build /opt/rust/share/doc/rust/COPYRIGHT-library.html /usr/share/doc/nosia-nano/
COPY LICENSE NOTICE THIRD_PARTY_NOTICES.md MODEL-LICENSE.md model.sha256 /usr/share/doc/nosia-nano/
COPY --from=build /build/target/release/nosia-nano /usr/local/bin/
ENV NANO_MODE=fp4 NANO_BIND=0.0.0.0 NANO_API_KEY_FILE=/run/secrets/api-key CUDA_CACHE_DISABLE=1
USER 1000:1000
EXPOSE 8888
HEALTHCHECK --start-period=180s --interval=15s --timeout=4s --retries=3 \
    CMD ["bash", "-ec", "exec 3<>/dev/tcp/127.0.0.1/8888; printf 'GET /health HTTP/1.1\\r\\nHost: localhost\\r\\n\\r\\n' >&3; read -r status <&3; [[ $status == 'HTTP/1.1 200 OK'* ]]"]
ENTRYPOINT ["/usr/local/bin/nosia-nano"]
CMD ["/model", "serve", "8888"]
