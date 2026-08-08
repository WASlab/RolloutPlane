FROM python:3.12-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2 AS builder

WORKDIR /build
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN python -m pip install --no-cache-dir uv==0.11.17 \
    && uv export --frozen --no-dev --no-emit-project \
        --format requirements.txt --output-file /tmp/requirements.txt \
    && python -m pip wheel --require-hashes --no-cache-dir \
        --wheel-dir /wheels --requirement /tmp/requirements.txt
COPY src ./src
RUN python -m pip wheel --no-cache-dir --no-deps --wheel-dir /wheels .

FROM python:3.12-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2 AS runtime

RUN groupadd --system --gid 10001 rolloutplane \
    && useradd --system --uid 10001 --gid 10001 \
        --home-dir /var/lib/rolloutplane rolloutplane \
    && mkdir -p /var/lib/rolloutplane \
    && chown rolloutplane:rolloutplane /var/lib/rolloutplane
COPY --from=builder /wheels /wheels
RUN python -m pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

USER 10001:10001
WORKDIR /var/lib/rolloutplane
VOLUME ["/var/lib/rolloutplane"]
EXPOSE 50051

ENTRYPOINT ["rolloutplaned"]
CMD ["--database", "/var/lib/rolloutplane/state.db", "--listen", "127.0.0.1:50051"]
