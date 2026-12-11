# NuSMV 2.6.0 (LGPL), the official Linux build: for the comparison in benchmarks/compare
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://nusmv.fbk.eu/distrib/NuSMV-2.6.0-linux64.tar.gz -o /tmp/n.tgz \
 && mkdir /opt/nusmv && tar -xzf /tmp/n.tgz -C /opt/nusmv --strip-components=1 && rm /tmp/n.tgz
ENV PATH=/opt/nusmv/bin:$PATH
WORKDIR /work
