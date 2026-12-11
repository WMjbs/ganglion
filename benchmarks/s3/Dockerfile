# CBMC (official release .deb) for the S3 comparison: if/else C + CBMC vs Ganglion.  docker build -t ganglion-cbmc .
FROM ubuntu:24.04
ADD https://github.com/diffblue/cbmc/releases/download/cbmc-6.11.0/ubuntu-24.04-cbmc-6.11.0-Linux.deb /tmp/cbmc.deb
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev /tmp/cbmc.deb && rm -rf /var/lib/apt/lists/* /tmp/cbmc.deb
WORKDIR /work
