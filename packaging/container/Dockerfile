# The image for a lab server an administrator already runs with the NVIDIA
# container toolkit (ZERO_SETUP 4.14). It is the release binary and nothing
# else: no Python, no PyTorch, no checkout. The machine builds its runtime on
# first need, into /data, which is what a volume is for.
#
#   scripts/ops/image.sh                  builds dscp-lab from a static build
#   docker run --rm -v dscp:/data dscp-lab join <link>
#   docker run -d --gpus all -v dscp:/data dscp-lab agent
#
# Build with the directory holding `dscp-worker` as the context; image.sh does.
FROM debian:bookworm-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY dscp-worker /usr/local/bin/dscp-worker
RUN ln -s dscp-worker /usr/local/bin/dscp \
 && mkdir /data && chmod 1777 /data
# HOME beside DSCP_HOME so a tool that asks for it finds somewhere writable
# under whatever user the container is run as.
ENV DSCP_HOME=/data HOME=/data
# The coordinator's port, and the data and control ports of a worker.
EXPOSE 47615 47599-47620
ENTRYPOINT ["dscp-worker"]
CMD ["doctor"]
