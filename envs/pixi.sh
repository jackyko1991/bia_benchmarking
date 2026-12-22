#!/usr/bin/env bash
# Arch-aware pixi wrapper. Use instead of `pixi` on every platform:
#   envs/pixi.sh install -e cuda
#   envs/pixi.sh run -e rocm python -m benchmarks.sweep ...
#
# Why: $HOME is shared between x86 login nodes and aarch64 GH200 nodes on BMRC, so a single
# ~/.pixi/bin/pixi is the wrong architecture on half of them ("Exec format error", notes §2.1).
# This keeps one pixi binary per OS/arch in ~/.pixi/bin-<os>-<arch>/ and downloads the official
# release binary on first use (login nodes only; compute nodes without internet need it present).
#
# Caches: if BENCH_CACHE_ROOT is set, every cache and TMPDIR go under it (project/scratch space,
# never the small $HOME quota).
set -euo pipefail

PIXI_VERSION="${PIXI_VERSION:-v0.81.0}"
OS=$(uname -s)
ARCH=$(uname -m)
case "$OS-$ARCH" in
    Linux-x86_64)   TRIPLE=x86_64-unknown-linux-musl ;;
    Linux-aarch64)  TRIPLE=aarch64-unknown-linux-musl ;;
    Darwin-arm64)   TRIPLE=aarch64-apple-darwin ;;
    Darwin-x86_64)  TRIPLE=x86_64-apple-darwin ;;
    *) echo "envs/pixi.sh: unsupported platform $OS-$ARCH" >&2; exit 2 ;;
esac

# With a cache root (HPC), keep the binary and pixi's home off the small $HOME quota.
if [[ -n "${BENCH_CACHE_ROOT:-}" ]]; then
    BIN_DIR="${PIXI_BIN_DIR:-$BENCH_CACHE_ROOT/bin/pixi-$OS-$ARCH}"
    export PIXI_HOME="${PIXI_HOME:-$BENCH_CACHE_ROOT/pixi-home}"
else
    BIN_DIR="${PIXI_BIN_DIR:-$HOME/.pixi/bin-$OS-$ARCH}"
fi
PIXI="$BIN_DIR/pixi"

# Drop conda/mamba from PATH: an x86 conda python shadows the env's interpreter on aarch64.
PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -viE 'mambaforge|miniforge|miniconda|anaconda|/\.pixi/bin$' | paste -sd: -)
export PATH

if [[ -n "${BENCH_CACHE_ROOT:-}" ]]; then
    mkdir -p "$BENCH_CACHE_ROOT"/{pixi,tmp,xdg,hf,torch,cellpose,microsam,instanseg,miopen}
    export PIXI_CACHE_DIR="$BENCH_CACHE_ROOT/pixi"
    export UV_CACHE_DIR="$BENCH_CACHE_ROOT/pixi/uv"
    export TMPDIR="$BENCH_CACHE_ROOT/tmp"
    export XDG_CACHE_HOME="$BENCH_CACHE_ROOT/xdg"
    export HF_HOME="$BENCH_CACHE_ROOT/hf"
    export TORCH_HOME="$BENCH_CACHE_ROOT/torch"
    export CELLPOSE_LOCAL_MODELS_PATH="$BENCH_CACHE_ROOT/cellpose"
    export MICROSAM_CACHEDIR="$BENCH_CACHE_ROOT/microsam"
    export INSTANSEG_BIOIMAGEIO_PATH="$BENCH_CACHE_ROOT/instanseg"
    export MIOPEN_USER_DB_PATH="$BENCH_CACHE_ROOT/miopen"
    export MIOPEN_CUSTOM_CACHE_DIR="$BENCH_CACHE_ROOT/miopen"
fi

if ! "$PIXI" --version >/dev/null 2>&1; then
    echo "envs/pixi.sh: installing pixi $PIXI_VERSION for $TRIPLE into $BIN_DIR" >&2
    mkdir -p "$BIN_DIR"
    tmp=$(mktemp -d)
    url="https://github.com/prefix-dev/pixi/releases/download/$PIXI_VERSION/pixi-$TRIPLE.tar.gz"
    if ! curl -fsSL --retry 3 -o "$tmp/pixi.tar.gz" "$url"; then
        echo "envs/pixi.sh: download failed ($url). On an offline node, run this once on a" >&2
        echo "  login node of the same arch, or copy a pixi binary to $PIXI." >&2
        rm -rf "$tmp"; exit 1
    fi
    tar -xzf "$tmp/pixi.tar.gz" -C "$tmp"
    install -m 0755 "$tmp/pixi" "$PIXI"
    rm -rf "$tmp"
fi

exec "$PIXI" "$@"
