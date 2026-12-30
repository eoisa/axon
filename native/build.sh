#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
src=".runtime/llama.cpp-b13810"
lib=".runtime/llama-b13810"
case "$(uname -s)" in
  Darwin) flags="-dynamiclib -Wl,-rpath,@loader_path/llama-b13810" ;;
  Linux) flags='-shared -fPIC -Wl,-rpath,$ORIGIN/llama-b13810' ;;
  *) echo "Use a Transformers checkpoint on this platform" >&2; exit 1 ;;
esac
c++ -O3 -std=c++17 $flags -I"$src/include" -I"$src/ggml/include" native/bridge.cpp \
    -L"$lib" -lllama -lggml -lggml-base -o .runtime/bridge.so
