#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
stage="${AXON_BUILD_DIR:-.runtime}"
src="$stage/llama.cpp-b13810"
lib="$stage/llama-b13810"
case "$(uname -s)" in
  Darwin) flags="-dynamiclib -Wl,-rpath,@loader_path/llama-b13810" ;;
  Linux) flags='-shared -fPIC -Wl,-rpath,$ORIGIN/llama-b13810' ;;
  *) echo "Use a Transformers checkpoint on this platform" >&2; exit 1 ;;
esac
out="$stage/bridge.$$.so"
trap 'rm -f "$out"' EXIT
for source in runtime observe; do
    target="$source"
    if [ "$source" = runtime ]; then target=bridge; fi
    c++ -O3 -std=c++17 $flags -I"$src/include" -I"$src/ggml/include" "native/$source.cpp" \
        -L"$lib" -lllama -lggml -lggml-base -o "$out"
    mv -f "$out" "$stage/$target.so"
done
