#!/bin/bash
# Copies the files changed against feat/lfm3-npu to the board checkout and rebuilds. Run from the repository root.
set -e
git diff --name-only feat/lfm3-npu -- . ':!docs' | tar -cf - -T - | ssh rk3588 'tar -xf - -C ~/rk-llama.cpp-omni'
ssh rk3588 'cd ~/rk-llama.cpp-omni && cmake --build build -j4 --target llama-tts llama-server llama-bench 2>&1 | grep -E "error|Error|Built target llama-(tts|server|bench)$" | head -20'
