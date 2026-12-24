#!/usr/bin/env bash
tmux kill-session -t vllm 2>/dev/null && echo "vllm stopped" || echo "vllm not running"
