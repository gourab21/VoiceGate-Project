#!/usr/bin/env bash
# Fetch the external repositories used by the code into voicegate/third_party/ at the pinned commits.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
get() {  # name url commit
  [ -d "third_party/$1/.git" ] || git clone -q "$2" "third_party/$1"
  git -C "third_party/$1" checkout -q "$3"
}
get aasist    https://github.com/clovaai/aasist.git                 a04c9863f63d44471dde8a6abcb3b082b07cd1d1
get asvspoof5 https://github.com/asvspoof-challenge/asvspoof5.git   fe23d3053a0889b305d98c9e4cadf418c213d972
get CosyVoice https://github.com/FunAudioLLM/CosyVoice.git          074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc
git -C third_party/CosyVoice submodule update -q --init --recursive
echo "third_party ready"
