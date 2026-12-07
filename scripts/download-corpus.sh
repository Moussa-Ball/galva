#!/bin/sh
# Download the tiny Shakespeare corpus (the classic char-GPT text) into data/.
set -e
mkdir -p data
if [ ! -f data/tinyshakespeare.txt ]; then
  curl -sL -o data/tinyshakespeare.txt \
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
fi
echo "corpus ready in data/tinyshakespeare.txt"
