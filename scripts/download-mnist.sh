#!/bin/sh
# Download the MNIST dataset (IDX format) into data/mnist/ and decompress it.
# Source: Google's mirror of Yann LeCun's original files.
set -e
mkdir -p data/mnist
cd data/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  if [ ! -f "$f" ]; then
    curl -sL -o "$f.gz" "https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz"
    gunzip -f "$f.gz"
  fi
done
echo "MNIST ready in data/mnist/"
