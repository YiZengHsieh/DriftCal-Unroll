#!/bin/bash
# Fetches public data into ./data (GitHub only)
set -e; mkdir -p data; cd data
git clone --depth 1 https://github.com/BIDS/BSDS500 bsds
git clone --depth 1 https://github.com/Waller-Lab/DiffuserCam-Tutorial dct
git clone --depth 1 https://github.com/SaoYan/DnCNN-PyTorch dncnn
git clone --depth 1 https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite kodak
cd ..; python measured.py prep
