#!/bin/sh
sudo apt-get update
sudo apt-get install -y tesseract-ocr
python3 -m venv .venv
source .venv/bin/activate
pip install opencv-python pillow pytesseract pandas numpy
pip install pillow pillow-heif

