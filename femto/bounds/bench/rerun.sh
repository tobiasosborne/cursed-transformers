#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -B run.py --cpu 48 > zen2.txt
python3 -B run.py --cpu 48 --extra > extra.txt
python3 -B decoder.py > decoder.txt
