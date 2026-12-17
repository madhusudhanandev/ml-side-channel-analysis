#!/usr/bin/env bash
# Download the ASCAD v1 fixed-key database from the official mirror listed in
# https://github.com/ANSSI-FR/ASCAD (ATMEGA_AES_v1/ATM_AES_v1_fixed_key) and
# verify its SHA-256 checksum. The archive is about 4.4 GB.
set -euo pipefail

URL="https://www.data.gouv.fr/api/1/datasets/r/e7ab6f9e-79bf-431f-a5ed-faf0ebe9b08e"
SHA256="a6884faf97133f9397aeb1af247dc71ab7616f3c181190f127ea4c474a0ad72c"
DEST="data/ascad"

mkdir -p "$DEST"
cd "$DEST"
if [ ! -f ASCAD_data.zip ]; then
  curl -L --fail -o ASCAD_data.zip "$URL"
fi
echo "$SHA256  ASCAD_data.zip" | shasum -a 256 -c -
unzip -n ASCAD_data.zip
echo "Ready: $DEST/ASCAD_data/ASCAD_databases/ASCAD.h5"
