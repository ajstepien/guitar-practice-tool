#!/bin/sh
# Mac/Linux equivalent of start.bat.
cd "$(dirname "$0")"
. .venv/bin/activate
echo
echo "Guitar Practice Tool - venv activated."
echo
python cli.py --help
echo
exec "${SHELL:-/bin/sh}"
