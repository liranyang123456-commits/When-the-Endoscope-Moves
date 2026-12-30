"""Extract wheel URLs from a pip dry-run report. Run on the server.

Usage: python3 extract_urls.py report.json > urls.txt
"""
import json
import sys

r = json.load(open(sys.argv[1]))
for item in r["install"]:
    print(item["download_info"]["url"])
