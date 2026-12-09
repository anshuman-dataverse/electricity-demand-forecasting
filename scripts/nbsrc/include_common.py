"""Expand the "# %% [include common]" marker in a notebook source with the contents of common.py.

usage: python include_common.py SOURCE.py common.py OUTPUT.py
"""
import sys

src, common, out = sys.argv[1:]
text = open(src).read().replace("# %% [include common]\n", open(common).read() + "\n")
open(out, "w").write(text)
