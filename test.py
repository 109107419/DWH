#!/usr/bin/env python
from dwh.cli import parse_args
from dwh.engine import run_eval


if __name__ == "__main__":
    run_eval(parse_args(require_train=False))
