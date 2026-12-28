#!/usr/bin/env python
from dwh.cli import parse_args
from dwh.engine import run_train


if __name__ == "__main__":
    run_train(parse_args(require_train=True))
