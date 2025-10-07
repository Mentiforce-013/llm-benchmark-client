# llm_bench/cli/__main__.py
import asyncio
from llm_bench.cli.parser import build_parser, prepare_run
from llm_bench.cli.runner import main

if __name__ == "__main__":
    args = build_parser().parse_args()
    ctx = prepare_run(args)
    asyncio.run(main(ctx))
