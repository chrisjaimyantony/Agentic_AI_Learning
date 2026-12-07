import argparse
import asyncio
import logging
from pathlib import Path

from service_wrapper import PerformanceService

ROOT = Path(__file__).resolve().parent
FILES = {"validate": "validated.csv", "score": "scores.csv", "report": "report.txt"}


async def main():
    parser = argparse.ArgumentParser(description="Analyze class marks through Semantic Kernel.")
    parser.add_argument("input", nargs="?", type=Path, default=ROOT / "data/marks.csv")
    parser.add_argument("--step", choices=FILES, help="Run one function on its expected input.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    service = PerformanceService()
    try:
        data = args.input.read_text(encoding="utf-8-sig")
        if args.step:
            results = {args.step: await service.run_step(args.step, data)}
        else:
            results = await service.run_chain(data)
        args.output.mkdir(parents=True, exist_ok=True)
        for step, content in results.items():
            print(f"[{step}]\n{content.rstrip()}\n")
            (args.output / FILES[step]).write_text(content.rstrip() + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    logging.getLogger("semantic_kernel").setLevel(logging.CRITICAL)
    asyncio.run(main())
