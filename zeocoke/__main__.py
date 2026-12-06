"""
Command-line entry point.

    python -m zeocoke new cases/my_catalyst.json     make a fill-in-the-blanks case file
    python -m zeocoke run cases/my_catalyst.json     run it and save results
"""
import argparse
import sys

from .runner import run_case, write_template, CaseFileError


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m zeocoke",
                                description="Zeolite catalyst effectiveness & coking model")
    sub = p.add_subparsers(dest="command", required=True)

    p_new = sub.add_parser("new", help="create a template case file")
    p_new.add_argument("path", help="where to save it, e.g. cases/my_catalyst.json")

    p_run = sub.add_parser("run", help="run a case file")
    p_run.add_argument("path", help="case file, e.g. cases/my_catalyst.json")
    p_run.add_argument("--out", default="results", help="results folder (default: results)")

    args = p.parse_args(argv)
    try:
        if args.command == "new":
            write_template(args.path)
            print(f"Created {args.path}. Open it, fill in your numbers, then run:\n"
                  f"  python -m zeocoke run {args.path}")
        else:
            summary, folder = run_case(args.path, args.out)
            print(summary)
            print(f"Saved summary.txt, timeseries.csv and plots.png to {folder}")
    except CaseFileError as e:
        print(f"Problem with the case file: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
