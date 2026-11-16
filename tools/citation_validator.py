"""Validate citation locations against approved source files."""

import argparse
import re
import sys

from explain_source import read_allowed_source

PATTERN = re.compile(
    r"\b(?:lines?|L)\s*(\d+)"
    r"(?:\s*[-–—]\s*L?\s*(\d+))?\b",
    re.IGNORECASE,
)


def validate_citations(filename: str, answer: str):
    """Locate citations without assuming they are factually correct."""

    numbered_source = read_allowed_source(filename)
    lines = {}

    for row in numbered_source.splitlines():
        label, _, content = row.partition(": ")
        lines[int(label[1:])] = content

    results = []

    for match in PATTERN.finditer(answer):
        start = int(match.group(1))
        end = int(match.group(2) or start)

        if start < 1 or end < start or end > len(lines):
            status = "INVALID_RANGE"
        elif end - start > 20:
            status = "RANGE_TOO_LARGE"
        elif not any(lines[n].strip() for n in range(start, end + 1)):
            status = "BLANK_SOURCE"
        else:
            status = "LOCATED_NOT_FACT_CHECKED"

        results.append((match.group(), status, start, end))

    return results, lines


def display(filename: str, answer: str):
    results, lines = validate_citations(filename, answer)

    if not results:
        print("NO CITATIONS FOUND")
        return

    for reference, status, start, end in results:
        print(f"\n{reference}: {status}")

        if status == "LOCATED_NOT_FACT_CHECKED":
            for n in range(start, end + 1):
                print(f"  L{n}: {lines[n]}")


def self_test():
    cases = [
        ("line 37", "LOCATED_NOT_FACT_CHECKED"),
        ("line 35", "BLANK_SOURCE"),
        ("line 999", "INVALID_RANGE"),
        ("lines 29-34", "LOCATED_NOT_FACT_CHECKED"),
    ]

    for text, expected in cases:
        results, _ = validate_citations("model_client.py", text)
        assert len(results) == 1
        assert results[0][1] == expected, text
        print(f"PASS: {text} -> {expected}")

    results, _ = validate_citations(
        "model_client.py", "No citations."
    )
    assert not results
    print("PASS: Missing citations detected")

    try:
        validate_citations("../.gitignore", "line 1")
    except PermissionError:
        print("PASS: Unauthorised file blocked")
    else:
        raise AssertionError("Unauthorised access was not blocked")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "filename", nargs="?", default="model_client.py"
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
    else:
        display(args.filename, sys.stdin.read())


if __name__ == "__main__":
    main()
