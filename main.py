"""LocalCodePilot entry point."""

import argparse
from model_client import ask_model


def main():
    parser = argparse.ArgumentParser(
        description="Local AI coding assistant"
    )
    parser.add_argument(
        "prompt",
        help="Question to ask the local coding model"
    )

    args = parser.parse_args()
    print("\n=== LocalCodePilot ===\n")
    print(ask_model(args.prompt))


if __name__ == "__main__":
    main()
