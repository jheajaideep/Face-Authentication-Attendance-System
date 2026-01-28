"""
Command-line interface for the face authentication attendance system.
"""

import argparse

from .attendance import recognize_and_mark
from .registration import register_user


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Face Authentication Attendance System (registration and punch-in/punch-out)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    register_parser = subparsers.add_parser("register", help="Register a new user's face.")
    register_parser.add_argument("--name", required=True, help="Display name for the user (e.g., 'Alice').")

    attend_parser = subparsers.add_parser("attendance", help="Mark punch-in or punch-out via face recognition.")
    attend_parser.add_argument(
        "--action",
        required=True,
        choices=["punch_in", "punch_out"],
        help="Attendance action to mark.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "register":
        register_user(args.name)
    elif args.command == "attendance":
        recognize_and_mark(args.action)
    else:
        # argparse enforces valid subcommands, so reaching this branch would be unexpected.
        # TODO: Add a defensive log entry here if additional commands are introduced.
        raise RuntimeError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()

