"""Retired local-experiment entry point; E205 belongs to GPT policy compilation.

The archived E205 local execution implementation is preserved in Git at
04a1f03c6c47f0be6d1427e98943fb7ea2b3a003. Its continuation is pact.e206.
This module never redirects an old command into a different experiment.
"""


def main(argv=None):
    raise SystemExit(
        "The former local E205 entry point is retired. E205 is GPT policy compilation "
        "(python -m pact.gpt_compiler). The local cross-model continuation is E206 "
        "(python -m pact.e206); it requires fresh E206 qualification and provenance. "
        "Archived E205 artifacts remain unchanged and are not automatically migrated."
    )


if __name__ == "__main__":
    main()
