# Contributing to WAVE-LAB

WAVE-LAB is developed in a private research workspace and published as curated, tested releases. External bug reports, documentation improvements, and scientific feedback are welcome via GitHub issues and pull requests.

## Verification Requirements

Before submitting any pull request:

1. Run the full test suite (`pytest -v`).
2. Keep physical assumptions, sign conventions (`p(x, t) = Re[P(x) exp(-i omega t)]`), and units explicit.
3. Preserve the separation between synthetic forward data generation and inverse reconstruction inputs (no inverse crime).
4. Never commit `.venv/`, cache directories, or unverified claims.

## Release Workflow (Maintainer Reference)

1. Validate the milestone in the private development workspace.
2. Review the publication manifest and exclude private notes or withheld ground truth.
3. Copy curated files into the independent public repository clone.
4. Run `pytest`, notebook execution, Markdown link checks, and leakage/security audits.
5. Commit, push, and tag only reviewed milestone releases with release notes documenting scope, tests, and limitations.
