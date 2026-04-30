# Contributing to fc

Copyright (c) 2026 Praveen Vaddadi <thynktank@gmail.com>
Licensed under the Apache License, Version 2.0.

Thanks for your interest in contributing to `fc`. This document describes how
to report issues, propose changes, and submit patches.

## Ground Rules

- **License**: All contributions to the project's own source files (`fc.c`,
  `fc.h`, `test_fc.c`, `Makefile`, build/test infrastructure, documentation)
  are accepted under the **Apache License, Version 2.0**. By submitting a
  patch you certify that you have the right to do so under those terms.
- **Developer Certificate of Origin (DCO)**: Sign off your commits with
  `git commit -s`. The sign-off line certifies the DCO 1.1
  (https://developercertificate.org/).
- **Third-party code**: `gorilla.c` / `gorilla.h` are bundled under their
  upstream Redis triple license (RSALv2 / SSPLv1 / AGPLv3). Do not modify
  those files except to track upstream; do not relicense them.
- **Scope**: This project targets IEEE-754 64-bit doubles on x86-64 Linux
  with AVX2 + SSE4.2 + BMI + LZCNT. Patches that broaden or narrow that
  scope should explain the trade-off.

## Reporting Issues

Open a GitHub issue with:
- A short, descriptive title.
- The output of `./test_fc` if relevant, plus your CPU/OS (`uname -a`,
  `lscpu | head`).
- A minimal reproducer (input shape, `fc_cfg` values, expected vs. actual
  size or behavior).
- For correctness bugs: the smallest input that round-trips incorrectly.

For security-sensitive reports, email **thynktank@gmail.com** instead of
opening a public issue.

## Building and Testing

```bash
make            # builds fc.o, gorilla.o, and test_fc
make test       # runs the benchmark / round-trip suite
make clean
```

Optional dependencies (`libzstd`, `liblz4`, `fpzip`) are auto-detected via
`pkg-config` and only affect the benchmark utility, not the library itself.

Before submitting a patch:

1. `make clean && make` builds with no new warnings under the existing
   `-Wall -Wextra -Wpedantic -Wconversion` flags.
2. `make test` round-trips every dataset (no `MISMATCH` lines).
3. Compression ratio and throughput on the synthetic corpus do not
   regress meaningfully. Include before/after numbers from `test_fc.csv`
   in the PR description for performance-sensitive changes.

## Pull Requests

- Branch from `main`, keep PRs focused on a single concern.
- Match the existing style: dense C, short identifiers, no gratuitous
  comments. Document only non-obvious invariants.
- Add new modes behind the `enum` in `fc.c` and register them in the mode
  dispatch tables; do not change existing mode IDs (they are part of the
  on-disk format).
- Any change that alters the wire format must bump the magic / version in
  the header and document the migration path.
- Apache 2.0 boilerplate goes at the top of any new source file you add
  (see existing files for the form).

## Commit Messages

- Imperative mood, ~72 char subject (`fc: tighten ALP exception bound`).
- Body explains the *why* and any benchmark deltas.
- End with `Signed-off-by: Your Name <you@example.com>`.

## Code of Conduct

Be respectful. Discuss ideas, not people. Maintainers may remove comments
or close issues that are abusive, off-topic, or in bad faith.

## Contact

- Issues: GitHub issue tracker
- Security / private: thynktank@gmail.com
- Maintainer: Praveen Vaddadi
