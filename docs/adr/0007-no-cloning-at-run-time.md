# 0007 — No-cloning at run time

**Status**: Accepted. Supersedes [ADR-002](../architecture/adr-002-no-cloning-type-system.md)
**Date**: 2026-12-20

## Context

1.1.1's `Qubit` cannot be copied, so a program that gives one qubit to two gates does not compile. Cyrius has no move-only types: any
record can be copied, and no diagnostic can be had.

## Decision

A handle, `KanaQubit`, holds its wire, its builder and a ticket. The builder knows the one ticket that is good for each wire. A gate
checks the handles it is given, uses them up, and writes fresh ones in their place. A copy made before a gate has an old ticket, and the
next gate it is given to refuses it. A builder never gives a ticket out twice, so neither is a handle of one circuit good in its next
(2.0.1; in 2.0.0 it was). `kana_builder_build` takes every handle back, so none was lost and none is there twice.

## Consequences

- **Positive** — a handle of another builder is refused too, which 1.1.1 documents as a panic.
- **Negative** — the mistake is found when the program runs, and only if the call's code is looked at.
- **Neutral** — a gate on handles costs a few comparisons more than one on indices. A builder stays at one address, which its handles hold.
