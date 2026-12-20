# Kana — Dependency Watch

The toolchain is pinned in `cyrius.cyml`, 6.7.24, and `lib/` is vendored at the pin by `cyrius deps`; `cyrius.lock` has every file's hash.

| Leaf | Used by | For |
|---|---|---|
| `string`, `fmt`, `alloc`, `vec`, `str`, `syscalls`, `io` | all | the base |
| `math` | `mathx` and all | Rust's float rules: `total_cmp`, `copysign`, `round`, `is_finite` |
| `ganita` | `mathx` | correctly rounded sin, cos, atan2, hypot, log2, log1p |
| `bayan` | `json`, `owned` | the JSON tree, and the text of floats as serde and `{}` have it |
| `float_text` | `owned` | `{:.N}` and `{:?}` of a float |
| `freelist` | `owned` | the default allocator |
| `sort` | `operator` | the columns of a sparse product |
| `sakshi` | `logging` | events and spans, with `KANA_LOGGING` |
| `thread` | `parallel` | in its own bundle |
| `sandhi` and what it asks for | `ai` | HTTP, in its own bundle |
| **hisab** 3.5.0, `[deps.hisab]`, test scope | `bridge` | hisab's complex matrices and their algebra, in its own bundle |

No library outside the stdlib in the core. hisab is pinned at its release tag, for the test scope only: the bridge's suite, its rows in the
truth gate and its example. It is put in front of every suite; the digest of the corpus without the bridge's rows is the same with it and
without. hisab's tree is in work by another agent, moving to cyrius 6.7.24, so a defect found in hisab is written up for it, never repaired
from here. Under 6.7.24, 3.5.0 gives 13 float warnings in code the bridge does not reach, which `scripts/gates.sh` passes for
`lib/hisab.cyr` alone (`HISAB_OWN`); drop that when the pin moves to the release that clears them, in kana 2.1.1 (the roadmap). kana reads a ComplexMatrix's entries
where hisab's `complex.cyr` header puts them, and `tests/bridge.tcyr` fails if they move. The cap, 65,536 entries, is copied into
`_KANA_BRIDGE_ENTRIES`: check it at each pin.

When a pin moves: `cyrius deps`, then `scripts/gates.sh`, whose digest says
whether any result changed by a bit.
