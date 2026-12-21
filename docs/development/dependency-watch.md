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
| **hisab** 3.6.0, `[deps.hisab]`, test scope | `bridge` | hisab's complex matrices and their algebra, in its own bundle |

No library outside the stdlib in the core. hisab is pinned at its release tag, for the test scope only: the bridge's suite, its rows in the
truth gate and its example. It is put in front of every suite; the digest of the corpus without the bridge's rows is the same with it and
without. hisab has an agent of its own, so a defect found in it is written up for that agent, never repaired from here. 3.6.0 is on kana's
toolchain, cyrius 6.7.24, and compiles without a warning, so the gate fails on any. From 3.5.0 to 3.6.0 (kana 2.1.1) the matrix code the
bridge calls did not change but for the power of two that `cmat_exp` scales by, now from the correctly rounded `pow`: every result is the
same to the bit. 3.6.0 needs cyrius 6.7.23 or later. kana reads a ComplexMatrix's entries where hisab's `complex.cyr` header puts them, and
copies its cap, 65,536 entries, into `_KANA_BRIDGE_ENTRIES`: `tests/bridge.tcyr` fails if either moves.

When a pin moves: delete `cyrius.lock` if a git dependency's tag moved (`cyrius deps` alone keeps the old tag's commit beside the new
one's, and says so), then `cyrius deps`, then `scripts/gates.sh`, whose digest says whether any result changed by a bit.
