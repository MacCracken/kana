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

No library outside the stdlib. hisab joins with its bridge. When the pin moves: `cyrius deps`, then `scripts/gates.sh`, whose digest says
whether any result changed by a bit.
