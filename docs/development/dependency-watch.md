# Kana — Dependency Watch

## Core Dependencies

### serde (1.0.230)
- **Status**: `^1.0.230`, `derive`
- **Note**: Used for Serialize/Deserialize on all core types. Hard dependency.

### thiserror (2.0.21)
- **Status**: `^2.0.21`
- **Note**: Error derive macro only. Zero runtime cost.

### tracing (0.1.44)
- **Status**: `^0.1.44`
- **Note**: Unconditional dependency. Since 1.1.1 every error is emitted as a `warn!` event (target `kana`) and expensive entry points have `trace` spans; without a subscriber this costs one atomic load per callsite. Structured logging when `logging` feature enables `tracing-subscriber`.

## Optional Dependencies

### hisab (1.4.0)
- **Status**: Optional, gated behind `hisab-bridge` feature, `default-features = false, features = ["num"]`
- **Note**: AGNOS math library. Provides ComplexMatrix, eigendecomposition, kronecker, matrix_exp. Only `num` is used, so consumers no longer compile hisab's transforms/geo/calc modules.
- **AGNOS owned**: Yes

### rayon (1.12.0)
- **Status**: Optional, gated behind `parallel` feature
- **Note**: Work-stealing parallelism for gate application on large statevectors. Auto-threshold at 1024 amplitudes (10 qubits).

### reqwest (0.13.5)
- **Status**: Optional, gated behind `ai` feature, `default-features = false, features = ["json", "rustls"]` (same as tarang)
- **Note**: HTTP client for daimon/hoosh registration. 0.13 makes rustls (aws-lc-rs) the TLS backend; native-tls/OpenSSL is no longer pulled in.

### tokio (removed in 1.1.1)
- **Note**: Was a direct optional dependency of `ai` but never used by kana's code; reqwest brings the runtime pieces it needs. Callers of `DaimonClient::register_agent` run it on their own runtime.

### serde_json (1.0.157)
- **Status**: Optional (ai feature) + dev-dependency
- **Note**: JSON parsing for AI responses and test serialization.

### tracing-subscriber (0.3.23)
- **Status**: Optional, gated behind `logging` feature
- **Note**: Subscriber with `env-filter` and `fmt` features.

## Dev Dependencies

### criterion (0.8.2)
- **Note**: Benchmarking with HTML reports. Not shipped to consumers. `criterion::black_box` is deprecated; benches use `std::hint::black_box`.

## Known Duplicates

- `syn` 2.x (criterion → ciborium → half → zerocopy-derive, dev only) and 3.x (reqwest → url → icu → displaydoc, `ai` only). Upstream ecosystem transition; `cargo deny` reports it as a warning.

### serde_json (1.x)
- **Note**: Test serialization roundtrips. Not shipped to consumers.
