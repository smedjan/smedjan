//! Smedjan — the library surface of the engine: tokenizer, data pipeline, model,
//! tensor/autograd, optimizers, checkpoint I/O, quantization, and the GPU backend facade.
//!
//! The `smedjan` binary is a thin front end over this crate, and `api::Smedjan` is the
//! embedding API for other Rust projects (`smedjan = "0.1"` + `use smedjan::api::Smedjan`).

// When CUDA is active and Metal is not, the CUDA backend's full API surface includes functions
// that mirror Metal but aren't yet called from the shared training/inference paths (e.g.
// `gpu_moe_gather`, `gpu_lion_update`). They are genuine implementations that complete backend
// parity, so the cuda-only build allows dead code there. Both backends expose the same names
// through `gpu::compute::*`, and only one backend compiles per build.
#![cfg_attr(all(feature = "cuda", not(feature = "metal")), allow(dead_code))]

// Exactly one backend, and only on the OS whose FFI bindings it needs: objc2 is a macOS-only
// dependency and cudarc is a Linux-only one (Cargo.toml target tables). A `metal` build on Linux
// or a `cuda` build on macOS could never link, so it fails here with one readable error instead
// of a wall of unresolved `objc2`/`cudarc` imports.
#[cfg(not(any(feature = "metal", feature = "cuda")))]
compile_error!(
    "smedjan needs exactly one GPU backend: the default `metal` feature on macOS, or \
     `--no-default-features --features cuda` on Linux."
);
#[cfg(all(feature = "metal", feature = "cuda"))]
compile_error!(
    "enable exactly one GPU backend, not both: `metal` (macOS) or `cuda` (Linux) — the shared \
     code dispatches through `gpu::compute`, so both at once would double-dispatch every matmul."
);
#[cfg(all(feature = "metal", not(target_os = "macos")))]
compile_error!(
    "the `metal` backend is macOS-only (Apple Silicon); use `--no-default-features --features cuda` on Linux."
);
#[cfg(all(feature = "cuda", not(target_os = "linux")))]
compile_error!(
    "the `cuda` backend is Linux-only (NVIDIA driver/cudarc); use the default `metal` feature on macOS."
);

#[cfg(feature = "metal")]
pub mod api;
pub mod attention;
pub mod autograd;
pub mod checkpoint;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod data;
pub mod datapipe;
pub mod distill;
pub mod dpo;
pub mod eval;
pub mod gated_deltanet;
pub mod generate;
pub mod gpu;
pub mod linear_attention;
pub mod lora;
pub mod loss;
#[cfg(feature = "metal")]
pub mod metal;
pub mod mla;
pub mod model;
pub mod optim;
pub mod quantize;
pub mod rwkv;
pub mod safetensors;
pub mod self_distill;
pub mod sft;
pub mod spec_decode;
pub mod ssm;
pub mod tensor;
pub mod tokenizer;
pub mod train;

#[cfg(test)]
mod audit_tests;
#[cfg(test)]
mod tests;

/// Truncate `s` to at most `max_bytes` bytes without splitting a UTF-8 character.
///
/// For human-readable previews of untrusted text in error/log messages: a plain
/// `&s[..max_bytes]` panics when the cut lands inside a multibyte char. Shared by the
/// binary's CLI paths and the library's training/eval logs.
pub fn truncate_on_char_boundary(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}
