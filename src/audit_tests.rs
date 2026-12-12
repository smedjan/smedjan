//! Independent audit tests (not part of the shipped suite): differential checks of
//! the matmul family against a naive CPU reference, precision-flag routing, and the
//! int4 dequantization convention. Written to prove or disprove specific defects.
#![cfg(test)]

use crate::autograd;
use crate::gpu::MetalContext;
use crate::gpu::compute;
use crate::tensor::Tensor;
use std::sync::Arc;

fn ctx() -> Arc<MetalContext> {
    MetalContext::new()
}

/// Naive CPU C = A @ B for 2D row-major `[m,k] @ [k,n]`.
fn cpu_mm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// Naive CPU batched C[b] = A[b] @ B[b].
fn cpu_bmm(a: &[f32], b: &[f32], batch: usize, m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = Vec::with_capacity(batch * m * n);
    for bi in 0..batch {
        c.extend(cpu_mm(
            &a[bi * m * k..(bi + 1) * m * k],
            &b[bi * k * n..(bi + 1) * k * n],
            m,
            k,
            n,
        ));
    }
    c
}

fn max_abs_diff(x: &[f32], y: &[f32]) -> f32 {
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn val(seed: u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(seed);
            ((h >> 33) % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. rank-3 matmul forward: documented as [..., M, K] @ [..., K, N]
// ---------------------------------------------------------------------------

#[test]
fn audit_matmul_rank3_batched_forward_vs_cpu() {
    let ctx = ctx();
    let (batch, m, k, n) = (2usize, 3usize, 4usize, 5usize);
    let a = val(7, batch * m * k);
    let b = val(11, batch * k * n);
    let (shape, r) = autograd::no_grad(|| {
        let ta = Tensor::from_slice(&ctx, &a, vec![batch, m, k]);
        let tb = Tensor::from_slice(&ctx, &b, vec![batch, k, n]);
        let out = ta.matmul(&tb);
        (out.shape.clone(), out.to_vec())
    });
    assert_eq!(shape, vec![batch, m, n], "rank-3 matmul shape");
    let want = cpu_bmm(&a, &b, batch, m, k, n);
    let d = max_abs_diff(&r, &want);
    assert!(
        d < 5e-2,
        "rank-3 matmul forward error {d} (fp16 tolerance 5e-2)"
    );
}

#[test]
fn audit_matmul_rank3_broadcast_b_forward_vs_cpu() {
    let ctx = ctx();
    let (batch, m, k, n) = (2usize, 3usize, 4usize, 5usize);
    let a = val(3, batch * m * k);
    let b = val(5, k * n);
    let (shape, r) = autograd::no_grad(|| {
        let ta = Tensor::from_slice(&ctx, &a, vec![batch, m, k]);
        let tb = Tensor::from_slice(&ctx, &b, vec![k, n]);
        let out = ta.matmul(&tb);
        (out.shape.clone(), out.to_vec())
    });
    assert_eq!(shape, vec![batch, m, n], "broadcast (rank-3 @ 2D) shape");
    let bfull: Vec<f32> = (0..batch).flat_map(|_| b.clone()).collect();
    let want = cpu_bmm(&a, &bfull, batch, m, k, n);
    let d = max_abs_diff(&r, &want);
    assert!(d < 5e-2, "broadcast rank-3 @ 2D forward error {d}");
}

#[test]
fn audit_matmul_rank3_broadcast_a_forward_vs_cpu() {
    let ctx = ctx();
    let (batch, m, k, n) = (2usize, 3usize, 4usize, 5usize);
    let a = val(13, m * k);
    let b = val(17, batch * k * n);
    let (shape, r) = autograd::no_grad(|| {
        let ta = Tensor::from_slice(&ctx, &a, vec![m, k]);
        let tb = Tensor::from_slice(&ctx, &b, vec![batch, k, n]);
        let out = ta.matmul(&tb);
        (out.shape.clone(), out.to_vec())
    });
    assert_eq!(shape, vec![batch, m, n], "broadcast (2D @ rank-3) shape");
    let afull: Vec<f32> = (0..batch).flat_map(|_| a.clone()).collect();
    let want = cpu_bmm(&afull, &b, batch, m, k, n);
    let d = max_abs_diff(&r, &want);
    assert!(d < 5e-2, "broadcast rank-2 @ rank-3 forward error {d}");
}

// ---------------------------------------------------------------------------
// 2. rank-3 matmul backward: gradient must cover the input's whole shape
// ---------------------------------------------------------------------------

#[test]
fn audit_matmul_rank3_backward_vs_cpu() {
    let ctx = ctx();
    let (batch, m, k, n) = (2usize, 3usize, 4usize, 5usize);
    let a = val(19, batch * m * k);
    let b = val(23, batch * k * n);
    let seed = val(29, batch * m * n);

    autograd::clear_tape();
    autograd::zero_grads();
    Tensor::clear_f16_cache();
    let prev_sg = compute::set_simdgroup_matmul(false);
    let prev_bf = compute::set_bf16_matmul(false);

    let ta = Tensor::from_slice(&ctx, &a, vec![batch, m, k]).with_grad();
    let tb = Tensor::from_slice(&ctx, &b, vec![batch, k, n]).with_grad();
    let out = ta.matmul(&tb);
    let total = batch * m * n;
    let seed_t = Tensor::from_slice(&ctx, &seed, vec![total, 1]);
    let loss = out.reshape(vec![1, total]).matmul(&seed_t);
    autograd::backward(&ctx, loss.id);

    let ga = autograd::get_grad(ta.id).map(|g| MetalContext::read_buffer(&g, batch * m * k));
    let gb = autograd::get_grad(tb.id).map(|g| MetalContext::read_buffer(&g, batch * k * n));
    autograd::clear_tape();
    autograd::zero_grads();
    compute::set_simdgroup_matmul(prev_sg);
    compute::set_bf16_matmul(prev_bf);

    let got_a = ga.expect("no grad for A");
    let got_b = gb.expect("no grad for B");

    // dA = seed @ B^T per batch: dA[b,i,p] = sum_j seed[b,i,j] * B[b,p,j] (B is [k,n]).
    let mut want_a = vec![0.0f32; batch * m * k];
    let mut want_b = vec![0.0f32; batch * k * n];
    for bi in 0..batch {
        for i in 0..m {
            for p in 0..k {
                let mut acc = 0.0f32;
                for j in 0..n {
                    acc += seed[bi * m * n + i * n + j] * b[bi * k * n + p * n + j];
                }
                want_a[bi * m * k + i * k + p] = acc;
            }
        }
        for p in 0..k {
            for j in 0..n {
                let mut acc = 0.0f32;
                for i in 0..m {
                    acc += a[bi * m * k + i * k + p] * seed[bi * m * n + i * n + j];
                }
                want_b[bi * k * n + p * n + j] = acc;
            }
        }
    }
    let da = max_abs_diff(&got_a, &want_a);
    let db = max_abs_diff(&got_b, &want_b);
    assert!(da < 5e-2, "rank-3 matmul dA error {da}");
    assert!(db < 5e-2, "rank-3 matmul dB error {db}");
}

#[test]
fn audit_matmul_rank3_broadcast_backward_vs_cpu() {
    let ctx = ctx();
    let (batch, m, k, n) = (2usize, 3usize, 4usize, 5usize);
    let a = val(59, m * k);
    let b = val(61, batch * k * n);
    let seed = val(67, batch * m * n);

    autograd::clear_tape();
    autograd::zero_grads();
    Tensor::clear_f16_cache();
    let prev_sg = compute::set_simdgroup_matmul(false);
    let prev_bf = compute::set_bf16_matmul(false);

    let ta = Tensor::from_slice(&ctx, &a, vec![m, k]).with_grad();
    let tb = Tensor::from_slice(&ctx, &b, vec![batch, k, n]).with_grad();
    let out = ta.matmul(&tb);
    let total = batch * m * n;
    let seed_t = Tensor::from_slice(&ctx, &seed, vec![total, 1]);
    let loss = out.reshape(vec![1, total]).matmul(&seed_t);
    autograd::backward(&ctx, loss.id);

    let ga = autograd::get_grad(ta.id).map(|g| MetalContext::read_buffer(&g, m * k));
    let gb = autograd::get_grad(tb.id).map(|g| MetalContext::read_buffer(&g, batch * k * n));
    autograd::clear_tape();
    autograd::zero_grads();
    compute::set_simdgroup_matmul(prev_sg);
    compute::set_bf16_matmul(prev_bf);

    let got_a = ga.expect("no grad for the broadcast operand A");
    let got_b = gb.expect("no grad for the batched operand B");

    // dA is the SUM over the batch axis (broadcast reduction); dB is per batch.
    let mut want_a = vec![0.0f32; m * k];
    let mut want_b = vec![0.0f32; batch * k * n];
    for bi in 0..batch {
        for i in 0..m {
            for p in 0..k {
                let mut acc = 0.0f32;
                for j in 0..n {
                    acc += seed[bi * m * n + i * n + j] * b[bi * k * n + p * n + j];
                }
                want_a[i * k + p] += acc;
            }
        }
        for p in 0..k {
            for j in 0..n {
                let mut acc = 0.0f32;
                for i in 0..m {
                    acc += a[i * k + p] * seed[bi * m * n + i * n + j];
                }
                want_b[bi * k * n + p * n + j] = acc;
            }
        }
    }
    let da = max_abs_diff(&got_a, &want_a);
    let db = max_abs_diff(&got_b, &want_b);
    assert!(da < 5e-2, "broadcast dA (sum over batch) error {da}");
    assert!(db < 5e-2, "broadcast dB error {db}");
}

// ---------------------------------------------------------------------------
// 3. Precision-flag routing: with simdgroup and bf16 OFF the engine documents a
//    precise fp32 path. A large-magnitude operand exposes any hidden fp16 cast.
// ---------------------------------------------------------------------------

#[test]
fn audit_matmul_precision_flag_2d() {
    let ctx = ctx();
    let a = vec![100_000.0f32, 1.0, 2.0, 3.0];
    let b = vec![1.0f32, 0.0, 0.0, 0.0];
    let prev_sg = compute::set_simdgroup_matmul(false);
    let prev_bf = compute::set_bf16_matmul(false);
    let r = autograd::no_grad(|| {
        let ta = Tensor::from_slice(&ctx, &a, vec![2, 2]);
        let tb = Tensor::from_slice(&ctx, &b, vec![2, 2]);
        ta.matmul(&tb).to_vec()
    });
    compute::set_simdgroup_matmul(prev_sg);
    compute::set_bf16_matmul(prev_bf);
    assert_eq!(
        r[0], 100_000.0,
        "2D precise path truncated A[0,0] to fp16: {r:?}"
    );
    assert_eq!(r[1], 0.0, "2D precise path wrong: {r:?}");
    assert_eq!(r[2], 2.0, "2D precise path wrong: {r:?}");
}

#[test]
fn audit_matmul_precision_flag_batched() {
    let ctx = ctx();
    let a = vec![100_000.0f32, 1.0, 2.0, 3.0];
    let b = vec![1.0f32, 0.0, 0.0, 0.0];
    let prev_sg = compute::set_simdgroup_matmul(false);
    let prev_bf = compute::set_bf16_matmul(false);
    let r = autograd::no_grad(|| {
        let ta = Tensor::from_slice(&ctx, &a, vec![1, 2, 2]);
        let tb = Tensor::from_slice(&ctx, &b, vec![1, 2, 2]);
        ta.matmul(&tb).to_vec()
    });
    compute::set_simdgroup_matmul(prev_sg);
    compute::set_bf16_matmul(prev_bf);
    assert_eq!(
        r[0], 100_000.0,
        "batched path ignores the precise-fp32 flag (A[0,0] became {})",
        r[0]
    );
}

#[test]
fn audit_bf16_flag_ignored_on_batched_path() {
    let ctx = ctx();
    let a = vec![100_000.0f32, 1.0, 2.0, 3.0];
    let b = vec![1.0f32, 0.0, 0.0, 0.0];
    // bf16 is the range-safe option and only applies with the simdgroup path off (documented
    // precedence in train.rs); the batched path must then stay in fp32 range, not fall back to fp16.
    let prev_sg = compute::set_simdgroup_matmul(false);
    let prev_bf = compute::set_bf16_matmul(true);
    let (r2d, r3d) = autograd::no_grad(|| {
        let ta = Tensor::from_slice(&ctx, &a, vec![2, 2]);
        let tb = Tensor::from_slice(&ctx, &b, vec![2, 2]);
        let r2d = ta.matmul(&tb).to_vec();
        let ta3 = Tensor::from_slice(&ctx, &a, vec![1, 2, 2]);
        let tb3 = Tensor::from_slice(&ctx, &b, vec![1, 2, 2]);
        let r3d = ta3.matmul(&tb3).to_vec();
        (r2d, r3d)
    });
    compute::set_simdgroup_matmul(prev_sg);
    compute::set_bf16_matmul(prev_bf);
    assert!(r2d[0] > 90_000.0, "bf16 2D path lost the range: {r2d:?}");
    assert!(
        r3d[0] > 90_000.0,
        "bf16 flag ignored on the batched path (A[0,0] became {})",
        r3d[0]
    );
}

#[test]
fn audit_matmul_detached_precision_flag() {
    let ctx = ctx();
    let a = vec![100_000.0f32, 1.0];
    let b = vec![1.0f32, 0.0, 0.0, 1.0];
    let prev_sg = compute::set_simdgroup_matmul(false);
    let r = autograd::no_grad(|| {
        let ta = Tensor::from_slice(&ctx, &a, vec![1, 2]);
        let tb = Tensor::from_slice(&ctx, &b, vec![2, 2]);
        ta.matmul_detached(&tb).to_vec()
    });
    compute::set_simdgroup_matmul(prev_sg);
    assert_eq!(
        r[0], 100_000.0,
        "matmul_detached ignores the precise-fp32 flag (A became {})",
        r[0]
    );
}

// ---------------------------------------------------------------------------
// 4. Tail shapes: M/N/K not multiples of the 32/64 tile, every path.
// ---------------------------------------------------------------------------

#[test]
fn audit_matmul_tail_shapes_all_paths() {
    let ctx = ctx();
    let mut worst = 0.0f32;
    let mut worst_case = (0usize, 0usize, 0usize, false);
    for &(m, k, n) in &[
        (1usize, 1usize, 1usize),
        (1, 3, 1),
        (3, 5, 7),
        (7, 9, 11),
        (15, 17, 19),
        (31, 33, 35),
        (33, 65, 37),
        (63, 65, 67),
        (65, 129, 70),
    ] {
        let a = val(31 + m as u64, m * k);
        let b = val(37 + n as u64, k * n);
        let want = cpu_mm(&a, &b, m, k, n);
        for &sg in &[true, false] {
            let prev = compute::set_simdgroup_matmul(sg);
            let r = autograd::no_grad(|| {
                let ta = Tensor::from_slice(&ctx, &a, vec![m, k]);
                let tb = Tensor::from_slice(&ctx, &b, vec![k, n]);
                ta.matmul(&tb).to_vec()
            });
            compute::set_simdgroup_matmul(prev);
            let d = max_abs_diff(&r, &want);
            if d > worst {
                worst = d;
                worst_case = (m, k, n, sg);
            }
        }
    }
    assert!(
        worst < 5e-2,
        "tail-shape matmul error {worst} at (m,k,n)=({},{},{}) simdgroup={}",
        worst_case.0,
        worst_case.1,
        worst_case.2,
        worst_case.3
    );
}

#[test]
fn audit_batched_matmul_tail_shapes() {
    let ctx = ctx();
    let (batch, m, k, n) = (3usize, 5usize, 7usize, 11usize);
    let a = val(41, batch * m * k);
    let b = val(43, batch * k * n);
    let want = cpu_bmm(&a, &b, batch, m, k, n);
    let mut worst = 0.0f32;
    for &sg in &[true, false] {
        let prev = compute::set_simdgroup_matmul(sg);
        let r = autograd::no_grad(|| {
            let ta = Tensor::from_slice(&ctx, &a, vec![batch, m, k]);
            let tb = Tensor::from_slice(&ctx, &b, vec![batch, k, n]);
            ta.batched_matmul(&tb).to_vec()
        });
        compute::set_simdgroup_matmul(prev);
        worst = worst.max(max_abs_diff(&r, &want));
    }
    assert!(worst < 5e-2, "batched_matmul tail error {worst}");
}

#[test]
fn audit_batched_matmul_trans_b_tail_shapes() {
    let ctx = ctx();
    let (batch, m, k, n) = (3usize, 5usize, 7usize, 11usize);
    let a = val(47, batch * m * k);
    let b = val(53, batch * n * k);
    let mut want = Vec::new();
    for bi in 0..batch {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[bi * m * k + i * k + p] * b[bi * n * k + j * k + p];
                }
                want.push(acc);
            }
        }
    }
    let mut worst = 0.0f32;
    for &sg in &[true, false] {
        let prev = compute::set_simdgroup_matmul(sg);
        let r = autograd::no_grad(|| {
            let ta = Tensor::from_slice(&ctx, &a, vec![batch, m, k]);
            let tb = Tensor::from_slice(&ctx, &b, vec![batch, n, k]);
            ta.batched_matmul_trans_b(&tb).to_vec()
        });
        compute::set_simdgroup_matmul(prev);
        worst = worst.max(max_abs_diff(&r, &want));
    }
    assert!(worst < 5e-2, "batched_matmul_trans_b tail error {worst}");
}

// ---------------------------------------------------------------------------
// 5. README claims the simdgroup-MMA path is "bit-identical to the scalar
//    kernels". Check bitwise equality on the same fp16 inputs.
// ---------------------------------------------------------------------------

#[test]
fn audit_simdgroup_bit_identity_claim() {
    let ctx = ctx();
    let (m, k, n) = (33usize, 47usize, 29usize);
    let a = Tensor::randn(&ctx, vec![m, k], 0.5);
    let b = Tensor::randn(&ctx, vec![k, n], 0.5);
    let a16 = a.cast_to_f16();
    let b16 = b.cast_to_f16();
    let out_mma = ctx.alloc_buffer(m * n * 4);
    let out_scalar = ctx.alloc_buffer(m * n * 4);
    compute::gpu_matmul_simdgroup_f16(&ctx, &a16, &b16, &out_mma, m as u32, n as u32, k as u32);
    compute::gpu_matmul_f16(&ctx, &a16, &b16, &out_scalar, m as u32, n as u32, k as u32);
    let mma = MetalContext::read_buffer(&out_mma, m * n);
    let scalar = MetalContext::read_buffer(&out_scalar, m * n);
    let bit_mismatch = mma
        .iter()
        .zip(&scalar)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    assert_eq!(
        bit_mismatch,
        0,
        "simdgroup MMA is not bit-identical to the scalar fp16 kernel: {bit_mismatch}/{} \
         elements differ (max delta {})",
        m * n,
        max_abs_diff(&mma, &scalar)
    );
}

// ---------------------------------------------------------------------------
// 6. int4 dequant convention: MLX affine int4 stores UNSIGNED nibbles and
//    dequantizes as `q * scale + bias` (verified against mlx's quantized.h).
// ---------------------------------------------------------------------------

fn bf16_bytes(f: f32) -> Vec<u8> {
    ((f.to_bits() >> 16) as u16).to_le_bytes().to_vec()
}

/// Pack 8 unsigned 4-bit values (MLX nibble order: value i at bits 4i..4i+3).
fn pack_unsigned(vals: &[u8]) -> Vec<u8> {
    let mut packed = 0u32;
    for (i, &v) in vals.iter().enumerate() {
        packed |= ((v & 0xF) as u32) << (i * 4);
    }
    packed.to_le_bytes().to_vec()
}

#[test]
#[ignore = "proves an OPEN defect: the int4 path sign-extends the nibble while MLX affine \
            int4 (mlx/backend/metal/kernels/quantized.h: scale*q_unsigned + bias) does not. \
            Run with `cargo test -- --ignored` to reproduce."]
fn audit_int4_dequant_matches_mlx_convention() {
    let out = 1usize;
    let inp = 64usize; // one MLX group at group_size 64
    // MLX artifact: q = 0..15 written as unsigned nibbles, scale 0.1, bias -0.75.
    let mut weight = Vec::new();
    for o in 0..out {
        for chunk in 0..(inp / 8) {
            let vals: Vec<u8> = (0..8)
                .map(|i| (((o * inp + chunk * 8 + i) % 16) as u8) & 0xF)
                .collect();
            weight.extend(pack_unsigned(&vals));
        }
    }
    let scales = bf16_bytes(0.1);
    let biases = bf16_bytes(-0.75);

    let got =
        crate::safetensors::dequant_int4_affine(&weight, &scales, &biases, out, inp, 64, "audit")
            .expect("dequant");
    let mut worst = 0.0f32;
    let mut worst_i = 0usize;
    for i in 0..inp {
        let q = (i % 16) as f32; // unsigned, as MLX stores it
        let want = q * 0.1 + -0.75;
        let d = (got[i] - want).abs();
        if d > worst {
            worst = d;
            worst_i = i;
        }
    }
    assert!(
        worst < 0.02,
        "int4 dequant disagrees with MLX affine convention: worst {worst} at i={worst_i} \
         (got {}, mlx {}) — the code sign-extends the nibble",
        got[worst_i],
        (worst_i % 16) as f32 * 0.1 - 0.75
    );
}

#[test]
#[ignore = "proves an OPEN defect: same MLX-affine convention break as the CPU dequant, in the \
            fused qmatmul kernel. Run with `cargo test -- --ignored` to reproduce."]
fn audit_qmatmul_matches_mlx_convention() {
    let ctx = ctx();
    let (m, n, k) = (1usize, 2usize, 64usize);
    let mut weight = Vec::new();
    for o in 0..n {
        for chunk in 0..(k / 8) {
            let vals: Vec<u8> = (0..8)
                .map(|i| (((o + 3 * chunk + i) % 16) as u8) & 0xF)
                .collect();
            weight.extend(pack_unsigned(&vals));
        }
    }
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    for _ in 0..n {
        scales.extend(bf16_bytes(0.1));
        biases.extend(bf16_bytes(-0.75));
    }
    let a_vals: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32 - 3.0) * 0.5).collect();
    let qw = crate::tensor::QuantizedTensor::from_bytes(&ctx, &weight, &scales, &biases, n, k, 64);
    let got = autograd::no_grad(|| {
        let ta = Tensor::from_slice(&ctx, &a_vals, vec![m, k]);
        qw.qmatmul(&ta).to_vec()
    });
    let mut want = vec![0.0f32; m * n];
    for j in 0..n {
        for p in 0..k {
            let q = ((j + 3 * (p / 8) + (p % 8)) % 16) as f32;
            want[j] += a_vals[p] * (q * 0.1 + -0.75);
        }
    }
    let d = max_abs_diff(&got, &want);
    assert!(
        d < 5e-2,
        "qmatmul disagrees with MLX affine convention: {got:?} vs {want:?} (err {d})"
    );
}
