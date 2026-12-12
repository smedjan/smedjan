use crate::autograd::{self, Op, TapeEntry};
use crate::gpu::{MetalContext, compute};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

/// Unique identifier for tensors on the autodiff tape.
pub type TensorId = usize;

// Thread-local FP16 cast cache: avoids redundant float→half casts for weights.
thread_local! {
    static F16_CAST_CACHE: RefCell<HashMap<usize, crate::gpu::Buf>> = RefCell::new(HashMap::new());
}

/// Cached ternary quantization state: (packed_ternary, absmean).
type TernaryCacheEntry = (crate::gpu::Buf, crate::gpu::Buf);

// Thread-local ternary weight cache: avoids requantizing every matmul call.
// Key: buffer pointer. Value: (packed_ternary, absmean) buffers.
thread_local! {
    static TERNARY_CACHE: RefCell<HashMap<usize, TernaryCacheEntry>> = RefCell::new(HashMap::new());
}

/// A tensor backed by Metal shared memory with automatic differentiation support.
#[derive(Clone)]
pub struct Tensor {
    pub id: TensorId,
    pub buffer: crate::gpu::Buf,
    pub shape: Vec<usize>,
    pub requires_grad: bool,
    pub ctx: Arc<MetalContext>,
}

/// A weight tensor stored in MLX affine-int4 quantized form — the 9B Qwythos stays 5 GB on the
/// GPU, never expanded to f32. Holds three GPU buffers:
///   - `weight`: U32 packed `[out, in/8]` (8 int4 nibbles per U32, little-endian nibble order)
///   - `scales`: BF16 `[out, in/group_size]`
///   - `biases`: BF16 `[out, in/group_size]`
///
/// Dequantization happens on-the-fly inside `gpu_matmul_qint4_trans_b` during the matmul, so the
/// weight never materializes as f32 in global memory. Use `QuantizedTensor::qmatmul` for linear
/// layers loaded from the Q4 artifact.
pub struct QuantizedTensor {
    pub weight: crate::gpu::Buf, // U32 [out, in/8]
    pub scales: crate::gpu::Buf, // BF16 [out, in/group_size]
    pub biases: crate::gpu::Buf, // BF16 [out, in/group_size]
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_size: usize,
    pub ctx: Arc<MetalContext>,
}

unsafe impl Send for QuantizedTensor {}
unsafe impl Sync for QuantizedTensor {}

impl QuantizedTensor {
    /// Upload raw U32 weight bytes, BF16 scale bytes, BF16 bias bytes to GPU buffers.
    /// The bytes are copied as-is — no dequantization, no f32 expansion.
    pub fn from_bytes(
        ctx: &Arc<MetalContext>,
        weight_bytes: &[u8], // [out * (in/8) * 4]
        scales_bytes: &[u8], // [out * (in/group_size) * 2]
        biases_bytes: &[u8], // [out * (in/group_size) * 2]
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> Self {
        let weight = ctx.alloc_buffer(weight_bytes.len());
        crate::gpu::buf_write_bytes(&weight, weight_bytes);
        let scales = ctx.alloc_buffer(scales_bytes.len());
        crate::gpu::buf_write_bytes(&scales, scales_bytes);
        let biases = ctx.alloc_buffer(biases_bytes.len());
        crate::gpu::buf_write_bytes(&biases, biases_bytes);
        QuantizedTensor {
            weight,
            scales,
            biases,
            out_dim,
            in_dim,
            group_size,
            ctx: Arc::clone(ctx),
        }
    }

    /// Quantized matmul: `out[M, out_dim] = activation[M, in_dim] @ self[in_dim, out_dim]`.
    /// The weight is stored as `[out_dim, in_dim]` (HF convention = transposed B); the kernel
    /// computes `A @ B^T` with on-the-fly int4 dequant. Returns a regular f32 `Tensor`.
    pub fn qmatmul(&self, activation: &Tensor) -> Tensor {
        let m = activation.shape[0];
        let k = self.in_dim;
        let n = self.out_dim;
        assert_eq!(
            activation.shape.get(1),
            Some(&k),
            "qmatmul: activation [{},{}] vs weight in_dim {}",
            m,
            k,
            k
        );
        let out_buf = self.ctx.alloc_buffer(m * n * 4);
        crate::gpu::compute::gpu_matmul_qint4_trans_b(
            &self.ctx,
            &activation.buffer,
            &crate::gpu::compute::Q4Params {
                weight: &self.weight,
                scales: &self.scales,
                biases: &self.biases,
                group_size: self.group_size as u32,
            },
            &out_buf,
            m as u32,
            n as u32,
            k as u32,
        );
        Tensor {
            id: crate::autograd::next_id(),
            buffer: out_buf,
            shape: vec![m, n],
            requires_grad: activation.requires_grad,
            ctx: Arc::clone(&self.ctx),
        }
    }

    /// **Output-centric decode matmul**: `output[N] = activation[K] @ weight[N, K]^T`.
    /// Uses the SIMD-group-per-neuron decode kernel — 2-3x faster than `qmatmul` at M=1
    /// because it eliminates threadgroup staging, barriers, and tile boundary checks.
    /// Use this for autoregressive decode (generating one token at a time).
    /// For M ≥ 16, use `qmatmul` instead (the tiled kernel amortizes tile loads).
    pub fn qmatmul_decode(&self, activation: &Tensor) -> Tensor {
        let k = self.in_dim;
        let n = self.out_dim;
        // The decode kernel expects a 1-D activation [K]. If the input is [1, K], flatten.
        let k_actual = activation.shape.iter().product::<usize>();
        assert_eq!(
            k_actual, k,
            "qmatmul_decode: activation numel {} != weight in_dim {}",
            k_actual, k
        );
        let out_buf = self.ctx.alloc_buffer(n * 4);
        crate::gpu::compute::gpu_matmul_qint4_decode(
            &self.ctx,
            &activation.buffer,
            &crate::gpu::compute::Q4Params {
                weight: &self.weight,
                scales: &self.scales,
                biases: &self.biases,
                group_size: self.group_size as u32,
            },
            &out_buf,
            n as u32,
            k as u32,
        );
        Tensor {
            id: crate::autograd::next_id(),
            buffer: out_buf,
            shape: vec![1, n],
            requires_grad: activation.requires_grad,
            ctx: Arc::clone(&self.ctx),
        }
    }

    /// **GPU-side embedding gather**: dequantize a single row `row_idx` from the quantized
    /// weight matrix and return it as a 1-D `Tensor [in_dim]`. This is how token embeddings
    /// are extracted from the quantized embedding table — the row IS the embedding for that
    /// token. Uses the decode kernel with a 1-hot activation at position `row_idx`.
    ///
    /// For gathering multiple tokens: call this per-token (it's a single kernel dispatch,
    /// ~1ms at d=4096) or batch-gather via a one-hot matrix.
    pub fn gather_row(&self, row_idx: usize) -> Tensor {
        assert!(
            row_idx < self.out_dim,
            "gather_row: idx {row_idx} >= out_dim {}",
            self.out_dim
        );
        // Dequant one row on the GPU using the decode kernel with a one-hot activation.
        // Build a 1-hot activation [in_dim] where position 0 = 1.0 (the kernel computes
        // output[n] = sum_k activation[k] * weight[n, k]; with a=onehot(0), this gives
        // output[n] = weight[n, 0] — which is column 0, not row n. That's wrong.
        //
        // The decode kernel computes C[N] = A[K] @ B_q[N,K]^T where B is [N, K].
        // To get row `row_idx` of B (the embedding for token `row_idx`), we need to
        // "select" row row_idx. We can do this by setting N=1 (output is 1 neuron = row_idx)
        // but the kernel dispatches one group per output neuron. If we dispatch only 1 group
        // (group_id = row_idx), it computes output[row_idx] = sum_k a[k] * weight[row_idx, k].
        // But we want the full row, not a single scalar.
        //
        // Actually, the embedding for token `row_idx` is row `row_idx` of the [vocab, d] weight
        // matrix. Each element of that row is weight[row_idx, k] for k in 0..d. To extract the
        // full row, we'd need to compute d separate dot products (one per k), which is what
        // the tiled kernel does with a one-hot input. But that's expensive.
        //
        // The simplest fast path: read the raw bytes for this row directly from the GPU buffer
        // (Metal shared memory = direct CPU access, no GPU dispatch needed), dequant on CPU
        // (fast — 4096 values), and upload. The GPU buffer read is a single memcpy in shared memory.
        let in_packed = self.in_dim / 8;
        let n_groups = self.in_dim / self.group_size;
        let row_bytes = in_packed * 4;
        let scale_bytes = n_groups * 2;

        // Single read call: read weight + scales + biases for this row in one contiguous slice.
        // On Metal shared-memory buffers, this is a direct CPU memcpy — no GPU dispatch.
        let weight_all = crate::gpu::buf_read_bytes(&self.weight, row_idx * row_bytes, row_bytes);
        let scales_all =
            crate::gpu::buf_read_bytes(&self.scales, row_idx * scale_bytes, scale_bytes);
        let biases_all =
            crate::gpu::buf_read_bytes(&self.biases, row_idx * scale_bytes, scale_bytes);

        // Dequant on CPU (fast — one row of d=4096, ~512 U32s + 128 groups).
        let data = crate::safetensors::dequant_int4_affine(
            &weight_all,
            &scales_all,
            &biases_all,
            1,
            self.in_dim,
            self.group_size,
            "gather_row",
        )
        .expect("gather_row dequant failed");

        Tensor::from_slice(&self.ctx, &data, vec![self.in_dim])
    }
}

// SAFETY: Tensor's non-Send fields are Metal GPU buffers. All GPU dispatch
// in this codebase is synchronous (waitUntilCompleted), and Metal buffers
// on Apple Silicon are safe to reference from any thread.
//
// INVARIANT: The autograd tape (TAPE, GRADS) and buffer pool (BUFFER_POOL)
// are thread-local. All training/inference must run on a single thread.
// If multi-threaded training is ever needed, these must be moved to
// Arc<Mutex<>> or use crossbeam scoped threads with explicit synchronization.
// The batch mode (begin_batch/flush_batch) is also thread-local and must not
// span threads.
unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}

impl Tensor {
    /// Create a tensor from raw float data.
    pub fn from_slice(ctx: &Arc<MetalContext>, data: &[f32], shape: Vec<usize>) -> Self {
        let expected: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            expected,
            "Data length {} != shape product {}",
            data.len(),
            expected
        );
        let buffer = ctx.buffer_from_slice(data);
        let id = autograd::next_id();
        Self {
            id,
            buffer,
            shape,
            requires_grad: false,
            ctx: Arc::clone(ctx),
        }
    }

    /// Create a tensor from an existing GPU buffer (no copy).
    pub fn from_buffer(ctx: Arc<MetalContext>, buffer: crate::gpu::Buf, shape: Vec<usize>) -> Self {
        let id = autograd::next_id();
        Self {
            id,
            buffer,
            shape,
            requires_grad: false,
            ctx,
        }
    }

    /// Create a tensor of zeros.
    pub fn zeros(ctx: &Arc<MetalContext>, shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        let buffer = ctx.alloc_buffer(size * 4);
        compute::gpu_fill(ctx, &buffer, size as u32, 0.0);
        let id = autograd::next_id();
        Self {
            id,
            buffer,
            shape,
            requires_grad: false,
            ctx: Arc::clone(ctx),
        }
    }

    /// Create a tensor filled with a value.
    pub fn full(ctx: &Arc<MetalContext>, shape: Vec<usize>, value: f32) -> Self {
        let size: usize = shape.iter().product();
        let buffer = ctx.alloc_buffer(size * 4);
        compute::gpu_fill(ctx, &buffer, size as u32, value);
        let id = autograd::next_id();
        Self {
            id,
            buffer,
            shape,
            requires_grad: false,
            ctx: Arc::clone(ctx),
        }
    }

    /// Create a parameter tensor (requires_grad=true) with random normal initialization.
    pub fn randn(ctx: &Arc<MetalContext>, shape: Vec<usize>, std_dev: f32) -> Self {
        use rand::Rng;
        let size: usize = shape.iter().product();
        let mut rng = rand::thread_rng();
        let data: Vec<f32> = (0..size)
            .map(|_| {
                // Box-Muller transform for normal distribution
                let u1: f32 = rng.r#gen::<f32>().max(1e-7);
                let u2: f32 = rng.r#gen();
                ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()) * std_dev
            })
            .collect();
        let buffer = ctx.buffer_from_slice(&data);
        let id = autograd::next_id();
        Self {
            id,
            buffer,
            shape,
            requires_grad: true,
            ctx: Arc::clone(ctx),
        }
    }

    /// Create a parameter tensor initialized with ones (for norm weights).
    pub fn ones(ctx: &Arc<MetalContext>, shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        let buffer = ctx.alloc_buffer(size * 4);
        compute::gpu_fill(ctx, &buffer, size as u32, 1.0);
        let id = autograd::next_id();
        Self {
            id,
            buffer,
            shape,
            requires_grad: true,
            ctx: Arc::clone(ctx),
        }
    }

    /// Mark this tensor as a parameter (requires gradient).
    pub fn with_grad(mut self) -> Self {
        self.requires_grad = true;
        self
    }

    /// Mark this tensor as not requiring gradient.
    pub fn detach(&self) -> Self {
        let id = autograd::next_id();
        Self {
            id,
            buffer: self.buffer.clone(),
            shape: self.shape.clone(),
            requires_grad: false,
            ctx: Arc::clone(&self.ctx),
        }
    }

    /// Number of elements.
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Read data back to CPU.
    pub fn to_vec(&self) -> Vec<f32> {
        MetalContext::read_buffer(&self.buffer, self.numel())
    }

    /// Zero-copy read access to Metal shared-memory contents as a slice.
    /// The slice is valid only while no GPU writes are pending on this buffer.
    #[cfg(feature = "metal")]
    pub fn as_slice(&self) -> &[f32] {
        MetalContext::buffer_as_slice(&self.buffer, self.numel())
    }

    /// Read data into a pre-allocated buffer — avoids allocation in hot loops.
    pub fn read_into(&self, dst: &mut [f32]) {
        assert!(dst.len() >= self.numel(), "destination buffer too small");
        MetalContext::read_buffer_into(&self.buffer, &mut dst[..self.numel()]);
    }

    // ===== Operations =====

    /// BitNet matmul: self @ weight where weight is quantized to ternary {-1,0,+1}.
    /// self: [M, K] float, weight: [K, N] float (quantized on-the-fly).
    /// Uses Straight-Through Estimator: forward uses ternary, backward uses float.
    /// BitNet b1.58 matmul: quantize weight to ternary, compute via add/subtract.
    /// Caches packed ternary weights per step (cleared with FP16 cache after optimizer).
    pub fn ternary_matmul(&self, weight: &Tensor) -> Tensor {
        let m = self.shape[0];
        let k = self.shape[1];
        let n = weight.shape[1];
        assert_eq!(self.shape[1], weight.shape[0], "ternary_matmul K mismatch");

        let packed_rows = k.div_ceil(16);

        // Check ternary cache (same pattern as FP16 cache)
        let cache_key = crate::gpu::buf_addr(&weight.buffer);
        let cached = TERNARY_CACHE.with(|c| c.borrow().get(&cache_key).cloned());

        let (packed_buf, absmean_buf) = if let Some((p, a)) = cached {
            (p, a)
        } else {
            // Quantize: compute absmean threshold per column, pack to ternary
            let absmean = self.ctx.alloc_buffer(n * 4);
            compute::gpu_ternary_absmean(&self.ctx, &weight.buffer, &absmean, k as u32, n as u32);
            let packed = self.ctx.alloc_buffer(packed_rows * n * 4);
            compute::gpu_ternary_pack(
                &self.ctx,
                &weight.buffer,
                &absmean,
                &packed,
                k as u32,
                n as u32,
            );
            TERNARY_CACHE.with(|c| {
                c.borrow_mut()
                    .insert(cache_key, (packed.clone(), absmean.clone()))
            });
            (packed, absmean)
        };

        // Ternary matmul: add/subtract only, no float multiply
        let out_buf = self.ctx.alloc_buffer(m * n * 4);
        compute::gpu_ternary_matmul(
            &self.ctx,
            &self.buffer,
            &packed_buf,
            &out_buf,
            m as u32,
            n as u32,
            k as u32,
        );

        // Scale output by absmean PER COLUMN: out[i][j] *= absmean[j]. This restores the magnitude
        // lost by ternary quantization. Each output column j comes from weight column j, which has
        // its own absmean[j]; the previous code scaled the WHOLE output by absmean[0] (a single
        // scalar), which is only correct when every column shares a scale — otherwise every column
        // but the first gets the wrong magnitude. Fixed via broadcast_rows (tile absmean[n] across m
        // rows) + elementwise mul. This also removes a per-matmul read_buffer that was force-flushing
        // the command batch mid-forward.
        let scale_full = self.ctx.alloc_buffer(m * n * 4);
        compute::gpu_broadcast_rows(&self.ctx, &absmean_buf, &scale_full, m as u32, n as u32);
        let scaled_buf = self.ctx.alloc_buffer(m * n * 4);
        compute::gpu_mul(
            &self.ctx,
            &out_buf,
            &scale_full,
            &scaled_buf,
            (m * n) as u32,
        );
        let out_scaled = Tensor::from_buffer(Arc::clone(&self.ctx), scaled_buf, vec![m, n]);

        // STE: the per-column scaling above uses raw compute kernels (not recorded on the tape).
        // The backward treats the whole ternary matmul as a regular matmul against the FULL-PRECISION
        // weight (input_buffers below), so the forward quantization/scaling never enters the gradient
        // — this is the Straight-Through Estimator. We record exactly one entry for out_scaled.id: even
        // when no_grad is active we keep this when is_recording(), matching the prior behavior.
        if self.requires_grad || weight.requires_grad || autograd::is_recording() {
            autograd::record(autograd::TapeEntry {
                op: autograd::Op::Matmul, // STE: backward treats ternary as regular matmul
                inputs: vec![self.id, weight.id],
                output: out_scaled.id,
                input_buffers: vec![self.buffer.clone(), weight.buffer.clone()],
                output_buffer: out_scaled.buffer.clone(),
                shapes: vec![
                    self.shape.clone(),
                    weight.shape.clone(),
                    out_scaled.shape.clone(),
                ],
                cached: None,
            });
        }

        out_scaled
    }

    /// Per-row scaling: output`[r]``[c]` = self`[r]``[c]` * scales`[r]`
    /// self: `[rows, cols]`, scales: `[rows]` → `[rows, cols]`
    /// On autograd tape — gradients flow to both input and scales.
    pub fn scale_rows(&self, scales: &Tensor) -> Tensor {
        assert_eq!(self.shape.len(), 2, "scale_rows requires 2D tensor");
        let rows = self.shape[0];
        let cols = self.shape[1];
        assert_eq!(scales.shape, vec![rows], "scales must be [rows]");

        let out_buf = self.ctx.alloc_buffer(rows * cols * 4);
        compute::gpu_scale_rows(
            &self.ctx,
            &self.buffer,
            &scales.buffer,
            &out_buf,
            rows as u32,
            cols as u32,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf.clone(),
            shape: self.shape.clone(),
            requires_grad: self.requires_grad || scales.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || scales.requires_grad || autograd::is_recording() {
            autograd::record(autograd::TapeEntry {
                op: autograd::Op::ScaleRows { rows, cols },
                inputs: vec![self.id, scales.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), scales.buffer.clone()],
                output_buffer: out_buf,
                shapes: vec![self.shape.clone(), scales.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Cast tensor contents to FP16 buffer with safe clamping.
    /// Uses thread-local cache: same buffer pointer → cached FP16 version.
    /// Call `Tensor::clear_f16_cache()` after optimizer step when weights change.
    pub fn cast_to_f16(&self) -> crate::gpu::Buf {
        let key = crate::gpu::buf_addr(&self.buffer);

        let cached = F16_CAST_CACHE.with(|c| c.borrow().get(&key).cloned());
        if let Some(buf) = cached {
            return buf;
        }

        let size = self.numel();
        let f16_buf = self.ctx.alloc_buffer(size * 2);
        compute::gpu_cast_f32_to_f16(&self.ctx, &self.buffer, &f16_buf, size as u32);
        F16_CAST_CACHE.with(|c| c.borrow_mut().insert(key, f16_buf.clone()));
        f16_buf
    }

    /// FP16 roundtrip: cast FP32→FP16→FP32 to reduce activation precision.
    /// The roundtrip quantizes values to half precision (~0.1% loss).
    /// On the autograd tape, this is a no-op for gradient flow (identity backward).
    /// The purpose: when gradient checkpointing stores this tensor as a checkpoint
    /// input, the quantized version has less numerical variation, and the tape's
    /// input_buffers reference a buffer that was written from a smaller source.
    pub fn fp16_roundtrip(&self) -> Tensor {
        let size = self.numel();
        let f16_buf = self.ctx.alloc_buffer(size * 2);
        compute::gpu_cast_f32_to_f16(&self.ctx, &self.buffer, &f16_buf, size as u32);
        let f32_buf = self.ctx.alloc_buffer(size * 4);
        compute::gpu_cast_f16_to_f32(&self.ctx, &f16_buf, &f32_buf, size as u32);

        // Record as identity on tape — gradient passes through unchanged
        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: f32_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Reshape, // Reuse Reshape — it's a gradient passthrough
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Invalidate any cached FP16 / ternary conversion keyed at buffer address `addr`.
    ///
    /// The conversion caches are keyed by `buffer.contents()` ptr, which is NOT a stable identity:
    /// a buffer can be freed and a *different* buffer allocated at the same address within a step
    /// (the per-step `clear_f16_cache_recycle` only fires after the optimizer). Without this, a
    /// fresh tensor reusing a freed address would get a stale cache HIT and a matmul would silently
    /// run on the wrong (previous tensor's) fp16 data. `alloc_buffer` calls this for every buffer it
    /// hands out, so a freshly-allocated address never carries a stale conversion. (Root cause of
    /// the RWKV `exp(u)`-reads-`exp(w)` bug and a likely cause of recompute-checkpointing drift.)
    pub fn invalidate_conversion_cache(addr: usize) {
        F16_CAST_CACHE.with(|c| {
            c.borrow_mut().remove(&addr);
        });
        TERNARY_CACHE.with(|c| {
            c.borrow_mut().remove(&addr);
        });
    }

    /// Clear weight caches. Call after optimizer step when weights change.
    pub fn clear_f16_cache() {
        F16_CAST_CACHE.with(|c| c.borrow_mut().clear());
        TERNARY_CACHE.with(|c| c.borrow_mut().clear());
    }

    /// Clear FP16 and ternary weight caches, recycling buffers to the pool.
    pub fn clear_f16_cache_recycle() {
        F16_CAST_CACHE.with(|c| {
            for (_key, buf) in c.borrow_mut().drain() {
                MetalContext::recycle_buffer(buf);
            }
        });
        TERNARY_CACHE.with(|c| {
            for (_key, (packed, absmean)) in c.borrow_mut().drain() {
                MetalContext::recycle_buffer(packed);
                MetalContext::recycle_buffer(absmean);
            }
        });
    }

    /// Matrix multiplication: self @ other
    /// self: [..., M, K], other: [..., K, N] → [..., M, N]
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let rank_a = self.shape.len();
        let rank_b = other.shape.len();
        assert!(
            rank_a >= 2 && rank_b >= 2,
            "matmul requires at least 2D tensors"
        );

        let m = self.shape[rank_a - 2];
        let k = self.shape[rank_a - 1];
        let k2 = other.shape[rank_b - 2];
        let n = other.shape[rank_b - 1];
        assert_eq!(k, k2, "matmul inner dimensions must match: {} vs {}", k, k2);

        // Compute batch dimensions
        let batch_a: usize = self.shape[..rank_a - 2].iter().product();
        let batch_b: usize = other.shape[..rank_b - 2].iter().product();
        let batch = batch_a.max(batch_b);
        assert!(
            batch_a == 1 || batch_b == 1 || batch_a == batch_b,
            "Incompatible batch dimensions"
        );

        let total_m = batch * m;
        let out_size = total_m * n;
        let out_buf = self.ctx.alloc_buffer(out_size * 4);

        // Pre-cast to FP16 then use FP16 tiled matmul — faster than inline FP32→FP16 cast
        // because FP16 tiles read 2× less device memory (bandwidth-bound).
        // The F16_CAST_CACHE avoids redundant casts for weights within a step.
        if batch == 1 {
            if compute::simdgroup_matmul_enabled() {
                // Fast path. CUDA: cuBLAS TF32 tensor-core SGEMM on the f32 buffers directly (no
                // fp16 cast). Metal: hardware simdgroup MMA on fp16 inputs.
                #[cfg(feature = "cuda")]
                compute::gpu_matmul_simdgroup(
                    &self.ctx,
                    &self.buffer,
                    &other.buffer,
                    &out_buf,
                    m as u32,
                    n as u32,
                    k as u32,
                );
                #[cfg(feature = "metal")]
                {
                    let a_f16 = self.cast_to_f16();
                    let b_f16 = other.cast_to_f16();
                    compute::gpu_matmul_simdgroup_f16(
                        &self.ctx, &a_f16, &b_f16, &out_buf, m as u32, n as u32, k as u32,
                    );
                }
            } else if compute::bf16_matmul_enabled() {
                // bf16 path: fp32 operands, fp32 range (no ±65504 clamp), bf16 mantissa.
                compute::gpu_matmul_bf16(
                    &self.ctx,
                    &self.buffer,
                    &other.buffer,
                    &out_buf,
                    m as u32,
                    n as u32,
                    k as u32,
                );
            } else {
                // precise fp32 path (gradchecks / simdgroup-off): `matmul_tiled_fp32` keeps the
                // shared tiles in float (no half cast, no ±65504 clamp), so large-magnitude inputs
                // survive and finite-difference perturbations register. `gpu_matmul` is NOT that
                // kernel — it stages half tiles and clamps, so it would silently truncate here.
                compute::gpu_matmul_fp32(
                    &self.ctx,
                    &self.buffer,
                    &other.buffer,
                    &out_buf,
                    m as u32,
                    n as u32,
                    k as u32,
                );
            }
        } else if batch_a == batch_b {
            // Equal batch dims: single-dispatch batched matmul (1 GPU dispatch for all batches).
            // Honours the precision flags exactly like the 2-D path above: the hardware MMA path
            // pre-casts to fp16, otherwise stay in fp32 (batched_matmul has no bf16 kernel, so
            // bf16_matmul_enabled() falls through to the fp32 batched path — never fp16).
            let bd = compute::BatchedDims {
                batch: batch as u32,
                m: m as u32,
                n: n as u32,
                k: k as u32,
            };
            if compute::simdgroup_matmul_enabled() {
                let a_f16 = self.cast_to_f16();
                let b_f16 = other.cast_to_f16();
                compute::gpu_batched_matmul_f16(&self.ctx, &a_f16, &b_f16, &out_buf, bd);
            } else {
                compute::gpu_batched_matmul(&self.ctx, &self.buffer, &other.buffer, &out_buf, bd);
            }
        } else {
            // Broadcast: one operand has batch=1. Single-dispatch batched FP32 matmul
            // with the unbatched operand repeated via gpu_repeat_kv-style expansion.
            // FP32 path because buffer_copy operates on float offsets.
            // Expand the broadcast operand to full batch size
            let (a_full, b_full) = if batch_a == 1 {
                let expanded = self.ctx.alloc_buffer(batch * m * k * 4);
                for i in 0..batch {
                    compute::gpu_buffer_copy(
                        &self.ctx,
                        &self.buffer,
                        &expanded,
                        0,
                        (i * m * k) as u32,
                        (m * k) as u32,
                    );
                }
                (expanded, other.buffer.clone())
            } else {
                let expanded = self.ctx.alloc_buffer(batch * k * n * 4);
                for i in 0..batch {
                    compute::gpu_buffer_copy(
                        &self.ctx,
                        &other.buffer,
                        &expanded,
                        0,
                        (i * k * n) as u32,
                        (k * n) as u32,
                    );
                }
                (self.buffer.clone(), expanded)
            };
            compute::gpu_batched_matmul(
                &self.ctx,
                &a_full,
                &b_full,
                &out_buf,
                compute::BatchedDims {
                    batch: batch as u32,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                },
            );
        }

        let mut out_shape = self.shape[..rank_a - 2].to_vec();
        if batch > 1 && batch_a == 1 {
            out_shape = other.shape[..rank_b - 2].to_vec();
        }
        out_shape.push(m);
        out_shape.push(n);

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: out_shape,
            requires_grad: self.requires_grad || other.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || other.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Matmul,
                inputs: vec![self.id, other.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Precise (full-FP32) 2D matmul: C = self @ other with no fp16 truncation or ±65504 clamp on
    /// the operands. ~2× slower than `matmul` (fp32 shared tiles) — opt-in for precision/range
    /// sensitive matmuls (e.g. logits, large-magnitude values). Records Op::Matmul, so the backward
    /// uses the standard path; this is a forward-precision tool.
    pub fn matmul_precise(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape.len(), 2, "matmul_precise expects 2D tensors");
        assert_eq!(other.shape.len(), 2, "matmul_precise expects 2D tensors");
        let m = self.shape[0];
        let k = self.shape[1];
        assert_eq!(
            k, other.shape[0],
            "matmul_precise inner dims: {} vs {}",
            k, other.shape[0]
        );
        let n = other.shape[1];

        let out_buf = self.ctx.alloc_buffer(m * n * 4);
        compute::gpu_matmul_fp32(
            &self.ctx,
            &self.buffer,
            &other.buffer,
            &out_buf,
            m as u32,
            n as u32,
            k as u32,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: vec![m, n],
            requires_grad: self.requires_grad || other.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };
        if self.requires_grad || other.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Matmul,
                inputs: vec![self.id, other.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }
        out
    }

    /// BF16 2D matmul: C = self @ other with `bfloat` shared tiles — fp32 RANGE (no ±65504 clamp,
    /// unlike `matmul`'s fp16 path) at ~half the bandwidth of `matmul_precise`, with bf16 mantissa
    /// precision. The range-safe mixed-precision option. Records Op::Matmul (standard backward).
    pub fn matmul_bf16(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape.len(), 2, "matmul_bf16 expects 2D tensors");
        assert_eq!(other.shape.len(), 2, "matmul_bf16 expects 2D tensors");
        let m = self.shape[0];
        let k = self.shape[1];
        assert_eq!(
            k, other.shape[0],
            "matmul_bf16 inner dims: {} vs {}",
            k, other.shape[0]
        );
        let n = other.shape[1];

        let out_buf = self.ctx.alloc_buffer(m * n * 4);
        compute::gpu_matmul_bf16(
            &self.ctx,
            &self.buffer,
            &other.buffer,
            &out_buf,
            m as u32,
            n as u32,
            k as u32,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: vec![m, n],
            requires_grad: self.requires_grad || other.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };
        if self.requires_grad || other.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Matmul,
                inputs: vec![self.id, other.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }
        out
    }

    /// Matrix multiply where B (other) is detached — no gradient flows to B.
    /// Used for ReLoRA frozen base weights: forward uses them, backward skips them.
    /// Gradients still flow to self (the input activations).
    pub fn matmul_detached(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape.len(), 2, "matmul_detached expects 2D tensors");
        assert_eq!(other.shape.len(), 2, "matmul_detached expects 2D tensors");
        let m = self.shape[0];
        let k = self.shape[1];
        let n = other.shape[1];
        assert_eq!(k, other.shape[0], "inner dimensions must match");

        let out_buf = self.ctx.alloc_buffer(m * n * 4);
        if compute::simdgroup_matmul_enabled() {
            // fp16 MMA fast path (training/inference default), same routing rule as `matmul`.
            let a_f16 = self.cast_to_f16();
            let b_f16 = other.cast_to_f16();
            compute::gpu_matmul_simdgroup_f16(
                &self.ctx, &a_f16, &b_f16, &out_buf, m as u32, n as u32, k as u32,
            );
        } else {
            // Precise fp32 path: was unconditionally fp16 here, which silently truncated the
            // frozen base matmul to ±65504 even with the precise flag set.
            compute::gpu_matmul_fp32(
                &self.ctx,
                &self.buffer,
                &other.buffer,
                &out_buf,
                m as u32,
                n as u32,
                k as u32,
            );
        }

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: vec![m, n],
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::MatmulDetachedB,
                inputs: vec![self.id, other.id], // other.id recorded but won't get grad
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output: out_id,
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Matrix multiply with B transposed: self @ other^T
    /// self: [M, K], other: [N, K] → [M, N]
    pub fn matmul_trans_b(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape.len(), 2, "matmul_trans_b expects 2D tensors");
        assert_eq!(other.shape.len(), 2, "matmul_trans_b expects 2D tensors");
        let m = self.shape[0];
        let k = self.shape[1];
        let n = other.shape[0];
        assert_eq!(k, other.shape[1], "Inner dim mismatch");

        let out_buf = self.ctx.alloc_buffer(m * n * 4);
        if compute::simdgroup_matmul_enabled() {
            // fp16 fast path (training/inference default).
            let a_f16 = self.cast_to_f16();
            let b_f16 = other.cast_to_f16();
            compute::gpu_matmul_trans_b_f16(
                &self.ctx, &a_f16, &b_f16, &out_buf, m as u32, n as u32, k as u32,
            );
        } else {
            // precise fp32 path (gradchecks / simdgroup-off): no fp16 cast, so finite-difference
            // perturbations register and gradients are not corrupted by fp16 rounding.
            compute::gpu_matmul_trans_b(
                &self.ctx,
                &self.buffer,
                &other.buffer,
                &out_buf,
                m as u32,
                n as u32,
                k as u32,
            );
        }

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: vec![m, n],
            requires_grad: self.requires_grad || other.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || other.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::MatmulTransB,
                inputs: vec![self.id, other.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Elementwise addition.
    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(
            self.shape, other.shape,
            "add shape mismatch: {:?} vs {:?}",
            self.shape, other.shape
        );
        let size = self.numel();
        let out_buf = self.ctx.alloc_buffer(size * 4);
        compute::gpu_add(
            &self.ctx,
            &self.buffer,
            &other.buffer,
            &out_buf,
            size as u32,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad || other.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || other.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Add,
                inputs: vec![self.id, other.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Elementwise multiply.
    pub fn mul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape, "mul shape mismatch");
        let size = self.numel();
        let out_buf = self.ctx.alloc_buffer(size * 4);
        compute::gpu_mul(
            &self.ctx,
            &self.buffer,
            &other.buffer,
            &out_buf,
            size as u32,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad || other.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || other.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Mul,
                inputs: vec![self.id, other.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Row-wise softmax (last dimension).
    pub fn softmax(&self) -> Tensor {
        assert!(!self.shape.is_empty(), "softmax needs at least 1D");
        let cols = *self.shape.last().unwrap();
        let rows: usize = self.numel() / cols;
        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        compute::gpu_softmax(&self.ctx, &self.buffer, &out_buf, rows as u32, cols as u32);

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf.clone(),
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Softmax,
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: Some(out_buf), // cache softmax output for backward
            });
        }

        out
    }

    /// Log-softmax: `log(softmax(x))` per row. Used by the self-distillation KL-divergence loss.
    /// Composed from softmax + log (both forward-only for the distillation path).
    pub fn log_softmax(&self) -> Tensor {
        self.softmax().log()
    }

    /// RMS normalization over the last dimension.
    pub fn rms_norm(&self, weight: &Tensor, eps: f32) -> Tensor {
        let cols = *self.shape.last().unwrap();
        let rows: usize = self.numel() / cols;
        assert_eq!(weight.shape, vec![cols], "norm weight shape mismatch");

        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        compute::gpu_rms_norm(
            &self.ctx,
            &self.buffer,
            &weight.buffer,
            &out_buf,
            rows as u32,
            cols as u32,
            eps,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad || weight.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || weight.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::RmsNorm { eps },
                inputs: vec![self.id, weight.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), weight.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), weight.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Fused residual add + RMS norm: output = rms_norm(self + residual, weight, eps)
    /// Saves 1 kernel dispatch + 1 temp buffer vs separate add() + rms_norm().
    pub fn rms_norm_residual(&self, residual: &Tensor, weight: &Tensor, eps: f32) -> Tensor {
        assert_eq!(
            self.shape, residual.shape,
            "rms_norm_residual shape mismatch"
        );
        let cols = *self.shape.last().unwrap();
        let rows: usize = self.numel() / cols;
        assert_eq!(weight.shape, vec![cols], "norm weight shape mismatch");

        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        let sum_buf = self.ctx.alloc_buffer(self.numel() * 4); // stores (self + residual)
        compute::gpu_rms_norm_residual(
            &self.ctx,
            &self.buffer,
            &residual.buffer,
            &weight.buffer,
            &out_buf,
            &sum_buf,
            compute::RmsResDims {
                rows: rows as u32,
                cols: cols as u32,
                eps,
            },
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad || residual.requires_grad || weight.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad
            || residual.requires_grad
            || weight.requires_grad
            || autograd::is_recording()
        {
            autograd::record(TapeEntry {
                op: Op::RmsNormResidual { eps },
                inputs: vec![self.id, residual.id, weight.id],
                output: out_id,
                input_buffers: vec![
                    self.buffer.clone(),
                    residual.buffer.clone(),
                    weight.buffer.clone(),
                ],
                output_buffer: out.buffer.clone(),
                shapes: vec![
                    self.shape.clone(),
                    residual.shape.clone(),
                    weight.shape.clone(),
                    out.shape.clone(),
                ],
                cached: Some(sum_buf),
            });
        }

        out
    }

    /// Fused add + RMS norm that also returns the sum tensor.
    /// Computes: sum = self + residual, out = rms_norm(sum, weight, eps)
    /// Returns (out, sum) — saves 1 kernel dispatch vs separate add + rms_norm.
    pub fn rms_norm_residual_with_sum(
        &self,
        residual: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> (Tensor, Tensor) {
        assert_eq!(
            self.shape, residual.shape,
            "rms_norm_residual shape mismatch"
        );
        let cols = *self.shape.last().unwrap();
        let rows: usize = self.numel() / cols;
        assert_eq!(weight.shape, vec![cols], "norm weight shape mismatch");

        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        let sum_buf = self.ctx.alloc_buffer(self.numel() * 4);
        compute::gpu_rms_norm_residual(
            &self.ctx,
            &self.buffer,
            &residual.buffer,
            &weight.buffer,
            &out_buf,
            &sum_buf,
            compute::RmsResDims {
                rows: rows as u32,
                cols: cols as u32,
                eps,
            },
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad || residual.requires_grad || weight.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        let sum_id = autograd::next_id();
        let sum = Tensor {
            id: sum_id,
            buffer: sum_buf.clone(),
            shape: self.shape.clone(),
            requires_grad: self.requires_grad || residual.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad
            || residual.requires_grad
            || weight.requires_grad
            || autograd::is_recording()
        {
            autograd::record(TapeEntry {
                op: Op::RmsNormResidual { eps },
                inputs: vec![self.id, residual.id, weight.id],
                output: out_id,
                input_buffers: vec![
                    self.buffer.clone(),
                    residual.buffer.clone(),
                    weight.buffer.clone(),
                ],
                output_buffer: out.buffer.clone(),
                shapes: vec![
                    self.shape.clone(),
                    residual.shape.clone(),
                    weight.shape.clone(),
                    out.shape.clone(),
                ],
                cached: Some(sum_buf),
            });
        }

        (out, sum)
    }

    /// SiLU activation: x * sigmoid(x)
    pub fn silu(&self) -> Tensor {
        let size = self.numel();
        let out_buf = self.ctx.alloc_buffer(size * 4);
        compute::gpu_silu(&self.ctx, &self.buffer, &out_buf, size as u32);

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Silu,
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Fused SiLU-gate: output = silu(self) * other
    /// Replaces separate silu() + mul() with a single kernel dispatch.
    pub fn silu_gate(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape, "silu_gate shape mismatch");
        let size = self.numel();
        let out_buf = self.ctx.alloc_buffer(size * 4);
        compute::gpu_silu_gate(
            &self.ctx,
            &self.buffer,
            &other.buffer,
            &out_buf,
            size as u32,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad || other.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || other.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::SiluGate,
                inputs: vec![self.id, other.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Reshape tensor (view, no data copy if contiguous).
    pub fn reshape(&self, new_shape: Vec<usize>) -> Tensor {
        let new_numel: usize = new_shape.iter().product();
        assert_eq!(
            self.numel(),
            new_numel,
            "reshape: incompatible sizes {} vs {}",
            self.numel(),
            new_numel
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: self.buffer.clone(),
            shape: new_shape,
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Reshape,
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Apply RoPE positional encoding in-place.
    /// self shape: [batch_heads, seq_len, head_dim]
    pub fn apply_rope(&self, offset: u32, theta: f32) -> Tensor {
        assert_eq!(
            self.shape.len(),
            3,
            "rope expects 3D: [batch_heads, seq, head_dim]"
        );
        let total_rows = self.shape[0];
        let seq_len = self.shape[1];
        let head_dim = self.shape[2];

        // Out-of-place RoPE: dst = rotate(src, θ) in 1 dispatch (was copy + in-place = 2)
        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        compute::gpu_rope_copy(
            &self.ctx,
            &self.buffer,
            &out_buf,
            compute::RopeDims {
                total_rows: total_rows as u32,
                seq_len: seq_len as u32,
                head_dim: head_dim as u32,
                offset,
                theta,
            },
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::RoPE {
                    seq_len: seq_len as u32,
                    head_dim: head_dim as u32,
                    offset,
                    theta,
                },
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Apply causal mask to attention scores.
    /// self shape: [batch_heads, seq_q, seq_k]
    /// Gradient passes through unchanged for non-masked positions (masked positions get zero grad).
    pub fn causal_mask(&self, offset: u32) -> Tensor {
        assert_eq!(self.shape.len(), 3);
        let batch_heads = self.shape[0];
        let seq_q = self.shape[1];
        let seq_k = self.shape[2];

        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        compute::gpu_copy(&self.ctx, &self.buffer, &out_buf, self.numel() as u32);
        compute::gpu_causal_mask(
            &self.ctx,
            &out_buf,
            batch_heads as u32,
            seq_q as u32,
            seq_k as u32,
            offset,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        // Record passthrough on tape — gradient flows through unchanged.
        // Masked positions already get -inf → softmax gives 0 weight → zero gradient naturally.
        // No special backward needed: just pass gradient through like Reshape.
        if autograd::is_recording() {
            autograd::record(autograd::TapeEntry {
                op: Op::Reshape, // passthrough: same data, gradient flows through
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone()],
                cached: None,
            });
        }
        out
    }

    /// Block-diagonal causal mask for SEQUENCE PACKING. `self` is attention scores
    /// `[batch_heads, seq, seq]`; `seg_ids` is a u32 GPU buffer of length `seq` giving each packed
    /// position's segment id. Masks future AND cross-segment positions to -inf, so packed sequences
    /// don't attend across each other. Backward is passthrough (masked → 0 softmax weight → 0 grad),
    /// identical to `causal_mask`.
    pub fn causal_doc_mask(&self, seg_ids: &crate::gpu::Buf, n_heads: usize) -> Tensor {
        assert_eq!(
            self.shape.len(),
            3,
            "causal_doc_mask expects [batch_heads, seq, seq] scores"
        );
        let batch_heads = self.shape[0];
        let seq = self.shape[1];
        assert_eq!(
            self.shape[2], seq,
            "causal_doc_mask requires seq_q == seq_k (packed training path)"
        );

        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        compute::gpu_copy(&self.ctx, &self.buffer, &out_buf, self.numel() as u32);
        compute::gpu_causal_doc_mask(
            &self.ctx,
            &out_buf,
            &crate::gpu::buf_as_u32(seg_ids),
            batch_heads as u32,
            seq as u32,
            n_heads as u32,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };
        if autograd::is_recording() {
            autograd::record(autograd::TapeEntry {
                op: Op::Reshape, // passthrough: gradient flows through unchanged
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone()],
                cached: None,
            });
        }
        out
    }

    /// Block-mean keys for block-sparse attention. `self` is K `[bh, seq, hd]`; returns
    /// `[bh, nb, hd]` where each block of `block_size` positions is averaged. NOT recorded on the
    /// tape — these means only drive the (non-differentiable) top-k block selection, like hard
    /// attention; gradients flow through the kept dense scores, not the routing.
    pub fn block_mean_keys(&self, block_size: usize) -> Tensor {
        assert_eq!(self.shape.len(), 3, "block_mean_keys expects [bh, seq, hd]");
        let (bh, seq, hd) = (self.shape[0], self.shape[1], self.shape[2]);
        let nb = seq.div_ceil(block_size);
        let out_buf = self.ctx.alloc_buffer(bh * nb * hd * 4);
        compute::gpu_block_mean_keys(
            &self.ctx,
            &self.buffer,
            &out_buf,
            compute::BlockMeanDims {
                bh: bh as u32,
                seq: seq as u32,
                hd: hd as u32,
                nb: nb as u32,
                block_size: block_size as u32,
            },
        );
        Tensor::from_buffer(Arc::clone(&self.ctx), out_buf, vec![bh, nb, hd])
    }

    /// Top-k block-sparse attention mask (MoBA/NSA routing). `self` is dense scores `[bh, seq, seq]`;
    /// `block_scores` is `[bh, seq, nb]` (query · block-mean-key). Masks every position outside the
    /// query's own block + its top-k past blocks (and the causal future). Backward is passthrough
    /// (masked → 0 softmax weight → 0 grad), identical to `causal_mask`; the selection itself is not
    /// differentiated.
    pub fn block_sparse_mask(
        &self,
        block_scores: &Tensor,
        block_size: usize,
        top_k: usize,
    ) -> Tensor {
        assert_eq!(
            self.shape.len(),
            3,
            "block_sparse_mask expects [bh, seq, seq] scores"
        );
        let (bh, seq) = (self.shape[0], self.shape[1]);
        assert_eq!(
            self.shape[2], seq,
            "block_sparse_mask requires seq_q == seq_k"
        );
        let nb = block_scores.shape[2];
        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        compute::gpu_copy(&self.ctx, &self.buffer, &out_buf, self.numel() as u32);
        compute::gpu_block_sparse_mask(
            &self.ctx,
            &out_buf,
            &block_scores.buffer,
            compute::BlockSparseDims {
                bh: bh as u32,
                seq: seq as u32,
                nb: nb as u32,
                block_size: block_size as u32,
                top_k: top_k as u32,
            },
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };
        if autograd::is_recording() {
            autograd::record(autograd::TapeEntry {
                op: Op::Reshape, // passthrough: gradient flows through unchanged
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone()],
                cached: None,
            });
        }
        out
    }

    /// Fused RMSNorm + Matmul: computes rms_norm(self, weight, eps) @ b in 2 dispatches
    /// instead of 3 (norm + matmul). Eliminates the intermediate normalized buffer.
    /// self: `[M, K]`, weight: `[K]`, b: `[K, N]` → output: `[M, N]`
    pub fn fused_norm_matmul(&self, weight: &Tensor, b: &Tensor, eps: f32) -> Tensor {
        assert_eq!(self.shape.len(), 2);
        let m = self.shape[0];
        let k = self.shape[1];
        let n = b.shape[1];
        assert_eq!(b.shape[0], k);
        assert_eq!(weight.shape[0], k);

        let out_buf = self.ctx.alloc_buffer(m * n * 4);
        compute::gpu_fused_norm_matmul(
            &self.ctx,
            &self.buffer,
            &weight.buffer,
            &b.buffer,
            &out_buf,
            compute::NormMatmulDims {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                eps,
            },
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: vec![m, n],
            requires_grad: self.requires_grad || b.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        // For backward: we need the original input (for norm backward) and b (for matmul backward).
        // Record as a standard Matmul op — the norm is absorbed into the computation.
        // The backward will compute gradients as if the normalized input was the matmul input.
        // This is an approximation — the true backward needs the norm Jacobian — but for
        // inference and forward-only mode, it's exact. For training backward, use the
        // separate norm + matmul path (which we keep as the default).
        if self.requires_grad || b.requires_grad || autograd::is_recording() {
            // Record norm + matmul as two ops for correct backward
            // The fused kernel only saves forward compute — backward still needs both ops
            // For now, record as a Matmul with the original input (backward will be approximate)
            autograd::record(TapeEntry {
                op: Op::Matmul,
                inputs: vec![self.id, b.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), b.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), b.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// ReLU activation: output = max(input, 0). Tape-tracked for gradient flow.
    pub fn relu(&self) -> Tensor {
        let size = self.numel();
        let out_buf = self.ctx.alloc_buffer(size * 4);
        compute::gpu_relu(&self.ctx, &self.buffer, &out_buf, size as u32);

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Relu,
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }
        out
    }

    /// Elementwise exp. Backward: d/dx exp(x) = exp(x) = output, so grad_input = grad_output * output.
    /// Used by SSM/RWKV selective-decay gates. Input is clamped to ≤80 in-kernel for overflow safety.
    pub fn exp(&self) -> Tensor {
        let size = self.numel();
        let out_buf = self.ctx.alloc_buffer(size * 4);
        compute::gpu_exp(&self.ctx, &self.buffer, &out_buf, size as u32);

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Exp,
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: None, // backward reads output_buffer (= exp(x))
            });
        }
        out
    }

    /// Elementwise natural log: `log(max(x, smallest_normal))`. Forward-only (gate weights are
    /// loaded constants for the strict Qwen3.5 path; add a backward entry if training needs it).
    pub fn log(&self) -> Tensor {
        let size = self.numel();
        let out_buf = self.ctx.alloc_buffer(size * 4);
        compute::gpu_log(&self.ctx, &self.buffer, &out_buf, size as u32);
        Tensor {
            id: autograd::next_id(),
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        }
    }

    /// Elementwise softplus: `log(1 + exp(x))`, numerically stable. Forward-only (see `log`).
    /// Used by Qwen3.5's gate: `g = -exp(A_log) * softplus(a + dt_bias)`.
    pub fn softplus(&self) -> Tensor {
        let size = self.numel();
        let out_buf = self.ctx.alloc_buffer(size * 4);
        compute::gpu_softplus(&self.ctx, &self.buffer, &out_buf, size as u32);
        Tensor {
            id: autograd::next_id(),
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        }
    }

    /// RMSNorm-Gated: `rms_norm(x, weight, eps) * silu(z)` per row — the Qwen3.5
    /// `linear_attn.norm` op. `self` is x `[rows, cols]`, `gate` is z `[rows, cols]`,
    /// `weight` is the per-feature scale `[cols]`. Forward-only (gate z is a loaded constant).
    pub fn rms_norm_gated(&self, gate: &Tensor, weight: &Tensor, eps: f32) -> Tensor {
        let rows = self.shape[0];
        let cols = self.shape[1];
        let out_buf = self.ctx.alloc_buffer(rows * cols * 4);
        compute::gpu_rms_norm_gated(
            &self.ctx,
            &self.buffer,
            &gate.buffer,
            &compute::NormConfig {
                weight: &weight.buffer,
                eps,
            },
            &out_buf,
            rows as u32,
            cols as u32,
        );
        Tensor {
            id: autograd::next_id(),
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        }
    }

    /// Broadcast a 1-D `[cols]` vector to `[rows, cols]` (each row a copy). A direct-copy kernel,
    /// cheaper than the `ones[rows,1] @ vec[1,cols]` outer-product matmul it replaces. Backward
    /// sums the gradient over rows (column-sum). `self` must be 1-D.
    pub fn broadcast_rows(&self, rows: usize) -> Tensor {
        let cols = self.numel();
        let out_buf = self.ctx.alloc_buffer(rows * cols * 4);
        compute::gpu_broadcast_rows(&self.ctx, &self.buffer, &out_buf, rows as u32, cols as u32);

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: vec![rows, cols],
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };
        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::BroadcastRows { rows, cols },
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }
        out
    }

    /// Causal mask with sliding window: mask future AND positions beyond window distance.
    pub fn causal_mask_window(&self, offset: u32, window: u32) -> Tensor {
        assert_eq!(self.shape.len(), 3);
        let batch_heads = self.shape[0];
        let seq_q = self.shape[1];
        let seq_k = self.shape[2];

        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        compute::gpu_copy(&self.ctx, &self.buffer, &out_buf, self.numel() as u32);
        compute::gpu_causal_mask_window(
            &self.ctx,
            &out_buf,
            batch_heads as u32,
            seq_q as u32,
            seq_k as u32,
            offset,
            window,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if autograd::is_recording() {
            autograd::record(autograd::TapeEntry {
                op: Op::Reshape,
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone()],
                cached: None,
            });
        }
        out
    }

    /// Fused scale + causal mask + softmax in one kernel.
    /// self shape: [batch_heads, seq_q, seq_k] (raw attention scores)
    /// Returns softmax(self * scale, causal_masked).
    pub fn scaled_causal_softmax(&self, scale: f32, kv_offset: u32) -> Tensor {
        assert_eq!(
            self.shape.len(),
            3,
            "scaled_causal_softmax needs 3D [batch_heads, seq_q, seq_k]"
        );
        let batch_heads = self.shape[0];
        let seq_q = self.shape[1];
        let seq_k = self.shape[2];
        let total_rows = batch_heads * seq_q;

        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        compute::gpu_scaled_causal_softmax(
            &self.ctx,
            &self.buffer,
            &out_buf,
            compute::SoftmaxDims {
                total_rows: total_rows as u32,
                seq_q: seq_q as u32,
                seq_k: seq_k as u32,
                scale,
                kv_offset,
            },
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf.clone(),
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::ScaledCausalSoftmax { scale },
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: Some(out_buf),
            });
        }

        out
    }

    /// Column-wise slice: extract columns [col_offset..col_offset+dst_cols) from [rows, src_cols].
    /// Returns [rows, dst_cols]. Tape-tracked for gradient flow.
    pub fn slice_cols(&self, col_offset: usize, dst_cols: usize) -> Tensor {
        assert_eq!(
            self.shape.len(),
            2,
            "slice_cols needs 2D, got {:?}",
            self.shape
        );
        let rows = self.shape[0];
        let src_cols = self.shape[1];
        assert!(col_offset + dst_cols <= src_cols);

        let out_buf = self.ctx.alloc_buffer(rows * dst_cols * 4);
        compute::gpu_slice_cols(
            &self.ctx,
            &self.buffer,
            &out_buf,
            rows as u32,
            src_cols as u32,
            dst_cols as u32,
            col_offset as u32,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: vec![rows, dst_cols],
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::SliceCols {
                    rows,
                    src_cols,
                    dst_cols,
                    col_offset,
                },
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Slice a contiguous region from the flat buffer. Tape-tracked for gradient flow.
    /// Returns a tensor with `length` elements starting at `offset` in the flat buffer.
    pub fn slice_flat(&self, offset: usize, length: usize, new_shape: Vec<usize>) -> Tensor {
        let source_size = self.numel();
        assert!(offset + length <= source_size, "slice out of bounds");
        assert_eq!(
            length,
            new_shape.iter().product::<usize>(),
            "shape doesn't match length"
        );

        // Copy the slice into a new buffer using GPU buffer copy — no CPU roundtrip
        let out_buf = self.ctx.alloc_buffer(length * 4);
        compute::gpu_buffer_copy(
            &self.ctx,
            &self.buffer,
            &out_buf,
            offset as u32,
            0,
            length as u32,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: new_shape,
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Slice {
                    offset,
                    length,
                    source_size,
                },
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Concatenate multiple tensors along flat dimension. Tape-tracked.
    pub fn concat_flat(tensors: &[&Tensor], new_shape: Vec<usize>) -> Tensor {
        let ctx = &tensors[0].ctx;
        let total: usize = tensors.iter().map(|t| t.numel()).sum();
        assert_eq!(
            total,
            new_shape.iter().product::<usize>(),
            "shape doesn't match total"
        );

        let mut part_sizes = Vec::with_capacity(tensors.len());
        let mut input_ids = Vec::with_capacity(tensors.len());
        let mut input_bufs = Vec::with_capacity(tensors.len());

        // Concatenate on GPU using buffer_copy — no CPU roundtrip
        let out_buf = ctx.alloc_buffer(total * 4);
        let mut offset = 0u32;
        for t in tensors {
            let n = t.numel();
            compute::gpu_buffer_copy(ctx, &t.buffer, &out_buf, 0, offset, n as u32);
            part_sizes.push(n);
            input_ids.push(t.id);
            input_bufs.push(t.buffer.clone());
            offset += n as u32;
        }
        let any_grad = tensors.iter().any(|t| t.requires_grad);
        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: new_shape,
            requires_grad: any_grad,
            ctx: Arc::clone(ctx),
        };

        if autograd::is_recording() {
            let shapes: Vec<Vec<usize>> = tensors
                .iter()
                .map(|t| t.shape.clone())
                .chain(std::iter::once(out.shape.clone()))
                .collect();
            autograd::record(TapeEntry {
                op: Op::ConcatParts { part_sizes },
                inputs: input_ids,
                output: out_id,
                input_buffers: input_bufs,
                output_buffer: out.buffer.clone(),
                shapes,
                cached: None,
            });
        }

        out
    }

    /// Batched matrix multiplication: self`[b]` @ other`[b]` for each batch element.
    /// self: [B, M, K], other: [B, K, N] → result: [B, M, N]
    /// Records a single Op::BatchedMatmul tape entry.
    pub fn batched_matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(
            self.shape.len(),
            3,
            "batched_matmul expects 3D tensors, got {:?}",
            self.shape
        );
        assert_eq!(
            other.shape.len(),
            3,
            "batched_matmul expects 3D tensors, got {:?}",
            other.shape
        );
        let batches = self.shape[0];
        let m = self.shape[1];
        let k = self.shape[2];
        assert_eq!(
            other.shape[0], batches,
            "batch dim mismatch: {} vs {}",
            batches, other.shape[0]
        );
        assert_eq!(
            other.shape[1], k,
            "inner dim mismatch: {} vs {}",
            k, other.shape[1]
        );
        let n = other.shape[2];

        let out_buf = self.ctx.alloc_buffer(batches * m * n * 4);

        // Batched matmul. NB: despite "FP32 inputs", the batched_matmul_tiled kernel casts both
        // operands to half in shared memory (like the dense matmul) — results are fp16-precision.
        let bd = compute::BatchedDims {
            batch: batches as u32,
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        if compute::simdgroup_matmul_enabled() {
            compute::gpu_batched_matmul_simdgroup(
                &self.ctx,
                &self.buffer,
                &other.buffer,
                &out_buf,
                bd,
            );
        } else {
            compute::gpu_batched_matmul(&self.ctx, &self.buffer, &other.buffer, &out_buf, bd);
        }

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: vec![batches, m, n],
            requires_grad: self.requires_grad || other.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || other.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::BatchedMatmul,
                inputs: vec![self.id, other.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Batched matrix multiply with B transposed: self`[b]` @ other`[b]`^T for each batch element.
    /// self: [B, M, K], other: [B, N, K] → result: [B, M, N]
    /// Records a single Op::BatchedMatmulTransB tape entry.
    pub fn batched_matmul_trans_b(&self, other: &Tensor) -> Tensor {
        assert_eq!(
            self.shape.len(),
            3,
            "batched_matmul_trans_b expects 3D tensors, got {:?}",
            self.shape
        );
        assert_eq!(
            other.shape.len(),
            3,
            "batched_matmul_trans_b expects 3D tensors, got {:?}",
            other.shape
        );
        let batches = self.shape[0];
        let m = self.shape[1];
        let k = self.shape[2];
        assert_eq!(
            other.shape[0], batches,
            "batch dim mismatch: {} vs {}",
            batches, other.shape[0]
        );
        assert_eq!(
            other.shape[2], k,
            "inner dim mismatch: {} vs {}",
            k, other.shape[2]
        );
        let n = other.shape[1];

        let out_buf = self.ctx.alloc_buffer(batches * m * n * 4);

        // Batched matmul trans_b. NB: the kernel casts both operands to half in shared memory —
        // results are fp16-precision, not fp32 (the "FP32 inputs" wording is misleading).
        let bd = compute::BatchedDims {
            batch: batches as u32,
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        if compute::simdgroup_matmul_enabled() {
            compute::gpu_batched_matmul_trans_b_simdgroup(
                &self.ctx,
                &self.buffer,
                &other.buffer,
                &out_buf,
                bd,
            );
        } else {
            compute::gpu_batched_matmul_trans_b(
                &self.ctx,
                &self.buffer,
                &other.buffer,
                &out_buf,
                bd,
            );
        }

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: vec![batches, m, n],
            requires_grad: self.requires_grad || other.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || other.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::BatchedMatmulTransB,
                inputs: vec![self.id, other.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Batched matrix multiply with A transposed: self`[b]`^T @ other`[b]` for each batch.
    /// self: [B, M, K], other: [B, M, N] → result: [B, K, N] (contracts the M dimension).
    /// This is the outer-product-sum `Σ_m self[b,m,:] ⊗ other[b,m,:]` — exactly the
    /// running-state update `Kᵀ V` used by linear-attention / SSM recurrences.
    /// Records a single Op::BatchedMatmulTransA tape entry.
    pub fn batched_matmul_trans_a(&self, other: &Tensor) -> Tensor {
        assert_eq!(
            self.shape.len(),
            3,
            "batched_matmul_trans_a expects 3D tensors, got {:?}",
            self.shape
        );
        assert_eq!(
            other.shape.len(),
            3,
            "batched_matmul_trans_a expects 3D tensors, got {:?}",
            other.shape
        );
        let batches = self.shape[0];
        let m = self.shape[1];
        let k = self.shape[2];
        assert_eq!(
            other.shape[0], batches,
            "batch dim mismatch: {} vs {}",
            batches, other.shape[0]
        );
        assert_eq!(
            other.shape[1], m,
            "contract dim mismatch: {} vs {}",
            m, other.shape[1]
        );
        let n = other.shape[2];

        let out_buf = self.ctx.alloc_buffer(batches * k * n * 4);

        compute::gpu_batched_matmul_trans_a(
            &self.ctx,
            &self.buffer,
            &other.buffer,
            &out_buf,
            compute::BatchedDims {
                batch: batches as u32,
                m: m as u32,
                n: n as u32,
                k: k as u32,
            },
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: vec![batches, k, n],
            requires_grad: self.requires_grad || other.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || other.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::BatchedMatmulTransA,
                inputs: vec![self.id, other.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone(), other.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), other.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Scale: self * scalar
    pub fn scale(&self, factor: f32) -> Tensor {
        // Fused out-of-place: dst = src * factor in 1 dispatch (was copy + scale = 2)
        let out_buf = self.ctx.alloc_buffer(self.numel() * 4);
        compute::gpu_scale_copy(
            &self.ctx,
            &self.buffer,
            &out_buf,
            self.numel() as u32,
            factor,
        );

        let out_id = autograd::next_id();
        let out = Tensor {
            id: out_id,
            buffer: out_buf,
            shape: self.shape.clone(),
            requires_grad: self.requires_grad,
            ctx: Arc::clone(&self.ctx),
        };

        if self.requires_grad || autograd::is_recording() {
            autograd::record(TapeEntry {
                op: Op::Scale { factor },
                inputs: vec![self.id],
                output: out_id,
                input_buffers: vec![self.buffer.clone()],
                output_buffer: out.buffer.clone(),
                shapes: vec![self.shape.clone(), out.shape.clone()],
                cached: None,
            });
        }

        out
    }

    /// Sum all elements into a scalar tensor [1]. Used by the KL-divergence loss.
    /// Forward-only (loss computation, not backprop target).
    pub fn sum_all(&self) -> Tensor {
        let _n = self.numel();
        // CPU reduction (simple, correct — only called once per loss computation, not in hot path).
        let data = self.to_vec();
        let total: f32 = data.iter().sum();
        Tensor::from_slice(&self.ctx, &[total], vec![1])
    }
}
