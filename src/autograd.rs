use crate::gpu::{MetalContext, compute};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Global tensor ID counter.
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

pub fn next_id() -> usize {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// A closure that re-runs a checkpointed forward pass to recover the sub-tape.
/// Takes the MetalContext and returns the sub-tape entries produced by the recomputed forward.
pub type RecomputeFn = Box<dyn Fn(&Arc<MetalContext>) -> Vec<TapeEntry>>;

/// Operations tracked by the tape.
#[derive(Debug, Clone)]
pub enum Op {
    Matmul,
    /// Matmul where B is detached: C = A @ B, grad flows to A only (not B).
    /// Used for ReLoRA base weights — frozen weights that participate in forward but not backward.
    MatmulDetachedB,
    MatmulTransB,
    Add,
    Mul,
    Softmax,
    RmsNorm {
        eps: f32,
    },
    Silu,
    Reshape,
    CrossEntropy,
    Embedding,
    Scale {
        factor: f32,
    },
    Transpose {
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        forward_dir: bool, // true = bsh→bhs, false = bhs→bsh
    },
    RoPE {
        seq_len: u32,
        head_dim: u32,
        offset: u32,
        theta: f32,
    },
    /// Fused transpose [batch*seq, n_heads*head_dim] → [batch*n_heads, seq, head_dim] + RoPE.
    /// Backward: inverse RoPE + inverse transpose in one dispatch.
    TransposeRoPE {
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        offset: u32,
        theta: f32,
        yarn_scale: f32,
        yarn_orig_max: f32,
    },
    Checkpoint {
        layer_idx: usize,
    },
    /// Slice a contiguous region from a flat buffer. offset and length in elements.
    Slice {
        offset: usize,
        length: usize,
        source_size: usize,
    },
    /// Concatenate multiple tensors along first dimension (used to reassemble heads).
    ConcatParts {
        part_sizes: Vec<usize>,
    },
    /// Batched matrix multiply: A`[b]` @ B`[b]` for each batch element.
    /// A: [B, M, K], B: [B, K, N] → C: [B, M, N]
    BatchedMatmul,
    /// Batched matrix multiply with B transposed: A`[b]` @ B`[b]`^T for each batch element.
    /// A: [B, M, K], B: [B, N, K] → C: [B, M, N]
    BatchedMatmulTransB,
    /// Batched matrix multiply with A transposed: A`[b]`^T @ B`[b]` for each batch element.
    /// A: [B, M, K], B: [B, M, N] → C: [B, K, N] (contracts M).
    /// dA = B @ dC^T (trans_b), dB = A @ dC (plain) — both existing batched kernels.
    BatchedMatmulTransA,
    /// Fused SiLU-gate: output = silu(gate) * up
    /// gate and up are the two inputs. Backward: d_gate = d_out * up * silu'(gate), d_up = d_out * silu(gate)
    SiluGate,
    /// Fused residual add + RMS norm: output = rms_norm(a + b, weight, eps)
    /// inputs: [a, b, weight], cached: (a+b) buffer for backward
    RmsNormResidual {
        eps: f32,
    },
    /// GQA KV head expansion: repeat each KV head group_size times.
    /// Backward: sum group_size gradient blocks back into each KV head.
    RepeatKv {
        n_kv_heads: usize,
        group_size: usize,
        seq_len: usize,
        head_dim: usize,
    },
    /// Per-row scaling: out`[r]``[c]` = input`[r]``[c]` * scales`[r]`
    ScaleRows {
        rows: usize,
        cols: usize,
    },
    /// Column slice: extract columns [col_offset..col_offset+dst_cols) from [rows, src_cols].
    /// Backward: scatter gradient columns back into a zero-filled [rows, src_cols] buffer.
    SliceCols {
        rows: usize,
        src_cols: usize,
        dst_cols: usize,
        col_offset: usize,
    },
    /// ReLU activation. Backward: grad * (input > 0).
    Relu,
    /// Elementwise exp. Backward: grad_input = grad_output * output (output = exp(input)).
    Exp,
    /// Broadcast a `[cols]` vector to `[rows, cols]`. Backward: grad_input = column-sum of grad_output
    /// (= ones`[1,rows]` @ grad_output).
    BroadcastRows {
        rows: usize,
        cols: usize,
    },
    /// Fused scale + causal mask + softmax. Backward: softmax_backward * scale.
    ScaledCausalSoftmax {
        scale: f32,
    },
    /// Flash Attention: fused Q@K^T → mask → softmax → @V
    /// inputs: [Q, K, V], output: O, cached: O (for backward D computation)
    FlashAttention {
        batch_heads: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
        kv_offset: u32,
    },
    /// Block gather for subquadratic block-sparse attention: gather selected source K/V blocks
    /// into a compact `[bh*nb, k_sel*block, hd]` buffer. inputs: `[src]`, cached: sel buffer (the
    /// fixed routing permutation, computed non-differentiably). Backward is a scatter-add
    /// (transpose of the gather): dSrc[bh, sel*block+w, hd] += dOut, accumulated atomically.
    GatherBlocks {
        bh: u32,
        nb: u32,
        seq: u32,
        hd: u32,
        block: u32,
        k_sel: u32,
    },
}

/// A single entry on the autodiff tape.
/// Uses fixed-size arrays to avoid heap allocation per entry (~60 entries per step).
/// Max 4 shapes, each max 4 dims. Max 3 inputs/input_buffers.
pub struct TapeEntry {
    pub op: Op,
    pub inputs: Vec<usize>, // TensorIds of inputs (1-3 typical)
    pub output: usize,      // TensorId of output
    pub input_buffers: Vec<crate::gpu::Buf>,
    pub output_buffer: crate::gpu::Buf,
    pub shapes: Vec<Vec<usize>>, // Still Vec for now — SmallVec needs a dep, fixed arrays need refactoring all callers
    pub cached: Option<crate::gpu::Buf>,
}

thread_local! {
    static TAPE: RefCell<Vec<TapeEntry>> = const { RefCell::new(Vec::new()) };
    static GRADS: RefCell<HashMap<usize, crate::gpu::Buf>> = RefCell::new(HashMap::new());
    static NO_GRAD: RefCell<bool> = const { RefCell::new(false) };
    static RECOMPUTE_REGISTRY: RefCell<HashMap<usize, RecomputeFn>> = RefCell::new(HashMap::new());
}

/// Check if we're currently recording ops.
pub fn is_recording() -> bool {
    NO_GRAD.with(|ng| !*ng.borrow())
}

/// Return diagnostic info about the current tape: (num_ops, total_output_bytes).
/// Reads output_buffer size from each tape entry to compute total activation memory.
pub fn tape_stats() -> (usize, usize) {
    TAPE.with(|tape| {
        let tape = tape.borrow();
        let num_ops = tape.len();
        let total_bytes: usize = tape
            .iter()
            .map(|entry| crate::gpu::buf_len_bytes(&entry.output_buffer))
            .sum();
        (num_ops, total_bytes)
    })
}

/// Record an operation on the tape.
pub fn record(entry: TapeEntry) {
    if is_recording() {
        TAPE.with(|tape| tape.borrow_mut().push(entry));
    }
}

fn cross_entropy_temp_input(entry: &TapeEntry, idx: usize) -> bool {
    matches!(entry.op, Op::CrossEntropy) && entry.inputs.len() == 2 && idx == 2
}

fn cross_entropy_weight_grad(entry: &TapeEntry) -> Option<&crate::gpu::Buf> {
    if matches!(entry.op, Op::CrossEntropy) && entry.inputs.len() == 2 {
        entry.input_buffers.get(2)
    } else {
        None
    }
}

/// Clear the tape and all stored gradients.
pub fn clear_tape() {
    TAPE.with(|tape| {
        // take() swaps in an empty Vec — avoids drain().collect() intermediate allocation
        let entries = std::mem::take(&mut *tape.borrow_mut());
        // Recycle output/cached buffers post-flush. A *view* op (reshape, etc.) sets its output_buffer
        // to one of its OWN input buffers; that shared address must never be pooled — a live source
        // tensor / parameter / the caller still holds it → next allocation overwrites live data: the
        // forward-after-clear_tape corruption behind recompute-checkpointing drift. But a *fresh*
        // activation output that merely flows into a later op as that op's input IS safe to pool once
        // the whole (already-flushed) tape is dropped — and it is the bulk of per-step allocations
        // (the old whole-tape input-union guard skipped these too → ~4% pool reuse). Parameters are
        // never an op's output_buffer, so the output loop can never pool a weight. So: protect only
        // self-aliased (view) output addrs; pool every other output. `cached` (softmax probs, reduction
        // sums — never a param) keeps the conservative whole-tape-input guard.
        let alias_addrs: std::collections::HashSet<usize> = entries
            .iter()
            .filter_map(|e| {
                let out = crate::gpu::buf_addr(&e.output_buffer);
                e.input_buffers
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| !cross_entropy_temp_input(e, *idx))
                    .any(|(_, b)| crate::gpu::buf_addr(b) == out)
                    .then_some(out)
            })
            .collect();
        let input_addrs: std::collections::HashSet<usize> = entries
            .iter()
            .flat_map(|e| {
                e.input_buffers
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| !cross_entropy_temp_input(e, *idx))
                    .map(|(_, b)| b)
            })
            .map(crate::gpu::buf_addr)
            .collect();
        let mut recycled = std::collections::HashSet::new();
        for entry in entries {
            if let Some(weight_grad) = cross_entropy_weight_grad(&entry) {
                let grad_addr = crate::gpu::buf_addr(weight_grad);
                if !input_addrs.contains(&grad_addr) && recycled.insert(grad_addr) {
                    MetalContext::recycle_buffer(weight_grad.clone());
                }
            }
            let out_addr = crate::gpu::buf_addr(&entry.output_buffer);
            if !alias_addrs.contains(&out_addr) && recycled.insert(out_addr) {
                MetalContext::recycle_buffer(entry.output_buffer);
            }
            if let Some(cached) = entry.cached {
                let c_addr = crate::gpu::buf_addr(&cached);
                if !input_addrs.contains(&c_addr) && recycled.insert(c_addr) {
                    MetalContext::recycle_buffer(cached);
                }
            }
        }
    });
    GRADS.with(|grads| grads.borrow_mut().clear());
}

/// Clear the tape entries (freeing activations) but preserve accumulated gradients.
/// Used in gradient accumulation: after each micro-step's backward pass we free the tape
/// to reclaim activation memory, but keep gradients so the next micro-step accumulates on top.
pub fn clear_tape_keep_grads() {
    // Collect gradient buffer contents() pointers so we don't recycle shared buffers.
    // A buffer in GRADS that's also in the tape (output_buffer/cached) must NOT be recycled,
    // or the next micro-step's forward pass would overwrite the gradient via pool reuse.
    let grad_ptrs: std::collections::HashSet<usize> =
        GRADS.with(|grads| grads.borrow().values().map(crate::gpu::buf_addr).collect());

    TAPE.with(|tape| {
        // take() swaps in an empty Vec — avoids drain().collect() intermediate allocation
        let entries = std::mem::take(&mut *tape.borrow_mut());
        // Any buffer used as an INPUT (a model parameter, the forward's input, or a view that
        // shares its source's buffer) is still live and must NOT be recycled — pooling it lets the
        // next micro-step's forward overwrite live data (silent stale-read corruption). Combined
        // with grad buffers and checkpoint outputs, and deduped so a shared buffer is pooled once.
        let input_addrs: std::collections::HashSet<usize> = entries
            .iter()
            .flat_map(|e| {
                e.input_buffers
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| !cross_entropy_temp_input(e, *idx))
                    .map(|(_, b)| b)
            })
            .map(crate::gpu::buf_addr)
            .collect();
        let mut recycled = std::collections::HashSet::new();
        let protected = |addr: usize| grad_ptrs.contains(&addr) || input_addrs.contains(&addr);
        for entry in entries {
            // Never recycle Checkpoint output buffers — they're input buffers for the next layer's
            // recompute closure. Recycling them causes the recompute to read garbage data.
            let is_checkpoint = matches!(entry.op, Op::Checkpoint { .. });

            if let Some(weight_grad) = cross_entropy_weight_grad(&entry) {
                let grad_ptr = crate::gpu::buf_addr(weight_grad);
                if !protected(grad_ptr) && recycled.insert(grad_ptr) {
                    MetalContext::recycle_buffer(weight_grad.clone());
                }
            }
            let out_ptr = crate::gpu::buf_addr(&entry.output_buffer);
            if !is_checkpoint && !protected(out_ptr) && recycled.insert(out_ptr) {
                MetalContext::recycle_buffer(entry.output_buffer);
            }
            if let Some(cached) = entry.cached {
                let cached_ptr = crate::gpu::buf_addr(&cached);
                if !protected(cached_ptr) && recycled.insert(cached_ptr) {
                    MetalContext::recycle_buffer(cached);
                }
            }
        }
    });
}

/// Zero all stored gradient buffers (drop without recycling).
/// Safe to call even if optimizer is still running async on GPU.
/// Test-only: production code uses `zero_grads_recycle` (returns buffers to the pool).
#[cfg(test)]
pub fn zero_grads() {
    GRADS.with(|grads| grads.borrow_mut().clear());
}

/// Zero all stored gradient buffers and recycle them to the buffer pool.
/// ONLY call after the optimizer's GPU work is complete (sync flush),
/// otherwise recycled buffers get reused while optimizer is still reading.
/// Store a gradient for testing purposes (bypasses normal backward flow).
#[cfg(test)]
pub fn accumulate_grad_for_test(
    ctx: &Arc<MetalContext>,
    tensor_id: usize,
    grad: &crate::gpu::Buf,
    size: usize,
) {
    accumulate_grad(ctx, tensor_id, grad.clone(), size);
}

pub fn zero_grads_recycle() {
    GRADS.with(|grads| {
        let mut g = grads.borrow_mut();
        for (_id, buf) in g.drain() {
            MetalContext::recycle_buffer(buf);
        }
    });
}

/// Scale all stored gradient buffers by a constant factor.
/// Used in gradient accumulation to average gradients: scale by 1/grad_accum_steps.
pub fn scale_grads(ctx: &Arc<MetalContext>, factor: f32) {
    GRADS.with(|grads| {
        let grads = grads.borrow();
        for (_id, grad_buf) in grads.iter() {
            let size = crate::gpu::buf_len_bytes(grad_buf) / 4; // f32 = 4 bytes
            compute::gpu_scale(ctx, grad_buf, size as u32, factor);
        }
    });
}

/// Clear all registered recompute functions. Call alongside `clear_tape()`.
pub fn clear_recompute_registry() {
    RECOMPUTE_REGISTRY.with(|reg| reg.borrow_mut().clear());
}

/// Register a recompute closure for a given layer index.
/// During backward, the `Op::Checkpoint` arm looks this up to re-run the forward.
pub fn register_recompute(layer_idx: usize, f: RecomputeFn) {
    RECOMPUTE_REGISTRY.with(|reg| {
        reg.borrow_mut().insert(layer_idx, f);
    });
}

/// Run a closure while temporarily capturing tape entries onto a fresh sub-tape.
/// The main tape is swapped out, the closure runs (recording onto the empty tape),
/// and the captured sub-tape entries are returned. The main tape is then restored.
/// The caller decides what to do with the sub-tape — it is NOT kept on the main tape.
pub fn checkpoint_forward<F, R>(f: F) -> (R, Vec<TapeEntry>)
where
    F: FnOnce() -> R,
{
    // Swap the main tape with an empty one
    let main_tape = TAPE.with(|tape| {
        let mut t = tape.borrow_mut();
        std::mem::take(&mut *t)
    });

    // Run the closure — all record() calls go to the now-empty TAPE
    let result = f();

    // Extract the sub-tape (everything the closure recorded)
    let sub_tape = TAPE.with(|tape| {
        let mut t = tape.borrow_mut();
        std::mem::take(&mut *t)
    });

    // Restore the main tape
    TAPE.with(|tape| {
        *tape.borrow_mut() = main_tape;
    });

    (result, sub_tape)
}

/// RAII guard that restores NO_GRAD state on drop (panic-safe).
struct NoGradGuard {
    prev: bool,
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        NO_GRAD.with(|ng| *ng.borrow_mut() = self.prev);
    }
}

/// Execute a closure with gradient computation disabled.
/// Panic-safe: restores recording state even if the closure panics.
pub fn no_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let prev = NO_GRAD.with(|ng| {
        let prev = *ng.borrow();
        *ng.borrow_mut() = true;
        prev
    });
    let _guard = NoGradGuard { prev };
    f()
}

/// Get the gradient buffer for a tensor ID.
pub fn get_grad(tensor_id: usize) -> Option<crate::gpu::Buf> {
    GRADS.with(|grads| grads.borrow().get(&tensor_id).cloned())
}

/// Store a gradient buffer for a tensor ID, accumulating if one already exists.
/// On first insert, uses the buffer directly (refcount clone — zero cost).
/// Callers that pass the SAME buffer to multiple accumulate_grad calls
/// (backward_add, backward_add_rms_norm) MUST use accumulate_grad_shared instead.
/// Accumulate gradient for a tensor. Takes ownership to enable recycling.
/// On first accumulation: moves buffer into GRADS (no copy).
/// On subsequent: adds to existing gradient and recycles the new buffer.
fn accumulate_grad(ctx: &Arc<MetalContext>, tensor_id: usize, grad: crate::gpu::Buf, size: usize) {
    GRADS.with(|grads| {
        let mut grads = grads.borrow_mut();
        if let Some(existing) = grads.get(&tensor_id) {
            compute::gpu_add_inplace(ctx, existing, &grad, size as u32);
            // Recycle the consumed gradient buffer back to the pool
            MetalContext::recycle_buffer(grad);
        } else {
            grads.insert(tensor_id, grad);
        }
    });
}

/// Like accumulate_grad but copies the buffer on first insert.
/// Use this ONLY when the same grad buffer is passed to multiple tensor IDs
/// (e.g. backward_add passes out_grad to both inputs).
fn accumulate_grad_shared(
    ctx: &Arc<MetalContext>,
    tensor_id: usize,
    grad: &crate::gpu::Buf,
    size: usize,
) {
    GRADS.with(|grads| {
        let mut grads = grads.borrow_mut();
        if let Some(existing) = grads.get(&tensor_id) {
            compute::gpu_add_inplace(ctx, existing, grad, size as u32);
        } else {
            let owned = ctx.alloc_buffer(size * 4);
            compute::gpu_copy(ctx, grad, &owned, size as u32);
            grads.insert(tensor_id, owned);
        }
    });
}

/// Run backward pass from a loss tensor. Scalar losses get a single 1.0 seed; tensor outputs are
/// treated as `sum(output)` and receive an all-ones gradient with the same element count.
pub fn backward(ctx: &Arc<MetalContext>, loss_id: usize) {
    // Take ownership of the tape so it's not borrowed during backward.
    // This is critical for gradient checkpointing: backward_checkpoint calls
    // checkpoint_forward which needs to borrow TAPE. If we held a borrow here,
    // that would panic with "RefCell already borrowed".
    let tape = TAPE.with(|tape| std::mem::take(&mut *tape.borrow_mut()));

    let seed_size = tape
        .iter()
        .rev()
        .find(|entry| entry.output == loss_id)
        .map(|entry| crate::gpu::buf_len_bytes(&entry.output_buffer) / 4)
        .unwrap_or(1)
        .max(1);
    let ones = ctx.alloc_buffer(seed_size * 4);
    compute::gpu_fill(ctx, &ones, seed_size as u32, 1.0);
    GRADS.with(|grads| grads.borrow_mut().insert(loss_id, ones));

    {
        // Walk tape in reverse
        for entry in tape.iter().rev() {
            let out_grad = GRADS.with(|grads| grads.borrow().get(&entry.output).cloned());
            let out_grad = match out_grad {
                Some(g) => g,
                None => continue, // No gradient flows to this op
            };
            dispatch_backward_op(ctx, entry, &out_grad);
        }
    }
    // Restore the tape (in case anything needs it later, though typically clear_tape is called)
    TAPE.with(|t| *t.borrow_mut() = tape);
}

/// Dispatch backward computation for a single tape entry.
/// Shared by both the main backward pass and gradient-checkpointing sub-tape backward.
fn dispatch_backward_op(ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    match &entry.op {
        Op::Matmul => backward_matmul(ctx, entry, out_grad),
        Op::MatmulDetachedB => backward_matmul_detached_b(ctx, entry, out_grad),
        Op::MatmulTransB => backward_matmul_trans_b(ctx, entry, out_grad),
        Op::Add => backward_add(ctx, entry, out_grad),
        Op::Mul => backward_mul(ctx, entry, out_grad),
        Op::Relu => {
            let size: usize = entry.shapes[0].iter().product();
            let grad_input = ctx.alloc_buffer(size * 4);
            compute::gpu_relu_backward(
                ctx,
                &entry.input_buffers[0],
                out_grad,
                &grad_input,
                size as u32,
            );
            accumulate_grad(ctx, entry.inputs[0], grad_input, size);
        }
        Op::Exp => {
            // d/dx exp(x) = exp(x) = output;  grad_input = grad_output * output
            let size: usize = entry.shapes[0].iter().product();
            let grad_input = ctx.alloc_buffer(size * 4);
            compute::gpu_mul(
                ctx,
                out_grad,
                &entry.output_buffer,
                &grad_input,
                size as u32,
            );
            accumulate_grad(ctx, entry.inputs[0], grad_input, size);
        }
        Op::BroadcastRows { rows, cols } => {
            // grad_input[1,cols] = ones[1,rows] @ grad_output[rows,cols]  (column-sum over rows)
            let ones = ctx.alloc_buffer(*rows * 4);
            compute::gpu_fill(ctx, &ones, *rows as u32, 1.0);
            let grad_input = ctx.alloc_buffer(*cols * 4);
            compute::gpu_matmul(
                ctx,
                &ones,
                out_grad,
                &grad_input,
                1,
                *cols as u32,
                *rows as u32,
            );
            accumulate_grad(ctx, entry.inputs[0], grad_input, *cols);
        }
        Op::Softmax => backward_softmax(ctx, entry, out_grad),
        Op::ScaledCausalSoftmax { scale } => {
            backward_scaled_causal_softmax(ctx, entry, out_grad, *scale)
        }
        Op::SliceCols {
            rows,
            src_cols,
            dst_cols,
            col_offset,
        } => {
            backward_slice_cols(
                ctx,
                entry,
                out_grad,
                *rows,
                *src_cols,
                *dst_cols,
                *col_offset,
            );
        }
        Op::RmsNorm { eps } => backward_rms_norm(ctx, entry, out_grad, *eps),
        Op::RmsNormResidual { eps } => backward_rms_norm_residual(ctx, entry, out_grad, *eps),
        Op::RepeatKv {
            n_kv_heads,
            group_size,
            seq_len,
            head_dim,
        } => {
            backward_repeat_kv(
                ctx,
                entry,
                out_grad,
                *n_kv_heads,
                *group_size,
                *seq_len,
                *head_dim,
            );
        }
        Op::ScaleRows { rows, cols } => backward_scale_rows(ctx, entry, out_grad, *rows, *cols),
        Op::FlashAttention {
            batch_heads,
            seq_q,
            seq_k,
            head_dim,
            kv_offset,
        } => {
            backward_flash_attention(
                ctx,
                entry,
                out_grad,
                compute::FlashDims {
                    batch_heads: *batch_heads as u32,
                    seq_q: *seq_q as u32,
                    seq_k: *seq_k as u32,
                    head_dim: *head_dim as u32,
                    kv_offset: *kv_offset,
                },
            );
        }
        Op::Silu => backward_silu(ctx, entry, out_grad),
        Op::SiluGate => backward_silu_gate(ctx, entry, out_grad),
        Op::Reshape => backward_reshape(ctx, entry, out_grad),
        Op::CrossEntropy => {
            if let Some(grad_logits) = &entry.cached {
                let size: usize = entry.shapes[0].iter().product();
                let upstream = MetalContext::read_buffer(out_grad, 1)[0];
                let scale_cached_grad = |grad: &crate::gpu::Buf, size: usize| {
                    if upstream == 1.0 {
                        grad.clone()
                    } else {
                        let scaled = ctx.alloc_buffer(size * 4);
                        compute::gpu_copy(ctx, grad, &scaled, size as u32);
                        compute::gpu_scale(ctx, &scaled, size as u32, upstream);
                        scaled
                    }
                };
                accumulate_grad(
                    ctx,
                    entry.inputs[0],
                    scale_cached_grad(grad_logits, size),
                    size,
                );
                if entry.inputs.len() == 2 {
                    let weight_size: usize = entry.shapes[1].iter().product();
                    let grad_weight = entry
                        .input_buffers
                        .get(2)
                        .expect("fused cross-entropy backward needs tied-weight gradient")
                        .clone();
                    accumulate_grad(
                        ctx,
                        entry.inputs[1],
                        scale_cached_grad(&grad_weight, weight_size),
                        weight_size,
                    );
                }
            }
        }
        Op::Embedding => backward_embedding(ctx, entry, out_grad),
        Op::Scale { factor } => backward_scale(ctx, entry, out_grad, *factor),
        Op::Transpose {
            batch,
            seq_len,
            n_heads,
            head_dim,
            forward_dir,
        } => {
            backward_transpose(
                ctx,
                entry,
                out_grad,
                &TransposeParams {
                    batch: *batch,
                    seq_len: *seq_len,
                    n_heads: *n_heads,
                    head_dim: *head_dim,
                    forward_dir: *forward_dir,
                },
            );
        }
        Op::Checkpoint { layer_idx } => backward_checkpoint(ctx, entry, out_grad, *layer_idx),
        Op::Slice {
            offset,
            length,
            source_size,
        } => {
            backward_slice(ctx, entry, out_grad, *offset, *length, *source_size);
        }
        Op::ConcatParts { part_sizes } => backward_concat_parts(ctx, entry, out_grad, part_sizes),
        Op::GatherBlocks {
            bh,
            nb,
            seq,
            hd,
            block,
            k_sel,
        } => backward_gather_blocks(
            ctx,
            entry,
            out_grad,
            compute::GatherDims {
                bh: *bh,
                nb: *nb,
                seq: *seq,
                hd: *hd,
                block: *block,
                k_sel: *k_sel,
            },
        ),
        Op::BatchedMatmul => backward_batched_matmul(ctx, entry, out_grad),
        Op::BatchedMatmulTransB => backward_batched_matmul_trans_b(ctx, entry, out_grad),
        Op::BatchedMatmulTransA => backward_batched_matmul_trans_a(ctx, entry, out_grad),
        Op::RoPE {
            seq_len,
            head_dim,
            offset,
            theta,
        } => {
            backward_rope(ctx, entry, out_grad, *seq_len, *head_dim, *offset, *theta);
        }
        Op::TransposeRoPE {
            batch,
            seq_len,
            n_heads,
            head_dim,
            offset,
            theta,
            yarn_scale,
            yarn_orig_max,
        } => {
            backward_transpose_rope(
                ctx,
                entry,
                out_grad,
                compute::TrRopeDims {
                    batch: *batch as u32,
                    seq: *seq_len as u32,
                    n_heads: *n_heads as u32,
                    head_dim: *head_dim as u32,
                    offset: *offset,
                    theta: *theta,
                    yarn_scale: *yarn_scale,
                    yarn_orig_max: *yarn_orig_max,
                },
            );
        }
    }
}

/// Cast a float buffer to half. Used for FP16 matmul backward (large matrices)
/// and API diagnostics. The standard FP32 matmul kernels cast internally in shared
/// memory, making this redundant for most backward passes.
pub fn cast_buf_f16(
    ctx: &Arc<MetalContext>,
    buf: &crate::gpu::Buf,
    num_elements: usize,
) -> crate::gpu::Buf {
    let f16_buf = ctx.alloc_buffer(num_elements * 2);
    compute::gpu_cast_f32_to_f16(ctx, buf, &f16_buf, num_elements as u32);
    f16_buf
}

fn backward_matmul(ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    // C = A @ B → dA = dC @ B^T, dB = A^T @ dC
    let a_shape = &entry.shapes[0];
    let b_shape = &entry.shapes[1];
    let rank_a = a_shape.len();
    let rank_b = b_shape.len();

    let m = a_shape[rank_a - 2];
    let k = a_shape[rank_a - 1];
    let n = b_shape[rank_b - 1];
    let batch_a: usize = a_shape[..rank_a - 2].iter().product();
    let batch_b: usize = b_shape[..rank_b - 2].iter().product();

    // Rank-3+ forward (and the batch-broadcast case) needs a batched backward. The
    // forward expands a batch-1 operand to the full batch, so the gradient for that
    // operand is the sum over the batch axis (PyTorch's broadcast reduction).
    if batch_a > 1 || batch_b > 1 {
        let batch = batch_a.max(batch_b);
        assert!(
            batch_a == 1 || batch_b == 1 || batch_a == batch_b,
            "backward_matmul: incompatible batch dims {:?} vs {:?}",
            a_shape,
            b_shape
        );

        // The batched kernels read every operand with a [batch, rows, cols] stride, so a
        // batch-1 operand (2-D, or [1, ...]) must be materialised to the full batch.
        let a_full = if batch_a == 1 {
            let expanded = ctx.alloc_buffer(batch * m * k * 4);
            for i in 0..batch {
                compute::gpu_buffer_copy(
                    ctx,
                    &entry.input_buffers[0],
                    &expanded,
                    0,
                    (i * m * k) as u32,
                    (m * k) as u32,
                );
            }
            expanded
        } else {
            entry.input_buffers[0].clone()
        };
        let b_full = if batch_b == 1 {
            let expanded = ctx.alloc_buffer(batch * k * n * 4);
            for i in 0..batch {
                compute::gpu_buffer_copy(
                    ctx,
                    &entry.input_buffers[1],
                    &expanded,
                    0,
                    (i * k * n) as u32,
                    (k * n) as u32,
                );
            }
            expanded
        } else {
            entry.input_buffers[1].clone()
        };

        // dA[b] = dC[b] @ B[b]^T : [B,M,N] @ [B,N,K] = [B,M,K]
        let da_total = ctx.alloc_buffer(batch * m * k * 4);
        compute::gpu_batched_matmul_trans_b(
            ctx,
            out_grad,
            &b_full,
            &da_total,
            compute::BatchedDims {
                batch: batch as u32,
                m: m as u32,
                n: k as u32,
                k: n as u32,
            },
        );

        // dB[b] = A[b]^T @ dC[b] : [B,K,M] @ [B,M,N] = [B,K,N]
        let db_total = ctx.alloc_buffer(batch * k * n * 4);
        compute::gpu_batched_matmul_trans_a(
            ctx,
            &a_full,
            out_grad,
            &db_total,
            compute::BatchedDims {
                batch: batch as u32,
                m: m as u32,
                n: n as u32,
                k: k as u32,
            },
        );

        // Reduce over the batch axis for a broadcast operand, keep it for a batched one.
        let da = if batch_a == 1 {
            sum_over_batch(ctx, &da_total, batch, m * k)
        } else {
            da_total
        };
        let db = if batch_b == 1 {
            sum_over_batch(ctx, &db_total, batch, k * n)
        } else {
            db_total
        };
        accumulate_grad(ctx, entry.inputs[0], da, m * k * batch_a);
        accumulate_grad(ctx, entry.inputs[1], db, k * n * batch_b);
        return;
    }

    // FP32 backward: the standard matmul kernels already cast float→half internally
    // in shared memory tile loading. Separate FP16 pre-cast is redundant — it casts
    // data to half, writes to buffer, then the matmul reads it back and casts again.
    // Skipping the pre-cast eliminates 3 GPU dispatches + 3 buffer allocations per op.
    // dA = dC @ B^T : [M, N] @ [N, K] = [M, K]
    let da_buf = ctx.alloc_buffer(m * k * 4);
    compute::gpu_matmul_trans_b(
        ctx,
        out_grad,
        &entry.input_buffers[1],
        &da_buf,
        m as u32,
        k as u32,
        n as u32,
    );
    accumulate_grad(ctx, entry.inputs[0], da_buf, m * k);

    // dB = A^T @ dC : [K, M] @ [M, N] = [K, N]
    let db_buf = ctx.alloc_buffer(k * n * 4);
    compute::gpu_matmul_trans_a(
        ctx,
        &entry.input_buffers[0],
        out_grad,
        &db_buf,
        m as u32,
        k as u32,
        n as u32,
    );
    accumulate_grad(ctx, entry.inputs[1], db_buf, k * n);
}

/// Sum a `[batch, rows]` buffer over its batch axis → `[rows]` (broadcast reduction).
fn sum_over_batch(
    ctx: &Arc<MetalContext>,
    src: &crate::gpu::Buf,
    batch: usize,
    rows: usize,
) -> crate::gpu::Buf {
    let acc = ctx.alloc_buffer(rows * 4);
    compute::gpu_fill(ctx, &acc, rows as u32, 0.0);
    for i in 0..batch {
        let tmp = ctx.alloc_buffer(rows * 4);
        compute::gpu_buffer_copy(ctx, src, &tmp, (i * rows) as u32, 0, rows as u32);
        compute::gpu_add_inplace(ctx, &acc, &tmp, rows as u32);
        MetalContext::recycle_buffer(tmp);
    }
    acc
}

/// Backward for C = A @ B where B is detached (frozen base weight).
/// Only computes dA = dC @ B^T. No gradient for B.
fn backward_matmul_detached_b(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
) {
    let a_shape = &entry.shapes[0];
    let b_shape = &entry.shapes[1];
    let rank_a = a_shape.len();
    let rank_b = b_shape.len();

    let m = a_shape[rank_a - 2];
    let k = a_shape[rank_a - 1];
    let n = b_shape[rank_b - 1];

    // dA = dC @ B^T : [M, N] @ [N, K] = [M, K]
    let da_buf = ctx.alloc_buffer(m * k * 4);
    compute::gpu_matmul_trans_b(
        ctx,
        out_grad,
        &entry.input_buffers[1],
        &da_buf,
        m as u32,
        k as u32,
        n as u32,
    );
    accumulate_grad(ctx, entry.inputs[0], da_buf, m * k);
    // No dB — base weight is frozen.
}

fn backward_matmul_trans_b(ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    // C = A @ B^T where A:[M,K], B:[N,K], C:[M,N]
    // dA = dC @ B : [M,N] @ [N,K] = [M,K]
    // dB = dC^T @ A : [N,M] @ [M,K] = [N,K]

    let a_shape = &entry.shapes[0];
    let b_shape = &entry.shapes[1];
    let m = a_shape[0];
    let k = a_shape[1];
    let n = b_shape[0];

    // FP32 backward — matmul kernels cast to half internally in shared memory
    // dA = dC @ B : [M,N] @ [N,K] = [M,K]
    let da_buf = ctx.alloc_buffer(m * k * 4);
    compute::gpu_matmul(
        ctx,
        out_grad,
        &entry.input_buffers[1],
        &da_buf,
        m as u32,
        k as u32,
        n as u32,
    );
    accumulate_grad(ctx, entry.inputs[0], da_buf, m * k);

    // dB = dC^T @ A : [N,M] @ [M,K] = [N,K]
    let db_buf = ctx.alloc_buffer(n * k * 4);
    compute::gpu_matmul_trans_a(
        ctx,
        out_grad,
        &entry.input_buffers[0],
        &db_buf,
        m as u32,
        n as u32,
        k as u32,
    );
    accumulate_grad(ctx, entry.inputs[1], db_buf, n * k);
}

fn backward_add(ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    // d(A + B) = dA = grad, dB = grad
    // SHARED: same out_grad passed to both inputs — must copy on first insert
    let size: usize = entry.shapes[0].iter().product();
    accumulate_grad_shared(ctx, entry.inputs[0], out_grad, size);
    accumulate_grad_shared(ctx, entry.inputs[1], out_grad, size);
}

fn backward_mul(ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    // d(A * B) → dA = grad * B, dB = grad * A
    let size: usize = entry.shapes[0].iter().product();

    let da_buf = ctx.alloc_buffer(size * 4);
    compute::gpu_mul(ctx, out_grad, &entry.input_buffers[1], &da_buf, size as u32);
    accumulate_grad(ctx, entry.inputs[0], da_buf, size);

    let db_buf = ctx.alloc_buffer(size * 4);
    compute::gpu_mul(ctx, out_grad, &entry.input_buffers[0], &db_buf, size as u32);
    accumulate_grad(ctx, entry.inputs[1], db_buf, size);
}

fn backward_softmax(ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    let shape = &entry.shapes[0];
    let cols = *shape.last().unwrap();
    let rows: usize = shape.iter().product::<usize>() / cols;

    let softmax_out = entry
        .cached
        .as_ref()
        .expect("softmax backward needs cached output");
    let grad_input = ctx.alloc_buffer(rows * cols * 4);
    compute::gpu_softmax_backward(
        ctx,
        softmax_out,
        out_grad,
        &grad_input,
        rows as u32,
        cols as u32,
    );
    accumulate_grad(ctx, entry.inputs[0], grad_input, rows * cols);
}

/// Backward for fused scaled_causal_softmax.
/// d(softmax(x * scale, masked))/dx = softmax_backward(d_out, cached_output) * scale
fn backward_scaled_causal_softmax(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    scale: f32,
) {
    let shape = &entry.shapes[0];
    let cols = *shape.last().unwrap();
    let rows: usize = shape.iter().product::<usize>() / cols;
    let size = rows * cols;

    let softmax_out = entry
        .cached
        .as_ref()
        .expect("scaled_causal_softmax backward needs cached output");
    let grad_input = ctx.alloc_buffer(size * 4);
    compute::gpu_softmax_backward(
        ctx,
        softmax_out,
        out_grad,
        &grad_input,
        rows as u32,
        cols as u32,
    );
    // Chain rule: pre-softmax input = raw_scores * scale, so d/d(raw_scores) = d_presoftmax * scale
    compute::gpu_scale(ctx, &grad_input, size as u32, scale);
    accumulate_grad(ctx, entry.inputs[0], grad_input, size);
}

/// SliceCols backward: scatter gradient back to source column positions.
/// out_grad: [rows, dst_cols] → grad_source: [rows, src_cols] (zeros with grad at col_offset)
fn backward_slice_cols(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    rows: usize,
    src_cols: usize,
    dst_cols: usize,
    col_offset: usize,
) {
    let source_size = rows * src_cols;
    let grad_source = ctx.alloc_buffer(source_size * 4);
    compute::gpu_fill(ctx, &grad_source, source_size as u32, 0.0);
    // Scatter: place out_grad [rows, dst_cols] into grad_source [rows, src_cols] at col_offset
    compute::gpu_concat_cols(
        ctx,
        out_grad,
        &grad_source,
        rows as u32,
        dst_cols as u32,
        src_cols as u32,
        col_offset as u32,
    );
    accumulate_grad(ctx, entry.inputs[0], grad_source, source_size);
}

fn backward_rms_norm(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    eps: f32,
) {
    let input_shape = &entry.shapes[0];
    let cols = *input_shape.last().unwrap();
    let rows: usize = input_shape.iter().product::<usize>() / cols;

    let grad_input = ctx.alloc_buffer(rows * cols * 4);
    let grad_weight = ctx.alloc_buffer(cols * 4);

    compute::gpu_rms_norm_backward(
        ctx,
        &entry.input_buffers[0], // input
        &entry.input_buffers[1], // weight
        out_grad,
        &grad_input,
        &grad_weight,
        &compute::RmsNormBackwardParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
        },
    );

    accumulate_grad(ctx, entry.inputs[0], grad_input, rows * cols);
    accumulate_grad(ctx, entry.inputs[1], grad_weight, cols);
}

/// Backward for fused residual+RMSNorm: rms_norm(a + b, weight, eps)
/// The cached buffer stores (a+b), which is the effective "input" to rms_norm.
/// Gradients flow equally to both a and b.
fn backward_rms_norm_residual(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    eps: f32,
) {
    let input_shape = &entry.shapes[0]; // shape of a (and b)
    let cols = *input_shape.last().unwrap();
    let rows: usize = input_shape.iter().product::<usize>() / cols;

    let grad_sum = ctx.alloc_buffer(rows * cols * 4);
    let grad_weight = ctx.alloc_buffer(cols * 4);

    // The cached buffer is (a+b), which was the effective input to rms_norm
    let sum_buf = entry
        .cached
        .as_ref()
        .expect("RmsNormResidual requires cached (a+b) buffer");

    compute::gpu_rms_norm_backward(
        ctx,
        sum_buf,                 // input to rms_norm was (a+b)
        &entry.input_buffers[2], // weight
        out_grad,
        &grad_sum,
        &grad_weight,
        &compute::RmsNormBackwardParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
        },
    );

    // grad flows equally to both a and b
    // SHARED: same grad_sum buffer — must copy on first insert
    accumulate_grad_shared(ctx, entry.inputs[0], &grad_sum, rows * cols);
    accumulate_grad_shared(ctx, entry.inputs[1], &grad_sum, rows * cols);
    accumulate_grad(ctx, entry.inputs[2], grad_weight, cols);
}

fn backward_silu(ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    let size: usize = entry.shapes[0].iter().product();
    let grad_input = ctx.alloc_buffer(size * 4);
    compute::gpu_silu_backward(
        ctx,
        &entry.input_buffers[0],
        out_grad,
        &grad_input,
        size as u32,
    );
    accumulate_grad(ctx, entry.inputs[0], grad_input, size);
}

fn backward_silu_gate(ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    let size: usize = entry.shapes[0].iter().product();
    let grad_gate = ctx.alloc_buffer(size * 4);
    let grad_up = ctx.alloc_buffer(size * 4);
    compute::gpu_silu_gate_backward(
        ctx,
        &entry.input_buffers[0], // gate
        &entry.input_buffers[1], // up
        out_grad,
        &grad_gate,
        &grad_up,
        size as u32,
    );
    accumulate_grad(ctx, entry.inputs[0], grad_gate, size);
    accumulate_grad(ctx, entry.inputs[1], grad_up, size);
}

fn backward_reshape(_ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    // Reshape backward: just pass the gradient through (same data, different shape)
    let size: usize = entry.shapes[0].iter().product();
    accumulate_grad(_ctx, entry.inputs[0], out_grad.clone(), size);
}

fn backward_embedding(ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    // entry.input_buffers[0] = tokens, input_buffers[1] = embedding matrix
    // shapes[0] = tokens shape, shapes[1] = embedding shape [vocab, dim]
    let vocab = entry.shapes[1][0];
    let dim = entry.shapes[1][1];
    let n_tokens: usize = entry.shapes[0].iter().product();

    let grad_embeddings = ctx.alloc_buffer(vocab * dim * 4);
    compute::gpu_embedding_backward(
        ctx,
        &crate::gpu::buf_as_u32(&entry.input_buffers[0]), // tokens (reinterpret tape-stored Buf as u32)
        out_grad,
        &grad_embeddings,
        n_tokens as u32,
        dim as u32,
    );
    accumulate_grad(ctx, entry.inputs[1], grad_embeddings, vocab * dim);
}

/// Block-gather backward: scatter-add the compact gradient back into the source K/V (transpose
/// of the gather). The routing `sel` (cached on the tape entry) is a fixed permutation; the
/// scatter accumulates atomically because multiple query-blocks may select the same source block.
fn backward_gather_blocks(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    dims: compute::GatherDims,
) {
    let sel = entry
        .cached
        .as_ref()
        .expect("gather_blocks backward needs cached sel buffer");
    let src_size = (dims.bh * dims.seq * dims.hd) as usize;
    let d_src = ctx.alloc_buffer(src_size * 4);
    // gpu_gather_blocks_backward SCATTER-ADDS (atomic_fetch_add) into d_src, so it must start zeroed
    // — alloc_buffer returns a POOLED buffer with stale contents, which the scatter accumulates onto
    // → corrupt K/V gradients (block-sparse training stayed pinned at init; clean only under
    // SMEDJAN_NO_POOL, where fresh OS pages happen to be zero). Every other scatter-add backward
    // (flash dk/dv, embedding) pre-zeros the same way; this one was missing it.
    compute::gpu_fill(ctx, &d_src, src_size as u32, 0.0);
    compute::gpu_gather_blocks_backward(ctx, out_grad, &crate::gpu::buf_as_u32(sel), &d_src, dims);
    accumulate_grad(ctx, entry.inputs[0], d_src, src_size);
}

fn backward_scale(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    factor: f32,
) {
    // Fused: dst[i] = src[i] * factor in 1 dispatch (was copy + scale = 2)
    let size: usize = entry.shapes[0].iter().product();
    let grad_input = ctx.alloc_buffer(size * 4);
    compute::gpu_scale_copy(ctx, out_grad, &grad_input, size as u32, factor);
    accumulate_grad(ctx, entry.inputs[0], grad_input, size);
}

/// RoPE backward: apply inverse rotation to propagate gradients through RoPE.
/// The forward pass rotates by angle θ, so backward rotates by -θ.
fn backward_rope(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    seq_len: u32,
    head_dim: u32,
    offset: u32,
    theta: f32,
) {
    // Out-of-place: dst = rotate(src, -θ) in 1 dispatch (was copy + in-place = 2)
    let size: usize = entry.shapes[0].iter().product();
    let total_rows = entry.shapes[0][0] as u32;
    let grad_input = ctx.alloc_buffer(size * 4);
    compute::gpu_rope_backward_copy(
        ctx,
        out_grad,
        &grad_input,
        compute::RopeDims {
            total_rows,
            seq_len,
            head_dim,
            offset,
            theta,
        },
    );
    accumulate_grad(ctx, entry.inputs[0], grad_input, size);
}

/// Fused transpose+RoPE backward: inverse RoPE + inverse transpose in one dispatch.
fn backward_transpose_rope(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    d: compute::TrRopeDims,
) {
    let size = (d.batch * d.seq * d.n_heads * d.head_dim) as usize;
    let grad_input = ctx.alloc_buffer(size * 4);
    compute::gpu_transpose_rope_backward(ctx, out_grad, &grad_input, d);
    accumulate_grad(ctx, entry.inputs[0], grad_input, size);
}

/// Checkpoint backward: re-run the forward pass to recover the sub-tape,
/// inject the output gradient, walk the sub-tape in reverse, and extract
/// the input gradient for the original input tensor.
fn backward_checkpoint(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    layer_idx: usize,
) {
    // Bypass the buffer pool for the whole recompute + sub-tape backward: its allocations must not
    // reuse pooled buffers the outer backward still references (which would silently corrupt
    // gradients), and its freed buffers must not pollute the pool the outer backward relies on.
    let _bypass = crate::gpu::PoolBypassGuard::new();

    // Temporarily remove the recompute fn from the registry so we can call it
    // without holding a RefCell borrow (the fn itself will borrow TAPE via
    // checkpoint_forward). We put it back after calling.
    let recompute = RECOMPUTE_REGISTRY
        .with(|reg| reg.borrow_mut().remove(&layer_idx))
        .expect("missing recompute fn for checkpoint layer");

    // Re-run the forward pass to get the sub-tape
    let sub_tape = recompute(ctx);

    // Put the recompute fn back for potential future use (e.g., gradient accumulation)
    RECOMPUTE_REGISTRY.with(|reg| reg.borrow_mut().insert(layer_idx, recompute));

    // The sub-tape's last entry's output should correspond to entry.output
    // (the checkpoint output tensor). Inject the output gradient for it.
    if let Some(last_sub_entry) = sub_tape.last() {
        let sub_output_id = last_sub_entry.output;
        let output_size: usize = last_sub_entry
            .shapes
            .last()
            .map(|s| s.iter().product())
            .unwrap_or_else(|| entry.shapes.last().map(|s| s.iter().product()).unwrap_or(0));
        accumulate_grad(ctx, sub_output_id, out_grad.clone(), output_size);
    }

    // Save first entry's input info before consuming the tape
    let first_input_id = sub_tape.first().map(|e| e.inputs[0]);
    let input_size: usize = entry.shapes[0].iter().product();

    // Collect sub-tape intermediate tensor IDs for cleanup after backward.
    // These are output IDs of sub-tape ops — they're ephemeral intermediates
    // (not model parameters). Cleaning them from GRADS reclaims memory between layers.
    let sub_intermediate_ids: Vec<usize> = sub_tape.iter().map(|e| e.output).collect();

    // Walk the sub-tape in reverse, CONSUMING entries to free GPU buffers incrementally.
    // This is critical: without this, all intermediate buffers stay pinned until the
    // entire sub-tape is processed, causing memory pressure on 16GB devices.
    let mut sub_tape_rev: Vec<TapeEntry> = sub_tape;
    sub_tape_rev.reverse();
    for sub_entry in sub_tape_rev.drain(..) {
        let sub_out_grad = GRADS.with(|grads| grads.borrow().get(&sub_entry.output).cloned());
        let sub_out_grad = match sub_out_grad {
            Some(g) => g,
            None => continue,
        };
        dispatch_backward_op(ctx, &sub_entry, &sub_out_grad);
    }

    // Extract gradient for the checkpoint's input tensor.
    // We saved first_input_id before consuming the sub-tape.
    if let Some(sub_input_id) = first_input_id
        && let Some(input_grad) = GRADS.with(|grads| grads.borrow().get(&sub_input_id).cloned())
    {
        accumulate_grad(ctx, entry.inputs[0], input_grad, input_size);
    }

    // Clean up sub-tape intermediate gradients. These are ephemeral activations
    // from the recomputed forward — not model parameter gradients. Removing them
    // from GRADS frees GPU buffers between checkpoint layers, reducing peak memory
    // by ~1 layer's worth of intermediates during backward.
    GRADS.with(|grads| {
        let mut g = grads.borrow_mut();
        // Drop (don't pool) the sub-intermediate gradient buffers. accumulate_grad_shared makes a
        // sub-intermediate's grad share its buffer with a NON-cleaned grad (e.g. a weight's, via an
        // add's shared out_grad). Pooling it here would hand a buffer the weight's grad still
        // references to the next layer's recompute → that weight's gradient gets overwritten
        // (a non-deterministic ~few-% error). Removing from GRADS lets ARC free it iff truly unused.
        for id in &sub_intermediate_ids {
            g.remove(id);
        }
    });
}

/// Parameters for the transpose backward pass.
pub struct TransposeParams {
    pub batch: usize,
    pub seq_len: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub forward_dir: bool,
}

/// Transpose backward: the inverse permutation.
/// Forward: [batch*seq, n_heads*head_dim] → [batch*n_heads, seq, head_dim]
/// Backward: apply the reverse permutation to the gradient.
fn backward_transpose(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    tp: &TransposeParams,
) {
    let TransposeParams {
        batch,
        seq_len,
        n_heads,
        head_dim,
        forward_dir,
    } = *tp;
    let size = batch * seq_len * n_heads * head_dim;

    let grad_buf = if forward_dir {
        // Forward was bsh→bhs. Backward is bhs→bsh.
        // out_grad is [batch*n_heads, seq, head_dim], need [batch*seq, n_heads*head_dim]
        let output = ctx.alloc_buffer(size * 4);
        compute::gpu_transpose_perm_backward(
            ctx,
            out_grad,
            &output,
            batch as u32,
            seq_len as u32,
            n_heads as u32,
            head_dim as u32,
        );
        output
    } else {
        // Forward was bhs→bsh. Backward is bsh→bhs.
        // out_grad is [batch*seq, n_heads*head_dim], need [batch*n_heads, seq, head_dim]
        // Use the forward transpose kernel (bsh→bhs is exactly the forward permutation)
        let output = ctx.alloc_buffer(size * 4);
        compute::gpu_transpose_perm_forward(
            ctx,
            out_grad,
            &output,
            batch as u32,
            seq_len as u32,
            n_heads as u32,
            head_dim as u32,
        );
        output
    };

    accumulate_grad(ctx, entry.inputs[0], grad_buf, size);
}

/// Slice backward: scatter gradient back into the source tensor's gradient at the correct offset.
fn backward_slice(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    offset: usize,
    length: usize,
    source_size: usize,
) {
    // Create a zero buffer the size of the source, then copy the slice gradient into it at offset
    let grad_source = ctx.alloc_buffer(source_size * 4);
    compute::gpu_fill(ctx, &grad_source, source_size as u32, 0.0);

    // Copy out_grad (length elements) into grad_source at offset — fully on GPU
    compute::gpu_buffer_copy(ctx, out_grad, &grad_source, 0, offset as u32, length as u32);

    accumulate_grad(ctx, entry.inputs[0], grad_source, source_size);
}

/// ConcatParts backward: split the gradient and distribute to each input part.
fn backward_concat_parts(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    part_sizes: &[usize],
) {
    let total: usize = part_sizes.iter().sum();
    let expected: usize = entry.shapes.last().map(|s| s.iter().product()).unwrap_or(0);
    assert_eq!(
        total, expected,
        "backward_concat_parts: part_sizes sum {} != output size {}",
        total, expected
    );
    let mut offset = 0u32;
    for (i, &part_size) in part_sizes.iter().enumerate() {
        let part_grad = ctx.alloc_buffer(part_size * 4);
        compute::gpu_buffer_copy(ctx, out_grad, &part_grad, offset, 0, part_size as u32);
        accumulate_grad(ctx, entry.inputs[i], part_grad, part_size);
        offset += part_size as u32;
    }
}

/// BatchedMatmul backward: C`[b]` = A`[b]` @ B`[b]`
/// dA`[b]` = dC`[b]` @ B`[b]`^T, dB`[b]` = A`[b]`^T @ dC`[b]`
fn backward_batched_matmul(ctx: &Arc<MetalContext>, entry: &TapeEntry, out_grad: &crate::gpu::Buf) {
    let a_shape = &entry.shapes[0]; // [B, M, K]
    let b_shape = &entry.shapes[1]; // [B, K, N]

    let batches = a_shape[0];
    let m = a_shape[1];
    let k = a_shape[2];
    let n = b_shape[2];

    // Batched backward — FP32 (small attention dims, cast overhead not worth it)
    // dA = dC @ B^T : [B,M,N] @ [B,N,K] = [B,M,K]
    let da_total = ctx.alloc_buffer(batches * m * k * 4);
    compute::gpu_batched_matmul_trans_b(
        ctx,
        out_grad,
        &entry.input_buffers[1],
        &da_total,
        compute::BatchedDims {
            batch: batches as u32,
            m: m as u32,
            n: k as u32,
            k: n as u32,
        },
    );

    // dB = A^T @ dC : [B,K,M] @ [B,M,N] = [B,K,N]
    let db_total = ctx.alloc_buffer(batches * k * n * 4);
    compute::gpu_batched_matmul_trans_a(
        ctx,
        &entry.input_buffers[0],
        out_grad,
        &db_total,
        compute::BatchedDims {
            batch: batches as u32,
            m: m as u32,
            n: n as u32,
            k: k as u32,
        },
    );

    accumulate_grad(ctx, entry.inputs[0], da_total, batches * m * k);
    accumulate_grad(ctx, entry.inputs[1], db_total, batches * k * n);
}

/// BatchedMatmulTransB backward: C`[b]` = A`[b]` @ B`[b]`^T
/// dA`[b]` = dC`[b]` @ B`[b]`, dB`[b]` = dC`[b]`^T @ A`[b]`
fn backward_batched_matmul_trans_b(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
) {
    let a_shape = &entry.shapes[0]; // [B, M, K]
    let b_shape = &entry.shapes[1]; // [B, N, K]

    let batches = a_shape[0];
    let m = a_shape[1];
    let k = a_shape[2];
    let n = b_shape[1];

    // Batched backward — FP32
    // dA = dC @ B : [B,M,N] @ [B,N,K] = [B,M,K]
    let da_total = ctx.alloc_buffer(batches * m * k * 4);
    compute::gpu_batched_matmul(
        ctx,
        out_grad,
        &entry.input_buffers[1],
        &da_total,
        compute::BatchedDims {
            batch: batches as u32,
            m: m as u32,
            n: k as u32,
            k: n as u32,
        },
    );

    // dB = dC^T @ A : [B,N,M] @ [B,M,K] = [B,N,K]
    let db_total = ctx.alloc_buffer(batches * n * k * 4);
    compute::gpu_batched_matmul_trans_a(
        ctx,
        out_grad,
        &entry.input_buffers[0],
        &db_total,
        compute::BatchedDims {
            batch: batches as u32,
            m: m as u32,
            n: k as u32,
            k: n as u32,
        },
    );

    accumulate_grad(ctx, entry.inputs[0], da_total, batches * m * k);
    accumulate_grad(ctx, entry.inputs[1], db_total, batches * n * k);
}

fn backward_batched_matmul_trans_a(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
) {
    // C = A^T @ B where A:[B,M,K], B:[B,M,N], C:[B,K,N], dC = out_grad:[B,K,N]
    // dA = B @ dC^T : [B,M,N] @ [B,N,K] = [B,M,K]   (batched trans_b of B, dC)
    // dB = A @ dC   : [B,M,K] @ [B,K,N] = [B,M,N]   (batched matmul of A, dC)
    let a_shape = &entry.shapes[0]; // [B, M, K]
    let b_shape = &entry.shapes[1]; // [B, M, N]

    let batches = a_shape[0];
    let m = a_shape[1];
    let k = a_shape[2];
    let n = b_shape[2];

    // dA = B @ dC^T : a=B[B,M,N], b=dC[B,K,N] → [B,M,K]
    let da_total = ctx.alloc_buffer(batches * m * k * 4);
    compute::gpu_batched_matmul_trans_b(
        ctx,
        &entry.input_buffers[1],
        out_grad,
        &da_total,
        compute::BatchedDims {
            batch: batches as u32,
            m: m as u32,
            n: k as u32,
            k: n as u32,
        },
    );
    accumulate_grad(ctx, entry.inputs[0], da_total, batches * m * k);

    // dB = A @ dC : a=A[B,M,K], b=dC[B,K,N] → [B,M,N]
    let db_total = ctx.alloc_buffer(batches * m * n * 4);
    compute::gpu_batched_matmul(
        ctx,
        &entry.input_buffers[0],
        out_grad,
        &db_total,
        compute::BatchedDims {
            batch: batches as u32,
            m: m as u32,
            n: n as u32,
            k: k as u32,
        },
    );
    accumulate_grad(ctx, entry.inputs[1], db_total, batches * m * n);
}

/// RepeatKv backward: sum group_size gradient blocks back into each KV head.
/// out_grad: [n_kv_heads * group_size, seq, head_dim], input grad: [n_kv_heads, seq, head_dim]
fn backward_repeat_kv(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    n_kv_heads: usize,
    group_size: usize,
    seq_len: usize,
    head_dim: usize,
) {
    let head_block = seq_len * head_dim;
    let kv_grad = ctx.alloc_buffer(n_kv_heads * head_block * 4);

    // Single kernel: each thread sums group_size gradient blocks for one element
    compute::gpu_repeat_kv_backward(
        ctx,
        out_grad,
        &kv_grad,
        n_kv_heads as u32,
        group_size as u32,
        seq_len as u32,
        head_dim as u32,
    );

    accumulate_grad(ctx, entry.inputs[0], kv_grad, n_kv_heads * head_block);
}

/// Flash Attention backward: compute dQ, dK, dV using Flash Attention backward kernel.
/// entry.inputs: [Q_id, K_id, V_id]
/// entry.cached: O (forward output, for D computation)
fn backward_flash_attention(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    dims: compute::FlashDims,
) {
    let compute::FlashDims {
        batch_heads,
        seq_q,
        seq_k,
        head_dim,
        kv_offset: _,
    } = dims;
    let (batch_heads, seq_q, seq_k, head_dim) = (
        batch_heads as usize,
        seq_q as usize,
        seq_k as usize,
        head_dim as usize,
    );
    let total_q_rows = batch_heads * seq_q;
    let total_k_rows = batch_heads * seq_k;

    // Get O from cached (saved during forward)
    let o_buf = entry
        .cached
        .as_ref()
        .expect("FlashAttention backward requires cached O buffer");

    // Precompute D[i] = sum_j(dO[i][j] * O[i][j])
    let d_buf = ctx.alloc_buffer(total_q_rows * 4);
    compute::gpu_flash_attn_precompute_d(
        ctx,
        out_grad,
        o_buf,
        &d_buf,
        total_q_rows as u32,
        head_dim as u32,
    );

    // Allocate gradient buffers
    let dq_buf = ctx.alloc_buffer(total_q_rows * head_dim * 4);
    let dk_buf = ctx.alloc_buffer(total_k_rows * head_dim * 4);
    let dv_buf = ctx.alloc_buffer(total_k_rows * head_dim * 4);

    // Zero dK and dV (they accumulate from multiple query rows)
    compute::gpu_fill(ctx, &dk_buf, (total_k_rows * head_dim) as u32, 0.0);
    compute::gpu_fill(ctx, &dv_buf, (total_k_rows * head_dim) as u32, 0.0);

    // Run Flash Attention backward kernel
    compute::gpu_flash_attention_backward(
        ctx,
        compute::FlashBwdBufs {
            q: &entry.input_buffers[0],
            k: &entry.input_buffers[1],
            v: &entry.input_buffers[2],
            output: o_buf,
            d_out: out_grad,
            d_buf: &d_buf,
            dq: &dq_buf,
            dk: &dk_buf,
            dv: &dv_buf,
        },
        dims,
    );

    // Accumulate gradients
    accumulate_grad(ctx, entry.inputs[0], dq_buf, total_q_rows * head_dim); // dQ
    accumulate_grad(ctx, entry.inputs[1], dk_buf, total_k_rows * head_dim); // dK
    accumulate_grad(ctx, entry.inputs[2], dv_buf, total_k_rows * head_dim); // dV
}

/// ScaleRows backward: d_input = d_out * scales (per-row), d_scales = rowsum(d_out * input)
fn backward_scale_rows(
    ctx: &Arc<MetalContext>,
    entry: &TapeEntry,
    out_grad: &crate::gpu::Buf,
    rows: usize,
    cols: usize,
) {
    // d_input[r][c] = d_out[r][c] * scales[r]
    let d_input = ctx.alloc_buffer(rows * cols * 4);
    compute::gpu_scale_rows(
        ctx,
        out_grad,
        &entry.input_buffers[1],
        &d_input,
        rows as u32,
        cols as u32,
    );
    accumulate_grad(ctx, entry.inputs[0], d_input, rows * cols);

    // d_scales[r] = sum_c(d_out[r][c] * input[r][c]) — single GPU dispatch
    let d_scales = ctx.alloc_buffer(rows * 4);
    compute::gpu_row_dot_reduce(
        ctx,
        out_grad,
        &entry.input_buffers[0],
        &d_scales,
        rows as u32,
        cols as u32,
    );
    accumulate_grad(ctx, entry.inputs[1], d_scales, rows);
}
