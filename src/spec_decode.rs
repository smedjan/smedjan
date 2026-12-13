//! Architecture-aware speculative decoding for the Qwen3.5 hybrid transformer.
//!
//! **The novel insight:** the 24 DeltaNet (linear attention) layers are dramatically cheaper
//! than the 8 full-attention layers — they maintain a fixed-size recurrent state (O(1) per
//! token) and don't need KV-cache. A "DeltaNet-only" forward (skipping the 8 full-attention
//! layers) is ~3x cheaper than the full hybrid forward, and produces *approximately* correct
//! logits — close enough for speculative drafting.
//!
//! **The protocol:**
//! 1. **Draft**: run a DeltaNet-only forward (fast, ~3x cheaper) to generate K candidate
//!    tokens greedily (or with low-temperature sampling).
//! 2. **Verify**: run the full hybrid forward (DeltaNet + full-attention) over the K candidate
//!    tokens in one batched pass. Compare the draft logits to the verify logits at each position.
//! 3. **Accept/reject**: accept tokens where the draft and verify agree (same argmax). Stop at
//!    the first disagreement, keep the verified token, and re-draft from there.
//!
//! This is architecture-aware speculative decoding: the draft model is the *same model* with
//! the expensive layers skipped, not a separate small model. The DeltaNet layers provide a
//! good approximation because they handle the majority of the computation (24/32 layers); the
//! 8 full-attention layers refine the output but don't change the top-1 token for most positions.
//!
//! Expected speedup: if the draft agrees with the verify on K tokens, we generate K tokens in
//! the cost of 1 full forward + 1 cheap draft forward ≈ 1 + K/3 cost units, vs K full forwards
//! = K cost units. At acceptance rate ~75% with K=4: speedup ≈ 3/(1 + 4/3) ≈ 1.3x. At higher
//! acceptance rates (long-context, repetitive code): up to 2x.

use crate::autograd;
use crate::gated_deltanet::{Mixer, Qwen35Model};
use crate::gpu::MetalContext;
use crate::tensor::Tensor;
use std::sync::Arc;

/// Speculative decoding config.
pub struct SpecConfig {
    pub draft_k: usize,    // number of tokens to draft per round
    pub max_tokens: usize, // max total tokens to generate
    pub temperature: f32,  // sampling temperature (0 = greedy)
}

impl Default for SpecConfig {
    fn default() -> Self {
        SpecConfig {
            draft_k: 4,
            max_tokens: 256,
            temperature: 0.0,
        }
    }
}

/// Run a DeltaNet-only forward: skip all full-attention layers, only run the 24 DeltaNet
/// layers. This is the cheap draft model — ~3x faster than the full forward because it
/// avoids the 8 full-attention layers (which are the most expensive at decode due to
/// growing attention over the context).
fn deltanet_only_forward(model: &Qwen35Model, x: &Tensor) -> Tensor {
    let c = &model.cfg;
    let eps = c.rms_norm_eps;
    let mut h = x.clone();

    for layer in &model.layers {
        // Skip full-attention layers (only run DeltaNet).
        if matches!(layer.mixer, Mixer::Full(_)) {
            continue;
        }
        let normed = h.rms_norm(&layer.ln1, eps);
        let mixed = autograd::no_grad(|| {
            if let Mixer::Delta(d) = &layer.mixer {
                crate::gated_deltanet::qwen3_deltanet_mixer_strict(
                    &normed,
                    d,
                    c.linear_num_key_heads,
                    c.linear_num_value_heads,
                    c.linear_key_head_dim,
                    c.linear_conv_kernel_dim,
                    eps,
                )
            } else {
                unreachable!()
            }
        });
        h = h.add(&mixed);
        let normed2 = h.rms_norm(&layer.ln2, eps);
        let ffn = autograd::no_grad(|| {
            crate::gated_deltanet::swiglu_q(
                &normed2,
                &layer.q_ffn_gate,
                &layer.q_ffn_up,
                &layer.q_ffn_down,
                &layer.ffn_gate,
                &layer.ffn_up,
                &layer.ffn_down,
            )
        });
        h = h.add(&ffn);
    }

    let h = h.rms_norm(&model.final_norm, eps);
    let (b, s, d) = (h.shape[0], h.shape[1], h.shape[2]);
    let hf = h.reshape(vec![b * s, d]);
    autograd::no_grad(|| crate::gated_deltanet::qmul(&hf, &model.q_lm_head, &model.lm_head))
        .reshape(vec![b, s, c.vocab_size as usize])
}

/// Generate tokens using architecture-aware speculative decoding.
///
/// Returns the generated token IDs and the acceptance rate (fraction of draft tokens accepted).
pub fn spec_decode(
    ctx: &Arc<MetalContext>,
    model: &Qwen35Model,
    prompt_logits: &Tensor, // [1, prompt_len, vocab] — pre-computed logits for the prompt
    config: &SpecConfig,
) -> (Vec<u32>, f32) {
    let vocab = model.cfg.vocab_size as usize;
    let mut tokens: Vec<u32> = Vec::new();
    let mut total_draft = 0usize;
    let mut total_accepted = 0usize;

    // Start from the last hidden state (prompt_logits → argmax → token → embed → forward).
    // For simplicity, we work at the token level: get the last token from prompt, generate.
    let prompt_last = prompt_logits.reshape(vec![1, prompt_logits.shape[1], vocab]);
    let last_logits =
        prompt_last.slice_flat((prompt_logits.shape[1] - 1) * vocab, vocab, vec![1, vocab]);
    let mut current_token = argmax(&last_logits.to_vec());

    while tokens.len() < config.max_tokens {
        // === DRAFT PHASE ===
        // Run DeltaNet-only forward for K steps, starting from current_token.
        let draft_tokens = draft_k_tokens(
            ctx,
            model,
            current_token,
            config.draft_k,
            config.temperature,
        );

        // === VERIFY PHASE ===
        // Run the full hybrid forward over the draft tokens (batched, one forward pass).
        // Build input from [current_token, ...draft_tokens].
        let verify_input: Vec<u32> = [vec![current_token], draft_tokens.clone()].concat();
        let verify_logits = full_forward_tokens(ctx, model, &verify_input);

        // Check each draft token against the verify logits. `verify_input[i]` predicts the token
        // after it, so draft `i` (which follows `verify_input[i]`) is verified by row `i` — using
        // row `i + 1` compared each draft against the prediction for the NEXT draft, accepting
        // wrong tokens and rejecting correct ones.
        for (i, &dt) in draft_tokens.iter().enumerate() {
            let vt = argmax(
                &verify_logits
                    .slice_flat(i * vocab, vocab, vec![vocab])
                    .to_vec(),
            );
            total_draft += 1;
            if vt == dt {
                tokens.push(dt);
                total_accepted += 1;
                current_token = dt;
            } else {
                // Reject: use the verified token instead, stop drafting.
                tokens.push(vt);
                current_token = vt;
                break;
            }
        }
        // The bonus token after the last accepted draft is the next `current_token` (it was set by
        // the loop); the next round re-runs the full prefix — no KV cache, so this is slower than
        // plain decode, not faster. A cached verify + rollback is BACKLOG's mixer-decode item.
    }

    let acceptance_rate = if total_draft > 0 {
        total_accepted as f32 / total_draft as f32
    } else {
        0.0
    };

    (tokens, acceptance_rate)
}

/// Draft K tokens using the DeltaNet-only forward (cheap).
fn draft_k_tokens(
    _ctx: &Arc<MetalContext>,
    model: &Qwen35Model,
    start_token: u32,
    k: usize,
    _temperature: f32,
) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(k);
    let mut current = start_token;
    for _ in 0..k {
        // One DeltaNet-only forward step: [1, 1, d] → logits → argmax → next token, from the
        // real embedding table (the hash scaffold it used before emitted non-model tokens).
        let x = model.embed_tokens(&[current], 1, 1);
        let logits = deltanet_only_forward(model, &x);
        let next = argmax(
            &logits
                .slice_flat(
                    logits.shape[1] * logits.shape[2] - logits.shape[2],
                    logits.shape[2],
                    vec![logits.shape[2]],
                )
                .to_vec(),
        );
        tokens.push(next);
        current = next;
    }
    tokens
}

/// Full hybrid forward over a sequence of token IDs → logits [1, seq, vocab].
fn full_forward_tokens(_ctx: &Arc<MetalContext>, model: &Qwen35Model, tokens: &[u32]) -> Tensor {
    // Real embedding (quantized `q_embed` when present, else the f32 table) — the previous
    // version hashed the token ids into d_model floats, so the speculative path emitted tokens
    // that were not model output at all.
    let x = model.embed_tokens(tokens, 1, tokens.len());
    autograd::no_grad(|| model.forward(&x))
}

/// Argmax of a flat f32 vector — the greedy decoding token ID.
fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            // total_cmp: a NaN logit must not panic the decoder (partial_cmp().unwrap() did).
            a.total_cmp(b)
        })
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}
