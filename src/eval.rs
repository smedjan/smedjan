//! Evaluation harness for Smedjan.
//! Measures model quality against domain-specific benchmarks.

use crate::generate::{self, SamplingConfig};
use crate::gpu::MetalContext;
use crate::model::Transformer;
use crate::tensor::Tensor;
use crate::tokenizer::BpeTokenizer;
use std::sync::Arc;

/// A single evaluation example: prompt → expected output.
pub struct EvalExample {
    pub prompt: String,
    pub expected: String,
    pub category: String,
}

/// Results from running an evaluation suite.
pub struct EvalResults {
    pub total: usize,
    pub exact_matches: usize,
    pub partial_matches: usize,
    pub category_scores: Vec<(String, usize, usize)>, // (category, correct, total)
    pub examples: Vec<EvalOutput>,
}

pub struct EvalOutput {
    pub prompt: String,
    pub expected: String,
    pub generated: String,
    pub exact_match: bool,
    pub partial_match: bool,
}

impl EvalResults {
    pub fn exact_match_rate(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        self.exact_matches as f64 / self.total as f64
    }

    pub fn partial_match_rate(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        self.partial_matches as f64 / self.total as f64
    }

    pub fn print_report(&self) {
        println!("=== Evaluation Report ===");
        println!("Total examples: {}", self.total);
        println!(
            "Exact match:   {}/{} ({:.1}%)",
            self.exact_matches,
            self.total,
            self.exact_match_rate() * 100.0
        );
        println!(
            "Partial match: {}/{} ({:.1}%)",
            self.partial_matches,
            self.total,
            self.partial_match_rate() * 100.0
        );
        println!();

        // Per-category breakdown
        println!("Per-category results:");
        for (cat, correct, total) in &self.category_scores {
            let pct = if *total > 0 {
                *correct as f64 / *total as f64 * 100.0
            } else {
                0.0
            };
            println!("  {:>20}: {}/{} ({:.1}%)", cat, correct, total, pct);
        }
        println!();

        // Show failures
        // Show individual results with exact/partial match status
        println!("Per-example results (first 20):");
        for (i, e) in self.examples.iter().take(20).enumerate() {
            let status = if e.exact_match {
                "EXACT"
            } else if e.partial_match {
                "PARTIAL"
            } else {
                "MISS"
            };
            println!(
                "  {:>3}. [{}] prompt: \"{}\" → \"{}\"",
                i + 1,
                status,
                e.prompt,
                e.generated.chars().take(60).collect::<String>()
            );
        }
        println!();

        let failures: Vec<&EvalOutput> =
            self.examples.iter().filter(|e| !e.partial_match).collect();
        if !failures.is_empty() {
            println!("Failed examples (first 10):");
            for (i, f) in failures.iter().take(10).enumerate() {
                println!(
                    "  {}. prompt: \"{}\"\n     expected: \"{}\"\n     got:      \"{}\"",
                    i + 1,
                    f.prompt,
                    f.expected,
                    f.generated.chars().take(80).collect::<String>()
                );
            }
        }
    }
}

/// Check if the generated output contains the expected answer.
/// Partial match: the expected string appears as a substring of the output.
fn is_partial_match(generated: &str, expected: &str) -> bool {
    let gen_lower = generated.to_lowercase();
    let exp_lower = expected.to_lowercase();
    gen_lower.contains(&exp_lower)
}

/// Check for exact match (first line of generated output matches expected).
fn is_exact_match(generated: &str, expected: &str) -> bool {
    let gen_first_line = generated.lines().next().unwrap_or("").trim();
    let exp_trimmed = expected.trim();
    gen_first_line == exp_trimmed
}

/// Perplexity over a token sequence: `exp(mean per-token NLL)` of predicting `tok[i+1]` from
/// `tok[..=i]`. The standard intrinsic language-modeling quality metric (lower is better; a model
/// uniform over `V` tokens scores `V`), complementing the string exact/partial-match metrics which
/// only measure task completion. Runs a single no-grad forward pass.
pub fn perplexity(ctx: &Arc<MetalContext>, model: &Transformer, tokens: &[u32]) -> f32 {
    assert!(tokens.len() >= 2, "perplexity needs at least 2 tokens");
    let seq_len = tokens.len() - 1;
    let inputs = &tokens[..seq_len];
    let targets = &tokens[1..];
    let mean_nll = crate::autograd::no_grad(|| {
        let logits = model.forward(inputs, 1, seq_len, None, false);
        let (loss, _) = crate::loss::cross_entropy_loss(ctx, &logits, targets);
        loss.to_vec()[0]
    });
    mean_nll.exp()
}

/// Run evaluation on a set of examples.
pub fn evaluate(
    ctx: &Arc<MetalContext>,
    model: &Transformer,
    tokenizer: &BpeTokenizer,
    examples: &[EvalExample],
) -> EvalResults {
    let config = SamplingConfig {
        temperature: 0.1,
        top_p: 0.9,
        top_k: 10,
        max_tokens: 64,
        repetition_penalty: 1.2,
        min_p: 0.0,
        typical_p: 1.0,
        no_repeat_ngram_size: 0,
    };

    let mut outputs = Vec::with_capacity(examples.len());
    let mut exact_matches = 0;
    let mut partial_matches = 0;

    // Category tracking
    let mut category_map: std::collections::HashMap<String, (usize, usize)> =
        std::collections::HashMap::new();

    for (i, example) in examples.iter().enumerate() {
        let generated = generate::generate(ctx, model, tokenizer, &example.prompt, &config);

        let exact = is_exact_match(&generated, &example.expected);
        let partial = is_partial_match(&generated, &example.expected);

        if exact {
            exact_matches += 1;
        }
        if partial {
            partial_matches += 1;
        }

        let entry = category_map
            .entry(example.category.clone())
            .or_insert((0, 0));
        if partial {
            entry.0 += 1;
        }
        entry.1 += 1;

        if (i + 1) % 10 == 0 || i == examples.len() - 1 {
            eprintln!(
                "  eval {}/{}: exact={}, partial={}",
                i + 1,
                examples.len(),
                exact_matches,
                partial_matches
            );
        }

        outputs.push(EvalOutput {
            prompt: example.prompt.clone(),
            expected: example.expected.clone(),
            generated,
            exact_match: exact,
            partial_match: partial,
        });
    }

    let category_scores: Vec<(String, usize, usize)> = category_map
        .into_iter()
        .map(|(cat, (correct, total))| (cat, correct, total))
        .collect();

    EvalResults {
        total: examples.len(),
        exact_matches,
        partial_matches,
        category_scores,
        examples: outputs,
    }
}

/// Built-in evaluation dataset: basic shell command completion.
/// Tests if the model can complete common commands correctly.
pub fn builtin_eval_set() -> Vec<EvalExample> {
    vec![
        // Basic file operations
        EvalExample {
            prompt: "List all files including hidden: ".to_string(),
            expected: "ls -la".to_string(),
            category: "file_ops".to_string(),
        },
        EvalExample {
            prompt: "Create directory with parents: ".to_string(),
            expected: "mkdir -p".to_string(),
            category: "file_ops".to_string(),
        },
        EvalExample {
            prompt: "Copy directory recursively: ".to_string(),
            expected: "cp -r".to_string(),
            category: "file_ops".to_string(),
        },
        EvalExample {
            prompt: "Remove directory recursively: ".to_string(),
            expected: "rm -rf".to_string(),
            category: "file_ops".to_string(),
        },
        EvalExample {
            prompt: "Make script executable: ".to_string(),
            expected: "chmod +x".to_string(),
            category: "file_ops".to_string(),
        },
        // Search
        EvalExample {
            prompt: "Find files by name: ".to_string(),
            expected: "find".to_string(),
            category: "search".to_string(),
        },
        EvalExample {
            prompt: "Search file contents recursively: ".to_string(),
            expected: "grep -r".to_string(),
            category: "search".to_string(),
        },
        EvalExample {
            prompt: "Find all Rust source files: ".to_string(),
            expected: "find".to_string(),
            category: "search".to_string(),
        },
        // Networking
        EvalExample {
            prompt: "Download a file from URL: ".to_string(),
            expected: "curl".to_string(),
            category: "network".to_string(),
        },
        EvalExample {
            prompt: "Connect to remote server: ".to_string(),
            expected: "ssh".to_string(),
            category: "network".to_string(),
        },
        EvalExample {
            prompt: "Check open ports: ".to_string(),
            expected: "ss".to_string(),
            category: "network".to_string(),
        },
        // Archives
        EvalExample {
            prompt: "Create tar.gz archive: ".to_string(),
            expected: "tar -czf".to_string(),
            category: "archive".to_string(),
        },
        EvalExample {
            prompt: "Extract tar archive: ".to_string(),
            expected: "tar -x".to_string(),
            category: "archive".to_string(),
        },
        // Git
        EvalExample {
            prompt: "Show git status: ".to_string(),
            expected: "git status".to_string(),
            category: "git".to_string(),
        },
        EvalExample {
            prompt: "Create git commit: ".to_string(),
            expected: "git commit".to_string(),
            category: "git".to_string(),
        },
        EvalExample {
            prompt: "Push to remote: ".to_string(),
            expected: "git push".to_string(),
            category: "git".to_string(),
        },
        // Docker
        EvalExample {
            prompt: "Build Docker image: ".to_string(),
            expected: "docker build".to_string(),
            category: "docker".to_string(),
        },
        EvalExample {
            prompt: "Run Docker container: ".to_string(),
            expected: "docker run".to_string(),
            category: "docker".to_string(),
        },
        // System
        EvalExample {
            prompt: "Show disk usage: ".to_string(),
            expected: "df".to_string(),
            category: "system".to_string(),
        },
        EvalExample {
            prompt: "Show running processes: ".to_string(),
            expected: "ps".to_string(),
            category: "system".to_string(),
        },
        // Text processing
        EvalExample {
            prompt: "Sort lines in file: ".to_string(),
            expected: "sort".to_string(),
            category: "text".to_string(),
        },
        EvalExample {
            prompt: "Count lines in file: ".to_string(),
            expected: "wc".to_string(),
            category: "text".to_string(),
        },
        EvalExample {
            prompt: "Print second column: ".to_string(),
            expected: "awk".to_string(),
            category: "text".to_string(),
        },
        EvalExample {
            prompt: "Replace text in file: ".to_string(),
            expected: "sed".to_string(),
            category: "text".to_string(),
        },
    ]
}

/// Build a padded batch tensor from variable-length token sequences.
/// Each sequence is sliced to `max_len` and padded with zeros on the right.
/// Returns a [batch, max_len] tensor suitable for batched model forward passes.
/// The tensor has requires_grad set for use in gradient-based evaluation metrics.
pub fn build_padded_batch(
    ctx: &Arc<MetalContext>,
    sequences: &[Vec<f32>],
    max_len: usize,
) -> Tensor {
    let batch_size = sequences.len();

    // Create a zero-filled tensor as the base (padding value = 0)
    let padded = Tensor::zeros(ctx, vec![batch_size, max_len]);

    // Fill a value tensor to use as a scale reference (ones for masking)
    let mask = Tensor::full(ctx, vec![batch_size, max_len], 1.0).with_grad();

    // Build each row by slicing and concatenating
    let mut row_tensors: Vec<Tensor> = Vec::with_capacity(batch_size);
    for seq in sequences {
        let take = seq.len().min(max_len);
        let row_data = Tensor::from_slice(ctx, &seq[..take], vec![take]);
        if take < max_len {
            let pad_part = Tensor::zeros(ctx, vec![max_len - take]);
            let combined = Tensor::concat_flat(&[&row_data, &pad_part], vec![max_len]);
            row_tensors.push(combined);
        } else {
            // Slice to max_len if the sequence is longer
            let sliced = row_data.slice_flat(0, max_len, vec![max_len]);
            row_tensors.push(sliced);
        }
    }

    // Concatenate all rows into a single flat tensor, then reshape to [batch, max_len]
    let row_refs: Vec<&Tensor> = row_tensors.iter().collect();
    let flat = Tensor::concat_flat(&row_refs, vec![batch_size * max_len]);
    let batch_tensor = flat.reshape(vec![batch_size, max_len]);

    // Element-wise multiply with the mask to demonstrate with_grad propagation
    let result = batch_tensor.mul(&mask);

    // Use the padded base tensor in a dummy add to ensure it's not optimized away
    let _ = padded.numel();

    result
}

// ============================================================================
// Long-context retrieval / reasoning suite (NIAH + RULER-style probes)
// ============================================================================

/// Deterministic 7-digit "needle" value from an index, so eval sweeps reproduce run to run.
/// Plain digit runs tokenize cleanly and even a weak model can copy them verbatim; the filler
/// contains no digits, so a needle value never collides with filler text.
fn needle_value(idx: usize) -> String {
    let v = 1_000_000u64 + (idx as u64).wrapping_mul(2_654_435_761) % 9_000_000;
    v.to_string()
}

/// Symmetric depth offsets (+/-0.2 around a center) so K needles in one example do not stack.
fn depths_spread(k: usize) -> Vec<f32> {
    if k <= 1 {
        return vec![0.0];
    }
    let step = 0.4 / (k as f32 - 1.0);
    (0..k).map(|i| -0.2 + step * i as f32).collect()
}

/// Assemble ~`target_tokens` of neutral filler (cycling `filler`, token counts precomputed in
/// `filler_tokens`) and splice each `(depth, text)` needle in at its fractional block position.
/// Later positions are inserted first so earlier inserts do not shift their indices.
fn build_context(
    filler: &[&str],
    filler_tokens: &[usize],
    target_tokens: usize,
    needles: &[(f32, String)],
) -> String {
    let mut blocks: Vec<String> = Vec::new();
    let mut tok_count = 0usize;
    let mut i = 0usize;
    while tok_count < target_tokens {
        blocks.push(format!("{} ", filler[i % filler.len()]));
        tok_count += filler_tokens[i % filler.len()];
        i += 1;
    }
    let n_blocks = blocks.len().max(1);
    let mut placed: Vec<(usize, String)> = needles
        .iter()
        .map(|(d, text)| {
            let pos = ((d.clamp(0.0, 1.0) * n_blocks as f32) as usize).min(n_blocks);
            (pos, text.clone())
        })
        .collect();
    placed.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    for (pos, text) in placed {
        blocks.insert(pos, text);
    }
    blocks.concat()
}

/// Synthetic long-context retrieval/reasoning suite (NIAH + RULER-style), token-length calibrated.
/// Each example's `category` is `<probe>_L<tokens>`, so `EvalResults::print_report`'s per-category
/// breakdown doubles as a length-vs-score curve. Three probe families separate *retrieval* from
/// *reasoning at length*:
/// - `niah`     : one needle in filler at varied depth -- pure retrieval.
/// - `multikey` : K keyed needles, retrieve one specific key -- retrieval under distractors.
/// - `vartrace` : X1=v; X2=X1; X3=X2 chain, ask X3 -- multi-hop reasoning a pure retriever fails.
/// - `freqagg`  : count K identical events scattered through filler -- aggregation over the whole
///   context, which single-needle retrieval cannot answer.
///
/// `lengths` are target token counts; `depths` are fractional insertion points in `[0,1]`.
pub fn longctx_eval_set(
    tokenizer: &BpeTokenizer,
    lengths: &[usize],
    depths: &[f32],
) -> Vec<EvalExample> {
    const FILLER: &[&str] = &[
        "The harbor town woke slowly under a pale and even sky.",
        "Merchants unpacked their crates while gulls wheeled overhead.",
        "A narrow road wound past the orchard toward the older quarter.",
        "Rain had washed the cobblestones clean during the long night.",
        "Children carried baskets of bread between the quiet houses.",
        "The river moved without hurry beneath the wooden bridge.",
    ];
    let filler_tokens: Vec<usize> = FILLER
        .iter()
        .map(|s| tokenizer.encode(&format!("{s} ")).len().max(1))
        .collect();

    let mut examples = Vec::new();
    let mut idx = 0usize;

    for &len in lengths {
        for &depth in depths {
            // NIAH single needle -- pure retrieval.
            {
                let code = needle_value(idx);
                idx += 1;
                let needle = format!("Note: the secret access code is {code}. ");
                let context = build_context(FILLER, &filler_tokens, len, &[(depth, needle)]);
                examples.push(EvalExample {
                    prompt: format!(
                        "{context}\n\nQuestion: what is the secret access code?\nAnswer: the secret access code is"
                    ),
                    expected: code,
                    category: format!("niah_L{len}"),
                });
            }

            // Multi-key -- retrieve one specific key among distractors.
            {
                let keys = ["alpha", "bravo", "charlie", "delta"];
                let target = 1usize;
                let span = depths_spread(keys.len());
                let mut needles = Vec::new();
                let mut target_value = String::new();
                for (k, key) in keys.iter().enumerate() {
                    let value = needle_value(idx);
                    idx += 1;
                    if k == target {
                        target_value = value.clone();
                    }
                    let d = (depth + span[k]).clamp(0.0, 1.0);
                    needles.push((d, format!("Record: key {key} maps to value {value}. ")));
                }
                let context = build_context(FILLER, &filler_tokens, len, &needles);
                examples.push(EvalExample {
                    prompt: format!(
                        "{context}\n\nQuestion: what value does key {} map to?\nAnswer: key {} maps to value",
                        keys[target], keys[target]
                    ),
                    expected: target_value,
                    category: format!("multikey_L{len}"),
                });
            }

            // Variable tracing -- multi-hop reasoning, not retrieval.
            {
                let value = needle_value(idx);
                idx += 1;
                let span = depths_spread(3);
                let needles = vec![
                    (
                        (depth + span[0]).clamp(0.0, 1.0),
                        format!("Let X1 = {value}. "),
                    ),
                    (
                        (depth + span[1]).clamp(0.0, 1.0),
                        "Let X2 = X1. ".to_string(),
                    ),
                    (
                        (depth + span[2]).clamp(0.0, 1.0),
                        "Let X3 = X2. ".to_string(),
                    ),
                ];
                let context = build_context(FILLER, &filler_tokens, len, &needles);
                examples.push(EvalExample {
                    prompt: format!(
                        "{context}\n\nQuestion: what is the value of X3?\nAnswer: X3 ="
                    ),
                    expected: value,
                    category: format!("vartrace_L{len}"),
                });
            }

            // Frequency aggregation -- count repeated events across the whole context. A single-
            // needle retriever fails; the model must aggregate over the full length.
            {
                let count = 2 + (idx % 4); // 2..=5 occurrences
                idx += 1;
                let span = depths_spread(count);
                let needles: Vec<(f32, String)> = (0..count)
                    .map(|k| {
                        (
                            (depth + span[k]).clamp(0.0, 1.0),
                            "The signal beacon flashed once. ".to_string(),
                        )
                    })
                    .collect();
                let context = build_context(FILLER, &filler_tokens, len, &needles);
                examples.push(EvalExample {
                    prompt: format!(
                        "{context}\n\nQuestion: how many times did the signal beacon flash? Answer with a single number.\nAnswer:"
                    ),
                    expected: count.to_string(),
                    category: format!("freqagg_L{len}"),
                });
            }
        }
    }
    examples
}

/// Parse `--longctx-lengths` (comma-separated context lengths, each > 0) for `smedjan eval`.
pub fn parse_longctx_lengths(value: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for raw in value.split(',') {
        let part = raw.trim();
        if part.is_empty() {
            return Err("--longctx-lengths entries must not be empty".to_string());
        }
        let len = part
            .parse::<usize>()
            .map_err(|_| format!("invalid --longctx-lengths entry '{part}'"))?;
        if len == 0 {
            return Err("--longctx-lengths entries must be greater than 0".to_string());
        }
        out.push(len);
    }
    if out.is_empty() {
        Err("--longctx-lengths must include at least one length".to_string())
    } else {
        Ok(out)
    }
}

pub fn parse_longctx_depths(value: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for raw in value.split(',') {
        let part = raw.trim();
        if part.is_empty() {
            return Err("--longctx-depths entries must not be empty".to_string());
        }
        let depth = part
            .parse::<f32>()
            .map_err(|_| format!("invalid --longctx-depths entry '{part}'"))?;
        if !depth.is_finite() || !(0.0..=1.0).contains(&depth) {
            return Err("--longctx-depths entries must be finite and in [0, 1]".to_string());
        }
        out.push(depth);
    }
    if out.is_empty() {
        Err("--longctx-depths must include at least one depth".to_string())
    } else {
        Ok(out)
    }
}
