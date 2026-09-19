#include "models.h"
#include "gemma4-common.h"

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

// DiffusionGemma: block text-diffusion MoE on a Gemma-4 backbone. A single no-cache bidirectional
// forward over [prompt | canvas] reproduces the two-pass (causal encoder prefill + bidirectional
// decoder denoise, zero self-conditioning) result. Three things are region-aware, split at
// P = n_tokens - canvas_length (canvas = the last canvas_length positions):
//   1. input embeddings: prompt = embed*sqrt(n_embd); canvas = rmsnorm_noscale(same)
//   2. per-layer scalar: prompt = encoder scalar; canvas = decoder scalar
//   3. attention mask: prompt causal over prompt only; canvas bidirectional over all prompt+canvas
// The Gemma-4 backbone is identical to gemma4 (shared via gemma4-common.h).

// Region-aware additive mask for the unified [prompt | canvas] forward. Prompt queries are causal
// (SWA-clipped in sliding layers); canvas queries are bidirectional. Canvas->prompt reach: global
// layers see all prompt, sliding layers only the last (n_swa-1) prompt positions.
class llm_graph_input_attn_diffusion : public llm_graph_input_attn_no_cache {
public:
    llm_graph_input_attn_diffusion(const llama_hparams & hparams, const llama_cparams & cparams,
                                   int64_t n_prompt) :
        llm_graph_input_attn_no_cache(hparams, cparams), n_prompt(n_prompt) {}
    ~llm_graph_input_attn_diffusion() = default;

    void set_input(const llama_ubatch * ubatch) override {
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t P        = n_prompt;

        // swa clips keys outside the sliding window, but only for prompt (causal) queries.
        const auto fill = [&](auto * data, bool swa) {
            using T = std::remove_reference_t<decltype(*data)>;
            std::fill(data, data + n_tokens * n_tokens, llama_cast<T>(-INFINITY));
            for (int64_t q = 0; q < n_tokens; ++q) {
                const bool q_is_canvas = q >= P;
                const uint64_t row = q * n_tokens;
                // canvas->prompt sliding bound: last (n_swa-1) prompt positions (<= 0 for short prompts)
                const int64_t canvas_prompt_lo = P - (int64_t) hparams.n_swa + 1;
                for (int64_t k = 0; k < n_tokens; ++k) {
                    const bool k_is_canvas = k >= P;
                    bool allow;
                    if (q_is_canvas) {
                        if (swa) {
                            // sliding: last (n_swa-1) prompt + all canvas
                            allow = k_is_canvas || (k >= canvas_prompt_lo);
                        } else {
                            allow = true; // global: all prompt + canvas
                        }
                    } else {
                        // prompt query: causal over earlier prompt, never canvas
                        allow = (!k_is_canvas) && (k <= q);
                    }
                    if (allow && swa && !q_is_canvas &&
                        llama_hparams::is_masked_swa(hparams.n_swa, hparams.swa_type, k, q)) {
                        allow = false;
                    }
                    if (allow) {
                        data[row + k] = llama_cast<T>(0.0f);
                    }
                }
            }
        };

        GGML_ASSERT(self_kq_mask && ggml_backend_buffer_is_host(self_kq_mask->buffer));
        if (self_kq_mask->type == GGML_TYPE_F16) {
            fill((ggml_fp16_t *) self_kq_mask->data, false);
        } else {
            fill((float *) self_kq_mask->data, false);
        }

        if (self_kq_mask_swa) {
            GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask_swa->buffer));
            if (self_kq_mask_swa->type == GGML_TYPE_F16) {
                fill((ggml_fp16_t *) self_kq_mask_swa->data, true);
            } else {
                fill((float *) self_kq_mask_swa->data, true);
            }
        }
    }

    bool can_reuse(const llm_graph_params & /*params*/) override { return false; }

    int64_t n_prompt;
};

// Self-conditioning input: uploads the previous step's raw logits [n_vocab, C] for the canvas embedding.
class llm_graph_input_sc : public llm_graph_input_i {
public:
    llm_graph_input_sc(const float * src, int64_t n_vocab, int64_t C) :
        src(src), n_vocab(n_vocab), C(C) {}
    ~llm_graph_input_sc() = default;

    void set_input(const llama_ubatch * /*ubatch*/) override {
        if (sc_logits && src) {
            GGML_ASSERT(ggml_nelements(sc_logits) == n_vocab * C);
            ggml_backend_tensor_set(sc_logits, src, 0, (size_t) n_vocab * C * sizeof(float));
        }
    }

    bool can_reuse(const llm_graph_params & /*params*/) override { return false; }

    ggml_tensor * sc_logits = nullptr;
    const float * src;
    int64_t       n_vocab;
    int64_t       C;
};

// Decode-phase mask (prompt-KV caching): canvas queries over [cached prompt | fresh canvas (last C)].
// Full layers see all P prompt keys, [P+C, C]. Sliding layers get the last n_prompt_swa prompt positions
// [P - n_prompt_swa, P) (all P when every position is stored, the last n_swa-1 from a ring) and see the
// last (n_swa-1) of them, [n_prompt_swa+C, C].
class llm_graph_input_attn_diffusion_decode : public llm_graph_input_attn_no_cache {
public:
    llm_graph_input_attn_diffusion_decode(const llama_hparams & hparams, const llama_cparams & cparams,
                                          int64_t n_prompt, int64_t n_canvas, int64_t n_prompt_swa) :
        llm_graph_input_attn_no_cache(hparams, cparams), n_prompt(n_prompt), n_canvas(n_canvas),
        n_prompt_swa(n_prompt_swa) {}
    ~llm_graph_input_attn_diffusion_decode() = default;

    void set_input(const llama_ubatch * /*ubatch*/) override {
        const int64_t P = n_prompt;
        const int64_t C = n_canvas;
        const int64_t canvas_prompt_lo = P - (int64_t) hparams.n_swa + 1;

        // n_pk prompt keys, the first at position P - n_pk, then the C canvas keys. A row is `width` wide:
        // under flash attention K,V are zero-padded to a multiple of 256 keys and the padding stays -inf.
        // Every canvas query sees the same keys (bidirectional over the canvas; the window depends on the key
        // only), so build one row and copy it: this runs before every denoise step, over up to n_ctx keys.
        const auto fill = [&](auto * data, int64_t width, int64_t n_pk, bool swa) {
            using T = std::remove_reference_t<decltype(*data)>;
            const int64_t n_kv = n_pk + C;
            GGML_ASSERT(n_kv <= width);
            const T zero = llama_cast<T>(0.0f);
            const T ninf = llama_cast<T>(-INFINITY);
            for (int64_t k = 0; k < width; ++k) {
                const bool allow = k < n_kv && (k >= n_pk || !swa || P - n_pk + k >= canvas_prompt_lo);
                data[k] = allow ? zero : ninf;
            }
            for (int64_t q = 1; q < C; ++q) {            // canvas query (position P+q)
                std::memcpy(data + q * width, data, (size_t) width * sizeof(T));
            }
        };

        GGML_ASSERT(self_kq_mask && ggml_backend_buffer_is_host(self_kq_mask->buffer));
        if (self_kq_mask->type == GGML_TYPE_F16) {
            fill((ggml_fp16_t *) self_kq_mask->data, self_kq_mask->ne[0], P, false);
        } else {
            fill((float *) self_kq_mask->data, self_kq_mask->ne[0], P, false);
        }
        if (self_kq_mask_swa) {
            GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask_swa->buffer));
            if (self_kq_mask_swa->type == GGML_TYPE_F16) {
                fill((ggml_fp16_t *) self_kq_mask_swa->data, self_kq_mask_swa->ne[0], n_prompt_swa, true);
            } else {
                fill((float *) self_kq_mask_swa->data, self_kq_mask_swa->ne[0], n_prompt_swa, true);
            }
        }
    }

    bool can_reuse(const llm_graph_params & /*params*/) override { return false; }

    int64_t n_prompt;
    int64_t n_canvas;
    int64_t n_prompt_swa;
};

// Chunked-prefill mask: n_q prompt queries at [off, off+n_q) attend causally over keys [0, off+n_q)
// (prior chunks in the store + this chunk), with SWA clipping; off=0 is the single-shot causal prefill.
class llm_graph_input_attn_diffusion_prefill : public llm_graph_input_attn_no_cache {
public:
    llm_graph_input_attn_diffusion_prefill(const llama_hparams & hparams, const llama_cparams & cparams,
                                           int64_t off, int64_t n_q, int64_t n_prefix_swa) :
        llm_graph_input_attn_no_cache(hparams, cparams), off(off), n_q(n_q), n_prefix_swa(n_prefix_swa) {}
    ~llm_graph_input_attn_diffusion_prefill() = default;

    void set_input(const llama_ubatch * /*ubatch*/) override {
        // n_prefix earlier positions [off - n_prefix, off) then the chunk: key k is at position off - n_prefix + k.
        // Full layers get every earlier position (n_prefix = off); sliding layers read from a ring get only
        // the last n_prefix_swa (<= n_swa-1), which is all a chunk query can reach.
        // A row is `width` wide: under flash attention K,V are zero-padded to a multiple of 256 keys and the
        // padding stays -inf.
        const auto fill = [&](auto * data, int64_t width, int64_t n_prefix, bool swa) {
            using T = std::remove_reference_t<decltype(*data)>;
            const int64_t n_kv = n_prefix + n_q;
            const int64_t pos0 = off - n_prefix;
            GGML_ASSERT(n_kv <= width);
            std::fill(data, data + width * n_q, llama_cast<T>(-INFINITY));
            for (int64_t i = 0; i < n_q; ++i) {        // query local i -> global position off+i
                const int64_t  q   = off + i;
                const uint64_t row = i * width;
                for (int64_t k = 0; k < n_kv && pos0 + k <= q; ++k) {  // causal
                    if (swa && llama_hparams::is_masked_swa(hparams.n_swa, hparams.swa_type, pos0 + k, q)) {
                        continue;                       // sliding layers clip keys outside the window
                    }
                    data[row + k] = llama_cast<T>(0.0f);
                }
            }
        };

        GGML_ASSERT(self_kq_mask && ggml_backend_buffer_is_host(self_kq_mask->buffer));
        if (self_kq_mask->type == GGML_TYPE_F16) {
            fill((ggml_fp16_t *) self_kq_mask->data, self_kq_mask->ne[0], off, false);
        } else {
            fill((float *) self_kq_mask->data, self_kq_mask->ne[0], off, false);
        }
        if (self_kq_mask_swa) {
            GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask_swa->buffer));
            if (self_kq_mask_swa->type == GGML_TYPE_F16) {
                fill((ggml_fp16_t *) self_kq_mask_swa->data, self_kq_mask_swa->ne[0], n_prefix_swa, true);
            } else {
                fill((float *) self_kq_mask_swa->data, self_kq_mask_swa->ne[0], n_prefix_swa, true);
            }
        }
    }

    bool can_reuse(const llm_graph_params & /*params*/) override { return false; }

    int64_t off;
    int64_t n_q;
    int64_t n_prefix_swa;
};

void llama_model_diffusion_gemma::load_arch_hparams(llama_model_loader & ml) {
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, hparams.n_layer());

    // bidirectional decoder; the forward fills its own region-aware mask
    hparams.causal_attn = false;

    hparams.f_attention_scale = 1.0f; // Gemma4 uses self.scaling = 1.0 (no pre-attn scaling)

    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,          hparams.rope_freq_base_train_swa, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA,    hparams.n_embd_head_k_swa);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,  hparams.n_embd_head_v_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);

    // canvas_length splits the forward (P = n_tokens - canvas_length); must be positive
    ml.get_key(LLM_KV_DIFFUSION_CANVAS_LENGTH, canvas_length);
    if (canvas_length <= 0) {
        throw std::runtime_error("DiffusionGemma requires a positive diffusion.canvas_length");
    }

    switch (hparams.n_layer()) {
        case 30: type = LLM_TYPE_26B_A4B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_diffusion_gemma::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_ff_exp = hparams.n_ff_exp();

    if (n_embd_head_k != n_embd_head_v) {
        throw std::runtime_error("DiffusionGemma requires n_embd_head_k == n_embd_head_v");
    }
    if (hparams.n_embd_head_k_swa != hparams.n_embd_head_v_swa) {
        throw std::runtime_error("DiffusionGemma requires n_embd_head_k_swa == n_embd_head_v_swa");
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // lm_head is tied to the (decoder) token embeddings
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

    // self-conditioning gated MLP (optional; unused in the zero-SC exactness forward)
    sc_pre_norm = create_tensor(tn(LLM_TENSOR_SC_PRE_NORM, "weight"), {n_embd}, TENSOR_NOT_REQUIRED);
    sc_gate     = create_tensor(tn(LLM_TENSOR_SC_GATE,     "weight"), {n_embd, n_ff}, TENSOR_NOT_REQUIRED);
    sc_up       = create_tensor(tn(LLM_TENSOR_SC_UP,       "weight"), {n_embd, n_ff}, TENSOR_NOT_REQUIRED);
    sc_down     = create_tensor(tn(LLM_TENSOR_SC_DOWN,     "weight"), {n_ff, n_embd}, TENSOR_NOT_REQUIRED);

    int rope_freqs_flag = 0;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_embd_k    = hparams.n_embd_k_gqa(i);
        const int64_t n_embd_v    = hparams.n_embd_v_gqa(i);

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        // global layers have no v_proj -> value reuses k_proj
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head * n_head}, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, n_embd_k}, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, n_embd_v}, TENSOR_NOT_REQUIRED);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head * n_head, n_embd}, 0);

        layer.attn_q_norm    = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,    "weight", i), {n_embd_head}, 0);
        layer.attn_k_norm    = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,    "weight", i), {n_embd_head}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // per-layer scalars: decoder (canvas) + encoder (prompt)
        layer.out_scale     = create_tensor(tn(LLM_TENSOR_LAYER_OUT_SCALE,     "weight", i), {1u}, 0);
        layer.enc_out_scale = create_tensor(tn(LLM_TENSOR_ENC_LAYER_OUT_SCALE, "weight", i), {1u}, 0);

        if (!hparams.is_swa(i)) {
            // full_attention layers use rope_freqs for proportional rope
            layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), {n_embd_head/2}, rope_freqs_flag);
            rope_freqs_flag = TENSOR_DUPLICATED;
        }

        // dense gated MLP = the shared expert
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // MoE router + experts
        layer.ffn_gate_inp   = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_gate_inp_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "scale",  i), {n_embd}, 0);

        layer.ffn_pre_norm_2  = create_tensor(tn(LLM_TENSOR_FFN_PRE_NORM_2,  "weight", i), {n_embd}, 0);
        layer.ffn_post_norm_1 = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM_1, "weight", i), {n_embd}, 0);
        layer.ffn_post_norm_2 = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM_2, "weight", i), {n_embd}, 0);

        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, n_ff_exp * 2, n_expert}, TENSOR_NOT_REQUIRED);
        if (layer.ffn_gate_up_exps == nullptr) {
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
        }
        layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
        // per-expert scale (router.per_expert_scale) is loaded as ffn_down_exps_s
    }
}

// fwd decl: lazily build the transposed/dequantized SC soft-embedding weight (defined below)
static void dg_ensure_sc_embT(const llama_model_diffusion_gemma & m);
// fwd decl: lazily (re)allocate the device-resident prev-step canvas-logits buffer for device SC (defined below)
static void dg_ensure_sc_dev(const llama_model_diffusion_gemma & m, int64_t C);
// fwd decl: lazily (re)allocate the device-resident prompt-KV store (per-layer K,V, grow-only) at the given
// element type and sliding-layer ring size (0 = every position). Allocated from the graph, where n_ubatch is known.
static void dg_ensure_pkv_store(const llama_model_diffusion_gemma & m, int64_t P, ggml_type type, int64_t ring);

// Sliding-window layers keep a ring of rows instead of every prompt position (see pkv_ring), whenever the
// model has a window. Shared by the graph and llama_diffusion_fa_turn_bytes.
static bool dg_swa_window_on(const llama_hparams & hp) {
    return hp.swa_type != LLAMA_SWA_TYPE_NONE && hp.n_swa > 1;
}

std::unique_ptr<llm_graph_context> llama_model_diffusion_gemma::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_diffusion_gemma::graph::graph(const llama_model & model, const llm_graph_params & params) :
        llm_graph_context(params),
        model(model) {
    ggml_tensor * cur;
    ggml_tensor * inpL;

    const auto & dmodel = (const llama_model_diffusion_gemma &) model;
    const auto   phase  = dmodel.pkv_phase;
    const bool is_prefill = (phase == llama_model_diffusion_gemma::PKV_PREFILL);
    const bool is_decode  = (phase == llama_model_diffusion_gemma::PKV_DECODE);

    const int64_t canvas_length = dmodel.canvas_length;
    // Region split P|C. UNIFIED: prompt = first (n_tokens - canvas_length), canvas = last canvas_length
    // (P=0 for tiny warmup graphs). PREFILL: all prompt. DECODE: all canvas, P = cached prompt length.
    int64_t P, C;
    if (is_decode) {
        P = dmodel.pkv_P;
        C = n_tokens;
    } else if (is_prefill) {
        P = n_tokens;
        C = 0;
    } else {
        P = (canvas_length > 0 && n_tokens > canvas_length) ? (n_tokens - canvas_length) : 0;
        C = n_tokens - P;
    }

    // PREFILL processes one prompt chunk of n_tokens queries starting at global position prefill_off; its
    // keys span [0, prefill_off + n_tokens) (prior chunks live in the store, this chunk is fresh).
    const int64_t prefill_off = is_prefill ? dmodel.pkv_prefill_off : 0;

    // Allocate the store on the first PREFILL chunk, sized to the whole prompt (pkv_P). DECODE only reads a
    // prior store.
    if (is_prefill && dmodel.pkv_P > 0) {
        // F16 halves the persistent store. Precision-neutral in practice: measured indistinguishable from a
        // ~1e-6 relative perturbation of an F32 store, and finer than the bf16 KV of the reference.
        const ggml_type store_type = GGML_TYPE_F16;
        // Ring rows for sliding layers: the window (n_swa-1) plus one prefill chunk (n_ubatch), which keeps a
        // chunk's reads [off-(n_swa-1), off) and writes [off, off+n_ubatch) on disjoint rows.
        const int64_t ring = dg_swa_window_on(hparams) ? (int64_t) hparams.n_swa - 1 + (int64_t) cparams.n_ubatch : 0;
        // With the ring only the full-attention layers grow per position (20 KiB/token at 26B-A4B), so size the
        // store for the whole context once. It then survives from one block's PREFILL to the next, which only
        // has to add the canvas just committed (llama_diffusion_pkv_generation). The FA sizing counts it so.
        const int64_t cap  = ring > 0 ? std::max<int64_t>(dmodel.pkv_P, (int64_t) cparams.n_ctx) : dmodel.pkv_P;
        dg_ensure_pkv_store(dmodel, cap, store_type, ring);
    }

    // guard the prompt-KV store is allocated and large enough (misuse fails loudly, not OOB)
    if (is_prefill || is_decode) {
        const int64_t need = is_prefill ? (prefill_off + n_tokens) : P;
        GGML_ASSERT(!dmodel.pkv_k.empty() && !dmodel.pkv_v.empty() && dmodel.pkv_cap >= need &&
                    "DiffusionGemma prompt-KV store not allocated/sized for this phase");
    }

    // Canvas input embedding = rms_norm_noscale(embed*sqrt(n_embd) [+ self-conditioning]). Shared by
    // UNIFIED canvas rows and the DECODE batch. Zero SC -> exactness forward.
    auto dg_canvas_embed = [&](ggml_tensor * canvas) -> ggml_tensor * {
        // build the SC subgraph whenever SC is enabled (reserve covers it; upload only when a buffer is set)
        if (dmodel.sc_enabled) {
            const int64_t Cc      = canvas->ne[1];
            const int64_t n_vocab = model.tok_embd->ne[1];
            canvas = ggml_cont(ctx0, canvas);

            // previous step's raw logits [n_vocab, Cc]
            ggml_tensor * sc_logits;
            if (dmodel.sc_device_resident) {
                // device-resident: read the persistent sc_dev buffer the prior step's lm_head wrote into
                // (see the ggml_cpy after t_logits below). No host input/upload. Values are identical to
                // the host path, so the SC math and the forward stay bit-for-bit the same.
                dg_ensure_sc_dev(dmodel, Cc);
                sc_logits = dmodel.sc_dev;
            } else {
                auto inp_sc = std::make_unique<llm_graph_input_sc>(dmodel.sc_logits_ptr, n_vocab, Cc);
                inp_sc->sc_logits = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_vocab, Cc);
                ggml_set_input(inp_sc->sc_logits);
                sc_logits = inp_sc->sc_logits;
                res->add_input(std::move(inp_sc));
            }

            // raw/temperature, then softmax over vocab (fp32)
            ggml_tensor * probs = ggml_soft_max(ctx0, ggml_scale(ctx0, sc_logits, dmodel.sc_temp_inv));
            // soft_emb = (softmax @ embed_tokens) * embed_scale. sc_embT is the embedding transposed/
            // dequantized once on-device (dg_ensure_sc_embT) so the per-step cost is one matmul vs a weight.
            dg_ensure_sc_embT(dmodel);
            // The reduction runs over the whole vocabulary into a small [n_embd, Cc] result, which a GEMM
            // tiles too coarsely to fill the GPU (rocBLAS without hipBLASLt: 108 ms of a ~220 ms step on
            // gfx1201). Split K: one batched matmul over 32 vocabulary slices, then add the slices. Same sum,
            // different order. A vocabulary that does not split evenly into slices of at least 512 keeps the
            // single matmul.
            const int64_t sk_want = 32;
            const int64_t n_split = (n_vocab % sk_want == 0 && n_vocab / sk_want >= 512) ? sk_want : 1;
            ggml_tensor * soft;
            if (n_split > 1) {
                const int64_t slice = n_vocab / n_split;
                ggml_tensor * a = ggml_view_3d(ctx0, dmodel.sc_embT, slice, dmodel.sc_embT->ne[1], n_split,
                                               dmodel.sc_embT->nb[1], slice * dmodel.sc_embT->nb[0], 0);
                ggml_tensor * b = ggml_view_3d(ctx0, probs, slice, Cc, n_split,
                                               probs->nb[1], slice * probs->nb[0], 0);
                ggml_tensor * parts = ggml_mul_mat(ctx0, a, b);                          // [n_embd, Cc, n_split]
                parts = ggml_cont(ctx0, ggml_permute(ctx0, parts, 1, 2, 0, 3));          // [n_split, n_embd, Cc]
                soft  = ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, parts), parts->ne[1], parts->ne[2]);
            } else {
                soft = ggml_mul_mat(ctx0, dmodel.sc_embT, probs);                        // [n_embd, Cc]
            }
            soft = ggml_scale(ctx0, soft, sqrtf((float) n_embd));
            // SC gated MLP: pre_norm (plain weight) -> down( gelu_tanh(gate) * up )
            ggml_tensor * normed = build_norm(soft, model.sc_pre_norm, nullptr, LLM_NORM_RMS, -1);
            ggml_tensor * g  = ggml_gelu(ctx0, ggml_mul_mat(ctx0, model.sc_gate, normed)); // [n_ff, Cc]
            ggml_tensor * u  = ggml_mul_mat(ctx0, model.sc_up, normed);                    // [n_ff, Cc]
            ggml_tensor * sc_sig = ggml_mul_mat(ctx0, model.sc_down, ggml_mul(ctx0, g, u)); // [n_embd, Cc]
            sc_sig = ggml_scale(ctx0, sc_sig, dmodel.sc_use); // runtime {0,1} gate (0 == first step)
            canvas = ggml_add(ctx0, canvas, sc_sig);
            canvas = ggml_rms_norm(ctx0, canvas, hparams.f_norm_rms_eps); // post_norm, no scale
        } else {
            canvas = ggml_rms_norm(ctx0, canvas, hparams.f_norm_rms_eps); // no scale (zero-SC)
        }
        return canvas;
    };

    inpL = build_inp_embd(model.tok_embd);
    inpL = ggml_scale(ctx0, inpL, sqrtf((float) n_embd)); // embed_scale = sqrt(n_embd) (ScaledWordEmbedding)
    cb(inpL, "inp_scaled", -1);

    if (is_prefill) {
        // prompt-only (encoder): scaled embedding feeds the layers directly
    } else if (is_decode) {
        // canvas-only (decoder)
        inpL = dg_canvas_embed(inpL);
    } else if (P > 0 && P < n_tokens) {
        ggml_tensor * prompt = ggml_view_2d(ctx0, inpL, n_embd, P, inpL->nb[1], 0);
        ggml_tensor * canvas = ggml_view_2d(ctx0, inpL, n_embd, C, inpL->nb[1], P * inpL->nb[1]);
        canvas = dg_canvas_embed(canvas);
        inpL = ggml_concat(ctx0, ggml_cont(ctx0, prompt), ggml_cont(ctx0, canvas), 1);
    } else {
        // pure-canvas (no prompt) path
        inpL = ggml_rms_norm(ctx0, inpL, hparams.f_norm_rms_eps);
    }
    cb(inpL, "inp_region", -1);

    ggml_tensor * inp_pos = build_inp_pos();

    // region-aware no-cache mask. DECODE: rectangular [P+C keys, C queries] over cached prompt + fresh
    // canvas K,V. PREFILL: rectangular [prefill_off+n_tokens keys, n_tokens queries], causal over the chunk
    // + prior chunks. UNIFIED: square [n_tokens, n_tokens] region-aware (prompt causal, canvas bidirectional).
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
    // Earlier prompt positions a sliding layer attends to: all of them when every position is stored, the
    // last (n_swa-1) from a ring (pkv_ring) - which is every position such a query can reach.
    const int64_t swa_reach = (int64_t) hparams.n_swa - 1;
    const bool    swa_ring  = (is_prefill || is_decode) && dmodel.pkv_ring > 0;
    // Flash attention's gqa-optimised kernels - the only GPU kernels for the 512-wide heads of the full layers
    // - need the key count to be a multiple of FATTN_KQ_STRIDE (256); pad K,V with zero rows and the mask
    // with -inf columns, which contribute exactly nothing.
    const int64_t kv_pad = cparams.flash_attn ? 256 : 1;
    llm_graph_input_attn_no_cache * inp_attn = nullptr;
    if (is_decode) {
        const int64_t n_kv     = P + C;
        const int64_t n_pk_swa = swa_ring ? std::min(P, swa_reach) : P;
        auto uptr = std::make_unique<llm_graph_input_attn_diffusion_decode>(hparams, cparams, P, C, n_pk_swa);
        uptr->self_kq_mask = ggml_new_tensor_4d(ctx0, type_mask, GGML_PAD(n_kv, kv_pad), C, 1, 1);
        ggml_set_input(uptr->self_kq_mask);
        uptr->self_kq_mask_cnv = uptr->self_kq_mask;
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            uptr->self_kq_mask_swa = ggml_new_tensor_4d(ctx0, type_mask, GGML_PAD(n_pk_swa + C, kv_pad), C, 1, 1);
            ggml_set_input(uptr->self_kq_mask_swa);
            uptr->self_kq_mask_swa_cnv = uptr->self_kq_mask_swa;
        }
        inp_attn = (llm_graph_input_attn_no_cache *) res->add_input(std::move(uptr));
    } else if (is_prefill) {
        const int64_t n_kv         = prefill_off + n_tokens;
        const int64_t n_prefix_swa = swa_ring ? std::min(prefill_off, swa_reach) : prefill_off;
        auto uptr = std::make_unique<llm_graph_input_attn_diffusion_prefill>(hparams, cparams, prefill_off, n_tokens,
                                                                             n_prefix_swa);
        uptr->self_kq_mask = ggml_new_tensor_4d(ctx0, type_mask, GGML_PAD(n_kv, kv_pad), n_tokens, 1, 1);
        ggml_set_input(uptr->self_kq_mask);
        uptr->self_kq_mask_cnv = uptr->self_kq_mask;
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            uptr->self_kq_mask_swa =
                ggml_new_tensor_4d(ctx0, type_mask, GGML_PAD(n_prefix_swa + n_tokens, kv_pad), n_tokens, 1, 1);
            ggml_set_input(uptr->self_kq_mask_swa);
            uptr->self_kq_mask_swa_cnv = uptr->self_kq_mask_swa;
        }
        inp_attn = (llm_graph_input_attn_no_cache *) res->add_input(std::move(uptr));
    } else {
        auto uptr = std::make_unique<llm_graph_input_attn_diffusion>(hparams, cparams, P);
        uptr->self_kq_mask = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
        ggml_set_input(uptr->self_kq_mask);
        uptr->self_kq_mask_cnv = uptr->self_kq_mask;
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            uptr->self_kq_mask_swa = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
            ggml_set_input(uptr->self_kq_mask_swa);
            uptr->self_kq_mask_swa_cnv = uptr->self_kq_mask_swa;
        }
        inp_attn = (llm_graph_input_attn_no_cache *) res->add_input(std::move(uptr));
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const int64_t n_embd_head = hparams.n_embd_head_k(il);
        GGML_ASSERT(n_embd_head == hparams.n_embd_head_v(il));
        const int64_t n_head_kv = hparams.n_head_kv(il);

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // Q/K/V + q/k-norm + partial rope: shared Gemma-4 backbone (gemma4-common.h)
        ggml_tensor * Qcur = gemma4_build_q(*this, model, cur, inp_pos, il);
        llm_graph_qkv kv   = gemma4_build_kv(*this, model, cur, inp_pos, il);
        ggml_tensor * Kcur = kv.k;
        ggml_tensor * Vcur = kv.v;

        // The store is F16. The fresh K,V stay F32: the store WRITE is an F32->store-type cpy, but the prefix
        // READ is cast back to F32 because the CUDA concat op is F32-only (FA re-casts to F16 itself).
        // cast_kv() would be a no-op for an F32 store.
        const auto cast_kv = [&](ggml_tensor * t) {
            return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx0, t, GGML_TYPE_F32);
        };

        // Store addressing. A full layer keeps position p at row p. A sliding layer with a ring keeps it at
        // row p mod rows, so a run of positions is at most two contiguous row ranges, returned in position
        // order as (first row, count).
        const bool layer_ring = swa_ring && hparams.is_swa(il);
        const auto store_ranges = [&](const ggml_tensor * store, int64_t pos, int64_t len) {
            std::vector<std::pair<int64_t, int64_t>> ranges;
            if (!layer_ring) {
                ranges.emplace_back(pos, len);
                return ranges;
            }
            const int64_t rows  = store->ne[2];
            GGML_ASSERT(len <= rows && "prompt-KV ring smaller than the positions requested");
            const int64_t row   = pos % rows;
            const int64_t first = std::min(len, rows - row);
            ranges.emplace_back(row, first);
            if (len > first) {
                ranges.emplace_back(0, len - first);
            }
            return ranges;
        };
        const auto store_rows = [&](ggml_tensor * store, int64_t row, int64_t n) {
            return ggml_view_3d(ctx0, store, n_embd_head, n_head_kv, n, store->nb[1], store->nb[2],
                                (size_t) row * store->nb[2]);
        };
        // positions [pos, pos+len) as one F32 tensor
        const auto store_read = [&](ggml_tensor * store, int64_t pos, int64_t len) {
            ggml_tensor * out = nullptr;
            for (const auto & [row, n] : store_ranges(store, pos, len)) {
                ggml_tensor * part = cast_kv(store_rows(store, row, n));
                out = out ? ggml_concat(ctx0, out, part, 2) : part;
            }
            return out;
        };
        // fresh K or V (dim 2 = positions [pos, pos+ne2)) into the store, F32 -> store type
        const auto store_write = [&](ggml_tensor * fresh, ggml_tensor * store, int64_t pos) {
            int64_t done = 0;
            for (const auto & [row, n] : store_ranges(store, pos, fresh->ne[2])) {
                ggml_tensor * src = ggml_view_3d(ctx0, fresh, fresh->ne[0], fresh->ne[1], n, fresh->nb[1],
                                                 fresh->nb[2], (size_t) done * fresh->nb[2]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, store_rows(store, row, n)));
                done += n;
            }
        };

        // zero-pad K or V (dim 2 = keys) to the mask's padded width (flash attention; no-op otherwise)
        const auto pad_keys = [&](ggml_tensor * t) {
            const int64_t n      = t->ne[2];
            const int64_t padded = GGML_PAD(n, kv_pad);
            if (padded == n) {
                return t;
            }
            return ggml_pad(ctx0, ggml_is_contiguous(t) ? t : ggml_cont(ctx0, t), 0, 0, (int) (padded - n), 0);
        };

        if (is_prefill) {
            // PREFILL: persist this chunk's K,V (positions [prefill_off, prefill_off+n_tokens)) for later chunks
            // and the block's DECODE steps, and attend causally over the earlier positions this layer keeps
            // plus the chunk. The rows read and the rows written are disjoint (a ring holds the reach plus a
            // whole chunk), so their order inside the graph does not matter.
            const int64_t n_prefix = layer_ring ? std::min(prefill_off, swa_reach) : prefill_off;
            // the rows read and the rows written must not alias: a ring holds the reach plus a whole chunk
            GGML_ASSERT(!layer_ring || n_prefix + n_tokens <= dmodel.pkv_k[il]->ne[2] ||
                        prefill_off + n_tokens <= dmodel.pkv_k[il]->ne[2]);
            store_write(Kcur, dmodel.pkv_k[il], prefill_off);
            store_write(Vcur, dmodel.pkv_v[il], prefill_off);
            ggml_tensor * Kfull = Kcur;
            ggml_tensor * Vfull = Vcur;
            if (n_prefix > 0) {
                Kfull = ggml_concat(ctx0, store_read(dmodel.pkv_k[il], prefill_off - n_prefix, n_prefix), Kcur, 2);
                Vfull = ggml_concat(ctx0, store_read(dmodel.pkv_v[il], prefill_off - n_prefix, n_prefix), Vcur, 2);
            }
            cur = build_attn(inp_attn, model.layers[il].wo, nullptr, nullptr,
                             Qcur, pad_keys(Kfull), pad_keys(Vfull), nullptr, nullptr, nullptr,
                             hparams.f_attention_scale, il);
        } else if (is_decode) {
            // DECODE: prepend the cached prompt K,V this layer keeps (all P, or the last n_swa-1 of a ring) to
            // the fresh canvas K,V
            const int64_t n_prefix = layer_ring ? std::min(P, swa_reach) : P;
            ggml_tensor * Kfull = ggml_concat(ctx0, store_read(dmodel.pkv_k[il], P - n_prefix, n_prefix), Kcur, 2);
            ggml_tensor * Vfull = ggml_concat(ctx0, store_read(dmodel.pkv_v[il], P - n_prefix, n_prefix), Vcur, 2);
            cur = build_attn(inp_attn, model.layers[il].wo, nullptr, nullptr,
                             Qcur, pad_keys(Kfull), pad_keys(Vfull), nullptr, nullptr, nullptr,
                             hparams.f_attention_scale, il);
        } else {
            cur = build_attn(inp_attn, model.layers[il].wo, nullptr, nullptr,
                             Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                             hparams.f_attention_scale, il);
        }

        // unlike AR gemma4, no inp_out_ids row-selection mid-stack: every canvas row's logits are needed

        cur = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * attn_out = ggml_add(ctx0, cur, inpL);
        cb(attn_out, "attn_out", il);

        // dense-MLP + 128-expert MoE + ffn_post_norm + residual: shared Gemma-4 backbone (gemma4-common.h)
        cur = gemma4_build_ffn_moe(*this, model, attn_out, il);

        // region-aware per-layer scalar: prompt * encoder scalar, canvas * decoder scalar
        if (is_prefill) {
            cur = ggml_mul(ctx0, cur, model.layers[il].enc_out_scale);
        } else if (is_decode) {
            cur = ggml_mul(ctx0, cur, model.layers[il].out_scale);
        } else if (P > 0 && P < n_tokens) {
            ggml_tensor * prompt = ggml_view_2d(ctx0, cur, n_embd, P, cur->nb[1], 0);
            ggml_tensor * canvas = ggml_view_2d(ctx0, cur, n_embd, C, cur->nb[1], P * cur->nb[1]);
            prompt = ggml_mul(ctx0, ggml_cont(ctx0, prompt), model.layers[il].enc_out_scale);
            canvas = ggml_mul(ctx0, ggml_cont(ctx0, canvas), model.layers[il].out_scale);
            cur = ggml_concat(ctx0, prompt, canvas, 1);
        } else {
            cur = ggml_mul(ctx0, cur, model.layers[il].out_scale);
        }
        cb(cur, "out_scaled", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);

    // device SC: persist this step's canvas logits (last C rows) into sc_dev for the next step to read on-
    // device, no host round-trip. The cpy is downstream of the SC read in the DAG, so topo order runs
    // read-before-write on the single buffer (no hazard). F32->F32 = the exact bytes the host path uploads.
    if (dmodel.sc_enabled && dmodel.sc_device_resident && C > 0) {
        dg_ensure_sc_dev(dmodel, C);
        const int64_t n_out   = cur->ne[1];
        const int64_t n_vocab = cur->ne[0];
        GGML_ASSERT(n_out >= C && "device SC expects the canvas rows to be present in the output logits");
        ggml_tensor * canvas_logits = ggml_view_2d(ctx0, cur, n_vocab, C,
                                                   cur->nb[1], (n_out - C) * cur->nb[1]);
        ggml_tensor * sc_cpy = ggml_cpy(ctx0, canvas_logits, dmodel.sc_dev);
        ggml_build_forward_expand(gf, sc_cpy);
    }
}

// Public API: set per-request self-conditioning (no-op on other models). sc_logits is borrowed and
// must stay valid through the next llama_decode (when the graph uploads it).
void llama_diffusion_set_sc(struct llama_model * model, const float * sc_logits,
                            float use_sc, float temp_inv, bool enabled) {
    auto * dm = dynamic_cast<llama_model_diffusion_gemma *>(model);
    if (!dm) {
        return;
    }
    dm->sc_logits_ptr = sc_logits;
    dm->sc_use        = use_sc;
    dm->sc_temp_inv   = temp_inv;
    dm->sc_enabled    = enabled;
}

// Public API: opt into device-resident self-conditioning (no-op on other models). See llama.h.
void llama_diffusion_set_device_sc(struct llama_model * model, bool enabled) {
    auto * dm = dynamic_cast<llama_model_diffusion_gemma *>(model);
    if (!dm) {
        return;
    }
    dm->sc_device_resident = enabled;
}

// Stage-1 device sampling entry. Fetches the CUDA backend's dense sampler via the backend-reg proc address
// (keeps the llama<->ggml-cuda link at the existing backend boundary) and runs it on sc_dev. Returns false
// for non-DiffusionGemma / no sc_dev / non-CUDA(/ROCm/MUSA) builds so the caller falls back to the host path.
typedef bool (*dg_cuda_sample_fn)(struct ggml_tensor *, const float *, int *, float *, int *, int, float);

bool llama_diffusion_device_sample(const struct llama_model * model, const float * u, int * argmax,
                                   float * entropy, int * sampled, int n_tokens, float inv_temp) {
    const auto * dm = dynamic_cast<const llama_model_diffusion_gemma *>(model);
    if (!dm || dm->sc_dev == nullptr || !u || !argmax || !entropy || !sampled || n_tokens <= 0) {
        return false;
    }
    // The ggml-cuda backend registers under a build-specific name (CUDA / ROCm / MUSA) but exports the same
    // diffusion-sample proc address from a single source, so probe all three to reach the device sampler on
    // HIP and MUSA builds too.
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (!reg) { reg = ggml_backend_reg_by_name("ROCm"); }
    if (!reg) { reg = ggml_backend_reg_by_name("MUSA"); }
    if (!reg) {
        return false;
    }
    static dg_cuda_sample_fn fn =
        (dg_cuda_sample_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_diffusion_sample");
    if (!fn) {
        return false;
    }
    return fn(dm->sc_dev, u, argmax, entropy, sampled, n_tokens, inv_temp);
}

llama_model_diffusion_gemma::~llama_model_diffusion_gemma() {
    if (pkv_buf) { ggml_backend_buffer_free(pkv_buf); pkv_buf = nullptr; }
    if (pkv_ctx) { ggml_free(pkv_ctx); pkv_ctx = nullptr; }
    if (sc_embT_buf) { ggml_backend_buffer_free(sc_embT_buf); sc_embT_buf = nullptr; }
    if (sc_embT_ctx) { ggml_free(sc_embT_ctx); sc_embT_ctx = nullptr; }
    if (sc_dev_buf)  { ggml_backend_buffer_free(sc_dev_buf);  sc_dev_buf  = nullptr; }
    if (sc_dev_ctx)  { ggml_free(sc_dev_ctx);  sc_dev_ctx  = nullptr; }
}

// Build the SC soft-embedding weight once: tok_embd dequantized + transposed to [n_vocab, n_embd] F16
// in a device weights buffer, so the per-step SC matmul runs on-device instead of on the CPU.
static void dg_ensure_sc_embT(const llama_model_diffusion_gemma & m) {
    if (m.sc_embT != nullptr) {
        return;
    }
    ggml_tensor * src = m.tok_embd;
    GGML_ASSERT(src != nullptr);
    const int64_t n_embd  = src->ne[0];
    const int64_t n_vocab = src->ne[1];

    ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, /*.no_alloc =*/ true };
    m.sc_embT_ctx = ggml_init(ip);
    GGML_ASSERT(m.sc_embT_ctx != nullptr);
    m.sc_embT = ggml_new_tensor_2d(m.sc_embT_ctx, GGML_TYPE_F16, n_vocab, n_embd);
    ggml_set_name(m.sc_embT, "sc_embT");

    ggml_backend_dev_t dev = m.dev_layer(0);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
    m.sc_embT_buf = ggml_backend_alloc_ctx_tensors_from_buft(m.sc_embT_ctx, buft);
    GGML_ASSERT(m.sc_embT_buf != nullptr);
    ggml_backend_buffer_set_usage(m.sc_embT_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // dequantize each row on the host and scatter the transpose into F16
    const ggml_type st       = src->type;
    const size_t    row_size = ggml_row_size(st, n_embd);
    std::vector<char> host_src((size_t) row_size * n_vocab);
    ggml_backend_tensor_get(src, host_src.data(), 0, host_src.size());

    std::vector<ggml_fp16_t> dstT((size_t) n_vocab * n_embd);
    const ggml_type_traits * tr = ggml_get_type_traits(st);

    const unsigned hw  = std::thread::hardware_concurrency();
    const unsigned nth = std::max(1u, std::min(hw ? hw : 1u, 32u));
    auto worker = [&](int64_t v0, int64_t v1) {
        std::vector<float> tmp(n_embd);
        for (int64_t v = v0; v < v1; ++v) {
            const char * row = host_src.data() + (size_t) v * row_size;
            if (st == GGML_TYPE_F32) {
                std::memcpy(tmp.data(), row, (size_t) n_embd * sizeof(float));
            } else {
                tr->to_float(row, tmp.data(), n_embd);
            }
            for (int64_t e = 0; e < n_embd; ++e) {
                dstT[(size_t) e * n_vocab + v] = ggml_fp32_to_fp16(tmp[e]);
            }
        }
    };
    std::vector<std::thread> pool;
    const int64_t chunk = (n_vocab + nth - 1) / nth;
    for (unsigned t = 0; t < nth; ++t) {
        const int64_t v0 = (int64_t) t * chunk;
        const int64_t v1 = std::min(v0 + chunk, n_vocab);
        if (v0 < v1) {
            pool.emplace_back(worker, v0, v1);
        }
    }
    for (auto & th : pool) {
        th.join();
    }

    ggml_backend_tensor_set(m.sc_embT, dstT.data(), 0, dstT.size() * sizeof(ggml_fp16_t));
}

// Lazily (re)allocate the device prev-step canvas-logits buffer [n_vocab, C] F32 (grow-only) on layer-0's
// buft. Zero-init so step 0 (SC gated off) reads finite values: soft_max(0)=uniform x 0 gate, no NaN.
static void dg_ensure_sc_dev(const llama_model_diffusion_gemma & m, int64_t C) {
    const int64_t n_vocab = m.tok_embd->ne[1];
    if (m.sc_dev != nullptr && m.sc_dev_C >= C) {
        return;
    }
    if (m.sc_dev_buf) { ggml_backend_buffer_free(m.sc_dev_buf); m.sc_dev_buf = nullptr; }
    if (m.sc_dev_ctx) { ggml_free(m.sc_dev_ctx); m.sc_dev_ctx = nullptr; }

    ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, /*.no_alloc =*/ true };
    m.sc_dev_ctx = ggml_init(ip);
    GGML_ASSERT(m.sc_dev_ctx != nullptr);
    m.sc_dev = ggml_new_tensor_2d(m.sc_dev_ctx, GGML_TYPE_F32, n_vocab, C);
    ggml_set_name(m.sc_dev, "sc_dev");

    ggml_backend_dev_t dev = m.dev_layer(0);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev)
                                          : ggml_backend_cpu_buffer_type();
    m.sc_dev_buf = ggml_backend_alloc_ctx_tensors_from_buft(m.sc_dev_ctx, buft);
    GGML_ASSERT(m.sc_dev_buf != nullptr);
    ggml_backend_buffer_clear(m.sc_dev_buf, 0);  // step-0 safety (see above)
    m.sc_dev_C = C;
}

// Lazily (re)allocate the device-resident prompt-KV store (per-layer K,V, grow-only) for a prompt of length
// P at element type `type`, on layer-0's buffer type (single-GPU; cross-device would need a per-buft context
// map). Reallocates when the capacity grows, the type changes or the ring size changes. Called from the graph
// (PREFILL). With ring > 0 each sliding layer gets min(P, ring) rows and the graph addresses it modulo its
// row count (see pkv_ring), so reusing a store allocated for a longer prompt stays consistent.
static void dg_ensure_pkv_store(const llama_model_diffusion_gemma & m, int64_t P, ggml_type type, int64_t ring) {
    if (m.pkv_buf != nullptr && m.pkv_cap >= P && !m.pkv_k.empty() && m.pkv_k[0]->type == type &&
        m.pkv_ring == ring) {
        return;
    }
    if (m.pkv_buf) { ggml_backend_buffer_free(m.pkv_buf); m.pkv_buf = nullptr; }
    if (m.pkv_ctx) { ggml_free(m.pkv_ctx); m.pkv_ctx = nullptr; }
    m.pkv_k.clear();
    m.pkv_v.clear();

    const int     n_layer = (int) m.hparams.n_layer();
    const int64_t cap     = P;

    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (size_t) (2 * n_layer + 4),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    m.pkv_ctx = ggml_init(ip);
    GGML_ASSERT(m.pkv_ctx != nullptr);
    m.pkv_k.resize(n_layer);
    m.pkv_v.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        const int64_t hd   = m.hparams.n_embd_head_k(il);
        const int64_t nkv  = m.hparams.n_head_kv(il);
        const int64_t rows = ring > 0 && m.hparams.is_swa(il) ? std::min(cap, ring) : cap;
        m.pkv_k[il] = ggml_new_tensor_3d(m.pkv_ctx, type, hd, nkv, rows);
        m.pkv_v[il] = ggml_new_tensor_3d(m.pkv_ctx, type, hd, nkv, rows);
        ggml_format_name(m.pkv_k[il], "pkv_k_l%d", il);
        ggml_format_name(m.pkv_v[il], "pkv_v_l%d", il);
    }

    ggml_backend_dev_t dev = m.dev_layer(0);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev)
                                          : ggml_backend_cpu_buffer_type();
    m.pkv_buf = ggml_backend_alloc_ctx_tensors_from_buft(m.pkv_ctx, buft);
    GGML_ASSERT(m.pkv_buf != nullptr);
    m.pkv_cap  = cap;
    m.pkv_ring = ring;
    m.pkv_generation++;
}

// Public API: bytes the prompt-KV store would consume per prompt token if every layer kept every position
// (sum over layers of K+V element counts x element size). 0 for non-DiffusionGemma. The store is F16 and its
// sliding layers keep a fixed ring, so this is an upper bound; llama_diffusion_fa_turn_bytes is the estimate.
size_t llama_diffusion_pkv_bytes_per_token(const struct llama_model * model, bool use_f16) {
    const auto * dm = dynamic_cast<const llama_model_diffusion_gemma *>(model);
    if (!dm) {
        return 0;
    }
    const size_t elt = use_f16 ? sizeof(ggml_fp16_t) : sizeof(float);
    size_t bytes = 0;
    for (int il = 0; il < (int) dm->hparams.n_layer(); ++il) {
        bytes += (size_t) dm->hparams.n_embd_head_k(il) * dm->hparams.n_head_kv(il) * 2 * elt; // K + V
    }
    return bytes;
}

// Public API: approximate device bytes a turn of up to n_ctx tokens adds on top of the weights and the compute
// buffer reserved at context creation, with flash attention on. Context creation reserves only the UNIFIED
// graph at n_ubatch tokens, so an allocation probe cannot see these. With FA there is no N^2 score tensor, so
// they are what bounds context. Counts:
//   - the F16 store: full-attention layers keep every position, sliding layers a ring of n_swa-1+n_ubatch rows;
//   - the DECODE graph's working copies of K,V over n_ctx keys for the widest layer that sees them all (F32
//     read, concat, pad: ~3 live copies);
//   - the device-resident self-conditioning canvas logits.
// Measured on gfx1201 (n_ubatch 2048) at 60.6K tokens: the runner grew 2.88 GiB and this returns 3.38 GiB.
// 0 for non-DiffusionGemma.
size_t llama_diffusion_fa_turn_bytes(const struct llama_model * model, int64_t n_ctx, int64_t n_ubatch) {
    const auto * dm = dynamic_cast<const llama_model_diffusion_gemma *>(model);
    if (!dm) {
        return 0;
    }
    const auto & hp     = dm->hparams;
    const bool   window = dg_swa_window_on(hp);
    size_t store  = 0;
    size_t widest = 0;   // K+V elements per position of the widest layer that attends over all n_ctx keys
    for (int il = 0; il < (int) hp.n_layer(); ++il) {
        const size_t row  = (size_t) hp.n_embd_head_k(il) * hp.n_head_kv(il) * 2;
        const bool   ring = window && hp.is_swa(il);   // reads at most n_swa-1 prompt keys: bounded, not per-token
        store += row * sizeof(ggml_fp16_t) * (size_t) (ring ? std::min(n_ctx, (int64_t) hp.n_swa - 1 + n_ubatch) : n_ctx);
        if (!ring) {
            widest = std::max(widest, row);
        }
    }
    const size_t work   = widest * sizeof(float) * 3 * (size_t) n_ctx;
    const size_t sc_dev = (size_t) dm->canvas_length * dm->vocab.n_tokens() * sizeof(float);
    return store + work + sc_dev;
}

// Public API: how many prompt positions the store holds without reallocating (0 = not allocated), and a
// counter bumped whenever it is (re)allocated. 0 / 0 for non-DiffusionGemma.
int64_t llama_diffusion_pkv_capacity(const struct llama_model * model) {
    const auto * dm = dynamic_cast<const llama_model_diffusion_gemma *>(model);
    return dm && dm->pkv_buf ? dm->pkv_cap : 0;
}

uint64_t llama_diffusion_pkv_generation(const struct llama_model * model) {
    const auto * dm = dynamic_cast<const llama_model_diffusion_gemma *>(model);
    return dm ? dm->pkv_generation : 0;
}

// Public API: select the prompt-KV-caching phase for the next llama_decode (no-op otherwise). UNIFIED =
// no-cache forward; PREFILL writes the prompt K,V store chunk at off (P = whole-prompt length, sizes the
// store); DECODE reads it. The store itself is allocated lazily from the PREFILL graph.
void llama_diffusion_set_phase(struct llama_model * model, int phase, int32_t P, int32_t off) {
    auto * dm = dynamic_cast<llama_model_diffusion_gemma *>(model);
    if (!dm) {
        return;
    }
    dm->pkv_phase       = (llama_model_diffusion_gemma::pkv_phase_t) phase;
    dm->pkv_P           = P;
    dm->pkv_prefill_off = off;   // PREFILL chunk start; ignored by UNIFIED/DECODE
}
