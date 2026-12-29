#include "engine.hpp"

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace zenz_bench {
namespace {

constexpr llama_token kFirstNormalToken = 4;

void errorOnlyLog(enum ggml_log_level level, const char *text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

void ensureLlamaBackendInit() {
    static std::once_flag once;
    std::call_once(once, []() {
        llama_log_set(errorOnlyLog, nullptr);
        llama_backend_init();
    });
}

// Decode one UTF-8 scalar from `s` starting at `pos`, advancing `pos`.
uint32_t nextUtf8(std::string_view s, size_t &pos) {
    unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80) {
        pos += 1;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
        pos += 2;
        return cp;
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((b0 & 0x0Fu) << 12) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
        pos += 3;
        return cp;
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((b0 & 0x07u) << 18) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
                      ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
        pos += 4;
        return cp;
    }
    throw std::runtime_error("Invalid UTF-8 input");
}

void appendUtf8(std::string &dst, uint32_t cp) {
    if (cp < 0x80) {
        dst.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        dst.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        dst.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        dst.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        dst.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// Normalize text matching Zenz's preprocessing (kana=true converts Hiragana to Katakana).
std::string normalizeZenz(std::string_view input, bool kana) {
    std::string out;
    out.reserve(input.size());
    size_t pos = 0;
    while (pos < input.size()) {
        uint32_t cp = nextUtf8(input, pos);
        if (cp == '\n' || cp == '\r') continue;
        if (cp == ' ') {
            cp = 0x3000;
        } else if (cp >= 0xFF01 && cp <= 0xFF5E) {
            cp -= 0xFEE0;
        } else if (kana && cp >= 0x3041 && cp <= 0x3096) {
            cp += 0x60;
        }
        appendUtf8(out, cp);
    }
    return out;
}

struct LogitSummary {
    llama_token best = 0;
    float max_logit = 0.0f;
    float logz = 0.0f;
};

LogitSummary summarizeLogits(const float *logits, int32_t vocab_size) {
    int32_t best = 0;
    float peak = logits[0];
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > peak) {
            peak = logits[i];
            best = i;
        }
    }
    double sum = 0.0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        sum += std::exp(static_cast<double>(logits[i] - peak));
    }
    return {best, peak, static_cast<float>(std::log(sum))};
}

llama_token argmaxLogits(const float *logits, int32_t vocab_size) {
    int32_t best = 0;
    float peak = logits[0];
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > peak) {
            peak = logits[i];
            best = i;
        }
    }
    return best;
}

class AzooKeyLlamaEngine final : public Engine {
public:
    AzooKeyLlamaEngine(const std::string &model_path, const Config &cfg) : context_limit_(cfg.context) {
        ensureLlamaBackendInit();

        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t devices[2] = {cpu_dev, nullptr};
        if (cpu_dev != nullptr) {
            mparams.devices = devices;
        }
        mparams.n_gpu_layers = 0;
        mparams.use_mmap = true;
        mparams.split_mode = LLAMA_SPLIT_MODE_NONE;

        model_ = llama_model_load_from_file(model_path.c_str(), mparams);
        if (!model_) {
            throw std::runtime_error("llama_model_load_from_file failed: " + model_path);
        }

        vocab_ = llama_model_get_vocab(model_);
        if (!vocab_) {
            llama_model_free(model_);
            throw std::runtime_error("llama_model_get_vocab failed");
        }
        vocab_size_ = llama_vocab_n_tokens(vocab_);
        eos_token_ = llama_vocab_eos(vocab_);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(cfg.context);
        cparams.n_batch = static_cast<uint32_t>(cfg.context);
        cparams.n_ubatch = 64;
        cparams.n_threads = static_cast<int32_t>(cfg.threads);
        cparams.n_threads_batch = static_cast<int32_t>(cfg.threads);
        cparams.no_perf = true;
        cparams.offload_kqv = false;
        cparams.flash_attn = true;
        cparams.n_seq_max = 1;

        ctx_ = llama_init_from_model(model_, cparams);
        if (!ctx_) {
            llama_model_free(model_);
            throw std::runtime_error("llama_init_from_model failed");
        }

        batch_ = llama_batch_init(static_cast<int32_t>(cfg.context), 0, 1);
        cached_.reserve(cfg.context);

        marker_input_ = tokenizeRaw("\xee\xb8\x80");  // U+EE00
        marker_output_ = tokenizeRaw("\xee\xb8\x81"); // U+EE01
        marker_before_ = tokenizeRaw("\xee\xb8\x82"); // U+EE02
    }

    ~AzooKeyLlamaEngine() override {
        llama_batch_free(batch_);
        if (ctx_) llama_free(ctx_);
        if (model_) llama_model_free(model_);
    }

    void reset() override {
        llama_kv_cache_clear(ctx_);
        cached_.clear();
    }

    std::string convert(std::string_view reading, std::string_view before, size_t max_tokens) override {
        const size_t reserve = std::min(max_tokens > 0 ? max_tokens - 1 : 0, context_limit_ / 2);
        std::vector<llama_token> prompt = buildPrompt(reading, before, reserve);

        const float *logits = evalPrompt(prompt);
        llama_token next = argmaxLogits(logits, vocab_size_);

        std::vector<llama_token> generated;
        generated.reserve(std::min(max_tokens, context_limit_));

        while (next >= kFirstNormalToken && next != eos_token_) {
            if (cached_.size() >= context_limit_) {
                throw std::runtime_error("ContextFull");
            }
            generated.push_back(next);

            // Stop if model emitted a reserved Zenz control tag (U+EE00..U+EE08).
            if (generated.size() >= 3 &&
                generated[generated.size() - 3] == marker_input_[0] &&
                generated[generated.size() - 2] == marker_input_[1]) {
                std::string piece = detokenizeToken(next);
                if (piece.size() == 1 &&
                    static_cast<unsigned char>(piece[0]) >= 0x80 &&
                    static_cast<unsigned char>(piece[0]) <= 0x88) {
                    generated.resize(generated.size() - 3);
                    break;
                }
            }

            if (generated.size() >= max_tokens) {
                throw std::runtime_error("GenerationLimit");
            }

            const llama_pos pos = static_cast<llama_pos>(cached_.size());
            batch_.n_tokens = 1;
            batch_.token[0] = next;
            batch_.pos[0] = pos;
            batch_.n_seq_id[0] = 1;
            batch_.seq_id[0][0] = 0;
            batch_.logits[0] = 1;

            if (llama_decode(ctx_, batch_) != 0) {
                throw std::runtime_error("llama_decode failed during generation");
            }
            cached_.push_back(next);

            logits = llama_get_logits_ith(ctx_, 0);
            next = argmaxLogits(logits, vocab_size_);
        }

        return detokenize(generated);
    }

    void score(
        std::string_view reading,
        std::string_view before,
        const std::vector<std::string> &candidates,
        std::vector<zenz_score_t> &out
    ) override {
        out.resize(candidates.size());
        if (candidates.empty()) return;

        std::vector<std::vector<llama_token>> cand_tokens(candidates.size());
        size_t max_cand_len = 0;
        for (size_t i = 0; i < candidates.size(); ++i) {
            cand_tokens[i] = tokenizeRaw(normalizeZenz(candidates[i], false));
            max_cand_len = std::max(max_cand_len, cand_tokens[i].size());
        }

        std::vector<llama_token> prompt = buildPrompt(reading, before, max_cand_len);
        const float *prompt_logits = evalPrompt(prompt);
        const LogitSummary prompt_summary = summarizeLogits(prompt_logits, vocab_size_);
        std::vector<float> saved_prompt_logits(prompt_logits, prompt_logits + vocab_size_);

        const size_t prompt_len = prompt.size();
        for (size_t c = 0; c < candidates.size(); ++c) {
            const auto &tokens = cand_tokens[c];
            zenz_score_t s{0.0f, 0, -1};

            auto extend = [&](const float *logits, const LogitSummary &sum, llama_token id) {
                s.log_probability += (logits[id] - sum.max_logit) - sum.logz;
                if (s.next_token < 0) {
                    if (id == sum.best && id != eos_token_) {
                        s.matched_tokens += 1;
                    } else {
                        s.next_token = sum.best;
                    }
                }
            };

            if (tokens.empty()) {
                extend(saved_prompt_logits.data(), prompt_summary, eos_token_);
                out[c] = s;
                continue;
            }

            extend(saved_prompt_logits.data(), prompt_summary, tokens[0]);

            batch_.n_tokens = static_cast<int32_t>(tokens.size());
            for (size_t i = 0; i < tokens.size(); ++i) {
                batch_.token[i] = tokens[i];
                batch_.pos[i] = static_cast<llama_pos>(prompt_len + i);
                batch_.n_seq_id[i] = 1;
                batch_.seq_id[i][0] = 0;
                batch_.logits[i] = 1;
            }

            if (llama_decode(ctx_, batch_) != 0) {
                throw std::runtime_error("llama_decode failed during scoring");
            }

            for (size_t i = 0; i < tokens.size(); ++i) {
                const float *logits = llama_get_logits_ith(ctx_, static_cast<int32_t>(i));
                const LogitSummary sum = summarizeLogits(logits, vocab_size_);
                const llama_token target = (i + 1 < tokens.size()) ? tokens[i + 1] : eos_token_;
                extend(logits, sum, target);
            }

            llama_kv_cache_seq_rm(ctx_, 0, static_cast<llama_pos>(prompt_len), -1);
            out[c] = s;
        }
    }

private:
    std::vector<llama_token> tokenizeRaw(std::string_view text) const {
        if (text.empty()) return {};
        int32_t cap = static_cast<int32_t>(text.size()) + 16;
        std::vector<llama_token> tokens(cap);
        int32_t n = llama_tokenize(
            vocab_,
            text.data(),
            static_cast<int32_t>(text.size()),
            tokens.data(),
            cap,
            false,
            false
        );
        if (n < 0) {
            tokens.resize(-n);
            n = llama_tokenize(
                vocab_,
                text.data(),
                static_cast<int32_t>(text.size()),
                tokens.data(),
                static_cast<int32_t>(tokens.size()),
                false,
                false
            );
        }
        if (n < 0) {
            throw std::runtime_error("llama_tokenize failed");
        }
        tokens.resize(static_cast<size_t>(n));
        return tokens;
    }

    std::string detokenizeToken(llama_token token) const {
        char buf[64];
        int32_t n = llama_token_to_piece(vocab_, token, buf, sizeof(buf), 0, false);
        if (n <= 0) return {};
        return std::string(buf, static_cast<size_t>(n));
    }

    std::string detokenize(const std::vector<llama_token> &tokens) const {
        std::string out;
        out.reserve(tokens.size() * 3);
        for (llama_token tok : tokens) {
            out += detokenizeToken(tok);
        }
        return out;
    }

    std::vector<llama_token> buildPrompt(std::string_view reading, std::string_view before, size_t reserve) const {
        std::vector<llama_token> reading_tokens = tokenizeRaw(normalizeZenz(reading, true));
        const size_t reading_block = marker_input_.size() + reading_tokens.size() + marker_output_.size();

        std::vector<llama_token> prompt;
        prompt.reserve(context_limit_);

        if (!before.empty() && context_limit_ > reading_block + reserve + marker_before_.size()) {
            const size_t avail = context_limit_ - reading_block - reserve - marker_before_.size();
            std::vector<llama_token> before_tokens = tokenizeRaw(normalizeZenz(before, false));
            size_t start = before_tokens.size() > avail ? before_tokens.size() - avail : 0;
            prompt.insert(prompt.end(), marker_before_.begin(), marker_before_.end());
            prompt.insert(prompt.end(), before_tokens.begin() + static_cast<ptrdiff_t>(start), before_tokens.end());
        }

        prompt.insert(prompt.end(), marker_input_.begin(), marker_input_.end());
        prompt.insert(prompt.end(), reading_tokens.begin(), reading_tokens.end());
        prompt.insert(prompt.end(), marker_output_.begin(), marker_output_.end());
        return prompt;
    }

    // Evaluates `prompt` with KV prefix reuse and returns logits for the final prompt token.
    const float *evalPrompt(const std::vector<llama_token> &prompt) {
        if (prompt.empty() || prompt.size() > context_limit_) {
            throw std::runtime_error("Prompt exceeds context limit");
        }

        size_t common = 0;
        const size_t max_common = std::min(cached_.size(), prompt.size() - 1);
        while (common < max_common && cached_[common] == prompt[common]) {
            ++common;
        }

        if (common < cached_.size()) {
            llama_kv_cache_seq_rm(ctx_, 0, static_cast<llama_pos>(common), -1);
            cached_.resize(common);
        }

        const size_t to_eval = prompt.size() - common;
        batch_.n_tokens = static_cast<int32_t>(to_eval);
        for (size_t i = 0; i < to_eval; ++i) {
            batch_.token[i] = prompt[common + i];
            batch_.pos[i] = static_cast<llama_pos>(common + i);
            batch_.n_seq_id[i] = 1;
            batch_.seq_id[i][0] = 0;
            batch_.logits[i] = (i + 1 == to_eval) ? 1 : 0;
        }

        if (llama_decode(ctx_, batch_) != 0) {
            throw std::runtime_error("llama_decode failed during prompt eval");
        }

        cached_.insert(cached_.end(), prompt.begin() + static_cast<ptrdiff_t>(common), prompt.end());
        return llama_get_logits_ith(ctx_, static_cast<int32_t>(to_eval - 1));
    }

    size_t context_limit_;
    llama_model *model_ = nullptr;
    const llama_vocab *vocab_ = nullptr;
    llama_context *ctx_ = nullptr;
    llama_batch batch_{};
    int32_t vocab_size_ = 0;
    llama_token eos_token_ = 3;
    std::vector<llama_token> cached_;
    std::vector<llama_token> marker_input_;
    std::vector<llama_token> marker_output_;
    std::vector<llama_token> marker_before_;
};

} // namespace

std::unique_ptr<Engine> createAzooKeyLlamaEngine(const std::string &model_path, const Config &cfg) {
    return std::make_unique<AzooKeyLlamaEngine>(model_path, cfg);
}

} // namespace zenz_bench
