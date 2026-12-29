#include "engine.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace zenz_bench {
namespace {

class ZenzInferEngine final : public Engine {
public:
    ZenzInferEngine(const std::string &model_path, const Config &cfg) {
        const char *err = zenz_open(model_path.c_str(), cfg.threads, cfg.context, &engine_);
        if (err != nullptr) {
            throw std::runtime_error(std::string("zenz_open failed: ") + err);
        }
    }

    ~ZenzInferEngine() override {
        if (engine_ != nullptr) {
            zenz_close(engine_);
        }
    }

    void reset() override {
        zenz_reset(engine_);
    }

    std::string convert(std::string_view reading, std::string_view before, size_t max_tokens) override {
        std::string reading_str(reading);
        std::string before_str(before);
        zenz_context_t ctx{};
        ctx.before = before_str.empty() ? nullptr : before_str.c_str();
        const char *out = nullptr;
        const char *err = zenz_convert(
            engine_,
            reading_str.c_str(),
            before_str.empty() ? nullptr : &ctx,
            max_tokens,
            &out
        );
        if (err != nullptr) {
            throw std::runtime_error(std::string("zenz_convert failed: ") + err);
        }
        return out != nullptr ? std::string(out) : std::string();
    }

    void score(
        std::string_view reading,
        std::string_view before,
        const std::vector<std::string> &candidates,
        std::vector<zenz_score_t> &out
    ) override {
        out.resize(candidates.size());
        if (candidates.empty()) return;

        std::string reading_str(reading);
        std::string before_str(before);
        cand_ptrs_.resize(candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            cand_ptrs_[i] = candidates[i].c_str();
        }

        zenz_context_t ctx{};
        ctx.before = before_str.empty() ? nullptr : before_str.c_str();
        const char *err = zenz_score(
            engine_,
            reading_str.c_str(),
            before_str.empty() ? nullptr : &ctx,
            cand_ptrs_.data(),
            cand_ptrs_.size(),
            out.data()
        );
        if (err != nullptr) {
            throw std::runtime_error(std::string("zenz_score failed: ") + err);
        }
    }

private:
    zenz_engine *engine_ = nullptr;
    std::vector<const char *> cand_ptrs_;
};

} // namespace

std::unique_ptr<Engine> createZenzInferEngine(const std::string &model_path, const Config &cfg) {
    return std::make_unique<ZenzInferEngine>(model_path, cfg);
}

} // namespace zenz_bench
