#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "zenzinfer.h"

namespace zenz_bench {

struct Config {
    size_t threads = 4;
    size_t context = 256;
    long pause_ms = 0;
};

class Engine {
public:
    virtual ~Engine() = default;

    virtual void reset() = 0;
    virtual std::string convert(std::string_view reading, std::string_view before, size_t max_tokens) = 0;
    virtual void score(
        std::string_view reading,
        std::string_view before,
        const std::vector<std::string> &candidates,
        std::vector<zenz_score_t> &out
    ) = 0;
};

std::unique_ptr<Engine> createZenzInferEngine(const std::string &model_path, const Config &cfg);
std::unique_ptr<Engine> createAzooKeyLlamaEngine(const std::string &model_path, const Config &cfg);

} // namespace zenz_bench
