#include <benchmark/benchmark.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "engine.hpp"

namespace {

using zenz_bench::Config;
using zenz_bench::Engine;

struct BackendSpec {
    std::string name;
    std::function<std::unique_ptr<Engine>(const std::string &, const Config &)> create;
};

struct ModelSpec {
    std::string label;
    std::string path;
};

const std::vector<std::string> kKeystrokeTrace = {
    "キ",
    "キョ",
    "キョウ",
    "キョウハ",
    "キョウハイ",
    "キョウハイイ",
    "キョウハイイテ",
    "キョウハイイテン",
    "キョウハイイテンキ",
    "キョウハイイテンキデ",
    "キョウハイイテンキデス",
    "キョウハイイテンキデ",
    "キョウハイイテンキ",
    "キョウハイイテンキダ",
};

const std::vector<std::string> kKeystrokeLongTrace = {
    "あ",
    "あし",
    "あした",
    "あしたま",
    "あしたまで",
    "あしたまでに",
    "あしたまでにも",
    "あしたまでにもう",
    "あしたまでにもうい",
    "あしたまでにもういち",
    "あしたまでにもういちど",
    "あしたまでにもういちどか",
    "あしたまでにもういちどかく",
    "あしたまでにもういちどかくに",
    "あしたまでにもういちどかくにん",
    "あしたまでにもういちどかくにんし",
    "あしたまでにもういちどかくにんして",
    "あしたまでにもういちどかくにんしてお",
    "あしたまでにもういちどかくにんしておき",
    "あしたまでにもういちどかくにんしておきま",
    "あしたまでにもういちどかくにんしておきます",
};

const std::string kLongBefore =
    "昨日の会議で決まった新しい仕様とスケジュールについて、チーム全体で共有された資料を読み返しながら整理したところ、";
const std::string kLongReading =
    "あしたのあさはやくおきてさんぽにでかけたいとおもいます";

const std::vector<std::string> kMixedPhrases = {
    "きょうはいいてんきです",
    "よろしくおねがいします",
    "とうきょうえきまで",
    "にほんごにゅうりょく",
    "あしたはあめです",
    "おつかれさまでした",
};

std::vector<std::vector<std::string>> buildMixedPrefixes() {
    std::vector<std::vector<std::string>> result;
    for (const auto &phrase : kMixedPhrases) {
        std::vector<std::string> prefixes;
        size_t i = 0;
        while (i < phrase.size()) {
            unsigned char c = static_cast<unsigned char>(phrase[i]);
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            i += len;
            prefixes.push_back(phrase.substr(0, i));
        }
        result.push_back(std::move(prefixes));
    }
    return result;
}

std::string basenameOf(const std::string &path) {
    auto pos = path.find_last_of('/');
    std::string base = (pos == std::string::npos) ? path : path.substr(pos + 1);
    if (base.size() > 5 && base.substr(base.size() - 5) == ".gguf") {
        base.resize(base.size() - 5);
    }
    return base;
}

ModelSpec parseModelArg(const std::string &arg) {
    auto eq = arg.find('=');
    if (eq == std::string::npos) {
        return {basenameOf(arg), arg};
    }
    return {arg.substr(0, eq), arg.substr(eq + 1)};
}

void maybePause(long pause_ms) {
    if (pause_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
    }
}

void registerModelBenchmarks(const BackendSpec &backend, const ModelSpec &model, const Config &cfg) {
    const std::string suffix = backend.name + "/" + model.label;

    benchmark::RegisterBenchmark(
        ("ConvertCold/" + suffix).c_str(),
        [backend, model, cfg](benchmark::State &state) {
            auto eng = backend.create(model.path, cfg);
            for (auto _ : state) {
                state.PauseTiming();
                eng->reset();
                maybePause(cfg.pause_ms);
                state.ResumeTiming();

                try {
                    auto out = eng->convert("きょうはいいてんきです", "", 96);
                    benchmark::DoNotOptimize(out);
                } catch (const std::exception &e) {
                    state.SkipWithError(e.what());
                    break;
                }
            }
        }
    )->Unit(benchmark::kMillisecond)->UseRealTime();

    benchmark::RegisterBenchmark(
        ("Keystroke/" + suffix).c_str(),
        [backend, model, cfg](benchmark::State &state) {
            auto eng = backend.create(model.path, cfg);
            size_t step = 0;
            for (auto _ : state) {
                state.PauseTiming();
                if (step == 0) eng->reset();
                maybePause(cfg.pause_ms);
                state.ResumeTiming();

                try {
                    auto out = eng->convert(kKeystrokeTrace[step], "", 96);
                    benchmark::DoNotOptimize(out);
                } catch (const std::exception &e) {
                    state.SkipWithError(e.what());
                    break;
                }
                step = (step + 1) % kKeystrokeTrace.size();
            }
        }
    )->Unit(benchmark::kMillisecond)->UseRealTime();

    benchmark::RegisterBenchmark(
        ("Mixed/" + suffix).c_str(),
        [backend, model, cfg](benchmark::State &state) {
            static const auto phrases = buildMixedPrefixes();
            auto eng = backend.create(model.path, cfg);
            size_t phrase_idx = 0;
            size_t char_idx = 0;
            for (auto _ : state) {
                state.PauseTiming();
                if (char_idx == 0) eng->reset();
                maybePause(cfg.pause_ms);
                state.ResumeTiming();

                try {
                    auto out = eng->convert(phrases[phrase_idx][char_idx], "", 96);
                    benchmark::DoNotOptimize(out);
                } catch (const std::exception &e) {
                    state.SkipWithError(e.what());
                    break;
                }

                char_idx++;
                if (char_idx == phrases[phrase_idx].size()) {
                    char_idx = 0;
                    phrase_idx = (phrase_idx + 1) % phrases.size();
                }
            }
        }
    )->Unit(benchmark::kMillisecond)->UseRealTime();

    benchmark::RegisterBenchmark(
        ("Verify9/" + suffix).c_str(),
        [backend, model, cfg](benchmark::State &state) {
            auto eng = backend.create(model.path, cfg);
            const std::vector<std::string> cands = {"今日はいい天気です"};
            std::vector<zenz_score_t> scores(1);
            for (auto _ : state) {
                state.PauseTiming();
                eng->reset();
                try {
                    (void)eng->convert("きょうはいいてんきで", "", 96);
                } catch (const std::exception &e) {
                    state.SkipWithError(e.what());
                    break;
                }
                maybePause(cfg.pause_ms);
                state.ResumeTiming();

                try {
                    eng->score("きょうはいいてんきです", "", cands, scores);
                    benchmark::DoNotOptimize(scores);
                } catch (const std::exception &e) {
                    state.SkipWithError(e.what());
                    break;
                }
            }
        }
    )->Unit(benchmark::kMillisecond)->UseRealTime();

    benchmark::RegisterBenchmark(
        ("ConvertLong/" + suffix).c_str(),
        [backend, model, cfg](benchmark::State &state) {
            auto eng = backend.create(model.path, cfg);
            for (auto _ : state) {
                state.PauseTiming();
                eng->reset();
                maybePause(cfg.pause_ms);
                state.ResumeTiming();

                try {
                    auto out = eng->convert(kLongReading, kLongBefore, 96);
                    benchmark::DoNotOptimize(out);
                } catch (const std::exception &e) {
                    state.SkipWithError(e.what());
                    break;
                }
            }
        }
    )->Unit(benchmark::kMillisecond)->UseRealTime();

    benchmark::RegisterBenchmark(
        ("KeystrokeLong/" + suffix).c_str(),
        [backend, model, cfg](benchmark::State &state) {
            auto eng = backend.create(model.path, cfg);
            size_t step = 0;
            for (auto _ : state) {
                state.PauseTiming();
                if (step == 0) eng->reset();
                maybePause(cfg.pause_ms);
                state.ResumeTiming();

                try {
                    auto out = eng->convert(kKeystrokeLongTrace[step], kLongBefore, 96);
                    benchmark::DoNotOptimize(out);
                } catch (const std::exception &e) {
                    state.SkipWithError(e.what());
                    break;
                }
                step = (step + 1) % kKeystrokeLongTrace.size();
            }
        }
    )->Unit(benchmark::kMillisecond)->UseRealTime();

    benchmark::RegisterBenchmark(
        ("Rank4/" + suffix).c_str(),
        [backend, model, cfg](benchmark::State &state) {
            auto eng = backend.create(model.path, cfg);
            const std::vector<std::string> cands = {"橋", "箸", "端", "はし"};
            std::vector<zenz_score_t> scores(4);
            for (auto _ : state) {
                state.PauseTiming();
                eng->reset();
                try {
                    (void)eng->convert("は", "川に架かる", 96);
                } catch (const std::exception &e) {
                    state.SkipWithError(e.what());
                    break;
                }
                maybePause(cfg.pause_ms);
                state.ResumeTiming();

                try {
                    eng->score("はし", "川に架かる", cands, scores);
                    benchmark::DoNotOptimize(scores);
                } catch (const std::exception &e) {
                    state.SkipWithError(e.what());
                    break;
                }
            }
        }
    )->Unit(benchmark::kMillisecond)->UseRealTime();
}

bool verifyBackends(const std::vector<BackendSpec> &backends, const std::vector<ModelSpec> &models, const Config &cfg) {
    if (backends.size() < 2) return true;

    struct ConvertCase {
        const char *name;
        std::string reading;
        std::string before;
    };
    const std::vector<ConvertCase> convert_cases = {
        {"cold-basic", "きょうはいいてんきです", ""},
        {"cold-norm", "きょうは２０２６ねんです", ""},
        {"ctx-bridge", "はし", "川に架かる"},
        {"ctx-chopsticks", "はし", "ご飯を食べる"},
        {"ctx-edge", "はし", "道の"},
        {"long-ctx", kLongReading, kLongBefore},
    };

    struct ScoreCase {
        const char *name;
        std::string warm_reading;
        std::string reading;
        std::string before;
        std::vector<std::string> candidates;
    };
    const std::vector<ScoreCase> score_cases = {
        {"rank-cold", "", "はし", "川に架かる", {"橋", "箸", "端", "はし", "橋", "橋の"}},
        {"rank-warm", "は", "はし", "川に架かる", {"橋", "箸", "端", "はし", "橋を", "橋の"}},
        {"verify-warm", "きょうはいいてんきで", "きょうはいいてんきです", "",
         {"今日はいい天気です", "今日は良い天気です", "今日", "きょうはいいてんきです"}},
    };

    bool ok = true;

    for (const auto &model : models) {
        bool model_ok = true;
        std::vector<std::unique_ptr<Engine>> engines;
        engines.reserve(backends.size());
        for (const auto &backend : backends) {
            engines.push_back(backend.create(model.path, cfg));
        }

        // 1. Cold & contextual conversions (including fullwidth normalization and long context).
        for (const auto &tc : convert_cases) {
            std::vector<std::string> outs;
            for (auto &eng : engines) {
                eng->reset();
                outs.push_back(eng->convert(tc.reading, tc.before, 96));
            }
            for (size_t i = 1; i < backends.size(); ++i) {
                if (outs[i] != outs[0]) {
                    std::fprintf(
                        stderr,
                        "[verify] CONVERT MISMATCH on %s/%s (%s vs %s): '%s' vs '%s'\n",
                        model.label.c_str(), tc.name,
                        backends[0].name.c_str(), backends[i].name.c_str(),
                        outs[0].c_str(), outs[i].c_str()
                    );
                    model_ok = false;
                }
            }
        }

        // 2. Incremental keystroke traces (short + backspace, and long with preceding context).
        const std::vector<std::pair<const char *, std::pair<const std::vector<std::string> *, std::string>>> traces = {
            {"trace-short", {&kKeystrokeTrace, ""}},
            {"trace-long", {&kKeystrokeLongTrace, kLongBefore}},
        };
        for (const auto &[trace_name, spec] : traces) {
            for (auto &eng : engines) eng->reset();
            for (size_t step = 0; step < spec.first->size(); ++step) {
                const auto &reading = (*spec.first)[step];
                std::vector<std::string> outs;
                for (auto &eng : engines) {
                    outs.push_back(eng->convert(reading, spec.second, 96));
                }
                for (size_t i = 1; i < backends.size(); ++i) {
                    if (outs[i] != outs[0]) {
                        std::fprintf(
                            stderr,
                            "[verify] TRACE MISMATCH on %s/%s step %zu ('%s'): '%s' vs '%s'\n",
                            model.label.c_str(), trace_name, step, reading.c_str(),
                            outs[0].c_str(), outs[i].c_str()
                        );
                        model_ok = false;
                    }
                }
            }
        }

        // 3. Cold & warm-prefix candidate scoring (matched_tokens, next_token, log_probability, ranking).
        for (const auto &sc : score_cases) {
            std::vector<std::vector<zenz_score_t>> all_scores(backends.size());
            for (size_t b = 0; b < backends.size(); ++b) {
                engines[b]->reset();
                if (!sc.warm_reading.empty()) {
                    (void)engines[b]->convert(sc.warm_reading, sc.before, 96);
                }
                engines[b]->score(sc.reading, sc.before, sc.candidates, all_scores[b]);
            }
            for (size_t i = 1; i < backends.size(); ++i) {
                for (size_t c = 0; c < sc.candidates.size(); ++c) {
                    const auto &a = all_scores[0][c];
                    const auto &b = all_scores[i][c];
                    const float diff = std::fabs(a.log_probability - b.log_probability);
                    const float tol = std::max(0.6f, 0.12f * std::fabs(a.log_probability));
                    if (a.matched_tokens != b.matched_tokens || a.next_token != b.next_token || diff > tol) {
                        std::fprintf(
                            stderr,
                            "[verify] SCORE MISMATCH on %s/%s cand='%s': (%f,%d,%d) vs (%f,%d,%d)\n",
                            model.label.c_str(), sc.name, sc.candidates[c].c_str(),
                            a.log_probability, a.matched_tokens, a.next_token,
                            b.log_probability, b.matched_tokens, b.next_token
                        );
                        model_ok = false;
                    }
                    for (size_t d = c + 1; d < sc.candidates.size(); ++d) {
                        if (std::fabs(all_scores[0][c].log_probability - all_scores[0][d].log_probability) <= 0.6f) {
                            continue;
                        }
                        const bool ord_a = all_scores[0][c].log_probability > all_scores[0][d].log_probability;
                        const bool ord_b = all_scores[i][c].log_probability > all_scores[i][d].log_probability;
                        if (ord_a != ord_b) {
                            std::fprintf(
                                stderr,
                                "[verify] RANKING MISMATCH on %s/%s (%s vs %s)\n",
                                model.label.c_str(), sc.name,
                                sc.candidates[c].c_str(), sc.candidates[d].c_str()
                            );
                            model_ok = false;
                        }
                    }
                }
            }
        }

        if (!model_ok) ok = false;
        std::fprintf(
            stderr,
            "[verify] %s: %s (%zu convert cases, %zu keystroke steps, %zu score suites)\n",
            model.label.c_str(),
            model_ok ? "PASS" : "FAIL",
            convert_cases.size(),
            kKeystrokeTrace.size() + kKeystrokeLongTrace.size(),
            score_cases.size()
        );
    }
    return ok;
}

} // namespace

int main(int argc, char **argv) {
    Config cfg;
    bool verify_only = false;
    std::vector<std::string> backend_names;
    std::vector<ModelSpec> models;

    std::vector<char *> gbench_argv;
    gbench_argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--backend" && i + 1 < argc) {
            backend_names.push_back(argv[++i]);
        } else if (arg == "--model" && i + 1 < argc) {
            models.push_back(parseModelArg(argv[++i]));
        } else if (arg == "--threads" && i + 1 < argc) {
            cfg.threads = std::stoull(argv[++i]);
        } else if (arg == "--ctx" && i + 1 < argc) {
            cfg.context = std::stoull(argv[++i]);
        } else if (arg == "--pause-ms" && i + 1 < argc) {
            cfg.pause_ms = std::stol(argv[++i]);
        } else if (arg == "--verify") {
            verify_only = true;
        } else {
            gbench_argv.push_back(argv[i]);
        }
    }

    int gbench_argc = static_cast<int>(gbench_argv.size());
    benchmark::Initialize(&gbench_argc, gbench_argv.data());
    if (benchmark::ReportUnrecognizedArguments(gbench_argc, gbench_argv.data())) {
        return 1;
    }

    if (backend_names.empty()) {
        backend_names = {"zenzinfer", "azookey-llama"};
    }

    std::vector<BackendSpec> backends;
    for (const auto &name : backend_names) {
        if (name == "zenzinfer") {
            backends.push_back({"zenzinfer", zenz_bench::createZenzInferEngine});
        } else if (name == "azookey-llama") {
            backends.push_back({"azookey-llama", zenz_bench::createAzooKeyLlamaEngine});
        } else {
            std::fprintf(stderr, "unknown backend: %s (expected 'zenzinfer' or 'azookey-llama')\n", name.c_str());
            return 1;
        }
    }

    if (models.empty()) {
        std::fprintf(
            stderr,
            "usage: zenz-gbench --model name=/path/to/model.gguf [--model ...] "
            "[--backend zenzinfer|azookey-llama ...] "
            "[--threads N] [--ctx N] [--pause-ms N] [--verify] [--benchmark_* ...]\n"
        );
        return 1;
    }

    if (verify_only) {
        return verifyBackends(backends, models, cfg) ? 0 : 1;
    }

    for (const auto &model : models) {
        for (const auto &backend : backends) {
            registerModelBenchmarks(backend, model, cfg);
        }
    }

    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
