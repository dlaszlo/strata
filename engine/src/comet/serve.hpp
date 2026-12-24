#pragma once

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace strata::comet {
namespace pipe {

constexpr int vocabulary = 131072;

struct RequestStopped : std::runtime_error {
    RequestStopped() : std::runtime_error("request stopped") {}
};

struct Sampling {
    double temperature = 0;
    int top_k = 0;
    double top_p = 1;
    double min_p = 0;
    std::uint64_t seed = 0;
};

struct Request {
    int limit = 0;
    int hold_after = 0, hold_end = -1;
    Sampling sampling;
    std::vector<int> prompt;
    std::string session;
};

template<class Number>
Number parse_number(std::string_view text, std::string_view name) {
    Number value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument("invalid " + std::string(name));
    }
    return value;
}

inline void set_sampling(Sampling& sampling, std::string_view key, std::string_view value) {
    if (key == "seed") {
        if (!value.empty() && value.front() == '-') {
            parse_number<std::int64_t>(value, key);
            sampling.seed = 0;
        } else {
            sampling.seed = parse_number<std::uint64_t>(value, key);
        }
        return;
    }
    if (key == "top_k") {
        sampling.top_k = parse_number<int>(value, key);
        return;
    }
    if (key != "temperature" && key != "top_p" && key != "min_p") {
        throw std::invalid_argument("unsupported sampling option " + std::string(key));
    }
    const double number = parse_number<double>(value, key);
    if (!std::isfinite(number) || (key == "top_p" && (number <= 0 || number > 1)) ||
        (key == "min_p" && (number < 0 || number > 1))) {
        throw std::invalid_argument("invalid " + std::string(key));
    }
    if (key == "temperature") sampling.temperature = number;
    if (key == "top_p") sampling.top_p = number;
    if (key == "min_p") sampling.min_p = number;
}

inline Request parse_request(std::istream& fields, int capacity, bool supports_hold=false,
                             bool managed=false) {
    Request request;
    std::string argument;
    if (!(fields >> argument)) throw std::invalid_argument("GEN needs a token limit and a prompt");
    request.limit = parse_number<int>(argument, "token limit");
    if (request.limit < 0) throw std::invalid_argument("token limit must be nonnegative");
    while (fields >> argument) {
        const std::string_view word(argument);
        const auto equal = word.find('=');
        if (equal != std::string_view::npos) {
            if (managed && word.substr(0, equal) == "session") {
                const auto tag = word.substr(equal + 1);
                if (!request.session.empty() || tag.size() != 32 ||
                    tag.find_first_not_of("0123456789abcdef") != std::string_view::npos)
                    throw std::invalid_argument("invalid session");
                request.session = tag;
                continue;
            }
            if (supports_hold && word.substr(0, equal) == "hold") {
                const auto value = word.substr(equal + 1);
                const auto colon = value.find(':');
                if (request.hold_after || colon == std::string_view::npos)
                    throw std::invalid_argument("invalid hold");
                request.hold_after = parse_number<int>(value.substr(0, colon), "hold count");
                request.hold_end = parse_number<int>(value.substr(colon + 1), "hold end");
                if (request.hold_after <= 0 || request.hold_end < 0 || request.hold_end >= vocabulary)
                    throw std::invalid_argument("invalid hold");
                continue;
            }
            set_sampling(request.sampling, word.substr(0, equal), word.substr(equal + 1));
            continue;
        }
        auto tokens = word;
        while (true) {
            const auto comma = tokens.find(',');
            const int token = parse_number<int>(tokens.substr(0, comma), "prompt token");
            if (token < 0 || token >= vocabulary) throw std::invalid_argument("prompt token outside vocabulary");
            if (request.prompt.size() == static_cast<std::size_t>(capacity)) {
                throw std::invalid_argument("prompt exceeds context capacity");
            }
            request.prompt.push_back(token);
            if (comma == std::string_view::npos) break;
            tokens.remove_prefix(comma + 1);
        }
        if (fields >> argument) throw std::invalid_argument("unexpected argument after prompt");
        break;
    }
    if (request.prompt.empty()) throw std::invalid_argument("GEN needs a nonempty prompt");
    if (request.limit > capacity - static_cast<int>(request.prompt.size())) {
        throw std::invalid_argument("prompt and token limit exceed context capacity");
    }
    return request;
}

class Sampler {
public:
    explicit Sampler(Sampling options) : options_(options), random_(options.seed) {
        if (options.temperature > 0 && options.seed == 0) random_.seed(std::random_device{}());
    }

    // Returns -1 for invalid logits. Top-p uses unscaled logits, matching the sampler order in llama.cpp.
    int select(const float* logits) {
        if (!logits || !std::isfinite(logits[0])) return -1;
        int best = 0;
        for (int i = 1; i < vocabulary; ++i) {
            if (!std::isfinite(logits[i])) return -1;
            if (logits[i] > logits[best]) best = i;
        }
        if (options_.temperature <= 0 || options_.top_k == 1) return best;
        ids_.clear();
        const double floor = options_.min_p == 0 ? -std::numeric_limits<double>::infinity()
                                                 : logits[best] + std::log(options_.min_p);
        for (int i = 0; i < vocabulary; ++i) {
            if (options_.top_p < 1 || logits[i] >= floor) ids_.push_back(i);
        }
        const auto order = [logits](int a, int b) {
            return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
        };
        if (options_.top_k > 0 && static_cast<std::size_t>(options_.top_k) < ids_.size()) {
            const auto end = ids_.begin() + options_.top_k;
            std::partial_sort(ids_.begin(), end, ids_.end(), order);
            ids_.erase(end, ids_.end());
        } else if (options_.top_p < 1) {
            std::sort(ids_.begin(), ids_.end(), order);
        }
        if (options_.top_p < 1) {
            double sum = 0;
            for (const int id : ids_) sum += std::exp(double(logits[id]) - logits[best]);
            const double cutoff = options_.top_p * sum;
            double mass = 0;
            auto end = ids_.begin();
            do { mass += std::exp(double(logits[*end++]) - logits[best]); }
            while (end != ids_.end() && mass < cutoff);
            ids_.erase(end, ids_.end());
            ids_.erase(std::remove_if(ids_.begin(), ids_.end(), [logits, floor](int id) {
                return logits[id] < floor;
            }), ids_.end());
        }
        weights_.clear();
        double sum = 0;
        for (const int id : ids_) {
            sum += std::exp((double(logits[id]) - logits[best]) / options_.temperature);
            weights_.push_back(sum);
        }
        const double draw = std::generate_canonical<double, 53>(random_) * sum;
        const auto chosen = std::upper_bound(weights_.begin(), weights_.end(), draw);
        return chosen == weights_.end() ? best : ids_[chosen - weights_.begin()];
    }

private:
    Sampling options_;
    std::mt19937_64 random_;
    std::vector<int> ids_;
    std::vector<double> weights_;
};

inline bool end_token(int token) { return token == 2 || token == 11; }

using Clock = std::chrono::steady_clock;
inline auto elapsed_ms(Clock::time_point from) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - from).count();
}

template<class Engine>
bool run_request(Engine& engine, const Request& request, std::ostream& out, bool supports_hold=false, bool track_prompt=false) {
    const auto prefill_start = Clock::now();
    Sampler sampler(request.sampling);
    const float* logits = nullptr;
    const size_t reused = engine.begin(request.prompt, logits);
    // A chat template can rewrite the assistant opening on the next turn.
    // Keep a small tail live so the saved state ends before that opening.
    const size_t end = request.prompt.size();
    const size_t cut = track_prompt && end >= 16 ? end - 8 : end;
    auto last_progress = prefill_start;
    for (std::size_t first = reused; first < request.prompt.size();) {
        const int n = int(std::min<std::size_t>(engine.tile_size(), (first < cut ? cut : end) - first));
        logits = engine.prefill(request.prompt.data() + first, n, true, first+n == end || first+n == cut);
        first += n;
        if (first == cut && cut < end) engine.save_boundary(request.prompt, cut, logits);
        const auto i = first - 1;
        const auto now = Clock::now();
        if (i == 0 || i + 1 == request.prompt.size() || now - last_progress >= std::chrono::seconds(1)) {
            out << "PP " << i + 1 << ' ' << request.prompt.size() << ' ' << elapsed_ms(prefill_start) << std::endl;
            last_progress = now;
        }
    }
    engine.checkpoint(request.prompt, logits, cut < end);
    const auto prefill_ms = elapsed_ms(prefill_start);
    const auto decode_start = Clock::now();
    int generated = 0, predicted = 0, matched = 0;
    bool holding = request.hold_after > 0;
    const char* finish = "length";
    while (generated < request.limit) {
        const int chosen = sampler.select(logits);
        if (chosen < 0) {
            finish = "nonfinite";
            break;
        }
        const int proposal = engine.predict();
        if (proposal >= 0) {
            ++predicted;
            matched += proposal == chosen;
        }
        ++generated;
        out << "T " << chosen << std::endl;
        if (end_token(chosen)) {
            finish = "eos";
            break;
        }
        if (chosen == request.hold_end) holding = false;
        if (generated == request.limit) break;
        // As at the normal token limit, the last emitted token is the
        // first new input on continuation. Never commit a speculative row.
        if (holding && generated == request.hold_after) {
            finish = "hold";
            break;
        }
        try {
            logits = engine.advance(chosen, request.limit - generated);
        } catch (const RequestStopped&) {
            // advance polls before modifying state. A stop in prefill or a
            // computation error must never publish a partially written tile.
            if (!supports_hold) throw;
            finish = "stop";
            break;
        }
    }
    engine.finish(std::string_view(finish) != "nonfinite");
    const auto decode_ms = elapsed_ms(decode_start);
    // Count only proposals reached by the sampler, excluding discarded suffixes.
    out << "DONE " << generated << ' ' << request.prompt.size() << ' ' << prefill_ms << ' '
        << decode_ms << ' ' << finish << ' ' << matched << ' ' << predicted << ' ' << reused << std::endl;
    // STOP and hold may still be continued in memory. Neither completes the turn on disk.
    return out.good() && (std::string_view(finish) == "eos" || std::string_view(finish) == "length");
}

} // namespace pipe

template<class Engine, class Sessions = void>
void serve(Engine& engine, int capacity, std::istream& in = std::cin, std::ostream& out = std::cout,
           bool supports_stop = false, bool supports_hold = false, Sessions* sessions = nullptr) {
    if (capacity <= 0) throw std::invalid_argument("Comet context capacity must be positive");
    if (sessions) out << "INFO managed_sessions=1" << std::endl;
    out << "READY " << capacity << (supports_stop ? " stop" : "")
        << (supports_hold ? " hold" : "") << std::endl;
    for (std::string line; std::getline(in, line);) {
        std::istringstream fields(line);
        std::string command;
        if (!(fields >> command) || command == "STOP") continue;
        if (command == "QUIT") return;
        try {
            if (command != "GEN") throw std::invalid_argument("unknown command " + command);
            const auto request = pipe::parse_request(fields, capacity, supports_hold, sessions != nullptr);
            bool track_prompt = false;
            if constexpr (!std::is_void_v<Sessions>) {
                if (sessions) {
                    sessions->select(engine, request.session, request.prompt);
                    track_prompt = request.session.empty() || sessions->owned();
                }
            }
            const bool complete = pipe::run_request(engine, request, out, supports_hold, track_prompt);
            if constexpr (!std::is_void_v<Sessions>)
                if (sessions) sessions->complete(complete);
        } catch (const std::exception& error) {
            std::string message(error.what());
            std::replace(message.begin(), message.end(), '\n', ' ');
            std::replace(message.begin(), message.end(), '\r', ' ');
            out << "ERR " << message << std::endl;
        }
    }
}

} // namespace strata::comet
