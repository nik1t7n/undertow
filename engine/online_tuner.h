// undertow: online tuning of small integer knobs by measured cost per token.
//
// Why: the best MTP draft depth and prefetch depth depend on the text, the model, the cache size and the machine
// (M5, 1024 slots: best draft depth 1 on code and Russian, 2 on English, +14-22% over the old fixed 3). Cost models
// built from measured disk latency and predictor precision mis-ranked the options (unmodelled SSD parallelism and
// GPU/IO overlap), so the engine measures the thing it optimises: milliseconds per generated token.
//
// How: coordinate descent with paired blocks. A block of decode steps runs at the current values, then a block runs
// with one knob moved to a neighbour; the neighbour is adopted if it is cheaper by `margin`. Adjacent blocks see
// nearly the same text, so slow drift in the content cancels. A knob that loses in both directions is probed less
// often (exponential back-off after every failed probe: 2, 4, 8, 16 blocks), so a settled run spends little time
// exploring (probing after every block cost 3-6% against the best fixed setting on 384 tokens). Only one knob is
// probed at a time.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace undertow {

class OnlineTuner {
public:
    int block_steps = 8;    // decode steps per block
    double margin = 0.03;   // a neighbour must be this much cheaper to be adopted

    int add(int lo, int hi, int start) {
        knobs_.push_back(Knob{lo, hi, std::clamp(start, lo, hi)});
        return int(knobs_.size()) - 1;
    }
    int value(int k) const {
        if (k < 0) return 0;
        return (probing_ && probe_knob_ == k) ? probe_val_ : knobs_[size_t(k)].cur;
    }
    int adopted(int k) const { return k < 0 ? 0 : knobs_[size_t(k)].cur; }
    int moves() const { return moves_; }

    // One decode step produced `tokens` tokens in `ms` milliseconds.
    void record(int tokens, double ms) {
        if (knobs_.empty() || tokens <= 0) return;
        if (skip_ > 0) { --skip_; return; }  // first step after a change still ran on drafts/prefetch of the old value
        const double c = ms / tokens;  // per-step cost per token, for the block mean and its variance
        blk_ms_ += ms; blk_tok_ += tokens; blk_sum_ += c; blk_sq_ += c * c;
        if (++blk_steps_ < block_steps) return;
        const double n = blk_steps_;
        const double cost = blk_ms_ / blk_tok_;
        const double mean = blk_sum_ / n, var = std::max(0.0, blk_sq_ / n - mean * mean) * n / std::max(1.0, n - 1);
        blk_ms_ = 0; blk_tok_ = 0; blk_steps_ = 0; blk_sum_ = 0; blk_sq_ = 0;
        if (!probing_) { base_var_ = var; start_probe(cost); return; }
        Knob& kn = knobs_[size_t(probe_knob_)];
        // Adopt only a significant win: larger than `margin` and than two standard errors of the difference of the
        // two block means (per-step cost varies with how many experts miss, so 8-step blocks are noisy; a fixed
        // 3% margin alone adopted false wins, -8% vs the best fixed setting on chat_ru).
        const double se = std::sqrt((base_var_ + var) / n);
        if (base_cost_ - cost > std::max(margin * base_cost_, 2.0 * se)) {
            kn.cur = probe_val_; kn.fails = 0; ++moves_;
        } else {
            kn.dir = -kn.dir;
            ++kn.fails;
            kn.wait = std::min(1 << std::min(kn.fails, 4), 16);  // 2, 4, 8, 16 blocks before this knob is probed again
        }
        probing_ = false;
        skip_ = 1;
    }

private:
    struct Knob { int lo, hi, cur; int dir = +1; int fails = 0; int wait = 0; };
    std::vector<Knob> knobs_;
    bool probing_ = false;
    int probe_knob_ = -1, probe_val_ = 0, rr_ = 0, skip_ = 1, moves_ = 0;
    int blk_steps_ = 0, blk_tok_ = 0;
    double blk_ms_ = 0, base_cost_ = 0, blk_sum_ = 0, blk_sq_ = 0, base_var_ = 0;

    void start_probe(double base_cost) {
        for (auto& k : knobs_) if (k.wait > 0) --k.wait;
        for (size_t i = 0; i < knobs_.size(); ++i) {
            const int k = (rr_ + int(i)) % int(knobs_.size());
            Knob& kn = knobs_[size_t(k)];
            if (kn.wait > 0 || kn.lo == kn.hi) continue;
            int v = kn.cur + kn.dir;
            if (v < kn.lo || v > kn.hi) { kn.dir = -kn.dir; v = kn.cur + kn.dir; }
            if (v < kn.lo || v > kn.hi) continue;
            probing_ = true; probe_knob_ = k; probe_val_ = v; base_cost_ = base_cost;
            rr_ = k + 1; skip_ = 1;
            return;
        }
    }
};

}  // namespace undertow
