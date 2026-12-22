#pragma once

#include "config.h"

#include <opencv2/core.hpp>

#include <vector>

// Share of crimson pixels in the roi, 0..1. Returns -1 if roi is off-frame.
// Fills mask (roi-sized) when given.
double crimson_fraction(const cv::Mat& bgr, const cv::Rect& roi, const ColorConfig& c,
                        cv::Mat* mask = nullptr);

enum class VeilState { Unknown, Closed, Open };

const char* to_string(VeilState s);

// What one square says. Unknown means it takes no side.
VeilState square_vote(double fraction, const DetectConfig& cfg);

// One look at the veil: every square, and how the vote went.
struct Reading {
    std::vector<double> shares;  // red share of each square
    double average = 0;
    int closed = 0;  // squares voting closed
    int open = 0;    // squares voting open
    VeilState verdict = VeilState::Unknown;
};

// Measures every square and counts the votes. Needs resolve_votes first.
// Returns false if any square is off-frame.
bool read_veil(const cv::Mat& bgr, const Config& cfg, Reading& out);

// Turns noisy readings into a steady state.
// A verdict must hold for the hold time before the state flips.
// Unknown verdicts change nothing. The last state stands.
class VeilTracker {
public:
    explicit VeilTracker(const DetectConfig& cfg) : cfg_(cfg) {}

    // t is in seconds, any monotonic origin. Returns true on a state change.
    bool update(double t, VeilState verdict);

    VeilState state() const { return state_; }
    VeilState previous() const { return prev_; }

private:
    DetectConfig cfg_;
    VeilState state_ = VeilState::Unknown;
    VeilState prev_ = VeilState::Unknown;
    double closed_since_ = -1;
    double open_since_ = -1;
};
