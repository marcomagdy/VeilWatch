#pragma once

#include "config.h"

#include <opencv2/core.hpp>

// Share of crimson pixels in the roi, 0..1. Returns -1 if roi is off-frame.
// Fills mask (roi-sized) when given.
double crimson_fraction(const cv::Mat& bgr, const cv::Rect& roi, const ColorConfig& c,
                        cv::Mat* mask = nullptr);

enum class VeilState { Unknown, Closed, Open };

const char* to_string(VeilState s);

// Turns noisy readings into a steady state.
// A reading must hold past its threshold for the hold time before the state flips.
class VeilTracker {
public:
    explicit VeilTracker(const DetectConfig& cfg) : cfg_(cfg) {}

    // t is in seconds, any monotonic origin. Returns true on a state change.
    bool update(double t, double fraction);

    VeilState state() const { return state_; }
    VeilState previous() const { return prev_; }

private:
    DetectConfig cfg_;
    VeilState state_ = VeilState::Unknown;
    VeilState prev_ = VeilState::Unknown;
    double closed_since_ = -1;
    double open_since_ = -1;
};
