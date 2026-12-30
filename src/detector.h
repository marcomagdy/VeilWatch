#pragma once

#include "config.h"

#include <opencv2/core.hpp>

#include <vector>

// Share of crimson pixels in the roi, 0..1. Returns -1 if roi is off-frame.
// Fills mask (roi-sized) when given.
double crimson_fraction(const cv::Mat& bgr, const cv::Rect& roi, const ColorConfig& c, cv::Mat* mask = nullptr);

enum class VeilState { Unknown, Closed, Open };

const char* to_string(VeilState s);

// What one square says. Unknown means it takes no side.
VeilState square_vote(double fraction, const DetectConfig& cfg);

// One look at the veil. The squares fill the vote. A model fills the chances instead.
struct Reading {
    std::vector<double> chances; // one per class of the model, 0..1
    std::vector<double> shares;  // red share of each square
    double average = 0;
    int closed = 0; // squares voting closed
    int open = 0;   // squares voting open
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
    explicit VeilTracker(const DetectConfig& cfg)
        : m_cfg(cfg)
    {
    }

    // t is in seconds, any monotonic origin. Returns true on a state change.
    bool update(double t, VeilState verdict);

    VeilState state() const { return m_state; }
    VeilState previous() const { return m_prev; }

private:
    DetectConfig m_cfg;
    VeilState m_state = VeilState::Unknown;
    VeilState m_prev = VeilState::Unknown;
    double m_closed_since = -1;
    double m_open_since = -1;
};
