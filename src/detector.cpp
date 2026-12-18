#include "detector.h"

#include <opencv2/imgproc.hpp>

double crimson_fraction(const cv::Mat& bgr, const cv::Rect& roi, const ColorConfig& c,
                        cv::Mat* mask) {
    if (bgr.empty() || bgr.type() != CV_8UC3) return -1;
    cv::Rect r = roi & cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (r.area() == 0 || r != roi) return -1;

    cv::Mat hsv;
    cv::cvtColor(bgr(r), hsv, cv::COLOR_BGR2HSV);

    // Red sits at both ends of the hue circle. Check both.
    cv::Mat low, high, red;
    cv::inRange(hsv, cv::Scalar(0, c.sat_min, c.val_min),
                cv::Scalar(c.hue_low_max, 255, c.val_max), low);
    cv::inRange(hsv, cv::Scalar(c.hue_high_min, c.sat_min, c.val_min),
                cv::Scalar(179, 255, c.val_max), high);
    cv::bitwise_or(low, high, red);

    if (mask) *mask = red;
    return static_cast<double>(cv::countNonZero(red)) / r.area();
}

const char* to_string(VeilState s) {
    switch (s) {
        case VeilState::Closed: return "CLOSED";
        case VeilState::Open: return "OPEN";
        default: return "UNKNOWN";
    }
}

bool VeilTracker::update(double t, double f) {
    // Start or reset each streak.
    if (f >= cfg_.closed_threshold) {
        if (closed_since_ < 0) closed_since_ = t;
    } else {
        closed_since_ = -1;
    }
    if (f >= 0 && f <= cfg_.open_threshold) {
        if (open_since_ < 0) open_since_ = t;
    } else {
        open_since_ = -1;
    }

    VeilState next = state_;
    if (closed_since_ >= 0 && t - closed_since_ >= cfg_.closed_hold_sec) next = VeilState::Closed;
    if (open_since_ >= 0 && t - open_since_ >= cfg_.open_hold_sec) next = VeilState::Open;

    if (next == state_) return false;
    prev_ = state_;
    state_ = next;
    return true;
}
