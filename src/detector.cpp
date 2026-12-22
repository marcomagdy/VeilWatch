#include "detector.h"

#include <opencv2/imgproc.hpp>

double crimson_fraction(const cv::Mat& bgr, const cv::Rect& roi, const ColorConfig& c, cv::Mat* mask)
{
    if (bgr.empty() || bgr.type() != CV_8UC3)
        return -1;
    cv::Rect r = roi & cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (r.area() == 0 || r != roi)
        return -1;

    cv::Mat hsv;
    cv::cvtColor(bgr(r), hsv, cv::COLOR_BGR2HSV);

    // Red sits at both ends of the hue circle. Check both.
    cv::Mat low, high, red;
    cv::inRange(hsv, cv::Scalar(0, c.sat_min, c.val_min), cv::Scalar(c.hue_low_max, 255, c.val_max), low);
    cv::inRange(hsv, cv::Scalar(c.hue_high_min, c.sat_min, c.val_min), cv::Scalar(179, 255, c.val_max), high);
    cv::bitwise_or(low, high, red);

    if (mask)
        *mask = red;
    return static_cast<double>(cv::countNonZero(red)) / r.area();
}

const char* to_string(VeilState s)
{
    switch (s) {
        case VeilState::Closed:
            return "CLOSED";
        case VeilState::Open:
            return "OPEN";
        default:
            return "UNKNOWN";
    }
}

VeilState square_vote(double f, const DetectConfig& cfg)
{
    if (f >= cfg.closed_threshold)
        return VeilState::Closed;
    if (f <= cfg.open_threshold)
        return VeilState::Open;
    return VeilState::Unknown;
}

bool read_veil(const cv::Mat& bgr, const Config& cfg, Reading& out)
{
    out = Reading { };
    for (const cv::Rect& sq : cfg.squares) {
        double f = crimson_fraction(bgr, sq, cfg.color);
        if (f < 0)
            return false;
        out.shares.push_back(f);
        out.average += f / cfg.squares.size();
        VeilState v = square_vote(f, cfg.detect);
        if (v == VeilState::Closed)
            ++out.closed;
        if (v == VeilState::Open)
            ++out.open;
    }
    if (out.shares.empty())
        return false;
    if (out.closed >= cfg.detect.closed_votes)
        out.verdict = VeilState::Closed;
    else if (out.open >= cfg.detect.open_votes)
        out.verdict = VeilState::Open;
    return true;
}

bool VeilTracker::update(double t, VeilState verdict)
{
    // Start or reset each streak.
    if (verdict == VeilState::Closed) {
        if (m_closed_since < 0)
            m_closed_since = t;
    }
    else {
        m_closed_since = -1;
    }
    if (verdict == VeilState::Open) {
        if (m_open_since < 0)
            m_open_since = t;
    }
    else {
        m_open_since = -1;
    }

    VeilState next = m_state;
    if (m_closed_since >= 0 && t - m_closed_since >= m_cfg.closed_hold_sec)
        next = VeilState::Closed;
    if (m_open_since >= 0 && t - m_open_since >= m_cfg.open_hold_sec)
        next = VeilState::Open;

    if (next == m_state)
        return false;
    m_prev = m_state;
    m_state = next;
    return true;
}
