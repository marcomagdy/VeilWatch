#pragma once

#include <opencv2/core.hpp>

#include <string>

// Crimson range in OpenCV HSV. Hue runs 0-179. Red wraps past 0.
struct ColorConfig {
    int hue_low_max = 10;    // red pixels: hue <= this ...
    int hue_high_min = 165;  // ... or hue >= this
    int sat_min = 80;
    int val_min = 40;
    int val_max = 255;
};

struct DetectConfig {
    double closed_threshold = 0.60;  // red share at or above: closed
    double open_threshold = 0.25;    // red share at or below: open
    double closed_hold_sec = 5.0;    // how long a reading must hold
    double open_hold_sec = 3.0;
};

enum class TriggerMode { FirstOfDay, Every };

struct TriggerConfig {
    TriggerMode mode = TriggerMode::FirstOfDay;
    int day_start_min = 3 * 60;   // the "day" rolls over here
    unsigned days_mask = 0x7f;    // bit 0 = Sunday
    int active_from_min = 0;
    int active_until_min = 24 * 60 - 1;
    std::string state_file = "veilwatch.state";
};

struct Config {
    std::string source;
    double sample_fps = 1.0;
    cv::Rect roi;
    cv::Size frame_size;  // frame the roi was drawn on. Empty if unknown.
    ColorConfig color;
    DetectConfig detect;
    TriggerConfig trigger;
    std::string on_open_command;
    std::string snapshot_dir;
};

// Returns false and fills err on bad input.
bool load_config(const std::string& path, Config& cfg, std::string& err);

// Rewrites the roi and frame_size lines in place. Keeps the rest of the file.
bool save_roi(const std::string& path, const cv::Rect& roi, const cv::Size& frame,
              std::string& err);

bool parse_roi(const std::string& text, cv::Rect& roi);
