#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

// Crimson range in OpenCV HSV. Hue runs 0-179. Red wraps past 0.
struct ColorConfig {
    int hue_low_max = 10;   // red pixels: hue <= this ...
    int hue_high_min = 165; // ... or hue >= this
    int sat_min = 80;
    int val_min = 40;
    int val_max = 255;
};

struct DetectConfig {
    double closed_threshold = 0.60; // a square this red votes closed
    double open_threshold = 0.25;   // a square with this little red votes open
    int closed_votes = 0;           // votes needed. 0 picks a default.
    int open_votes = 0;
    double closed_hold_sec = 5.0; // how long a reading must hold
    double open_hold_sec = 3.0;
};

enum class DetectorKind { Votes, Model };

enum class TriggerMode { FirstOfDay, Every };

struct TriggerConfig {
    TriggerMode mode = TriggerMode::FirstOfDay;
    int day_start_min = 3 * 60; // the "day" rolls over here
    unsigned days_mask = 0x7f;  // bit 0 = Sunday
    int active_from_min = 0;
    int active_until_min = 24 * 60 - 1;
    std::string state_file = "veilwatch.state";
};

struct Config {
    std::string source;
    double sample_fps = 1.0;
    DetectorKind detector = DetectorKind::Votes;
    std::string model_file;        // ONNX, with its model.json in the same folder
    std::vector<cv::Rect> squares; // one per roi line. Each one votes.
    cv::Size frame_size;           // frame they were drawn on. Empty if unknown.
    ColorConfig color;
    DetectConfig detect;
    TriggerConfig trigger;
    std::string on_open_command;
    std::string snapshot_dir;
};

// Returns false and fills err on bad input.
bool load_config(const std::string& path, Config& cfg, std::string& err);

// Fills in default vote counts. Fails if the counts cannot work with the squares.
bool resolve_votes(Config& cfg, std::string& err);

// Rewrites the roi and frame_size lines in place. Keeps the rest of the file.
bool save_squares(
    const std::string& path,
    const std::vector<cv::Rect>& squares,
    const cv::Size& frame,
    std::string& err);

bool parse_roi(const std::string& text, cv::Rect& roi);
