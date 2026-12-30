// veilwatch: watch a fixed region of a video feed and act when a crimson veil opens.

#include "action.h"
#include "config.h"
#include "detector.h"
#include "log.h"
#include "model.h"
#include "schedule.h"
#include "source.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_signal(int)
{
    g_stop = 1;
}

void usage()
{
    std::puts(
        "usage:\n"
        "  veilwatch calibrate -c CONFIG [--source SRC] [--image FILE] [--at SEC]\n"
        "                      [--roi X,Y,W,H]... [--save-frame FILE]\n"
        "  veilwatch check -c CONFIG IMAGE_OR_VIDEO [--at SEC] [--save-frame FILE] [--verbose]\n"
        "  veilwatch run -c CONFIG [--source SRC] [--preview] [--verbose]\n"
        "                [--trace FILE.csv] [--ignore-schedule] [--dry-run]\n"
        "\n"
        "calibrate  Pick squares on the veil and save them to the config. They vote.\n"
        "           Drag a box and press ENTER to add it. ENTER with no box finishes.\n"
        "           On a headless machine pass --roi once for each square.\n"
        "           --image uses a screenshot. --at picks a time in a video file.\n"
        "           --save-frame alone saves the frame and exits.\n"
        "           Not needed with detector = model.\n"
        "check      Test the detector: the squares and colors, or the model. Changes nothing.\n"
        "           An image, or a video frame with --at: says CLOSED, OPEN or NEITHER.\n"
        "           A whole video: lists every change and where it would fire.\n"
        "           --save-frame writes the frame with counted pixels painted green,\n"
        "           or with the part the model looks at.\n"
        "           --verbose prints every sample of a video as it is checked.\n"
        "run        Watch the source and run on_open_command when the veil opens.\n"
        "           --preview shows the frame, --verbose logs every sample,\n"
        "           --trace writes every sample to CSV for tuning,\n"
        "           --ignore-schedule skips days and hours (for testing),\n"
        "           --dry-run logs the trigger but runs no command.");
}

struct Args {
    std::string command, config, source, image, save_frame, trace, input;
    std::vector<std::string> rois;
    double at = -1;
    bool preview = false, verbose = false, ignore_schedule = false, dry_run = false;
};

bool parse_args(int argc, char** argv, Args& a)
{
    if (argc < 2)
        return false;
    a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](std::string& out) {
            if (i + 1 >= argc)
                return false;
            out = argv[++i];
            return true;
        };
        std::string tmp;
        bool ok = true;
        if (k == "-c" || k == "--config")
            ok = next(a.config);
        else if (k == "--source")
            ok = next(a.source);
        else if (k == "--image")
            ok = next(a.image);
        else if (k == "--roi") {
            ok = next(tmp);
            a.rois.push_back(tmp);
        }
        else if (k == "--save-frame")
            ok = next(a.save_frame);
        else if (k == "--trace")
            ok = next(a.trace);
        else if (k == "--at") {
            ok = next(tmp);
            a.at = std::atof(tmp.c_str());
        }
        else if (k == "--preview")
            a.preview = true;
        else if (k == "--verbose")
            a.verbose = true;
        else if (k == "--ignore-schedule")
            a.ignore_schedule = true;
        else if (k == "--dry-run")
            a.dry_run = true;
        else if (k[0] != '-' && a.input.empty())
            a.input = k;
        else
            ok = false;
        if (!ok) {
            std::fprintf(stderr, "bad argument: %s\n", k.c_str());
            return false;
        }
    }
    return !a.config.empty();
}

std::string fmt(double v, const char* f = "%.3f")
{
    char buf[32];
    std::snprintf(buf, sizeof buf, f, v);
    return buf;
}

// Seconds as H:MM:SS.
std::string clock_time(double sec)
{
    int s = static_cast<int>(sec);
    char buf[32];
    std::snprintf(buf, sizeof buf, "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60);
    return buf;
}

bool is_image_file(const std::string& path)
{
    std::string ext = std::filesystem::path(path).extension().string();
    for (char& c : ext)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".webp" || ext == ".tif" ||
           ext == ".tiff";
}

// Warns when a frame differs in size from the one the squares were drawn on.
// A crop or another resolution puts them over the wrong spots.
bool frame_matches(const cv::Mat& frame, const Config& cfg)
{
    if (cfg.frame_size.empty() || frame.size() == cfg.frame_size)
        return true;
    std::fprintf(
        stderr,
        "WARNING: this frame is %dx%d, but the squares were drawn on a %dx%d frame.\n"
        "         The squares are over the wrong spots. Use a full, uncropped frame\n"
        "         from the same stream, or recalibrate.\n",
        frame.cols,
        frame.rows,
        cfg.frame_size.width,
        cfg.frame_size.height);
    return false;
}

cv::Scalar state_color(VeilState s)
{
    if (s == VeilState::Open)
        return cv::Scalar(0, 255, 0);
    if (s == VeilState::Closed)
        return cv::Scalar(0, 0, 255);
    return cv::Scalar(0, 255, 255);
}

// A state holds over time. A verdict is one look, so Unknown reads as NEITHER.
const char* verdict_name(VeilState v)
{
    return v == VeilState::Unknown ? "NEITHER" : to_string(v);
}

// "7 closed, 1 open, 1 abstained". A square abstains when its red share is between the two
// thresholds, so it takes no side.
std::string vote_text(const Reading& r)
{
    const int abstained = static_cast<int>(r.shares.size()) - r.closed - r.open;
    return std::to_string(r.closed) + " closed, " + std::to_string(r.open) + " open, " + std::to_string(abstained) +
           " abstained";
}

// The detector the config asks for: voting squares, or a trained model.
class Detector {
public:
    explicit Detector(Config& cfg)
        : m_cfg(cfg)
    {
    }

    bool uses_model() const { return m_cfg.detector == DetectorKind::Model; }
    const VeilModel& model() const { return m_model; }

    // Call once before read.
    bool prepare(std::string& err)
    {
        return uses_model() ? m_model.load(m_cfg.model_file, err) : resolve_votes(m_cfg, err);
    }

    bool read(const cv::Mat& frame, Reading& out)
    {
        return uses_model() ? m_model.read(frame, out) : read_veil(frame, m_cfg, out);
    }

    // What to say when read fails.
    std::string misfit(const cv::Mat& frame) const
    {
        const std::string size = std::to_string(frame.cols) + "x" + std::to_string(frame.rows);
        if (!uses_model())
            return "a square is outside the " + size + " frame. Recalibrate.";
        if (m_model.region_in(frame.size()).empty())
            return "the frame is " + size + ", which is not the shape the model was trained on (" +
                   std::to_string(m_model.frame_size().width) + "x" + std::to_string(m_model.frame_size().height) +
                   ").";
        return "the model gave no usable answer.";
    }

    // "votes: 7 closed, 1 open, 1 abstained" or "model: closed 0.98, open 0.01, other 0.01".
    std::string describe(const Reading& r) const
    {
        if (!uses_model())
            return "votes: " + vote_text(r);
        std::string text = "model:";
        for (size_t i = 0; i < r.chances.size(); ++i)
            text += (i ? ", " : " ") + m_model.classes()[i] + " " + fmt(r.chances[i], "%.2f");
        return text;
    }

private:
    Config& m_cfg;
    VeilModel m_model;
};

void draw_text(cv::Mat& view, const std::string& text, cv::Point at, double scale, cv::Scalar color, double zoom = 1)
{
    scale *= zoom;
    cv::putText(view, text, at, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), cvRound(4 * zoom));
    cv::putText(view, text, at, cv::FONT_HERSHEY_SIMPLEX, scale, color, cvRound(2 * zoom));
}

// Draws each square in the color of its vote, and the result in the corner.
// With paint, every pixel counted as red turns bright green.
// Zoom enlarges the text and lines, so they survive a shrunken window.
cv::Mat annotate(
    const cv::Mat& frame,
    const Config& cfg,
    const Reading& r,
    VeilState state,
    const char* label,
    bool paint,
    double zoom = 1)
{
    cv::Mat view = frame.clone();
    for (size_t i = 0; i < cfg.squares.size(); ++i) {
        const cv::Rect& sq = cfg.squares[i];
        if (paint) {
            cv::Mat mask;
            crimson_fraction(frame, sq, cfg.color, &mask);
            view(sq).setTo(cv::Scalar(0, 255, 0), mask);
        }
        cv::Scalar color = state_color(square_vote(r.shares[i], cfg.detect));
        cv::rectangle(view, sq, color, cvRound(2 * zoom));
        draw_text(
            view,
            std::to_string(i + 1) + ": " + fmt(r.shares[i], "%.2f"),
            cv::Point(sq.x, cvRound(std::max(14 * zoom, sq.y - 6 * zoom))),
            0.5,
            color,
            zoom);
    }
    std::string text = std::string(label) + "  closed " + std::to_string(r.closed) + " open " + std::to_string(r.open) +
                       " of " + std::to_string(cfg.squares.size());
    const cv::Point corner(cvRound(10 * zoom), view.rows - cvRound(12 * zoom));
    draw_text(view, text, corner, 0.7, state_color(state), zoom);
    return view;
}

// Draws the part of the frame the model looks at, and its answer in the corner.
cv::Mat annotate_model(
    const cv::Mat& frame,
    const Detector& detector,
    const Reading& r,
    VeilState state,
    const char* label,
    double zoom = 1)
{
    cv::Mat view = frame.clone();
    cv::rectangle(view, detector.model().region_in(frame.size()), state_color(r.verdict), cvRound(2 * zoom));
    const cv::Point corner(cvRound(10 * zoom), view.rows - cvRound(12 * zoom));
    draw_text(view, std::string(label) + "  " + detector.describe(r), corner, 0.7, state_color(state), zoom);
    return view;
}

// How far a preview shrinks to open at 960x540 or less. That fits most screens, footer and all.
double preview_scale(const cv::Mat& frame)
{
    return std::min({ 1.0, 960.0 / frame.cols, 540.0 / frame.rows });
}

// Shows a preview in a window the user can resize.
void show_preview(const char* title, const cv::Mat& view, bool first)
{
    // A closed window comes back. Name it each time, or it comes back at a fixed size.
    cv::namedWindow(title, cv::WINDOW_NORMAL);
    cv::imshow(title, view);
    if (!first)
        return;
    // Size it after the image. macOS fits the window to its first image.
    const double scale = preview_scale(view);
    cv::resizeWindow(title, cvRound(view.cols * scale), cvRound(view.rows * scale));
}

// Saves the frame painted, to show what the colors catch and what they miss.
// With a model, shows the part it looks at.
bool save_checked(
    const std::string& path,
    const cv::Mat& frame,
    const Config& cfg,
    const Detector& detector,
    const Reading& r)
{
    if (detector.uses_model()) {
        if (!cv::imwrite(path, annotate_model(frame, detector, r, r.verdict, verdict_name(r.verdict))))
            return false;
        std::printf("saved %s (the box is what the model sees)\n", path.c_str());
        return true;
    }
    if (!cv::imwrite(path, annotate(frame, cfg, r, r.verdict, verdict_name(r.verdict), true)))
        return false;
    std::printf("saved %s (green = counted as red)\n", path.c_str());
    return true;
}

// Gets one frame from an image, a file at a time, or a live source.
bool grab_one_frame(const Args& a, const std::string& source, cv::Mat& frame)
{
    if (!a.image.empty()) {
        frame = cv::imread(a.image);
        return !frame.empty();
    }
    FrameSource src(source);
    if (!src.start())
        return false;
    if (src.is_file()) {
        double t = 0;
        return src.frame_at(std::max(0.0, a.at), frame, t);
    }
    std::uint64_t seq = 0;
    for (int i = 0; i < 300 && !g_stop; ++i) { // up to 30 s
        if (src.latest(frame, seq))
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

// Says in plain words what the model thinks.
void print_model_verdict(const Reading& r, const VeilModel& model)
{
    std::puts("class        chance");
    for (size_t i = 0; i < r.chances.size(); ++i)
        std::printf("  %-10s %.3f\n", model.classes()[i].c_str(), r.chances[i]);
    std::printf("An answer needs %.2f or more.\n\n", model.threshold());
    std::printf("verdict:  %s\n", verdict_name(r.verdict));
    if (r.verdict == VeilState::Unknown)
        std::puts(
            "          The model is unsure, or says the veil is not in view.\n"
            "          The last known state would stand.");
}

// Says in plain words how each square votes, and who wins.
void print_verdict(const Reading& r, const Config& cfg)
{
    const DetectConfig& d = cfg.detect;
    const int n = static_cast<int>(cfg.squares.size());
    std::puts("square   red share   votes");
    for (int i = 0; i < n; ++i)
        std::printf(
            "  %2d       %.3f     %s\n",
            i + 1,
            r.shares[i],
            square_vote(r.shares[i], d) == VeilState::Unknown ? "ABSTAINED" : to_string(square_vote(r.shares[i], d)));
    std::printf(
        "A square votes CLOSED at %.2f or more, OPEN at %.2f or less, and abstains in between.\n\n",
        d.closed_threshold,
        d.open_threshold);
    std::printf(
        "votes:    %d closed (needs %d), %d open (needs %d), %d abstained, of %d\n",
        r.closed,
        d.closed_votes,
        r.open,
        d.open_votes,
        n - r.closed - r.open,
        n);
    std::printf("verdict:  %s\n", verdict_name(r.verdict));
    if (r.verdict == VeilState::Unknown)
        std::puts(
            "          Not enough votes either way. The last known state would stand.\n"
            "          Fine if someone is blocking the veil. If the veil is in plain view,\n"
            "          move the squares that vote wrong, or adjust the colors.");
}

// Prints the colors in the squares next to the config's limits, to guide tuning.
void print_color_stats(const cv::Mat& frame, const Config& cfg)
{
    const ColorConfig& c = cfg.color;
    int hist[180] = { };
    double sat_sum = 0, val_sum = 0;
    int n = 0;
    for (const cv::Rect& sq : cfg.squares) {
        cv::Mat hsv;
        cv::cvtColor(frame(sq), hsv, cv::COLOR_BGR2HSV);
        for (int y = 0; y < hsv.rows; ++y) {
            for (int x = 0; x < hsv.cols; ++x) {
                cv::Vec3b p = hsv.at<cv::Vec3b>(y, x);
                if (p[1] < 50 || p[2] < 15)
                    continue; // skip grey and black
                ++hist[p[0]];
                sat_sum += p[1];
                val_sum += p[2];
                ++n;
            }
        }
    }
    std::puts("\ncolors in the squares (grey and black left out):");
    if (n == 0) {
        std::puts("  almost no color at all");
        return;
    }
    int mode = 0;
    for (int h = 1; h < 180; ++h)
        if (hist[h] > hist[mode])
            mode = h;
    std::printf("  most common hue:    %3d   counts as red if <= %d or >= %d\n", mode, c.hue_low_max, c.hue_high_min);
    std::printf("  average saturation: %3.0f   counts as red if >= %d\n", sat_sum / n, c.sat_min);
    std::printf("  average brightness: %3.0f   counts as red if %d to %d\n", val_sum / n, c.val_min, c.val_max);
    std::puts("  These are averages over every colored pixel, gold included.");
}

// Lets the user drag squares one at a time. Those already picked stay in view.
std::vector<cv::Rect> pick_squares(const cv::Mat& frame)
{
    const char* title = "veilwatch: drag a square, ENTER adds it, ENTER alone finishes";
    std::puts(
        "Drag a square on plain veil and press ENTER to add it. Repeat, spread out.\n"
        "Press ENTER without dragging to finish.");
    std::vector<cv::Rect> squares;
    cv::Mat view = frame.clone();
    for (;;) {
        cv::Rect r = cv::selectROI(title, view, false, false);
        if (r.area() == 0)
            break;
        squares.push_back(r);
        cv::rectangle(view, r, cv::Scalar(0, 255, 255), 2);
        draw_text(view, std::to_string(squares.size()), cv::Point(r.x + 4, r.y + 18), 0.5, cv::Scalar(0, 255, 255));
    }
    cv::destroyAllWindows();
    return squares;
}

int cmd_calibrate(const Args& a, Config& cfg)
{
    if (cfg.detector == DetectorKind::Model)
        std::puts("note: this config uses detector = model, which ignores the squares.");
    cfg.detector = DetectorKind::Votes;
    const Detector detector(cfg);
    std::string source = a.source.empty() ? cfg.source : a.source;
    cv::Mat frame;
    if (!grab_one_frame(a, source, frame)) {
        std::fprintf(stderr, "could not get a frame\n");
        return 1;
    }
    std::printf("frame size: %dx%d\n", frame.cols, frame.rows);

    // Headless: save the raw frame, so coordinates can be read in an image editor.
    if (!a.save_frame.empty() && a.rois.empty()) {
        if (!cv::imwrite(a.save_frame, frame))
            return 1;
        std::printf("saved %s. Read x,y,w,h for each square from it and pass --roi.\n", a.save_frame.c_str());
        return 0;
    }

    std::vector<cv::Rect> squares;
    if (a.rois.empty()) {
        squares = pick_squares(frame);
    }
    else {
        for (const std::string& text : a.rois) {
            cv::Rect r;
            if (!parse_roi(text, r)) {
                std::fprintf(stderr, "bad --roi %s, expected X,Y,W,H\n", text.c_str());
                return 1;
            }
            squares.push_back(r);
        }
    }
    if (squares.empty()) {
        std::fprintf(stderr, "no squares chosen\n");
        return 1;
    }
    const cv::Rect whole(0, 0, frame.cols, frame.rows);
    for (const cv::Rect& r : squares) {
        if (r.width <= 0 || r.height <= 0 || (r & whole) != r) {
            std::fprintf(stderr, "square %d,%d,%d,%d does not fit the frame\n", r.x, r.y, r.width, r.height);
            return 1;
        }
    }

    // Check the votes first. A bad count must not cost the old squares.
    cfg.squares = squares;
    std::string err;
    if (!resolve_votes(cfg, err) || !save_squares(a.config, squares, frame.size(), err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf(
        "saved %d square%s to %s\n\n",
        static_cast<int>(squares.size()),
        squares.size() == 1 ? "" : "s",
        a.config.c_str());

    Reading r;
    if (!read_veil(frame, cfg, r))
        return 1;
    print_verdict(r, cfg);
    print_color_stats(frame, cfg);
    if (!a.save_frame.empty())
        save_checked(a.save_frame, frame, cfg, detector, r);

    std::printf(
        "\nThis frame should be CLOSED. Next, test an open frame:\n"
        "  veilwatch check -c %s OPEN_IMAGE_OR_VIDEO\n",
        a.config.c_str());
    return 0;
}

// Runs a whole video through the tracker and reports every change.
int check_video(const Args& a, const Config& cfg, Detector& detector, FrameSource& src)
{
    const double period = 1.0 / cfg.sample_fps;
    bool first_only = cfg.trigger.mode == TriggerMode::FirstOfDay;
    VeilTracker tracker(cfg.detect);
    cv::Mat frame;
    double t = 0, frame_t = 0, lo = 1, hi = 0;
    int samples = 0, neither = 0, fires = 0;
    bool ever_closed = false, size_checked = false;

    std::printf("scanning %s at %g samples per second...\n\n", a.input.c_str(), cfg.sample_fps);
    while (!g_stop && src.frame_at(t, frame, frame_t)) {
        t = frame_t + period;
        if (!size_checked && !detector.uses_model()) {
            frame_matches(frame, cfg);
            size_checked = true;
        }
        Reading r;
        if (!detector.read(frame, r)) {
            std::fprintf(stderr, "%s\n", detector.misfit(frame).c_str());
            return 1;
        }
        ++samples;
        lo = std::min(lo, r.average);
        hi = std::max(hi, r.average);
        if (r.verdict == VeilState::Unknown)
            ++neither;

        const bool changed = tracker.update(frame_t, r.verdict);
        if (a.verbose && detector.uses_model()) {
            std::printf(
                "  %s  %s  -> %-7s state %s\n",
                clock_time(frame_t).c_str(),
                detector.describe(r).c_str(),
                verdict_name(r.verdict),
                to_string(tracker.state()));
        }
        else if (a.verbose) {
            std::printf(
                "  %s  red %.3f  votes: %s  -> %-7s state %s",
                clock_time(frame_t).c_str(),
                r.average,
                vote_text(r).c_str(),
                verdict_name(r.verdict),
                to_string(tracker.state()));
            std::printf("  [");
            for (size_t i = 0; i < r.shares.size(); ++i)
                std::printf("%s%.2f", i ? " " : "", r.shares[i]);
            std::puts("]");
        }
        if (!changed)
            continue;
        std::string note;
        bool save_now = false;
        if (tracker.state() == VeilState::Closed)
            ever_closed = true;
        if (tracker.state() == VeilState::Open && tracker.previous() == VeilState::Closed) {
            if (fires == 0 || !first_only) {
                note = "  <- would fire";
                save_now = fires == 0 && !a.save_frame.empty();
            }
            else {
                note = "  (not first of the day, ignored)";
            }
            ++fires;
        }
        else if (tracker.state() == VeilState::Open) {
            note = "  (never seen closed first, ignored)";
        }
        std::printf(
            "%s  %s  %-6s  %s%s\n",
            a.verbose ? "=>" : "",
            clock_time(frame_t).c_str(),
            to_string(tracker.state()),
            detector.describe(r).c_str(),
            note.c_str());
        if (save_now)
            save_checked(a.save_frame, frame, cfg, detector, r);
    }

    if (samples == 0) {
        std::fprintf(stderr, "no frames read\n");
        return 1;
    }
    if (detector.uses_model())
        std::printf("\n%d samples.\n", samples);
    else
        std::printf("\n%d samples. Average red share ranged %.3f to %.3f.\n", samples, lo, hi);
    std::printf(
        "%.0f%% of samples were NEITHER (%s).\n",
        100.0 * neither / samples,
        detector.uses_model() ? "unsure, or the veil not in view" : "too few votes either way");
    if (!ever_closed)
        std::puts(
            "The veil never registered as CLOSED, so nothing would fire. "
            "Check a closed frame with --at.");
    else if (fires == 0)
        std::puts("The veil never registered as OPEN after being closed, so nothing would fire.");
    std::puts("Days, hours and the state file are ignored here.");
    return 0;
}

int cmd_check(const Args& a, Config& cfg)
{
    if (a.input.empty()) {
        std::fprintf(stderr, "check needs an image or video file\n");
        return 2;
    }
    std::string err;
    Detector detector(cfg);
    if (!detector.prepare(err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }

    cv::Mat frame;
    FrameSource src(a.input);
    if (is_image_file(a.input)) {
        frame = cv::imread(a.input);
        if (frame.empty()) {
            std::fprintf(stderr, "cannot read %s\n", a.input.c_str());
            return 1;
        }
    }
    else {
        if (!src.is_file() || !src.start()) {
            std::fprintf(stderr, "cannot open video %s\n", a.input.c_str());
            return 1;
        }
        if (a.at < 0)
            return check_video(a, cfg, detector, src);
        double t = 0;
        if (!src.frame_at(a.at, frame, t)) {
            std::fprintf(stderr, "no frame at %.1f s\n", a.at);
            return 1;
        }
        std::printf("frame at %s\n", clock_time(t).c_str());
    }

    std::printf("frame size: %dx%d\n", frame.cols, frame.rows);
    if (!detector.uses_model())
        frame_matches(frame, cfg);
    std::puts("");
    Reading r;
    if (!detector.read(frame, r)) {
        if (detector.uses_model()) {
            std::fprintf(stderr, "%s\n", detector.misfit(frame).c_str());
            return 1;
        }
        std::fprintf(
            stderr,
            "the squares do not fit this frame. Use a full frame from the "
            "same stream, not a crop.\n");
        return 1;
    }
    if (detector.uses_model()) {
        print_model_verdict(r, detector.model());
    }
    else {
        print_verdict(r, cfg);
        print_color_stats(frame, cfg);
    }
    if (!a.save_frame.empty())
        save_checked(a.save_frame, frame, cfg, detector, r);
    return 0;
}

int cmd_run(const Args& a, Config& cfg)
{
    if (!a.source.empty())
        cfg.source = a.source;
    if (cfg.source.empty()) {
        std::fprintf(stderr, "no source set\n");
        return 1;
    }
    std::string err;
    Detector detector(cfg);
    if (!detector.prepare(err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }

    FrameSource src(cfg.source);
    if (!src.start()) {
        std::fprintf(stderr, "cannot open %s\n", cfg.source.c_str());
        return 1;
    }

    VeilTracker tracker(cfg.detect);
    Schedule schedule(cfg.trigger, a.ignore_schedule);
    CommandRunner runner;

    std::ofstream trace;
    if (!a.trace.empty()) {
        trace.open(a.trace, std::ios::trunc);
        if (detector.uses_model()) {
            trace << "wall_time,t_sec,state";
            for (const std::string& name : detector.model().classes())
                trace << ",p_" << name;
        }
        else {
            trace << "wall_time,t_sec,red_share,state,closed_votes,open_votes";
            for (size_t i = 1; i <= cfg.squares.size(); ++i)
                trace << ",square_" << i;
        }
        trace << "\n";
    }

    log_line("watching " + cfg.source + (src.is_file() ? " (file)" : " (live)"));
    if (detector.uses_model())
        log_line("using the model " + cfg.model_file);
    bool misfit_warned = false, size_warned = false, first_preview = true;

    // Keeps the windows alive for a while and watches for the quit keys.
    // Windows and macOS hold us here while the user drags or resizes a window.
    // That time is a pause. It must not count toward a hold.
    using clock = std::chrono::steady_clock;
    clock::duration paused { };
    auto poll_keys = [&](int ms) {
        const auto before = clock::now();
        int key = cv::waitKey(ms);
        const auto held = clock::now() - before;
        if (held > std::chrono::milliseconds(ms + 200)) {
            paused += held;
            log_line("window moved or resized, paused " + fmt(std::chrono::duration<double>(held).count()) + " s");
        }
        if (key == 'q' || key == 27)
            g_stop = 1;
    };

    auto draw = [&](const cv::Mat& frame, const Reading& r, VeilState state, const char* label, double zoom) {
        return detector.uses_model() ? annotate_model(frame, detector, r, state, label, zoom)
                                     : annotate(frame, cfg, r, state, label, false, zoom);
    };

    // One sample: measure, update state, maybe fire.
    auto process = [&](const cv::Mat& frame, double t) {
        Reading r;
        if (!detector.read(frame, r)) {
            if (!misfit_warned)
                log_line(detector.misfit(frame));
            misfit_warned = true;
            return;
        }
        misfit_warned = false;
        if (!size_warned && !detector.uses_model()) {
            frame_matches(frame, cfg);
            size_warned = true;
        }

        bool changed = tracker.update(t, r.verdict);
        std::time_t now = std::time(nullptr);

        const std::string reading = detector.describe(r);

        if (trace.is_open()) {
            if (detector.uses_model()) {
                trace << local_time_string(now) << "," << fmt(t) << "," << to_string(tracker.state());
                for (double chance : r.chances)
                    trace << "," << fmt(chance, "%.4f");
            }
            else {
                trace << local_time_string(now) << "," << fmt(t) << "," << fmt(r.average) << ","
                      << to_string(tracker.state()) << "," << r.closed << "," << r.open;
                for (double share : r.shares)
                    trace << "," << fmt(share);
            }
            trace << "\n";
        }
        if (a.verbose)
            log_line(
                "t=" + fmt(t, "%.1f") + (detector.uses_model() ? "" : " red=" + fmt(r.average)) + " " + reading + "  " +
                to_string(tracker.state()));

        if (changed) {
            log_line(
                std::string("veil ") + to_string(tracker.state()) + " (" + reading + ", t=" + fmt(t, "%.1f") + ")");

            // Fire only on a seen CLOSED -> OPEN change. Starting up with the
            // veil already open fires nothing.
            if (tracker.state() == VeilState::Open && tracker.previous() == VeilState::Closed) {
                std::string why;
                if (!schedule.should_fire(now, why)) {
                    log_line("opening ignored: " + why);
                }
                else {
                    std::string snap;
                    if (!cfg.snapshot_dir.empty()) {
                        std::error_code ec;
                        std::filesystem::create_directories(cfg.snapshot_dir, ec);
                        snap = cfg.snapshot_dir + "/opened-" + local_time_string(now, "%Y%m%d-%H%M%S") + ".jpg";
                        if (!cv::imwrite(snap, draw(frame, r, tracker.state(), "OPEN", 1)))
                            snap.clear();
                    }
                    log_line("TRIGGER: veil opened" + (snap.empty() ? "" : ", snapshot " + snap));
                    if (a.dry_run || cfg.on_open_command.empty()) {
                        log_line("no command run" + std::string(a.dry_run ? " (dry run)" : ""));
                    }
                    else {
                        runner.run(
                            cfg.on_open_command,
                            { { "VEILWATCH_EVENT", "opened" },
                              { "VEILWATCH_TIME", local_time_string(now) },
                              { "VEILWATCH_RED_SHARE", detector.uses_model() ? "" : fmt(r.average) },
                              { "VEILWATCH_SNAPSHOT", snap } });
                    }
                    schedule.mark_fired(now);
                }
            }
        }

        if (a.preview) {
            const double zoom = 1 / preview_scale(frame);
            show_preview("veilwatch", draw(frame, r, tracker.state(), to_string(tracker.state()), zoom), first_preview);
            if (!detector.uses_model())
                show_preview(
                    "veilwatch: counted as red",
                    annotate(frame, cfg, r, r.verdict, verdict_name(r.verdict), true, zoom),
                    first_preview);
            first_preview = false;
            poll_keys(1);
        }
    };

    const double period = 1.0 / cfg.sample_fps;
    cv::Mat frame;

    if (src.is_file()) {
        // Sample by media time, as fast as the machine allows.
        double t = 0, frame_t = 0;
        while (!g_stop && src.frame_at(t, frame, frame_t)) {
            process(frame, frame_t);
            t = frame_t + period;
        }
        log_line("end of file");
    }
    else {
        const auto start = clock::now();
        const auto step = std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(period));
        auto next = start;
        std::uint64_t seq = 0;
        bool stale_warned = false;

        while (!g_stop) {
            next += step;
            const auto due = [&] { return next + paused; };
            // Between samples the windows still need care, or they will not drag or resize.
            while (a.preview && !first_preview && !g_stop && clock::now() < due()) {
                poll_keys(10);
            }
            if (g_stop)
                break;
            std::this_thread::sleep_until(due());
            runner.reap();

            if (!src.latest(frame, seq)) {
                if (src.seconds_since_frame() > 15 && !stale_warned) {
                    log_line("no new frames for 15 s");
                    stale_warned = true;
                }
                continue;
            }
            stale_warned = false;
            double t = std::chrono::duration<double>(clock::now() - start - paused).count();
            process(frame, t);
        }
    }

    runner.reap();
    log_line("stopped");
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    Args args;
    bool parsed = parse_args(argc, argv, args);
    bool known = args.command == "calibrate" || args.command == "check" || args.command == "run";
    if (!parsed || !known) {
        usage();
        return 2;
    }

    Config cfg;
    std::string err;
    if (!load_config(args.config, cfg, err)) {
        std::fprintf(stderr, "config error: %s\n", err.c_str());
        return 1;
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    if (args.command == "calibrate")
        return cmd_calibrate(args, cfg);
    if (args.command == "check")
        return cmd_check(args, cfg);
    return cmd_run(args, cfg);
}
