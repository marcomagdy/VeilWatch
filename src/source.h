#pragma once

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

// Where frames come from. Two modes:
//  - Live (camera, RTSP, RTMP, SRT, HLS): a thread reads every frame and keeps
//    only the newest. Reading slowly from a live stream would fall behind.
//  - File: read in order, by media time. For testing on recordings.
class FrameSource {
public:
    explicit FrameSource(std::string spec);
    ~FrameSource();

    FrameSource(const FrameSource&) = delete;
    FrameSource& operator=(const FrameSource&) = delete;

    bool is_file() const { return is_file_; }

    // Live: starts the reader thread. File: opens it. False if a file fails to open.
    bool start();

    // Live only. Copies the newest frame if newer than seq. Updates seq.
    bool latest(cv::Mat& out, std::uint64_t& seq);

    // Live only. Seconds since the last frame arrived (or since start).
    double seconds_since_frame() const;

    // File only. First frame at or after t seconds. False at the end.
    bool frame_at(double t, cv::Mat& out, double& frame_t);

private:
    bool open();
    void reader_loop();

    std::string spec_;
    bool is_file_ = false;
    cv::VideoCapture cap_;

    std::thread reader_;
    std::atomic<bool> running_{false};
    std::mutex mu_;
    cv::Mat newest_;
    std::uint64_t newest_seq_ = 0;
    std::atomic<std::int64_t> last_frame_ms_{0};
};
