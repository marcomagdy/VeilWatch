#include "model.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>

// This file alone is built with exceptions and RTTI on. OpenCV throws on a damaged model, and there
// is no way to check one beforehand. Nothing may leave this file as an exception.

struct VeilModel::Net {
    cv::dnn::Net net;
};

VeilModel::VeilModel() = default;
VeilModel::~VeilModel() = default;

namespace {

bool read_ints(const cv::FileNode& node, size_t count, std::vector<int>& out)
{
    out.clear();
    if (!node.isSeq() || node.size() != count)
        return false;
    for (const cv::FileNode& n : node) {
        if (!n.isInt())
            return false;
        out.push_back(static_cast<int>(n));
    }
    return true;
}

bool is_unset(const cv::FileNode& node)
{
    return node.empty() || node.isNone();
}

} // namespace

bool VeilModel::load_info(const std::string& path, std::string& err)
{
    cv::FileStorage file(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!file.isOpened()) {
        err = "cannot open " + path + ". It must sit beside the model.";
        return false;
    }

    const cv::FileNode classes = file["classes"];
    for (const cv::FileNode& n : classes)
        m_classes.push_back(n.isString() ? static_cast<std::string>(n) : "");
    for (const char* name : { "closed", "open" }) {
        if (std::count(m_classes.begin(), m_classes.end(), name) != 1) {
            err = path + ": the model needs a class named \"" + name + "\"";
            return false;
        }
    }

    const cv::FileNode input = file["input"];
    const cv::FileNode size = input["size"];
    if (!size.isInt() || static_cast<int>(size) <= 0) {
        err = path + ": bad input size";
        return false;
    }
    m_size = static_cast<int>(size);
    if (static_cast<std::string>(input["resize"]) != "area" || static_cast<std::string>(input["color"]) != "RGB") {
        err = path + ": this version only knows models with area resizing and RGB color";
        return false;
    }

    std::vector<int> v;
    if (!is_unset(input["frame_size"])) {
        if (!read_ints(input["frame_size"], 2, v) || v[0] <= 0 || v[1] <= 0) {
            err = path + ": bad frame_size";
            return false;
        }
        m_frame_size = cv::Size(v[0], v[1]);
    }
    if (!is_unset(input["region"])) {
        const cv::Rect frame(cv::Point(0, 0), m_frame_size);
        if (read_ints(input["region"], 4, v))
            m_region = cv::Rect(v[0], v[1], v[2], v[3]);
        if (m_region.empty() || (m_region & frame) != m_region) {
            err = path + ": bad region";
            return false;
        }
    }

    const cv::FileNode threshold = file["decide"]["threshold"];
    m_threshold = threshold.isInt() || threshold.isReal() ? static_cast<double>(threshold) : 0;
    if (!(m_threshold > 0 && m_threshold <= 1)) {
        err = path + ": bad threshold";
        return false;
    }
    return true;
}

bool VeilModel::load(const std::string& path, std::string& err)
{
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        err = "no model at " + path;
        return false;
    }
    const std::string info = (std::filesystem::path(path).parent_path() / "model.json").string();
    try {
        if (!load_info(info, err))
            return false;
    }
    catch (const std::exception& e) {
        err = "cannot read " + info + ": " + e.what();
        return false;
    }
    try {
        m_net = std::make_unique<Net>();
        m_net->net = cv::dnn::readNetFromONNX(path);
    }
    catch (const std::exception& e) {
        err = "cannot load " + path + ": " + e.what();
        return false;
    }

    // One try now. A model that cannot run should fail here, not during a service.
    std::vector<double> chances;
    if (!run(cv::Mat::zeros(m_size, m_size, CV_8UC3), chances)) {
        err = path + " does not run, or does not match " + info;
        return false;
    }
    return true;
}

// Mirrors region_in() in training/src/watchtrain/video.py. The two must agree.
cv::Rect VeilModel::region_in(const cv::Size& frame) const
{
    if (m_frame_size.empty())
        return cv::Rect(cv::Point(0, 0), frame);
    // Recordings come in several sizes, so the region scales. Another shape is another view.
    const int fw = m_frame_size.width, fh = m_frame_size.height;
    if (std::abs(frame.width * fh - frame.height * fw) > std::max(fw, fh)) // a pixel of rounding
        return cv::Rect();
    const cv::Rect r = m_region.empty() ? cv::Rect(0, 0, fw, fh) : m_region;
    const cv::Point from(r.x * frame.width / fw, r.y * frame.height / fh);
    const cv::Point to(r.br().x * frame.width / fw, r.br().y * frame.height / fh);
    return cv::Rect(from, to) & cv::Rect(cv::Point(0, 0), frame);
}

// Mirrors crop() in video.py and compare() in export.py.
bool VeilModel::run(const cv::Mat& bgr, std::vector<double>& chances)
{
    chances.clear();
    try {
        cv::Mat small;
        cv::resize(bgr, small, cv::Size(m_size, m_size), 0, 0, cv::INTER_AREA);
        m_net->net.setInput(cv::dnn::blobFromImage(small, 1.0 / 255, cv::Size(), cv::Scalar(), true));
        const cv::Mat out = m_net->net.forward();
        if (out.type() != CV_32F || out.total() != m_classes.size() || !out.isContinuous())
            return false;
        for (size_t i = 0; i < out.total(); ++i) {
            const double p = out.ptr<float>()[i];
            if (!std::isfinite(p))
                return false;
            chances.push_back(p);
        }
    }
    catch (const std::exception&) {
        return false;
    }
    return true;
}

bool VeilModel::read(const cv::Mat& bgr, Reading& out)
{
    out = Reading { };
    if (!m_net || bgr.empty() || bgr.type() != CV_8UC3)
        return false;
    const cv::Rect region = region_in(bgr.size());
    if (region.empty() || !run(bgr(region), out.chances))
        return false;
    const auto best = std::max_element(out.chances.begin(), out.chances.end());
    const std::string& name = m_classes[best - out.chances.begin()];
    if (*best < m_threshold)
        return true;
    if (name == "closed")
        out.verdict = VeilState::Closed;
    else if (name == "open")
        out.verdict = VeilState::Open;
    return true;
}
