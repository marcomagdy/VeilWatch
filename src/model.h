#pragma once

#include "detector.h"

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

// A trained classifier: an ONNX file, and the model.json written beside it by
// "watchtrain export". See training/README.md.
class VeilModel {
public:
    VeilModel();
    ~VeilModel();

    // Loads path and the model.json in the same folder, then tries the model once.
    bool load(const std::string& path, std::string& err);

    // Judges one frame. The class "closed" reads CLOSED and "open" reads OPEN. Any other
    // class, or a chance below the threshold, reads Unknown.
    // Returns false if the frame is not the shape the model was trained on.
    bool read(const cv::Mat& bgr, Reading& out);

    // The part of a frame the model looks at. Empty if the frame has another shape.
    cv::Rect region_in(const cv::Size& frame) const;

    const std::vector<std::string>& classes() const { return m_classes; }
    double threshold() const { return m_threshold; }
    cv::Size frame_size() const { return m_frame_size; }

private:
    bool load_info(const std::string& path, std::string& err);
    bool run(const cv::Mat& bgr, std::vector<double>& chances);

    struct Net; // keeps the dnn header out of the rest of the program
    std::unique_ptr<Net> m_net;
    std::vector<std::string> m_classes;
    cv::Rect m_region;     // empty means the whole frame
    cv::Size m_frame_size; // the frame the region was measured on. Empty if unknown.
    int m_size = 0;        // the network takes m_size x m_size pixels
    double m_threshold = 1;
};
