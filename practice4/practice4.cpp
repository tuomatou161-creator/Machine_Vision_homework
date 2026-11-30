#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// 用概率霍夫变换找到线段端点。最短长度用于过滤圆孔和槽的短边。
std::vector<cv::Vec4i> findStraightSegments(const cv::Mat& edges)
{
    std::vector<cv::Vec4i> detected;
    cv::HoughLinesP(edges, detected, 1, CV_PI / 360, 30, 43, 9);

    // 优先保留最长的候选，再过滤落在同一条直线上的重复短线段。
    const auto length = [](const cv::Vec4i& line) {
        return std::hypot(line[2] - line[0], line[3] - line[1]);
    };
    std::sort(detected.begin(), detected.end(), [&](const auto& a, const auto& b) {
        return length(a) > length(b);
    });

    std::vector<cv::Vec4i> segments;
    for (const auto& candidate : detected) {
        const cv::Point2d first(candidate[0], candidate[1]);
        const cv::Point2d last(candidate[2], candidate[3]);
        const bool overlaps = std::any_of(segments.begin(), segments.end(), [&](const auto& segment) {
            const cv::Point2d start(segment[0], segment[1]);
            const cv::Point2d direction = cv::Point2d(segment[2], segment[3]) - start;
            const double size = length(segment);
            const cv::Point2d unit = direction * (1.0 / size);
            const double firstPosition = unit.dot(first - start);
            const double lastPosition = unit.dot(last - start);
            return std::abs(unit.cross(first - start)) < 3 && std::abs(unit.cross(last - start)) < 3 &&
                std::min(firstPosition, lastPosition) <= size && std::max(firstPosition, lastPosition) >= 0;
        });
        if (!overlaps) {
            segments.push_back(candidate);
        }
    }
    return segments;
}

int main(int argc, char* argv[])
{
    const bool checkOnly = argc == 2 && std::string(argv[1]) == "--check";
    const std::string path = argc == 2 && !checkOnly ? argv[1] : "3916.jpg";
    if (argc > 2) {
        std::cerr << "Usage: practice4.exe [image_path | --check]\n";
        return 1;
    }

    const cv::Mat gray = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
        std::cerr << "Cannot read image: " << path << '\n';
        return 1;
    }

    // 等比例放大近裁图，让工件在画面中的尺寸接近练习截图。
    const int canvasWidth = 760;
    const int canvasHeight = 570;
    const double scale = std::min(251.0 / gray.cols, 124.0 / gray.rows);
    cv::Mat enlarged;
    cv::resize(gray, enlarged, cv::Size(std::max(1, cvRound(gray.cols * scale)),
        std::max(1, cvRound(gray.rows * scale))), 0, 0, cv::INTER_CUBIC);
    const cv::Rect region(235, 246, enlarged.cols, enlarged.rows);

    cv::Mat blurred, edges;
    cv::GaussianBlur(enlarged, blurred, cv::Size(5, 5), 1.0);
    cv::Canny(blurred, edges, 50, 120, 3, true);
    const auto segments = findStraightSegments(edges);
    if (segments.size() != 5) {
        std::cerr << "Expected five straight segments, detected " << segments.size() << '\n';
        return 2;
    }


    // 用输入图四角的平均灰度填充画布，淡化近裁图周围的拼接边界。
    const double background = (gray.at<uchar>(0, 0) + gray.at<uchar>(0, gray.cols - 1) +
        gray.at<uchar>(gray.rows - 1, 0) + gray.at<uchar>(gray.rows - 1, gray.cols - 1)) / 4.0;
    cv::Mat padded(canvasHeight, canvasWidth, CV_8UC1, cv::Scalar(background));
    constexpr int feather = 12;
    for (int y = region.y - feather; y < region.y + region.height + feather; ++y) {
        for (int x = region.x - feather; x < region.x + region.width + feather; ++x) {
            const int sourceX = std::clamp(x - region.x, 0, region.width - 1);
            const int sourceY = std::clamp(y - region.y, 0, region.height - 1);
            const int distance = std::max(std::abs(x - region.x - sourceX), std::abs(y - region.y - sourceY));
            const double weight = 1.0 - static_cast<double>(distance) / feather;
            padded.at<uchar>(y, x) = cv::saturate_cast<uchar>(
                weight * enlarged.at<uchar>(sourceY, sourceX) + (1.0 - weight) * background);
        }
    }

    cv::Mat src;
    cv::cvtColor(padded, src, cv::COLOR_GRAY2BGR);
    // 保留检测到的端点，只在工件和槽口的直边上画线。
    for (const auto& segment : segments) {
        const cv::Point start(segment[0], segment[1]);
        const cv::Point end(segment[2], segment[3]);
        cv::line(src, start + region.tl(), end + region.tl(), cv::Scalar(0, 255, 255), 3, cv::LINE_AA);
        std::cout << "Segment: " << start << " -> " << end << '\n';
    }
    if (checkOnly) {
        return 0;
    }

    cv::imshow("src", src);
    cv::moveWindow("src", 335, 100);
    while (cv::waitKey(50) < 0 && cv::getWindowProperty("src", cv::WND_PROP_VISIBLE) >= 1) {
    }
    cv::destroyAllWindows();
    return 0;
}
