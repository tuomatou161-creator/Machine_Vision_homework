#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// 使用线段的斜率计算延长线在指定横坐标处的纵坐标。
double lineY(const cv::Vec4i& line, double x)
{
    return line[1] + (x - line[0]) * (line[3] - line[1]) / (line[2] - line[0]);
}

// 检测明显长于内孔边缘的线段，并合并来自同一条长边的候选。
std::vector<cv::Vec4i> findLongEdges(const cv::Mat& edges)
{
    std::vector<cv::Vec4i> candidates;
    cv::HoughLinesP(edges, candidates, 1, CV_PI / 360, 45, edges.cols * 0.53, 10);
    const auto span = [](const cv::Vec4i& line) { return std::abs(line[2] - line[0]); };
    std::sort(candidates.begin(), candidates.end(), [&](const cv::Vec4i& a, const cv::Vec4i& b) {
        return span(a) > span(b);
    });

    std::vector<cv::Vec4i> longEdges;
    const double centerX = (edges.cols - 1) / 2.0;
    for (const auto& line : candidates) {
        if (span(line) < edges.cols * 0.53 || std::abs(line[3] - line[1]) > span(line) * 0.25) {
            continue;
        }
        if (longEdges.empty() || std::abs(lineY(line, centerX) - lineY(longEdges.front(), centerX)) >
            edges.rows * 0.35) {
            longEdges.push_back(line);
        }
        if (longEdges.size() == 2) {
            break;
        }
    }
    std::sort(longEdges.begin(), longEdges.end(), [&](const cv::Vec4i& a, const cv::Vec4i& b) {
        return lineY(a, centerX) < lineY(b, centerX);
    });
    return longEdges;
}

// 处理 3916.jpg，生成边缘图和标出工件长边的原图。
int main(int argc, char* argv[])
{
    const bool checkOnly = argc == 2 && std::string(argv[1]) == "--check";
    const std::string path = argc == 2 && !checkOnly ? argv[1] : "3916.jpg";
    if (argc > 2) {
        std::cerr << "Usage: practice3.exe [image_path | --check]\n";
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
    const auto longEdges = findLongEdges(edges);
    if (longEdges.size() != 2) {
        std::cerr << "Expected two long edges, detected " << longEdges.size() << '\n';
        return 2;
    }

    cv::Mat canny = cv::Mat::zeros(canvasHeight, canvasWidth, CV_8UC1);
    edges.copyTo(canny(region));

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
    for (const auto& line : longEdges) {
        const cv::Point left(0, cvRound(region.y + lineY(line, -region.x)));
        const cv::Point right(canvasWidth - 1, cvRound(region.y + lineY(line, canvasWidth - 1 - region.x)));
        cv::line(src, left, right, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        std::cout << "Long edge: " << left << " -> " << right << '\n';
    }
    if (checkOnly) {
        return 0;
    }

    // 区域插值缩小预览，避免单像素边缘在窗口缩放时出现断点。
    const cv::Size previewSize(650, 488);
    cv::Mat cannyPreview, srcPreview;
    cv::resize(canny, cannyPreview, previewSize, 0, 0, cv::INTER_AREA);
    cv::resize(src, srcPreview, previewSize, 0, 0, cv::INTER_AREA);
    cv::imshow("canny", cannyPreview);
    cv::imshow("src", srcPreview);
    cv::moveWindow("canny", 24, 72);
    cv::moveWindow("src", 700, 72);
    while (cv::waitKey(50) < 0 && cv::getWindowProperty("canny", cv::WND_PROP_VISIBLE) >= 1 &&
        cv::getWindowProperty("src", cv::WND_PROP_VISIBLE) >= 1) {
    }
    cv::destroyAllWindows();
    return 0;
}
