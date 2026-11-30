#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <iostream>
#include <string>
#include <vector>

// 从彩色区域找到照片的四个角，按左上、右上、右下、左下排序。
std::vector<cv::Point2f> findPhotoCorners(const cv::Mat& source)
{
    cv::Mat hsv, mask;
    cv::cvtColor(source, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, 30, 0), cv::Scalar(180, 255, 255), mask);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE,
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) {
        return {};
    }
    const auto largest = std::max_element(contours.begin(), contours.end(),
        [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); });
    std::vector<cv::Point> hull, polygon;
    cv::convexHull(*largest, hull);
    cv::approxPolyDP(hull, polygon, 0.012 * cv::arcLength(hull, true), true);
    if (polygon.size() != 4) {
        return {};
    }

    std::sort(polygon.begin(), polygon.end(), [](const auto& a, const auto& b) { return a.y < b.y; });
    if (polygon[0].x > polygon[1].x) {
        std::swap(polygon[0], polygon[1]);
    }
    if (polygon[2].x < polygon[3].x) {
        std::swap(polygon[2], polygon[3]);
    }
    return {polygon.begin(), polygon.end()};
}

// 将照片四角映射到水平矩形，矩形外的白底和黑框会被裁去。
int main(int argc, char* argv[])
{
    const bool checkOnly = argc == 2 && std::string(argv[1]) == "--check";
    if (argc > 1 && !checkOnly) {
        std::cerr << "Usage: practice5.exe [--check]\n";
        return 1;
    }
    const std::string input = "3914.png";
    const std::string output = "3914_upright.png";
    const cv::Mat source = cv::imread(input, cv::IMREAD_COLOR);
    if (source.empty()) {
        std::cerr << "Cannot read " << input << '\n';
        return 1;
    }

    const auto corners = findPhotoCorners(source);
    if (corners.size() != 4) {
        std::cerr << "Cannot detect the four photo corners.\n";
        return 2;
    }
    const int width = cvRound((cv::norm(corners[1] - corners[0]) + cv::norm(corners[2] - corners[3])) / 2);
    const int height = cvRound((cv::norm(corners[3] - corners[0]) + cv::norm(corners[2] - corners[1])) / 2);
    constexpr int inset = 3;
    if (width <= 2 * inset || height <= 2 * inset) {
        std::cerr << "Detected photo is too small.\n";
        return 2;
    }

    const float right = static_cast<float>(width - 1);
    const float bottom = static_cast<float>(height - 1);
    const std::array<cv::Point2f, 4> target{{{0, 0}, {right, 0}, {right, bottom}, {0, bottom}}};
    const cv::Mat transform = cv::getPerspectiveTransform(corners.data(), target.data());
    cv::Mat upright;
    cv::warpPerspective(source, upright, transform, cv::Size(width, height), cv::INTER_LINEAR);
    // 裁掉四边最外侧的 3 像素，以清除原图边缘混入的白底和黑框。
    const cv::Mat result = upright(cv::Rect(inset, inset, width - 2 * inset, height - 2 * inset));
    if (!cv::imwrite(output, result)) {
        std::cerr << "Cannot write " << output << '\n';
        return 3;
    }
    std::cout << "Saved " << result.cols << " x " << result.rows << " to " << output << '\n';
    if (checkOnly) {
        return 0;
    }

    cv::imshow("practice5 - upright", result);
    cv::moveWindow("practice5 - upright", 430, 90);
    while (cv::waitKey(50) < 0 && cv::getWindowProperty("practice5 - upright", cv::WND_PROP_VISIBLE) >= 1) {
    }
    cv::destroyAllWindows();
    return 0;
}
