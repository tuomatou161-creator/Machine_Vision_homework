#include <opencv2/opencv.hpp>

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

// 蓝色封面的 B 通道比 R 通道亮，棕色桌面则通常相反。
cv::Mat segmentBookByColor(const cv::Mat& image)
{
    std::vector<cv::Mat> bgr;
    cv::split(image, bgr);
    cv::Mat blueMinusRed, mask;
    cv::subtract(bgr[0], bgr[2], blueMinusRed, cv::noArray(), CV_16S);
    cv::compare(blueMinusRed, 10, mask, cv::CMP_GT);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE,
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15)));
    return mask;
}

// 用最大区域的外轮廓恢复书的四边，保留书面上的浅色文字和图案。
std::vector<cv::Point> findBookOutline(const cv::Mat& mask)
{
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) {
        return {};
    }
    const auto largest = std::max_element(contours.begin(), contours.end(),
        [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); });
    std::vector<cv::Point> hull, outline;
    cv::convexHull(*largest, hull);
    cv::approxPolyDP(hull, outline, 0.012 * cv::arcLength(hull, true), true);
    return outline;
}

// 保留书本原来的朝向，将外侧桌面写为透明背景。
int main(int argc, char* argv[])
{
    const bool checkOnly = argc == 2 && std::string(argv[1]) == "--check";
    if (argc > 1 && !checkOnly) {
        std::cerr << "Usage: practice6.exe [--check]\n";
        return 1;
    }
    const std::string input = "ac5e31b44b4248ff693175d636624f1c.jpg";
    const std::string output = "book_extracted.png";
    const cv::Mat image = cv::imread(input, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Cannot read " << input << '\n';
        return 1;
    }

    const auto outline = findBookOutline(segmentBookByColor(image));
    if (outline.size() != 4 || !cv::isContourConvex(outline)) {
        std::cerr << "Cannot detect the four sides of the book.\n";
        return 2;
    }

    const cv::Rect bounds = cv::boundingRect(outline);
    cv::Mat alpha = cv::Mat::zeros(image.size(), CV_8UC1);
    cv::fillConvexPoly(alpha, outline, cv::Scalar(255), cv::LINE_AA);
    cv::Mat book;
    cv::cvtColor(image(bounds), book, cv::COLOR_BGR2BGRA);
    cv::insertChannel(alpha(bounds), book, 3);
    book.setTo(cv::Scalar(0, 0, 0, 0), alpha(bounds) == 0);
    if (!cv::imwrite(output, book)) {
        std::cerr << "Cannot write " << output << '\n';
        return 3;
    }
    std::cout << "Saved " << book.cols << " x " << book.rows << " RGBA PNG to " << output << '\n';
    if (checkOnly) {
        return 0;
    }

    cv::Mat preview(book.size(), CV_8UC3, cv::Scalar(48, 48, 48));
    image(bounds).copyTo(preview, alpha(bounds) > 127);
    cv::resize(preview, preview, cv::Size(), 0.65, 0.65, cv::INTER_AREA);
    cv::imshow("practice6 - extracted book", preview);
    cv::moveWindow("practice6 - extracted book", 440, 60);
    while (cv::waitKey(50) < 0 && cv::getWindowProperty("practice6 - extracted book", cv::WND_PROP_VISIBLE) >= 1) {
    }
    cv::destroyAllWindows();
    return 0;
}
