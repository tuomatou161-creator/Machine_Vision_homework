// 第十一周课堂练习：Gamma 校正、彩色直方图均衡、暗图文字恢复。
#include <opencv2/opencv.hpp>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// 将像素归一化后做幂律变换，再量化回 8 位。
uchar gammaValue(uchar value, double gamma)
{
    return cv::saturate_cast<uchar>(255.0 * std::pow(value / 255.0, gamma));
}

// 练习一：逐像素计算，分别变换 B、G、R。
cv::Mat gammaDirect(const cv::Mat& source, double gamma)
{
    cv::Mat result(source.size(), source.type());
    for (int y = 0; y < source.rows; ++y) {
        const auto* input = source.ptr<cv::Vec3b>(y);
        auto* output = result.ptr<cv::Vec3b>(y);
        for (int x = 0; x < source.cols; ++x) {
            for (int channel = 0; channel < 3; ++channel) {
                output[x][channel] = gammaValue(input[x][channel], gamma);
            }
        }
    }
    return result;
}

// 练习一：先生成 256 项查找表，再按像素值查表。
cv::Mat gammaLut(const cv::Mat& source, double gamma)
{
    cv::Mat table(1, 256, CV_8U);
    for (int value = 0; value < table.cols; ++value) {
        table.at<uchar>(0, value) = gammaValue(static_cast<uchar>(value), gamma);
    }
    cv::Mat result;
    cv::LUT(source, table, result);
    return result;
}

// 练习二：拆分三通道，单独均衡，再合并成彩色图。
cv::Mat equalizeColor(const cv::Mat& source)
{
    std::vector<cv::Mat> channels;
    cv::split(source, channels);
    for (auto& channel : channels) {
        cv::equalizeHist(channel, channel);
    }
    cv::Mat result;
    cv::merge(channels, result);
    return result;
}

// 显示前将较大的图像等比例缩小，不改变保存结果。
void showPreview(const std::string& title, const cv::Mat& image, int x, int y)
{
    cv::Mat preview = image;
    if (image.cols > 600) {
        cv::resize(image, preview, cv::Size(), 600.0 / image.cols, 600.0 / image.cols, cv::INTER_AREA);
    }
    cv::imshow(title, preview);
    cv::moveWindow(title, x, y);
}

// 运行三个练习。--check 保存结果并检查两种 Gamma 实现，不打开窗口。
int main(int argc, char* argv[])
{
    const bool checkOnly = argc == 2 && std::string(argv[1]) == "--check";
    if (argc > 1 && !checkOnly) {
        std::cerr << "Usage: week11.exe [--check]\n";
        return 1;
    }
    const cv::Mat source = cv::imread("Lena.jpg", cv::IMREAD_COLOR);
    const cv::Mat hidden = cv::imread("hidden_original.jpg", cv::IMREAD_COLOR);
    if (source.empty() || hidden.empty()) {
        std::cerr << "Run from the week11 folder containing Lena.jpg and hidden_original.jpg.\n";
        return 1;
    }

    const cv::Mat direct = gammaDirect(source, 0.55);
    const cv::Mat lut = gammaLut(source, 0.55);
    if (cv::norm(direct, lut, cv::NORM_INF) != 0) {
        std::cerr << "Direct and LUT Gamma results differ.\n";
        return 2;
    }
    const cv::Mat equalized = equalizeColor(source);
    const cv::Mat revealed = gammaLut(hidden, 0.22);
    // 文字位于暗图右侧墙面；局部图只裁切放大，未额外锐化或重绘。
    cv::Mat enlarged;
    cv::resize(revealed(cv::Rect(835, 245, 345, 85)), enlarged, cv::Size(), 3, 3, cv::INTER_CUBIC);

    if (!cv::imwrite("gamma_direct.png", direct) || !cv::imwrite("gamma_lut.png", lut) ||
        !cv::imwrite("equalized_bgr.png", equalized) || !cv::imwrite("hidden_revealed.png", revealed) ||
        !cv::imwrite("hidden_detail.png", enlarged)) {
        std::cerr << "Cannot save result images.\n";
        return 3;
    }
    std::cout << "Gamma methods match pixel for pixel. Saved all five result images.\n";
    if (checkOnly) {
        return 0;
    }

    showPreview("Gamma (direct and LUT)", lut, 30, 65);
    showPreview("Equalized BGR", equalized, 590, 65);
    showPreview("Hidden message (Gamma 0.22)", enlarged, 30, 640);
    showPreview("Enhanced dark image", revealed, 670, 640);
    cv::waitKey(0);
    cv::destroyAllWindows();
    return 0;
}
