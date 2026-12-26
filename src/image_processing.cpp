// image_processing.cpp: Ucitavanje, konverzija u grayscale, cuvanje slika

#include "image_processing.h"
#include <iostream>

#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

bool load_image(const std::string& path, cv::Mat& output_color) {
    output_color = cv::imread(path, cv::IMREAD_COLOR);

    if (output_color.empty()) {
        std::cerr << "Greska: Ne mogu da ucitam sliku: " << path << "\n";
        return false;
    }

    std::cout << "Ucitana: " << path
              << " (" << output_color.cols << "x" << output_color.rows << ")\n";
    return true;
}

// Paralelna konverzija: TBB deli redove slike na blokove po nitima
GrayscaleImage parallel_to_grayscale(const cv::Mat& color_image) {
    int height = color_image.rows;
    int width  = color_image.cols;

    GrayscaleImage result;
    result.width  = width;
    result.height = height;
    result.pixels.resize(width * height);

    tbb::parallel_for(tbb::blocked_range<int>(0, height),
        [&](const tbb::blocked_range<int>& range) {
            for (int row = range.begin(); row < range.end(); ++row) {
                for (int col = 0; col < width; ++col) {
                    // OpenCV cuva piksele kao BGR
                    const cv::Vec3b& px = color_image.at<cv::Vec3b>(row, col);
                    // Luminance formula za konverziju u grayscale
                    double gray = 0.299 * px[2] + 0.587 * px[1] + 0.114 * px[0];
                    result.at(row, col) = static_cast<uint8_t>(gray);
                }
            }
        }
    );

    return result;
}

GrayscaleImage sequential_to_grayscale(const cv::Mat& color_image) {
    int height = color_image.rows;
    int width  = color_image.cols;

    GrayscaleImage result;
    result.width  = width;
    result.height = height;
    result.pixels.resize(width * height);

    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const cv::Vec3b& px = color_image.at<cv::Vec3b>(row, col);
            double gray = 0.299 * px[2] + 0.587 * px[1] + 0.114 * px[0];
            result.at(row, col) = static_cast<uint8_t>(gray);
        }
    }

    return result;
}

void save_grayscale(const std::string& path, const GrayscaleImage& img) {
    cv::Mat mat(img.height, img.width, CV_8UC1);
    for (int row = 0; row < img.height; ++row)
        for (int col = 0; col < img.width; ++col)
            mat.at<uint8_t>(row, col) = img.at(row, col);
    cv::imwrite(path, mat);
    std::cout << "Sacuvano: " << path << "\n";
}

void save_color_image(const std::string& path, const cv::Mat& img) {
    cv::imwrite(path, img);
    std::cout << "Sacuvano: " << path << "\n";
}
