// sobel.cpp - Sobel operator za detekciju ivica
//
// Za svaki piksel racunamo gradijent intenziteta u x i y pravcu
// koristeci dve 3x3 maske (Gx i Gy). Ako je |Gx|+|Gy| > threshold,
// piksel je ivica.

#include "sobel.h"
#include <cmath>
#include <algorithm>

#include <tbb/parallel_for.h>
#include <tbb/blocked_range2d.h>

// Gx:         Gy:
// -1  0  +1   -1  -2  -1
// -2  0  +2    0   0   0
// -1  0  +1   +1  +2  +1

GrayscaleImage parallel_sobel(const GrayscaleImage& input, int threshold) {
    int height = input.height;
    int width  = input.width;

    GrayscaleImage result;
    result.width  = width;
    result.height = height;
    result.pixels.resize(width * height, 0);

    // blocked_range2d deli 2D prostor efikasnije od dve ugnezdene parallel_for petlje
    tbb::parallel_for(
        tbb::blocked_range2d<int>(1, height - 1, 1, width - 1),
        [&](const tbb::blocked_range2d<int>& range) {
            for (int row = range.rows().begin(); row < range.rows().end(); ++row) {
                for (int col = range.cols().begin(); col < range.cols().end(); ++col) {

                    int p[3][3];
                    for (int dr = -1; dr <= 1; ++dr)
                        for (int dc = -1; dc <= 1; ++dc)
                            p[dr+1][dc+1] = input.at(row+dr, col+dc);

                    int gx = -p[0][0] + p[0][2] - 2*p[1][0] + 2*p[1][2] - p[2][0] + p[2][2];
                    int gy = -p[0][0] - 2*p[0][1] - p[0][2] + p[2][0] + 2*p[2][1] + p[2][2];

                    result.at(row, col) = (std::abs(gx) + std::abs(gy) > threshold) ? 255 : 0;
                }
            }
        }
    );

    return result;
}

GrayscaleImage sequential_sobel(const GrayscaleImage& input, int threshold) {
    int height = input.height;
    int width  = input.width;

    GrayscaleImage result;
    result.width  = width;
    result.height = height;
    result.pixels.resize(width * height, 0);

    for (int row = 1; row < height - 1; ++row) {
        for (int col = 1; col < width - 1; ++col) {
            int p[3][3];
            for (int dr = -1; dr <= 1; ++dr)
                for (int dc = -1; dc <= 1; ++dc)
                    p[dr+1][dc+1] = input.at(row+dr, col+dc);

            int gx = -p[0][0] + p[0][2] - 2*p[1][0] + 2*p[1][2] - p[2][0] + p[2][2];
            int gy = -p[0][0] - 2*p[0][1] - p[0][2] + p[2][0] + 2*p[2][1] + p[2][2];

            result.at(row, col) = (std::abs(gx) + std::abs(gy) > threshold) ? 255 : 0;
        }
    }

    return result;
}
