// hough.cpp - Implementacija Hough transformacije za detekciju linija
//
// Svaka prava u slici opisuje se parametrima (rho, theta):
//   rho = x * cos(theta) + y * sin(theta)
//
// Za svaki piksel ivice glasamo u akumulatoru za sve uglove theta.
// Mesta sa najvise glasova odgovaraju pravim linijama
//
// Paralelizacija: koristimo parallel_reduce sa lokalnim akumulatorima
// po niti, cime izbegavamo race condition bez mutexa

#include "hough.h"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <iomanip>

#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/blocked_range.h>

#include <opencv2/imgproc.hpp>

static const double MY_PI = std::acos(-1.0);

// Konstruktor HoughAccumulator

HoughAccumulator::HoughAccumulator(int width, int height, int theta_res) {
    theta_bins = theta_res;
    d_theta    = MY_PI / theta_bins;
    rho_max    = std::sqrt((double)width * width + (double)height * height);
    rho_bins   = static_cast<int>(2.0 * rho_max) + 1;
    data.assign(rho_bins * theta_bins, 0);
}

// Paralelna Hough transformacija (TBB)
//
// parallel_reduce: svaka nit dobija podskup redova i puni sopstveni
// lokalni akumulator. join() sabira lokalne akumulatore na kraju.

namespace {

struct HoughBody {
    const GrayscaleImage&      edges;
    const std::vector<double>& cos_table;
    const std::vector<double>& sin_table;
    const HoughAccumulator&    ref_acc;
    std::vector<int>           local_data;

    HoughBody(const GrayscaleImage& e,
              const std::vector<double>& ct,
              const std::vector<double>& st,
              const HoughAccumulator& acc)
        : edges(e), cos_table(ct), sin_table(st), ref_acc(acc),
          local_data(acc.rho_bins * acc.theta_bins, 0) {}

    // Splitting konstruktor, TBB kreira novi objekat za svaku novu nit
    HoughBody(HoughBody& other, tbb::split)
        : edges(other.edges), cos_table(other.cos_table),
          sin_table(other.sin_table), ref_acc(other.ref_acc),
          local_data(other.ref_acc.rho_bins * other.ref_acc.theta_bins, 0) {}

    void operator()(const tbb::blocked_range<int>& range) {
        int width      = edges.width;
        int theta_res  = ref_acc.theta_bins;
        int rho_bins   = ref_acc.rho_bins;
        double rho_max = ref_acc.rho_max;

        for (int row = range.begin(); row < range.end(); ++row) {
            for (int col = 0; col < width; ++col) {
                if (edges.at(row, col) == 0) continue;

                for (int t = 0; t < theta_res; ++t) {
                    double rho  = col * cos_table[t] + row * sin_table[t];
                    int rho_idx = static_cast<int>(rho + rho_max);

                    if (rho_idx >= 0 && rho_idx < rho_bins) {
                        local_data[rho_idx * theta_res + t]++;
                    }
                }
            }
        }
    }

    // Dodaje glasove druge niti u lokalni akumulator trenutne
    void join(const HoughBody& other) {
        for (size_t i = 0; i < local_data.size(); ++i)
            local_data[i] += other.local_data[i];
    }
};

}

HoughAccumulator parallel_hough(const GrayscaleImage& edges, int theta_res) {
    int height = edges.height;
    int width  = edges.width;

    HoughAccumulator global_acc(width, height, theta_res);

    std::vector<double> cos_table(theta_res);
    std::vector<double> sin_table(theta_res);
    for (int t = 0; t < theta_res; ++t) {
        double theta = t * global_acc.d_theta;
        cos_table[t] = std::cos(theta);
        sin_table[t] = std::sin(theta);
    }

    HoughBody body(edges, cos_table, sin_table, global_acc);
    tbb::parallel_reduce(tbb::blocked_range<int>(0, height), body);

    global_acc.data = std::move(body.local_data);
    return global_acc;
}


// Sekvencijalna Hough transformacija

HoughAccumulator sequential_hough(const GrayscaleImage& edges, int theta_res) {
    int height = edges.height;
    int width  = edges.width;

    HoughAccumulator acc(width, height, theta_res);

    std::vector<double> cos_table(theta_res);
    std::vector<double> sin_table(theta_res);
    for (int t = 0; t < theta_res; ++t) {
        double theta = t * acc.d_theta;
        cos_table[t] = std::cos(theta);
        sin_table[t] = std::sin(theta);
    }

    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (edges.at(row, col) == 0) continue;

            for (int t = 0; t < theta_res; ++t) {
                double rho  = col * cos_table[t] + row * sin_table[t];
                int rho_idx = static_cast<int>(rho + acc.rho_max);

                if (rho_idx >= 0 && rho_idx < acc.rho_bins)
                    acc.at(rho_idx, t)++;
            }
        }
    }

    return acc;
}

// Pronalazenje lokalnih maksimuma

std::vector<DetectedLine> find_lines(const HoughAccumulator& acc,
                                     int threshold,
                                     int min_distance) {
    std::vector<DetectedLine> lines;

    for (int r = 0; r < acc.rho_bins; ++r) {
        for (int t = 0; t < acc.theta_bins; ++t) {
            int votes = acc.at(r, t);
            if (votes < threshold) continue;

            bool is_local_max = true;
            int r0 = std::max(0, r - min_distance);
            int r1 = std::min(acc.rho_bins - 1, r + min_distance);
            int t0 = std::max(0, t - min_distance);
            int t1 = std::min(acc.theta_bins - 1, t + min_distance);

            for (int nr = r0; nr <= r1 && is_local_max; ++nr)
                for (int nt = t0; nt <= t1 && is_local_max; ++nt)
                    if ((nr != r || nt != t) && acc.at(nr, nt) > votes)
                        is_local_max = false;

            if (is_local_max) {
                DetectedLine line;
                line.rho   = r - acc.rho_max;
                line.theta = t * acc.d_theta;
                line.votes = votes;
                lines.push_back(line);
            }
        }
    }

    std::sort(lines.begin(), lines.end(),
        [](const DetectedLine& a, const DetectedLine& b) {
            return a.votes > b.votes;
        });

    return lines;
}

// Crtanje linija (OpenCV)

void draw_lines(cv::Mat& image, const std::vector<DetectedLine>& lines) {
    for (const auto& line : lines) {
        double cos_t = std::cos(line.theta);
        double sin_t = std::sin(line.theta);
        double x0    = cos_t * line.rho;
        double y0    = sin_t * line.rho;

        cv::Point pt1(static_cast<int>(x0 - sin_t * 1000.0),
                      static_cast<int>(y0 + cos_t * 1000.0));
        cv::Point pt2(static_cast<int>(x0 + sin_t * 1000.0),
                      static_cast<int>(y0 - cos_t * 1000.0));

        cv::line(image, pt1, pt2, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
    }
}


// Histogram glasova (dodatna analiza)

void print_vote_histogram(const std::vector<DetectedLine>& lines) {
    if (lines.empty()) {
        std::cout << "  Nema detektovanih linija.\n";
        return;
    }

    int max_votes = lines[0].votes;
    int count     = std::min((int)lines.size(), 15);

    std::cout << "\n=== Histogram glasova ===\n" << std::left;

    for (int i = 0; i < count; ++i) {
        const auto& l = lines[i];
        int bar       = static_cast<int>(40.0 * l.votes / max_votes);
        double deg    = l.theta * 180.0 / MY_PI;

        std::cout << "  L" << std::setw(2) << (i + 1)
                  << " | rho="   << std::setw(7) << std::fixed << std::setprecision(1) << l.rho
                  << " | theta=" << std::setw(6) << std::setprecision(1) << deg << " deg"
                  << " | glasovi=" << std::setw(5) << l.votes << " | ";

        for (int j = 0; j < bar; ++j) std::cout << '*';
        std::cout << "\n";
    }

    if ((int)lines.size() > count)
        std::cout << "  ... i jos " << (lines.size() - count) << " linija.\n";

    std::cout << "========================\n";
}
