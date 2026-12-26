#pragma once
// hough.h - Zaglavlje za Hough transformaciju detekcije linija
//
// Svaka prava u prostoru slike moze se opisati sa dva parametra:
//   - rho (rho): normalno rastojanje od koordinatnog pocetka do prave
//   - theta (theta): ugao normale te prave (od 0 do 180 stepeni)
//
// Jednacina: rho = x*cos(theta) + y*sin(theta)
//
// Za svaki piksel koji je ivica, za sve moguce uglove theta,
// izracunamo odgovarajuce rho i "glasamo" u akumulatoru.
// Mesta sa mnogo glasova su prave linije na slici!
//
// Akumulator je 2D niz: accumulator[rho_idx][theta_idx] = broj glasova

#include "image_processing.h"
#include <vector>
#include <utility>

// Struktura koja cuva jednu detektovanu liniju
struct DetectedLine {
    double rho;    // rastojanje od koordinatnog pocetka (u pikselima)
    double theta;  // ugao u radijanima
    int votes;     // broj glasova u akumulatoru
};

// Klasa koja drzi akumulator Hough transformacije
class HoughAccumulator {
public:
    int rho_bins;    // broj kanti za rho
    int theta_bins;  // broj kanti za theta (ugao)
    double rho_max;  // maksimalna vrednost rho (dijagonala slike)
    double d_theta;  // korak za theta u radijanima

    // Sam akumulator - 1D vektor koji simulira 2D niz
    // accumulator[rho_idx * theta_bins + theta_idx]
    std::vector<int> data;

    // Konstruktor koji alocira memoriju i inicijalizuje na nule
    HoughAccumulator(int width, int height, int theta_resolution = 180);

    // Pristup elementu
    int& at(int rho_idx, int theta_idx) {
        return data[rho_idx * theta_bins + theta_idx];
    }
    const int& at(int rho_idx, int theta_idx) const {
        return data[rho_idx * theta_bins + theta_idx];
    }
};

// Paralelna Hough transformacija koristeci TBB
HoughAccumulator parallel_hough(const GrayscaleImage& edges, int theta_resolution = 180);

// Sekvencijalna verzija za poredenje
HoughAccumulator sequential_hough(const GrayscaleImage& edges, int theta_resolution = 180);

// Pronalazenje lokalnih maksimuma u akumulatoru
// threshold: minimalan broj glasova
// min_distance: minimalno rastojanje izmedju dva maksimuma
std::vector<DetectedLine> find_lines(const HoughAccumulator& acc,
                                     int threshold,
                                     int min_distance = 20);

// Crtanje detektovanih linija na slici (koristi OpenCV)
void draw_lines(cv::Mat& image, const std::vector<DetectedLine>& lines);

// Ispisuje histogram glasova (dodatna analiza)
void print_vote_histogram(const std::vector<DetectedLine>& lines);
