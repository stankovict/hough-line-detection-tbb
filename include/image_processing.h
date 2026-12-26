#pragma once
// image_processing.h - Zaglavlje za operacije obrade slike
// Sadrzi funkcije za ucitavanje, konverziju i cuvanje slika

#include <vector>
#include <string>
#include <cstdint>
#include <opencv2/core.hpp>

// Struktura koja cuva sliku kao dvodimenzionalni niz piksela
// Koristimo std::vector jer je lak za upravljanje memorijom
struct GrayscaleImage {
    int width;
    int height;
    std::vector<uint8_t> pixels; // vrednosti od 0 (crna) do 255 (bela)

    // Pomocna funkcija za pristup pikselu na poziciji (row, col)
    uint8_t& at(int row, int col) {
        return pixels[row * width + col];
    }
    const uint8_t& at(int row, int col) const {
        return pixels[row * width + col];
    }
};

// Ucitava sliku sa diska koristeci OpenCV
// Vraca true ako je uspesno ucitana
bool load_image(const std::string& path, cv::Mat& output_color);

// Paralelna konverzija slike u boji u grayscale koristeci TBB
// Formula: gray = 0.299*R + 0.587*G + 0.114*B
GrayscaleImage parallel_to_grayscale(const cv::Mat& color_image);

// Sekvencijalna verzija za poredenje performansi
GrayscaleImage sequential_to_grayscale(const cv::Mat& color_image);

// Cuva grayscale sliku na disk
void save_grayscale(const std::string& path, const GrayscaleImage& img);

// Cuva OpenCV matricu (sliku sa linijama) na disk
void save_color_image(const std::string& path, const cv::Mat& img);
