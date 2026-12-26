#pragma once
// timer.h - Jednostavan tajmer za merenje vremena izvrsavanja
// Koristimo std::chrono iz standarnde biblioteke

#include <chrono>
#include <string>
#include <iostream>

class Timer {
public:
    // Konstruktor koji odmah pokrece merenje
    Timer() {
        reset();
    }

    // Pokretanje tajmera iznova
    void reset() {
        start_time = std::chrono::high_resolution_clock::now();
    }

    // Vraca proteklo vreme u milisekundama
    double elapsed_ms() const {
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
            end_time - start_time
        );
        return duration.count() / 1000.0;
    }

    // Ispisuje proteklo vreme sa opisom
    void print(const std::string& label) const {
        std::cout << "[Vreme] " << label << ": " << elapsed_ms() << " ms\n";
    }

private:
    std::chrono::high_resolution_clock::time_point start_time;
};
