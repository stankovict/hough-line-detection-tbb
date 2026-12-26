#pragma once
// sobel.h - Zaglavlje za Sobel detekciju ivica
//
// Sobel operator radi tako sto za svaki piksel racuna gradijent intenziteta
// u horizontalnom (Gx) i vertikalnom (Gy) pravcu.
// Koristimo dve 3x3 maske (kernele):
//
// Gx (horizontalne ivice):    Gy (vertikalne ivice):
//  -1  0  +1                   -1  -2  -1
//  -2  0  +2                    0   0   0
//  -1  0  +1                   +1  +2  +1
//
// Jacina gradijenta: G = sqrt(Gx^2 + Gy^2)
// Aproksimacija: G ≈ |Gx| + |Gy|

#include "image_processing.h"

// Paralelna Sobel detekcija ivica koristeci TBB parallel_for
// threshold: pikseli sa gradijentom vecim od ovog su "ivica"
GrayscaleImage parallel_sobel(const GrayscaleImage& input, int threshold = 80);

// Sekvencijalna verzija Sobel operatora za poredenje
GrayscaleImage sequential_sobel(const GrayscaleImage& input, int threshold = 80);
