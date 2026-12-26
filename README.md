# Hough Line Detection (TBB)

Paralelna implementacija Hough-ove transformacije za detekciju linija na slikama, u C++17 uz Intel TBB (Flow Graph) i OpenCV.

Obrada je organizovana kao TBB Flow Graph sa 4 faze:

```
grayscale -> sobel -> hough -> detekcija linija
```

## Zavisnosti

- CMake 3.16+
- C++17 kompajler
- OpenCV (core, imgcodecs, imgproc)
- Intel oneTBB

Na Ubuntu/Debianu: `sudo apt install cmake g++ libopencv-dev libtbb-dev`

## Build

```bash
mkdir build && cd build
cmake ..
cmake --build .
```

## Pokretanje

```bash
./hough_detector <slika1> [slika2] ... [--out <dir>] [--hough-th <n>] [--sobel-th <n>] [--threads <n>]
```

Bez argumenata program traži `test_images/test.png`.

## Dokumentacija

Detaljan opis rada je u [`docs/dokumentacija.pdf`](docs/dokumentacija.pdf).
