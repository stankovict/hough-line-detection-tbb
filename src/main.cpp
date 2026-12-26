// main.cpp - Paralelna implementacija Hough-ove transformacije
// Student: Teodora Stankovic SV8/2024
// Predmet: Paralelno programiranje, SIIT 2026

// Program je organizovan kao TBB Flow Graph sa 4 faze:
//
//   [grayscale_node]       
//        |
//        v
//   [sobel_node]  
//        |
//        v
//   [hough_node]  
//        |
//        v
//   [detect_node]    

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <filesystem>
#include <chrono>
#include <ctime>
#include <iomanip>

#include <tbb/flow_graph.h>
#include <tbb/task_arena.h>
#include <opencv2/core.hpp>

#include "image_processing.h"
#include "sobel.h"
#include "hough.h"
#include "timer.h"

namespace fs = std::filesystem;

// Podaci koji putuju kroz graf (jedna struktura po slici)
struct PipelineData {
    std::string input_path;
    cv::Mat     color_image;
    GrayscaleImage gray;
    GrayscaleImage edges;
    HoughAccumulator* acc;
    std::vector<DetectedLine> lines;

    double time_gray  = 0.0;
    double time_sobel = 0.0;
    double time_hough = 0.0;
    double time_lines = 0.0;

    double seq_time_gray  = 0.0;
    double seq_time_sobel = 0.0;
    double seq_time_hough = 0.0;

    PipelineData() : acc(nullptr) {}
    ~PipelineData() { delete acc; }

    PipelineData(const PipelineData&) = delete;
    PipelineData& operator=(const PipelineData&) = delete;
};

// Ispis i cuvanje rezultata

void print_results(const PipelineData& data, const std::string& name) {
    std::cout << "\n=== Rezultati za: " << name << " ===\n";
    std::cout << "  Detektovano linija: " << data.lines.size() << "\n\n";

    std::cout << "  Paralelno vreme (ms):\n";
    std::cout << "    Grayscale : " << data.time_gray  << "\n";
    std::cout << "    Sobel     : " << data.time_sobel << "\n";
    std::cout << "    Hough     : " << data.time_hough << "\n";
    std::cout << "    Linije    : " << data.time_lines << "\n";
    double par_total = data.time_gray + data.time_sobel + data.time_hough + data.time_lines;
    std::cout << "    Ukupno    : " << par_total << "\n\n";

    std::cout << "  Sekvencijalno vreme (ms):\n";
    std::cout << "    Grayscale : " << data.seq_time_gray  << "\n";
    std::cout << "    Sobel     : " << data.seq_time_sobel << "\n";
    std::cout << "    Hough     : " << data.seq_time_hough << "\n";
    double seq_total = data.seq_time_gray + data.seq_time_sobel + data.seq_time_hough;
    std::cout << "    Ukupno*   : " << seq_total << "\n";
    std::cout << "    (* bez Line Detection faze)\n\n";

    double par_comp = data.time_gray + data.time_sobel + data.time_hough;
    if (par_comp > 0 && seq_total > 0) {
        std::cout << "  Speedup: " << std::fixed << std::setprecision(2)
                  << (seq_total / par_comp) << "x\n";
    }
}

void save_report(const std::string& path, const std::string& name,
                 const PipelineData& data, int threads) {
    std::ofstream out(path, std::ios::app);
    if (!out.is_open()) return;

    double par_comp  = data.time_gray + data.time_sobel + data.time_hough;
    double seq_total = data.seq_time_gray + data.seq_time_sobel + data.seq_time_hough;

    out << "----------------------------------------\n";
    out << "Slika: " << name << "\n";
    out << "Broj tredova: " << threads << "\n";
    out << "Detektovano linija: " << data.lines.size() << "\n\n";

    out << "Paralelno vreme (ms):\n";
    out << "  Grayscale : " << data.time_gray  << "\n";
    out << "  Sobel     : " << data.time_sobel << "\n";
    out << "  Hough     : " << data.time_hough << "\n";
    out << "  Linije    : " << data.time_lines << "\n";
    out << "  Ukupno    : " << (data.time_gray + data.time_sobel +
                                data.time_hough + data.time_lines) << "\n\n";

    out << "Sekvencijalno vreme (ms):\n";
    out << "  Grayscale : " << data.seq_time_gray  << "\n";
    out << "  Sobel     : " << data.seq_time_sobel << "\n";
    out << "  Hough     : " << data.seq_time_hough << "\n";
    out << "  Ukupno    : " << seq_total << "\n\n";

    if (par_comp > 0 && seq_total > 0)
        out << "Speedup: " << std::fixed << std::setprecision(2)
            << (seq_total / par_comp) << "x\n\n";

    out << "Detektovane linije (prvih 10):\n";
    int n = std::min((int)data.lines.size(), 10);
    for (int i = 0; i < n; ++i) {
        const auto& l = data.lines[i];
        out << "  L" << (i+1) << ": rho=" << l.rho
            << " theta=" << (l.theta * 180.0 / std::acos(-1.0)) << " deg"
            << " glasovi=" << l.votes << "\n";
    }
    out << "\n";

    out << "Histogram glasova:\n";
    int count     = std::min((int)data.lines.size(), 15);
    int max_votes = data.lines.empty() ? 1 : data.lines[0].votes;
    for (int i = 0; i < count; ++i) {
        const auto& l = data.lines[i];
        int bar    = static_cast<int>(30.0 * l.votes / max_votes);
        double deg = l.theta * 180.0 / std::acos(-1.0);
        out << "  L" << std::setw(2) << (i+1)
            << " | rho=" << std::setw(7) << std::fixed << std::setprecision(1) << l.rho
            << " | theta=" << std::setw(6) << std::setprecision(1) << deg << " deg"
            << " | glasovi=" << std::setw(5) << l.votes << " | ";
        for (int j = 0; j < bar; ++j) out << '*';
        out << "\n";
    }
    out << "\n";
}

// Obrada jedne slike kroz Flow Graph

bool process_image(const std::string& input_path,
                   const std::string& output_dir,
                   const std::string& report_path,
                   int hough_threshold,
                   int sobel_threshold,
                   int num_threads) {

    std::string base_name = fs::path(input_path).stem().string();
    std::cout << "\n>>> Obradjujem: " << input_path << "\n";

    tbb::flow::graph g;
    using DataPtr = std::shared_ptr<PipelineData>;

    auto data = std::make_shared<PipelineData>();
    data->input_path = input_path;

    if (!load_image(input_path, data->color_image))
        return false;

    // Faza 1: Grayscale konverzija
    tbb::flow::function_node<DataPtr, DataPtr> grayscale_node(g,
        tbb::flow::unlimited,
        [&output_dir, &base_name](DataPtr d) -> DataPtr {
            Timer t;

            t.reset();
            d->gray = parallel_to_grayscale(d->color_image);
            d->time_gray = t.elapsed_ms();

            t.reset();
            sequential_to_grayscale(d->color_image);
            d->seq_time_gray = t.elapsed_ms();

            std::cout << "  [Faza 1] Grayscale: " << d->time_gray << " ms (par) | "
                << d->seq_time_gray << " ms (seq)\n";

            // Sacuvaj grayscale sliku
            save_grayscale(output_dir + "/" + base_name + "_gray.png", d->gray);

            return d;
        }
    );

    // Faza 2: Sobel detekcija ivica
    tbb::flow::function_node<DataPtr, DataPtr> sobel_node(g,
        tbb::flow::unlimited,
        [sobel_threshold](DataPtr d) -> DataPtr {
            Timer t;

            t.reset();
            d->edges = parallel_sobel(d->gray, sobel_threshold);
            d->time_sobel = t.elapsed_ms();

            t.reset();
            sequential_sobel(d->gray, sobel_threshold);
            d->seq_time_sobel = t.elapsed_ms();

            std::cout << "  [Faza 2] Sobel: " << d->time_sobel << " ms (par) | "
                      << d->seq_time_sobel << " ms (seq)\n";
            return d;
        }
    );

    // Faza 3: Hough transformacija
    tbb::flow::function_node<DataPtr, DataPtr> hough_node(g,
        tbb::flow::unlimited,
        [](DataPtr d) -> DataPtr {
            Timer t;

            t.reset();
            d->acc  = new HoughAccumulator(d->edges.width, d->edges.height, 180);
            *d->acc = parallel_hough(d->edges, 180);
            d->time_hough = t.elapsed_ms();

            t.reset();
            sequential_hough(d->edges, 180);
            d->seq_time_hough = t.elapsed_ms();

            std::cout << "  [Faza 3] Hough: " << d->time_hough << " ms (par) | "
                      << d->seq_time_hough << " ms (seq)\n";
            return d;
        }
    );

    // Faza 4: Detekcija linija i crtanje
    tbb::flow::function_node<DataPtr, tbb::flow::continue_msg> detect_node(g,
        tbb::flow::unlimited,
        [&output_dir, &base_name, hough_threshold](DataPtr d) -> tbb::flow::continue_msg {
            Timer t;

            t.reset();
            d->lines = find_lines(*d->acc, hough_threshold, 20);
            d->time_lines = t.elapsed_ms();

            std::cout << "  [Faza 4] Detekcija: " << d->time_lines << " ms | "
                      << d->lines.size() << " linija\n";

            cv::Mat result = d->color_image.clone();
            draw_lines(result, d->lines);

            save_grayscale(output_dir + "/" + base_name + "_edges.png", d->edges);
            save_color_image(output_dir + "/" + base_name + "_result.png", result);

            print_vote_histogram(d->lines);

            return tbb::flow::continue_msg{};
        }
    );

    tbb::flow::make_edge(grayscale_node, sobel_node);
    tbb::flow::make_edge(sobel_node, hough_node);
    tbb::flow::make_edge(hough_node, detect_node);

    grayscale_node.try_put(data);
    g.wait_for_all();

    print_results(*data, base_name);
    save_report(report_path, base_name, *data, num_threads);

    return true;
}

// =============================================
// Main

int main(int argc, char* argv[]) {
    std::cout << "  Hough Line Detection - TBB            \n";
    std::cout << "-----------------------------------------\n\n";

    std::vector<std::string> input_images;
    std::string output_dir  = "output";
    std::string report_path = "output/report.txt";
    int hough_threshold     = 100;
    int sobel_threshold     = 80;
    int num_threads         = tbb::task_arena::automatic;

    if (argc < 2) {
        std::cout << "Upotreba: " << argv[0]
                  << " <slika1> [slika2] ... [--out <dir>] [--hough-th <n>] [--sobel-th <n>] [--threads <n>]\n\n";

        if (fs::exists("test_images/test.png"))
            input_images.push_back("test_images/test.png");
        else if (fs::exists("test.png"))
            input_images.push_back("test.png");
        else {
            std::cerr << "Nema ulaznih slika.\n";
            return 1;
        }
    } else {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if      (arg == "--out"      && i+1 < argc) { output_dir = argv[++i]; report_path = output_dir + "/report.txt"; }
            else if (arg == "--hough-th" && i+1 < argc)   hough_threshold = std::stoi(argv[++i]);
            else if (arg == "--sobel-th" && i+1 < argc)   sobel_threshold = std::stoi(argv[++i]);
            else if (arg == "--threads"  && i+1 < argc)   num_threads     = std::stoi(argv[++i]);
            else input_images.push_back(arg);
        }
    }

    fs::create_directories(output_dir);

    tbb::task_arena arena(num_threads);
    int actual_threads = arena.max_concurrency();

    std::cout << "TBB niti  : " << actual_threads   << "\n";
    std::cout << "Hough threshold: " << hough_threshold << "\n";
    std::cout << "Sobel threshold: " << sobel_threshold << "\n\n";

    // Inicijalizacija izvestaja sa tacnim vremenom pokretanja
    {
        std::ofstream report(report_path);
        auto now   = std::chrono::system_clock::now();
        std::time_t t = std::chrono::system_clock::to_time_t(now);
        char buf[64];
        std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", std::localtime(&t));

        report << "=== Izvestaj ===\n";
        report << "Datum: " << buf << "\n";
        report << "Niti: " << actual_threads << "\n";
        report << "Hough threshold: " << hough_threshold << "\n";
        report << "Sobel threshold: " << sobel_threshold << "\n\n";
    }

    int success = 0;
    arena.execute([&]() {
        for (const auto& img : input_images)
            if (process_image(img, output_dir, report_path,
                              hough_threshold, sobel_threshold, actual_threads))
                success++;
    });

    std::cout << "\n========================================\n";
    std::cout << "Obradjeno: " << success << "/" << input_images.size() << " slika\n";
    std::cout << "Izlaz   : " << output_dir << "/\n";
    std::cout << "Izvestaj: " << report_path << "\n";
    std::cout << "========================================\n";

    return (success == (int)input_images.size()) ? 0 : 1;
}
