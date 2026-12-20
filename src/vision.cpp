// Small CPU reference for independent M01 -> M02 training. No external models.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <utility>

namespace {
constexpr int side = 32, pixels = side * side;
using Image = std::array<unsigned char, pixels>;
struct Sample {
    Image input{}, mask{};
    int blocks = 0, holes = 0;
};

Sample sample(std::mt19937& rng, int index, bool validation) {
    Sample s;
    // Topology classes (1,0), (1,1), (2,0), (2,1), (2,2).
    const int kind = index % 5;
    s.blocks = kind < 2 ? 1 : 2;
    s.holes = kind < 2 ? kind : kind - 2;
    bool flip = rng() % 2;
    for (int k = 0; k < s.blocks; ++k) {
        // Left edge of the first shape is disjoint across splits, even across seeds.
        int left = k ? 17 + int(rng()%3) : validation ? 3 : 1 + int(rng()%2);
        int right = left + 6 + int(rng()%6);
        int top = 2 + int(rng()%10), bottom = top + 7 + int(rng()%10);
        int gap = (left + right)/2;
        int width = 1 + int(rng()%3);
        bool closed = (s.blocks == 2 && flip ? 1-k : k) < s.holes;
        for (int y = top; y <= bottom; ++y)
            for (int x = left; x <= right; ++x) {
                if (!closed && y == top && x >= gap && x < gap + width) continue;
                if (x == left || x == right || y == top || y == bottom)
                    s.mask[y*side+x] = 1;
            }
    }
    for (int i = 0; i < pixels; ++i)
        s.input[i] = static_cast<unsigned char>(rng()%129 + 127*s.mask[i]);
    return s;
}

using Pixel = std::array<double, 6>;
Pixel patch(const Image& img, int i) {
    auto gray = [&](int j) { return img[j]/127.5 - 1; };
    double horizontal = (i%side && i%side != side-1) ? (gray(i-1)+gray(i+1))/2 : 0;
    double vertical = (i >= side && i+side < pixels) ? (gray(i-side)+gray(i+side))/2 : 0;
    // A weak center pixel means more when neighboring pixels support it.
    double support = -1;
    if (i%side) support = std::max(support, gray(i-1));
    if (i%side != side-1) support = std::max(support, gray(i+1));
    if (i >= side) support = std::max(support, gray(i-side));
    if (i+side < pixels) support = std::max(support, gray(i+side));
    return {gray(i), horizontal, vertical, support, std::clamp(12*gray(i), -1., 1.), 0.25};
}

double probability(const Pixel& w, const Pixel& x) {
    double score = 0;
    for (std::size_t j = 0; j < w.size(); ++j) score += w[j]*x[j];
    return 1/(1+std::exp(-score));
}
Image segment(const Pixel& w, const Image& input) {
    Image out{};
    for (int i = 0; i < pixels; ++i) out[i] = probability(w, patch(input, i)) >= 0.5;
    return out;
}

// The classifier sees the frequency of eight-neighbor patterns in the
// predicted mask only. Geometry parameters and target masks stay outside.
using Histogram = std::array<double, 257>;
using Counter = std::array<Histogram, 5>;
Histogram histogram(const Image& mask) {
    Histogram h{};
    for (int y = 1; y < side-1; ++y)
        for (int x = 1; x < side-1; ++x) {
            int i = y*side+x;
            if (!mask[i]) continue;
            unsigned pattern = 0;
            for (int j : {-side-1,-side,-side+1,-1,1,side-1,side,side+1})
                pattern = 2*pattern + mask[i+j];
            ++h[pattern];
        }
    for (double& v : h) v = std::log1p(v);
    h.back() = 1;
    return h;
}
std::array<double, 5> distribution(const Counter& w, const Histogram& x) {
    std::array<double, 5> p{};
    for (int k = 0; k < 5; ++k)
        for (std::size_t j = 0; j < x.size(); ++j) p[k] += x[j]*w[k][j];
    for (auto [begin, end] : {std::pair{0,2}, std::pair{2,5}}) {
        double peak = *std::max_element(p.begin()+begin, p.begin()+end), total = 0;
        for (int k = begin; k < end; ++k) total += (p[k] = std::exp(p[k] - peak));
        for (int k = begin; k < end; ++k) p[k] /= total;
    }
    return p;
}
std::pair<int,int> counts(const Counter& w, const Image& mask) {
    auto p = distribution(w, histogram(mask));
    return {1 + int(p[1] > p[0]), int(std::max_element(p.begin()+2,p.end()) - (p.begin()+2))};
}

constexpr int ntrain = 500, nval = 150;
void fit_pixel(Pixel& w, std::uint32_t seed) {
    for (int epoch = 0; epoch < 6; ++epoch) {
        std::mt19937 rng(seed);
        double loss = 0;
        for (int n = 0; n < ntrain; ++n) {
            auto s = sample(rng, n, false);
            for (int i = 0; i < pixels; ++i) {
                auto x = patch(s.input, i);
                auto p = probability(w, x);
                loss -= std::log(std::max(1e-15, s.mask[i] ? p : 1-p));
                double step = 0.04/(epoch+1) * (s.mask[i] - p);
                for (std::size_t j = 0; j < w.size(); ++j) w[j] += step*x[j];
            }
        }
        std::cout << epoch+1 << '\t' << loss/(ntrain*pixels) << '\n';
    }
}
void fit_counter(Counter& w, const Pixel& frozen, std::uint32_t seed) {
    struct Row { Histogram x; int c, h; };
    std::vector<Row> rows;
    std::mt19937 rng(seed);
    for (int i = 0; i < ntrain; ++i) {
        auto s = sample(rng, i, false);
        rows.push_back({histogram(segment(frozen, s.input)), s.blocks-1, s.holes+2});
    }
    for (int e = 0; e < 24; ++e) {
        std::shuffle(rows.begin(), rows.end(), rng);
        double loss = 0;
        for (const auto& row : rows) {
            auto p = distribution(w, row.x);
            loss -= std::log(std::max(1e-15, p[row.c]*p[row.h]));
            p[row.c] -= 1;
            p[row.h] -= 1;
            for (int k = 0; k < 5; ++k)
                for (std::size_t j = 0; j < row.x.size(); ++j)
                    w[k][j] -= 0.09/std::sqrt(e+1)*p[k]*row.x[j];
        }
        std::cout << e+1 << '\t' << loss/ntrain << '\n';
    }
}
void evaluate(const Pixel& a, const Counter& b, bool first) {
    std::mt19937 rng(20261220);
    double iou = 0;
    int blocks = 0, holes = 0, joint = 0;
    for (int i = 0; i < nval; ++i) {
        auto s = sample(rng, i, true);
        auto mask = segment(a, s.input);
        int common = 0, united = 0;
        for (int j = 0; j < pixels; ++j) {
            common += mask[j] && s.mask[j];
            united += mask[j] || s.mask[j];
        }
        iou += double(common) / united;
        if (!first) {
            auto [c,h] = counts(b, mask);
            blocks += c == s.blocks;
            holes += h == s.holes;
            joint += c == s.blocks && h == s.holes;
        }
    }
    std::cout << "{\"n\":" << nval;
    if (first) std::cout << ",\"mean_iou\":" << iou/nval;
    else std::cout << ",\"blocks\":" << blocks << ",\"holes\":" << holes << ",\"joint\":" << joint;
    std::cout << "}\n";
}
void load(const char* path, bool first, Pixel& a, Counter& b) {
    std::ifstream in(path);
    std::string tag;
    if (!(in >> tag) || tag != (first ? "qicore.m01.v2" : "qicore.m02.v1"))
        throw std::runtime_error("wrong vision checkpoint");
    auto read = [&](auto& row) {
        for (double& v : row)
            if (!(in >> v) || !std::isfinite(v) || std::abs(v)>1e4)
                throw std::runtime_error("bad vision weights");
    };
    if (first) read(a);
    else for (auto& row : b) read(row);
    if (in >> tag) throw std::runtime_error("extra checkpoint data");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) throw std::invalid_argument("vision fit|eval m01|m02 FILE [SEED] [M01_FILE]");
        std::string_view op = argv[1], task = argv[2];
        bool fit = op == "fit", first = task == "m01";
        if ((!fit && op != "eval") || (!first && task != "m02") || argc != 4+fit+!first)
            throw std::invalid_argument("bad vision arguments");
        Pixel a{};
        Counter b{};
        if (!first) load(argv[argc-1], true, a, b);
        if (fit) {
            if (std::filesystem::exists(argv[3])) throw std::runtime_error("output already exists");
            std::string_view s = argv[4];
            std::uint32_t seed;
            auto [p, ec] = std::from_chars(s.data(), s.data()+s.size(), seed);
            if (p != s.data()+s.size() || ec != std::errc{}) throw std::invalid_argument("bad seed");
            if (first) fit_pixel(a, seed);
            else fit_counter(b, a, seed);
            std::ofstream out(argv[3]);
            out << (first ? "qicore.m01.v2\n" : "qicore.m02.v1\n") << std::setprecision(17);
            if (first) for (auto v : a) out << v << '\n';
            else for (const auto& row : b) for (double v : row) out << v << '\n';
            out.close();
            if (!out) throw std::runtime_error("cannot write weights");
        } else {
            load(argv[3], first, a, b);
            evaluate(a, b, first);
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
