#include "qicore/text.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using qicore::Head;
using qicore::Text;

namespace {
Head read_head(const std::string& name, const fs::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("missing checkpoint for " + name);
    Head net(name);
    net.load(file);
    return net;
}
void infer(Text mode, const std::string& task, const fs::path& path) {
    constexpr std::array<const char*, 4> keys{"intent","field","ref","source"};
    std::vector<Head> heads;
    if (mode == "plan") {
        for (auto key : keys) {
            std::string name = std::string("m05.") + key;
            heads.push_back(read_head(name, path / (name+".qcw")));
        }
    } else heads.push_back(read_head(task, path));
    std::cout << std::setprecision(9);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto x = qicore::encode(line);
        if (mode == "plan") {
            double score = 1;
            std::cout << '{';
            for (std::size_t i = 0; i < heads.size(); ++i) {
                auto p = heads[i].predict(x);
                score = std::min(score, p.score);
                std::cout << '"' << keys[i] << "\":\"" << p.label << "\",";
            }
            std::cout << "\"score\":" << score << '}' << std::endl;
        } else {
            auto p = heads[0].predict(x);
            std::cout << p.label << '\t' << p.score << std::endl;
        }
    }
    if (!std::cin.eof()) throw std::runtime_error("input stream error");
}
} // namespace

int main(int argc, char** argv) {
    try {
        Text action = argc > 1 ? argv[1] : "";
        if (action == "fit" && argc == 5) {
            std::uint32_t seed;
            Text s = argv[4];
            auto [end, ec] = std::from_chars(s.data(), s.data()+s.size(), seed);
            if (ec != std::errc{} || end != s.data()+s.size()) throw std::invalid_argument("bad seed");
            if (fs::exists(argv[3])) throw std::runtime_error("output already exists");
            Head net(argv[2]);
            net.fit(std::cin, seed);
            std::ofstream out(argv[3]);
            net.save(out);
            out.close();
            if (!out) throw std::runtime_error("could not write checkpoint");
        } else if (action == "predict" && argc == 4) {
            infer(action, argv[2], argv[3]);
        } else if (action == "plan" && argc == 3) {
            infer(action, "", argv[2]);
        } else {
            std::cerr << "fit HEAD NEW_FILE SEED | predict HEAD FILE | plan M05_DIRECTORY\n";
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
