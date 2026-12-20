#pragma once
#include <array>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>
#include <vector>

namespace qicore {
using Text = std::string_view;
struct Features {
    std::vector<std::uint32_t> grams;
    std::array<std::vector<std::uint32_t>, 5> cues;
};
inline constexpr std::uint32_t buckets = 32768;
inline constexpr std::uint32_t slots = buckets + 32;
Features encode(Text question);

// A head has its own weights, label set and checkpoint. No shared optimizer state.
struct Prediction { std::string label; double score; };
class Head {
public:
    explicit Head(std::string name);
    void fit(std::istream& data, std::uint32_t seed);
    Prediction predict(const Features& x) const;
    void save(std::ostream& out) const;
    void load(std::istream& in);
private:
    static constexpr unsigned capacity = 16;
    using Row = std::array<float, capacity>;
    std::string name_;
    int cue_ = -1;
    std::vector<std::string> labels_;
    std::vector<Row> weights_;
    Row probabilities(const Features& x) const;
};
} // namespace qicore
