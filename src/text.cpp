#include "qicore/text.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace qicore {
namespace {
constexpr int epochs = 10;
constexpr auto format = "qicore.text.v1";
struct RowData { Features x; unsigned label; };
template<class Fn>
void visit(const Features& x, int cue, Fn fn) {
    float scale = 1.0f / std::sqrt(static_cast<float>(x.grams.size()));
    for (auto i : x.grams) fn(i, scale);
    if (cue >= 0)
        for (auto i : x.cues[cue]) fn(i, 1.25f);
    fn(slots - 1, 0.25f); // bias
}
} // namespace

Head::Head(std::string name) : name_(std::move(name)), weights_(slots, Row{}) {
    if (name_ == "m05.intent") {
        cue_ = 0;
        labels_ = {"count","sum","difference","explain","clarify","unknown"};
    } else if (name_ == "m05.field") {
        cue_ = 1;
        labels_ = {"C","H","both","unknown"};
    } else if (name_ == "m05.ref") {
        cue_ = 2;
        labels_ = {"current","previous","current_previous","previous_current","unknown"};
    } else if (name_ == "m05.source") {
        cue_ = 3;
        labels_ = {"pred","rule","both","unknown"};
    } else if (name_ == "m03") {
        cue_ = 4;
        labels_ = {"model","mask","num","components","holes","end"};
    } else if (name_ == "m04") {
        labels_ = {"blocks","holes","describe","compare","reason","source","clarify","outside","locate","followup"};
    } else if (name_ == "m06") {
        labels_ = {"difference","sum","equal","compare"};
    } else if (name_ == "m07") {
        labels_ = {"gt","lt","eq","ge","le"};
    } else throw std::invalid_argument("unknown trainable text head");
    if (labels_.size() > capacity) throw std::logic_error("class capacity exceeded");
}

Head::Row Head::probabilities(const Features& x) const {
    Row p{};
    const auto n = labels_.size();
    visit(x, cue_, [&](unsigned id, float val) {
        for (std::size_t j = 0; j < n; ++j) p[j] += weights_[id][j] * val;
    });
    float peak = *std::max_element(p.begin(), p.begin() + n);
    float sum = 0;
    for (std::size_t j = 0; j < n; ++j) sum += (p[j] = std::exp(p[j] - peak));
    for (std::size_t j = 0; j < n; ++j) p[j] /= sum;
    return p;
}

void Head::fit(std::istream& data, std::uint32_t seed) {
    std::vector<RowData> examples;
    std::array<bool, capacity> seen{};
    std::string line;
    while (std::getline(data, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto cut = line.find('\t');
        if (cut == std::string::npos) throw std::invalid_argument("expected label TAB input");
        auto label = line.substr(0, cut);
        auto found = std::find(labels_.begin(), labels_.end(), label);
        if (found == labels_.end()) throw std::invalid_argument("unrecognized label");
        auto y = static_cast<unsigned>(found - labels_.begin());
        seen[y] = true;
        examples.push_back({encode(line.substr(cut+1)), y});
    }
    if (!data.eof() || std::count(seen.begin(), seen.end(), true) != static_cast<int>(labels_.size()))
        throw std::invalid_argument("incomplete input or missing classes");
    std::fill(weights_.begin(), weights_.end(), Row{});
    std::mt19937 random(seed);
    std::vector<std::size_t> order(examples.size());
    std::iota(order.begin(), order.end(), 0);
    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), random);
        const float lr = 0.3f / std::sqrt(1.0f + epoch);
        double loss = 0;
        for (auto i : order) {
            const auto& [x, y] = examples[i];
            auto gradient = probabilities(x);
            loss -= std::log(std::max(gradient[y], 1e-30f));
            gradient[y] -= 1;
            visit(x, cue_, [&](unsigned id, float val) {
                for (std::size_t j = 0; j < labels_.size(); ++j)
                    weights_[id][j] -= lr * val * gradient[j];
            });
        }
        std::cout << epoch+1 << '\t' << loss / examples.size() << '\n';
    }
}

Prediction Head::predict(const Features& x) const {
    Row p = probabilities(x);
    auto it = std::max_element(p.begin(), p.begin()+labels_.size());
    return {labels_[it-p.begin()], *it};
}

void Head::save(std::ostream& out) const {
    out << format << ' ' << name_ << '\n';
    out << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (std::size_t i = 0; i < weights_.size(); ++i) {
        if (weights_[i] == Row{}) continue;
        out << i;
        for (std::size_t j = 0; j < labels_.size(); ++j) out << ' ' << weights_[i][j];
        out << '\n';
    }
    out << "END\n";
}
void Head::load(std::istream& in) {
    std::string header, name, token;
    if (!(in >> header >> name) || header != format || name != name_)
        throw std::runtime_error("wrong checkpoint type for " + name_);
    std::vector<Row> loaded(slots, Row{});
    int last = -1;
    while (in >> token && token != "END") {
        std::size_t used = 0;
        auto id = std::stoul(token, &used);
        if (used != token.size() || id >= slots || static_cast<int>(id) <= last)
            throw std::runtime_error("invalid feature index");
        last = static_cast<int>(id);
        for (std::size_t j = 0; j < labels_.size(); ++j) {
            auto& weight = loaded[id][j];
            if (!(in >> weight) || !std::isfinite(weight) || std::abs(weight) > 1e4)
                throw std::runtime_error("invalid model weight");
        }
    }
    if (token != "END" || last < 0 || (in >> token))
        throw std::runtime_error("invalid or incomplete checkpoint");
    weights_.swap(loaded);
}
} // namespace qicore
