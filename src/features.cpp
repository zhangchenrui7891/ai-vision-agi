#include "qicore/text.hpp"
#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace qicore {
namespace {
using Terms = std::initializer_list<Text>;
bool contains(Text s, Terms words) {
    for (Text w : words) if (s.find(w) != Text::npos) return true;
    return false;
}

std::vector<std::size_t> boundaries(Text s) {
    std::vector<std::size_t> pos;
    for (std::size_t i = 0; i < s.size();) {
        if (pos.size() == 512) throw std::invalid_argument("question exceeds 512 characters");
        pos.push_back(i);
        const auto c = static_cast<unsigned char>(s[i]);
        unsigned n = c < 128 ? 1 : c < 194 ? 0 : c < 224 ? 2 : c < 240 ? 3 : c < 245 ? 4 : 0;
        if (n == 0 || i + n > s.size() || c < 32)
            throw std::invalid_argument("invalid UTF-8 or control character");
        for (unsigned j = 1; j < n; ++j)
            if ((s[i+j] & 0xc0) != 0x80) throw std::invalid_argument("invalid UTF-8 continuation");
        if (n >= 3) {
            auto b = static_cast<unsigned char>(s[i+1]);
            if ((c == 224 && b < 160) || (c == 237 && b >= 160) ||
                (c == 240 && b < 144) || (c == 244 && b >= 144))
                throw std::invalid_argument("invalid UTF-8 scalar");
        }
        i += n;
    }
    if (pos.empty() || s.find_first_not_of(' ') == Text::npos)
        throw std::invalid_argument("empty question");
    pos.push_back(s.size());
    return pos;
}

// A modifier applies to the adjacent mention, not the whole sentence.
// Consume long forms before short ones so a rejected 孔洞 is counted only once.
bool excluded(Text left, Text right) {
    for (Text w : {"不要","不看","别看","别用","不用","忽略","略去","跳过","排除",
                   "不是","别说","不统计","不计","别数","不数","不算","别信","去掉"})
        if (left.ends_with(w)) return true;
    for (Text w : {"不要","免了","不用","先放一边","放一边","先不算","不算","暂时放一边"})
        if (right.starts_with(w)) return true;
    return false;
}

struct Mention { int mask = 0; int first = 0; };
Mention mentions(Text s, const std::vector<std::size_t>& pos, Terms a, Terms b) {
    Mention m;
    std::size_t next = 0;
    for (auto i : pos) {
        if (i < next || i == s.size()) continue;
        auto match = [&](Terms words, int bit) {
            for (Text w : words) {
                if (!s.substr(i).starts_with(w)) continue;
                next = i + w.size();
                if (!excluded(s.substr(0, i), s.substr(next))) {
                    m.mask |= bit;
                    if (!m.first) m.first = bit;
                }
                return true;
            }
            return false;
        };
        if (!match(a, 1)) match(b, 2);
    }
    return m;
}
} // namespace

Features encode(Text s) {
    const auto pos = boundaries(s);
    Features x;
    x.grams.reserve(3 * pos.size());
    for (std::size_t i = 0; i + 1 < pos.size(); ++i) {
        std::uint32_t hash = 2166136261u;
        for (std::size_t j = i; j < i+3 && j+1 < pos.size(); ++j) {
            for (unsigned char c : s.substr(pos[j], pos[j+1] - pos[j]))
                hash = (hash ^ c) * 16777619u;
            x.grams.push_back(hash % buckets);
        }
    }

    auto field = mentions(s, pos, {"连通块","实心块","黑块","色块","块"},
                                 {"孔洞","空洞","窟窿","孔","洞"});
    auto src = mentions(s, pos, {"模型预测","网络预测","预测","模型","网络","估算","估计"},
                               {"掩码规则","掩码","规则","复核","校验"});
    auto ref = mentions(s, pos,
        {"刚才","上一","上张","上回","上次","上幅","前一","前面","前张","旧图","先前","之前"},
        {"刚刚上传","刚刚发","刚上传","刚传","刚发","刚送","当前这张","当前",
         "现在这张","眼前这张","最新这张","最新这幅","这张","这幅","这图","这一张",
         "这一幅","这个图","现在","本图","本张","此图","眼前","最新","新图"});
    if (contains(s, {"两路","两种","两边","双路","两套","双方"})) src.mask = 3;

    bool pair = ref.mask == 3 || contains(s, {"两张","两幅","两图","二者","两者"});
    bool diff = contains(s, {"减","差","比","多出","相对","多几","多了","少了"});
    bool add = contains(s, {"加","共","合计","总计","合在","总和","合并","求和","之和"});
    bool reverse = false;
    if (auto i = s.find("比"); i != Text::npos) {
        for (auto j = s.find("少", i); j != Text::npos; j = s.find("少", j+1))
            if (!s.substr(0, j).ends_with("多")) reverse = true;
    }
    int order = ref.mask;
    if (ref.mask == 3 && ((ref.first == 2) != reverse)) order = 4;

    // The model learns weights for these indicators. They never overwrite a prediction.
    auto cue = [&](int head, int id) { x.cues[head].push_back(buckets + id); };
    cue(0, pair ? 2 : ref.mask ? 1 : 0);
    if (pair) cue(0, diff ? 3 : add ? 4 : 5);
    if (contains(s, {"定义","什么是","解释","指的","含义","意思","判断","判定","如何认定","怎么算作"})) cue(0, 6);
    cue(1, 7 + field.mask);
    cue(2, 11 + order);
    cue(3, 16 + src.mask);
    if (!ref.mask && !pair) cue(3, 20);
    // M03 conditions the next token on the last token and each slot.
    // Pairwise features let it generalize to an unseen source/field pair.
    if (s.starts_with("来源") && contains(s, {" 上词"})) {
        const auto cut = s.find(" 上词");
        auto step = s.substr(cut);
        auto fields = s.substr(0, cut);
        const auto space = fields.find(' ');
        if (space != Text::npos) {
            for (auto attr : {fields.substr(0, space), fields.substr(space+1)}) {
                std::uint32_t h = 2166136261u;
                for (auto token : {step, attr})
                    for (unsigned char c : token) h = (h ^ c) * 16777619u;
                x.cues[4].push_back(h % buckets);
            }
        }
    }
    return x;
}
} // namespace qicore
