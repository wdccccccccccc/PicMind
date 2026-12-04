#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>

namespace picmind::chinese_clip {

class ChineseClipTokenizer {
public:
    explicit ChineseClipTokenizer(std::filesystem::path vocabPath);

    // Accepts UTF-8 text; malformed UTF-8 throws std::invalid_argument.
    std::array<std::int64_t, 52> tokenize(std::string_view text) const;

private:
    std::unordered_map<std::u32string, std::int64_t> vocab_;
};

}  // namespace picmind::chinese_clip
