// Port of Chinese-CLIP cn_clip/clip/bert_tokenizer.py and utils.py, pinned at
// https://github.com/OFA-Sys/Chinese-CLIP/tree/31863c707501bf1605d36842f43deb78793dbc5d/cn_clip/clip
// The BERT tokenizer is Copyright 2018 The Google AI Language Team Authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "tokenizer.hpp"
#include "unicode_tables.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace picmind::chinese_clip {
namespace {

constexpr std::uint32_t whitespace = 1;
constexpr std::uint32_t control = 2;
constexpr std::uint32_t punctuation = 4;
constexpr std::uint32_t nonspacingMark = 8;
constexpr std::uint32_t cased = 16;
constexpr std::uint32_t caseIgnorable = 32;
constexpr std::size_t maxWordLength = 200;

std::uint32_t properties(char32_t cp) {
    const auto end = std::end(unicode::properties);
    const auto range = std::lower_bound(std::begin(unicode::properties), end, cp,
        [](const unicode::Range& item, char32_t value) { return item.last < value; });
    return range != end && range->first <= cp ? range->value : 0;
}

std::uint32_t combiningClass(char32_t cp) {
    return properties(cp) >> 8;
}

template <std::size_t N>
void appendMapping(std::u32string& result, char32_t cp,
                   const unicode::Mapping (&mappings)[N], const char32_t* data) {
    const auto end = std::end(mappings);
    const auto mapping = std::lower_bound(std::begin(mappings), end, cp,
        [](const unicode::Mapping& item, char32_t value) { return item.cp < value; });
    if (mapping != end && mapping->cp == cp) {
        result.append(data + mapping->offset, mapping->length);
    } else {
        result.push_back(cp);
    }
}

std::u32string decodeUtf8(std::string_view text) {
    std::u32string result;
    for (std::size_t pos = 0; pos < text.size();) {
        const auto lead = static_cast<unsigned char>(text[pos++]);
        if (lead < 0x80) {
            result.push_back(lead);
            continue;
        }
        unsigned count;
        char32_t cp;
        char32_t minimum;
        if (lead >= 0xC2 && lead <= 0xDF) {
            count = 1;
            cp = lead & 0x1F;
            minimum = 0x80;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            count = 2;
            cp = lead & 0x0F;
            minimum = 0x800;
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            count = 3;
            cp = lead & 0x07;
            minimum = 0x10000;
        } else {
            throw std::invalid_argument("Invalid UTF-8 leading byte");
        }
        if (text.size() - pos < count) {
            throw std::invalid_argument("Incomplete UTF-8 sequence");
        }
        for (unsigned i = 0; i < count; ++i) {
            const auto byte = static_cast<unsigned char>(text[pos++]);
            if ((byte & 0xC0) != 0x80) {
                throw std::invalid_argument("Invalid UTF-8 continuation byte");
            }
            cp = (cp << 6) | (byte & 0x3F);
        }
        if (cp < minimum || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
            throw std::invalid_argument("Invalid UTF-8 scalar value");
        }
        result.push_back(cp);
    }
    return result;
}

bool isHan(char32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)
        || (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2B73F)
        || (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF)
        || (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
}

bool isFinalSigma(std::u32string_view word, std::size_t pos) {
    bool precededByCased = false;
    for (std::size_t i = pos; i != 0;) {
        const auto flags = properties(word[--i]);
        if (!(flags & caseIgnorable)) {
            precededByCased = (flags & cased) != 0;
            break;
        }
    }
    if (!precededByCased) {
        return false;
    }
    for (std::size_t i = pos + 1; i < word.size(); ++i) {
        const auto flags = properties(word[i]);
        if (!(flags & caseIgnorable)) {
            return (flags & cased) == 0;
        }
    }
    return true;
}

std::u32string lowerAndDecompose(std::u32string_view word) {
    std::u32string lowered;
    lowered.reserve(word.size());
    for (std::size_t pos = 0; pos < word.size(); ++pos) {
        const auto cp = word[pos];
        if (cp == U'\u03A3' && isFinalSigma(word, pos)) {
            lowered.push_back(U'\u03C2');
        } else {
            appendMapping(lowered, cp, unicode::lowercase, unicode::lowercaseData);
        }
    }

    std::u32string normalized;
    normalized.reserve(lowered.size());
    for (const auto cp : lowered) {
        appendMapping(normalized, cp, unicode::decomposition, unicode::decompositionData);
    }

    // Per-scalar NFD still needs stable canonical ordering across scalar boundaries.
    auto pos = normalized.begin();
    while (pos != normalized.end()) {
        if (combiningClass(*pos) == 0) {
            ++pos;
            continue;
        }
        const auto start = pos++;
        while (pos != normalized.end() && combiningClass(*pos) != 0) {
            ++pos;
        }
        if (pos - start > 1) {
            std::stable_sort(start, pos,
                [](char32_t a, char32_t b) { return combiningClass(a) < combiningClass(b); });
        }
    }
    return normalized;
}

}  // namespace

ChineseClipTokenizer::ChineseClipTokenizer(std::filesystem::path vocabPath) {
    std::ifstream input(vocabPath, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Could not open Chinese-CLIP vocabulary");
    }
    std::string line;
    std::int64_t id = 0;
    const auto addLine = [&] {
        const auto token = decodeUtf8(line);
        const auto isNotWhitespace = [](char32_t cp) { return !(properties(cp) & whitespace); };
        const auto start = std::find_if(token.begin(), token.end(), isNotWhitespace);
        const auto end = std::find_if(token.rbegin(), std::make_reverse_iterator(start),
                                      isNotWhitespace).base();
        vocab_[std::u32string(start, end)] = id++;
        line.clear();
    };
    // Python's text-mode readline recognizes LF, CRLF and standalone CR.
    char byte;
    while (input.get(byte)) {
        if (byte == '\n' || byte == '\r') {
            addLine();
            if (byte == '\r' && input.peek() == '\n') {
                input.get();
            }
        } else {
            line.push_back(byte);
        }
    }
    if (input.bad()) {
        throw std::runtime_error("Could not read Chinese-CLIP vocabulary");
    }
    if (!line.empty()) {
        addLine();
    }
    if (vocab_.find(U"[PAD]") == vocab_.end() || vocab_.at(U"[PAD]") != 0 ||
        vocab_.find(U"[UNK]") == vocab_.end() || vocab_.find(U"[CLS]") == vocab_.end() ||
        vocab_.find(U"[SEP]") == vocab_.end()) {
        throw std::runtime_error("Invalid Chinese-CLIP vocabulary special tokens");
    }
}

std::array<std::int64_t, 52> ChineseClipTokenizer::tokenize(std::string_view text) const {
    const auto decoded = decodeUtf8(text);
    std::array<std::int64_t, 52> result{};
    std::size_t used = 0;
    result[used++] = vocab_.at(U"[CLS]");

    const auto appendId = [&](std::int64_t id) {
        if (used < result.size() - 1) {
            result[used++] = id;
        }
    };
    const auto wordPiece = [&](std::u32string_view word) {
        if (word.size() > maxWordLength) {
            appendId(vocab_.at(U"[UNK]"));
            return;
        }
        std::array<std::int64_t, maxWordLength> pieces;
        std::size_t count = 0;
        std::u32string candidate;
        for (std::size_t start = 0; start < word.size();) {
            candidate.assign(start == 0 ? U"" : U"##");
            const auto prefixSize = candidate.size();
            candidate.append(word.substr(start));
            auto match = vocab_.end();
            while (candidate.size() > prefixSize) {
                match = vocab_.find(candidate);
                if (match != vocab_.end()) {
                    break;
                }
                candidate.pop_back();
            }
            if (match == vocab_.end()) {
                appendId(vocab_.at(U"[UNK]"));
                return;
            }
            pieces[count++] = match->second;
            start += candidate.size() - prefixSize;
        }
        for (std::size_t i = 0; i < count; ++i) {
            appendId(pieces[i]);
        }
    };

    const auto basicToken = [&](std::u32string_view word) {
        const auto normalized = lowerAndDecompose(word);
        std::u32string piece;
        const auto flush = [&] {
            if (!piece.empty()) {
                wordPiece(piece);
                piece.clear();
            }
        };
        for (const auto cp : normalized) {
            const auto flags = properties(cp);
            if (flags & nonspacingMark) {
                continue;
            }
            if (flags & whitespace) {
                flush();
            } else if (flags & punctuation) {
                flush();
                wordPiece(std::u32string_view(&cp, 1));
            } else {
                piece.push_back(cp);
            }
        }
        flush();
    };

    std::u32string word;
    const auto flush = [&] {
        if (!word.empty()) {
            basicToken(word);
            word.clear();
        }
    };
    for (const auto cp : decoded) {
        const auto flags = properties(cp);
        if (cp == 0 || cp == 0xFFFD || (flags & control)) {
            continue;
        }
        if (flags & whitespace) {
            flush();
        } else if (isHan(cp)) {
            flush();
            basicToken(std::u32string_view(&cp, 1));
        } else {
            word.push_back(cp);
        }
    }
    flush();
    result[used] = vocab_.at(U"[SEP]");
    return result;
}

}  // namespace picmind::chinese_clip
