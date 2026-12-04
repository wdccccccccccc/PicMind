#include "tokenizer.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

unsigned hexDigit(char digit) {
    if (digit >= '0' && digit <= '9') {
        return digit - '0';
    }
    if (digit >= 'a' && digit <= 'f') {
        return digit - 'a' + 10;
    }
    if (digit >= 'A' && digit <= 'F') {
        return digit - 'A' + 10;
    }
    throw std::invalid_argument("Expected an ASCII hexadecimal digit");
}

}  // namespace

int main() {
    try {
        const picmind::chinese_clip::ChineseClipTokenizer tokenizer("vocab.txt");
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.size() % 2 != 0) {
                throw std::invalid_argument("Expected an even number of hexadecimal digits");
            }
            std::string text;
            text.reserve(line.size() / 2);
            for (std::size_t i = 0; i < line.size(); i += 2) {
                text.push_back(static_cast<char>((hexDigit(line[i]) << 4) | hexDigit(line[i + 1])));
            }
            const auto ids = tokenizer.tokenize(text);
            std::cout << ids.front();
            for (std::size_t i = 1; i < ids.size(); ++i) {
                std::cout << ' ' << ids[i];
            }
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
