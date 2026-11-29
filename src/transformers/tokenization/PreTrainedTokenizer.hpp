#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <tokenizers_cpp.h>

class PreTrainedTokenizer {
public:
    explicit PreTrainedTokenizer(const std::filesystem::path& tokenizer_file);

    std::vector<int> encode(
        const std::string& text,
        int max_length = 0,
        std::vector<int>* mask = nullptr,
        size_t* num_real_tokens = nullptr) const;

    std::string decode(const std::vector<int>& ids) const;

    // The id of a vocabulary token (the base vocabulary or an added
    // token), or -1 when the tokenizer does not know it.
    int convert_tokens_to_ids(const std::string& token) const;
    virtual int pad_token_id() const = 0;

private:
    std::unique_ptr<tokenizers::Tokenizer> tokenizer_;
};
