// Metadata-only probe using the pinned llama.cpp public C API; does not create a context.
#include "llama.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::string hex(const std::string & s) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    out.reserve(s.size()*2);
    for (unsigned char c : s) { out += digits[c >> 4]; out += digits[c & 15]; }
    return out;
}
static std::string unhex(const std::string & s) {
    if (s.size() % 2) throw std::runtime_error("odd input hex");
    std::string out;
    for (size_t i=0; i<s.size(); i+=2) {
        size_t n=0;
        auto b=std::stoul(s.substr(i,2), &n, 16);
        if (n!=2 || b>255) throw std::runtime_error("bad input hex");
        out += static_cast<char>(b);
    }
    return out;
}
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true; params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], params);
    if (!model) { llama_backend_free(); return 3; }
    int code=0;
    try {
        const auto * vocab = llama_model_get_vocab(model);
        if (!vocab) throw std::runtime_error("missing vocab");
        auto * tmpl = llama_model_chat_template(model, nullptr);
        int n=llama_vocab_n_tokens(vocab);
        std::cout << "M\t" << n << "\t" << llama_model_n_params(model) << "\t"
                  << llama_vocab_bos(vocab) << "\t" << llama_vocab_eos(vocab) << "\t"
                  << llama_vocab_eot(vocab) << "\t" << llama_vocab_pad(vocab) << "\t"
                  << llama_vocab_get_add_bos(vocab) << "\t" << llama_vocab_get_add_eos(vocab)
                  << "\t" << hex(tmpl ? tmpl : "") << "\n";
        for (int i=0; i<n; ++i) {
            const char * tok=llama_vocab_get_text(vocab,i);
            if (!tok) throw std::runtime_error("missing token text");
            std::cout << "V\t" << i << "\t" << int(llama_vocab_get_attr(vocab,i)) << "\t"
                      << llama_vocab_is_eog(vocab,i) << "\t" << hex(tok) << "\n";
        }
        std::ifstream in(argv[2]);
        if (!in) throw std::runtime_error("missing probe file");
        for (std::string line; std::getline(in,line);) {
            std::istringstream row(line);
            std::string label, a, p, encoded, extra;
            if (!std::getline(row,label,'\t') || !std::getline(row,a,'\t') ||
                !std::getline(row,p,'\t') || !std::getline(row,encoded,'\t') ||
                std::getline(row,extra,'\t') || (a!="0" && a!="1") || (p!="0" && p!="1"))
                throw std::runtime_error("invalid probe row");
            auto s=unhex(encoded);
            if (s.size()>65536) throw std::runtime_error("probe exceeds bound");
            std::vector<llama_token> tokens(s.size()*2+32);
            auto count=llama_tokenize(vocab,s.data(),s.size(),tokens.data(),tokens.size(),a=="1",p=="1");
            if (count<0 || size_t(count)>tokens.size()) throw std::runtime_error("tokenization failed");
            std::cout << "T\t" << label << "\t" << a << "\t" << p << "\t";
            for (int i=0;i<count;++i) { if (i) std::cout << ','; std::cout << tokens[i]; }
            std::cout << "\n";
        }
        if (!std::cout) throw std::runtime_error("output failure");
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n"; code=4;
    }
    llama_model_free(model); llama_backend_free();
    return code;
}
