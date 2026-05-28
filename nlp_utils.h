#ifndef NLP_UTILS_H
#define NLP_UTILS_H

#include <string>
#include <vector>
#include <unordered_set>
#include <sstream>
#include <algorithm>
#include <cctype>

// ─────────────────────────────────────────────
//  NLP Preprocessing Utilities
//  Tokenization → Normalization → Stopword removal → Stemming
// ─────────────────────────────────────────────

namespace nlp {

// Common English stopwords
static const std::unordered_set<std::string> STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","was","are","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","need","dare","ought","used","it","its","this","that",
    "these","those","i","me","my","we","our","you","your","he","his","she",
    "her","they","their","them","what","which","who","whom","not","no","nor",
    "so","yet","both","either","neither","each","few","more","most","other",
    "some","such","than","too","very","just","as","if","then","than","about",
    "above","after","before","between","into","through","during","up","down",
    "out","off","over","under","again","further","once","only","also","here"
};

// Convert string to lowercase
inline std::string to_lower(const std::string& s) {
    std::string result = s;
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char c){ return std::tolower(c); });
    return result;
}

// Strip punctuation, keep alphanumerics and spaces
inline std::string strip_punctuation(const std::string& s) {
    std::string result;
    result.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c) || std::isspace(c)) result += c;
    }
    return result;
}

// Minimal suffix-stripping stemmer (Porter-lite)
// Handles common English suffixes for vocabulary compression
inline std::string stem(const std::string& word) {
    if (word.size() <= 3) return word;
    std::string w = word;

    // Step 1: plurals / past tense
    auto ends_with = [&](const std::string& suffix) {
        return w.size() >= suffix.size() &&
               w.compare(w.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    auto strip = [&](size_t len) { w = w.substr(0, w.size() - len); };

    if (ends_with("ational")) { strip(7); w += "ate"; }
    else if (ends_with("ization")) { strip(7); w += "ize"; }
    else if (ends_with("fulness")) { strip(7); w += "ful"; }
    else if (ends_with("ousness")) { strip(7); w += "ous"; }
    else if (ends_with("iveness")) { strip(7); w += "ive"; }
    else if (ends_with("ication")) { strip(7); w += "ic"; }
    else if (ends_with("ating"))   { strip(3); }           // "relating" → "relat"
    else if (ends_with("izing"))   { strip(3); }
    else if (ends_with("izing"))   { strip(3); }
    else if (ends_with("ness"))    { strip(4); }
    else if (ends_with("ment"))    { strip(4); }
    else if (ends_with("tion"))    { strip(3); w += "t"; }
    else if (ends_with("able"))    { strip(4); }
    else if (ends_with("ible"))    { strip(4); }
    else if (ends_with("ing") && w.size() > 5) { strip(3); }
    else if (ends_with("edly") && w.size() > 6) { strip(4); }
    else if (ends_with("edly"))    {}
    else if (ends_with("ful"))     { strip(3); }
    else if (ends_with("ous"))     { strip(3); }
    else if (ends_with("ive"))     { strip(3); }
    else if (ends_with("ize"))     { strip(3); }
    else if (ends_with("ise"))     { strip(3); }
    else if (ends_with("ed") && w.size() > 4)  { strip(2); }
    else if (ends_with("er") && w.size() > 4)  { strip(2); }
    else if (ends_with("ly") && w.size() > 4)  { strip(2); }
    else if (ends_with("es") && w.size() > 3)  { strip(2); }
    else if (ends_with("s")  && w.size() > 3 &&
             !ends_with("ss"))                  { strip(1); }

    return w.empty() ? word : w;
}

// Full preprocessing pipeline: raw text → feature tokens
inline std::vector<std::string> preprocess(const std::string& text,
                                            bool use_stemming    = true,
                                            bool remove_stopwords = true) {
    std::string cleaned = strip_punctuation(to_lower(text));
    std::istringstream ss(cleaned);
    std::vector<std::string> tokens;
    std::string tok;
    while (ss >> tok) {
        if (tok.size() < 2) continue;                           // skip single chars
        if (remove_stopwords && STOPWORDS.count(tok)) continue; // stopword filter
        if (use_stemming) tok = stem(tok);
        tokens.push_back(tok);
    }
    return tokens;
}

} // namespace nlp

#endif // NLP_UTILS_H
