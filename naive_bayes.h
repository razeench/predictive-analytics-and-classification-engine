#ifndef NAIVE_BAYES_H
#define NAIVE_BAYES_H

#include "nlp_utils.h"
#include <string>
#include <vector>
#include <unordered_map>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numeric>

// ─────────────────────────────────────────────
//  Multinomial Naive Bayes Classifier
//
//  P(class | doc) ∝ P(class) × ∏ P(word | class)
//
//  Uses log-space to avoid underflow.
//  Laplace (add-k) smoothing to handle unseen words.
// ─────────────────────────────────────────────

class NaiveBayes {
public:
    struct TrainingSample {
        std::string text;
        std::string label;
    };

    struct Prediction {
        std::string label;
        double      confidence;                   // probability of winning class
        std::unordered_map<std::string, double> log_probs; // per-class scores
    };

    // smoothing_k: Laplace smoothing constant (default 1.0)
    explicit NaiveBayes(double smoothing_k = 1.0,
                        bool   stemming    = true,
                        bool   rm_stopwords = true)
        : k_(smoothing_k), stemming_(stemming), rm_stopwords_(rm_stopwords) {}

    // ── Training ─────────────────────────────
    void train(const std::vector<TrainingSample>& samples) {
        if (samples.empty()) throw std::invalid_argument("Training set is empty.");

        // Reset state
        class_doc_count_.clear();
        word_counts_.clear();
        class_word_total_.clear();
        vocab_.clear();
        total_docs_ = 0;

        // Count word occurrences per class
        for (const auto& sample : samples) {
            ++total_docs_;
            ++class_doc_count_[sample.label];
            auto tokens = nlp::preprocess(sample.text, stemming_, rm_stopwords_);
            for (const auto& tok : tokens) {
                ++word_counts_[sample.label][tok];
                ++class_word_total_[sample.label];
                vocab_.insert(tok);
            }
        }

        vocab_size_ = static_cast<int>(vocab_.size());

        // Cache log priors  log P(c) = log(count(c) / N)
        for (const auto& [label, cnt] : class_doc_count_) {
            log_prior_[label] = std::log(static_cast<double>(cnt) / total_docs_);
        }
    }

    // ── Single prediction ────────────────────
    Prediction predict(const std::string& text) const {
        if (class_doc_count_.empty()) throw std::runtime_error("Model not trained.");

        auto tokens = nlp::preprocess(text, stemming_, rm_stopwords_);

        std::unordered_map<std::string, double> scores;
        for (const auto& [label, _] : class_doc_count_) {
            double score = log_prior_.at(label);
            double denom = class_word_total_.at(label) + k_ * vocab_size_;
            for (const auto& tok : tokens) {
                double word_count = 0.0;
                auto it = word_counts_.find(label);
                if (it != word_counts_.end()) {
                    auto wt = it->second.find(tok);
                    if (wt != it->second.end()) word_count = wt->second;
                }
                score += std::log((word_count + k_) / denom);
            }
            scores[label] = score;
        }

        // Find winning class
        auto best = std::max_element(scores.begin(), scores.end(),
            [](const auto& a, const auto& b){ return a.second < b.second; });

        // Convert log-scores to softmax probabilities for confidence
        double max_score = best->second;
        double sum_exp   = 0.0;
        for (const auto& [lbl, s] : scores)
            sum_exp += std::exp(s - max_score);
        double confidence = 1.0 / sum_exp;   // softmax of winner

        return {best->first, confidence, scores};
    }

    // ── Batch prediction ─────────────────────
    std::vector<Prediction> predict_batch(const std::vector<std::string>& texts) const {
        std::vector<Prediction> results;
        results.reserve(texts.size());
        for (const auto& t : texts) results.push_back(predict(t));
        return results;
    }

    // ── Model info ───────────────────────────
    int    vocab_size()   const { return vocab_size_; }
    int    num_classes()  const { return static_cast<int>(class_doc_count_.size()); }
    int    total_docs()   const { return total_docs_; }
    double smoothing_k()  const { return k_; }

    std::vector<std::string> classes() const {
        std::vector<std::string> v;
        for (const auto& [lbl, _] : class_doc_count_) v.push_back(lbl);
        std::sort(v.begin(), v.end());
        return v;
    }

    // Top-N most informative words for a class
    std::vector<std::pair<std::string,double>>
    top_words(const std::string& label, int n = 10) const {
        std::vector<std::pair<std::string,double>> wv;
        auto it = word_counts_.find(label);
        if (it == word_counts_.end()) return wv;
        double denom = class_word_total_.at(label) + k_ * vocab_size_;
        for (const auto& [w, c] : it->second)
            wv.push_back({w, (c + k_) / denom});
        std::sort(wv.begin(), wv.end(),
                  [](const auto& a, const auto& b){ return a.second > b.second; });
        if (static_cast<int>(wv.size()) > n) wv.resize(n);
        return wv;
    }

private:
    double k_;
    bool   stemming_;
    bool   rm_stopwords_;
    int    total_docs_  = 0;
    int    vocab_size_  = 0;

    std::unordered_set<std::string>                               vocab_;
    std::unordered_map<std::string, int>                          class_doc_count_;
    std::unordered_map<std::string, std::unordered_map<std::string,int>> word_counts_;
    std::unordered_map<std::string, int>                          class_word_total_;
    std::unordered_map<std::string, double>                       log_prior_;
};

#endif // NAIVE_BAYES_H
