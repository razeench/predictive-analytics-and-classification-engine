#ifndef BENCHMARK_H
#define BENCHMARK_H

#include "naive_bayes.h"
#include <vector>
#include <string>
#include <unordered_map>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <chrono>

// ─────────────────────────────────────────────
//  Statistical Benchmarking & Evaluation
//  Accuracy, Precision, Recall, F1 (per-class + macro)
//  Confusion matrix, throughput timing
// ─────────────────────────────────────────────

namespace benchmark {

struct ClassMetrics {
    std::string label;
    int    tp = 0, fp = 0, fn = 0, support = 0;
    double precision() const { return (tp + fp) > 0 ? (double)tp / (tp + fp) : 0.0; }
    double recall()    const { return (tp + fn) > 0 ? (double)tp / (tp + fn) : 0.0; }
    double f1()        const {
        double p = precision(), r = recall();
        return (p + r) > 0 ? 2 * p * r / (p + r) : 0.0;
    }
};

struct EvalResult {
    double accuracy        = 0.0;
    double macro_precision = 0.0;
    double macro_recall    = 0.0;
    double macro_f1        = 0.0;
    double latency_ms      = 0.0;  // average per-sample prediction time
    int    total_samples   = 0;
    int    correct         = 0;
    std::unordered_map<std::string, ClassMetrics> per_class;
    // confusion matrix: actual → predicted → count
    std::unordered_map<std::string, std::unordered_map<std::string,int>> confusion;
};

// Evaluate model on held-out test set
EvalResult evaluate(
    const NaiveBayes& model,
    const std::vector<NaiveBayes::TrainingSample>& test_set)
{
    EvalResult res;
    res.total_samples = static_cast<int>(test_set.size());
    if (res.total_samples == 0) return res;

    // Timing
    auto t_start = std::chrono::high_resolution_clock::now();

    for (const auto& sample : test_set) {
        auto pred = model.predict(sample.text);
        const std::string& actual    = sample.label;
        const std::string& predicted = pred.label;

        res.confusion[actual][predicted]++;

        if (predicted == actual) {
            ++res.correct;
            ++res.per_class[actual].tp;
        } else {
            ++res.per_class[actual].fn;
            ++res.per_class[predicted].fp;
        }
        ++res.per_class[actual].support;
        res.per_class[actual].label    = actual;
        res.per_class[predicted].label = predicted;
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double,std::milli>(t_end - t_start).count();
    res.latency_ms = elapsed_ms / res.total_samples;

    res.accuracy = static_cast<double>(res.correct) / res.total_samples;

    // Macro averages
    int n = 0;
    for (auto& [lbl, cm] : res.per_class) {
        if (cm.support == 0) continue;
        res.macro_precision += cm.precision();
        res.macro_recall    += cm.recall();
        res.macro_f1        += cm.f1();
        ++n;
    }
    if (n > 0) {
        res.macro_precision /= n;
        res.macro_recall    /= n;
        res.macro_f1        /= n;
    }
    return res;
}

// Pretty-print full evaluation report
void print_report(const EvalResult& r, const std::string& dataset_name = "Test") {
    const int W = 60;
    std::string bar(W, '=');
    std::cout << "\n" << bar << "\n";
    std::cout << "  EVALUATION REPORT — " << dataset_name << "\n";
    std::cout << bar << "\n";

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  Samples   : " << r.total_samples << "\n";
    std::cout << "  Correct   : " << r.correct << "\n";
    std::cout << "  Accuracy  : " << r.accuracy * 100.0 << " %\n";
    std::cout << "  Macro-P   : " << r.macro_precision * 100.0 << " %\n";
    std::cout << "  Macro-R   : " << r.macro_recall    * 100.0 << " %\n";
    std::cout << "  Macro-F1  : " << r.macro_f1        * 100.0 << " %\n";
    std::cout << "  Latency   : " << std::setprecision(3) << r.latency_ms << " ms/sample\n";

    // Per-class table
    std::cout << "\n  " << std::left
              << std::setw(18) << "Class"
              << std::setw(10) << "Precision"
              << std::setw(10) << "Recall"
              << std::setw(10) << "F1"
              << std::setw(8)  << "Support"
              << "\n";
    std::cout << "  " << std::string(54, '-') << "\n";

    // Sort classes alphabetically
    std::vector<std::string> labels;
    for (const auto& [lbl, _] : r.per_class) labels.push_back(lbl);
    std::sort(labels.begin(), labels.end());

    for (const auto& lbl : labels) {
        const auto& cm = r.per_class.at(lbl);
        if (cm.support == 0) continue;
        std::cout << "  " << std::left
                  << std::setw(18) << lbl
                  << std::setw(10) << std::setprecision(4) << cm.precision()
                  << std::setw(10) << cm.recall()
                  << std::setw(10) << cm.f1()
                  << std::setw(8)  << cm.support
                  << "\n";
    }

    // Confusion matrix
    std::cout << "\n  CONFUSION MATRIX (rows=actual, cols=predicted)\n";
    std::cout << "  " << std::string(54, '-') << "\n";
    std::cout << "  " << std::setw(16) << "";
    for (const auto& lbl : labels) std::cout << std::setw(12) << lbl;
    std::cout << "\n";
    for (const auto& actual : labels) {
        std::cout << "  " << std::setw(16) << actual;
        for (const auto& pred : labels) {
            int cnt = 0;
            auto a_it = r.confusion.find(actual);
            if (a_it != r.confusion.end()) {
                auto p_it = a_it->second.find(pred);
                if (p_it != a_it->second.end()) cnt = p_it->second;
            }
            std::cout << std::setw(12) << cnt;
        }
        std::cout << "\n";
    }
    std::cout << bar << "\n\n";
}

} // namespace benchmark

#endif // BENCHMARK_H
