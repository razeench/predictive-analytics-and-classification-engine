#include "naive_bayes.h"
#include "benchmark.h"
#include "dataset.h"
#include <iostream>
#include <iomanip>
#include <string>

// ─────────────────────────────────────────────
//  Predictive Analytics & Classification Engine
//  Naive Bayes NLP Text Classifier
//  Main Demo Driver
// ─────────────────────────────────────────────

void print_banner() {
    std::cout << R"(
 ╔══════════════════════════════════════════════════════════╗
 ║     Naive Bayes Text Classification Engine              ║
 ║     NLP · Probabilistic Inference · Benchmarking        ║
 ╚══════════════════════════════════════════════════════════╝
)" << "\n";
}

void demo_predictions(const NaiveBayes& model) {
    std::cout << "┌─────────────────────────────────────────────────────┐\n";
    std::cout << "│  LIVE PREDICTION DEMO                               │\n";
    std::cout << "└─────────────────────────────────────────────────────┘\n";

    std::vector<std::pair<std::string,std::string>> demos = {
        {"The senator introduced a bill to reform campaign finance laws", "politics"},
        {"The striker scored a hat-trick in the final match", "sports"},
        {"A new open-source library accelerates transformer model inference", "technology"},
        {"Doctors found the treatment reduces inflammation in arthritic patients", "health"},
        {"The film adaptation received rave reviews from critics worldwide", "entertainment"},
        {"The president vetoed the spending bill citing fiscal concerns", "politics"},
        {"Quantum error correction brings fault-tolerant computing closer", "technology"},
    };

    std::cout << std::left;
    for (const auto& [text, expected] : demos) {
        auto pred = model.predict(text);
        bool correct = (pred.label == expected);
        std::string trunc = text.size() > 52 ? text.substr(0, 49) + "..." : text;
        std::cout << "\n  Text     : " << trunc << "\n";
        std::cout << "  Expected : " << expected << "\n";
        std::cout << "  Predicted: " << pred.label
                  << "  (" << std::fixed << std::setprecision(1)
                  << pred.confidence * 100.0 << "% conf)"
                  << "  " << (correct ? "✓" : "✗") << "\n";
    }
    std::cout << "\n";
}

void demo_top_words(const NaiveBayes& model) {
    std::cout << "┌─────────────────────────────────────────────────────┐\n";
    std::cout << "│  TOP DISCRIMINATIVE FEATURES (per class)            │\n";
    std::cout << "└─────────────────────────────────────────────────────┘\n";
    for (const auto& cls : model.classes()) {
        std::cout << "\n  [" << cls << "]\n  ";
        auto words = model.top_words(cls, 8);
        for (size_t i = 0; i < words.size(); ++i) {
            std::cout << words[i].first;
            if (i + 1 < words.size()) std::cout << ", ";
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}

void demo_hyperparameter_sweep(const dataset::Dataset& train,
                                const dataset::Dataset& test) {
    std::cout << "┌─────────────────────────────────────────────────────┐\n";
    std::cout << "│  HYPERPARAMETER SWEEP — Laplace smoothing k         │\n";
    std::cout << "└─────────────────────────────────────────────────────┘\n";
    std::cout << "  " << std::setw(10) << "k"
              << std::setw(12) << "Accuracy"
              << std::setw(12) << "Macro-F1"
              << std::setw(14) << "Latency(ms)\n";
    std::cout << "  " << std::string(46, '-') << "\n";

    for (double k : {0.01, 0.1, 0.5, 1.0, 2.0, 5.0}) {
        NaiveBayes model(k);
        model.train(train);
        auto res = benchmark::evaluate(model, test);
        std::cout << std::fixed
                  << "  " << std::setw(10) << std::setprecision(2) << k
                  << std::setw(11) << std::setprecision(4) << res.accuracy * 100.0 << "%"
                  << std::setw(11) << res.macro_f1 * 100.0 << "%"
                  << std::setw(13) << std::setprecision(4) << res.latency_ms << "\n";
    }
    std::cout << "\n";
}

int main() {
    print_banner();

    // ── 1. Load Dataset ──────────────────────────────────────────────
    std::cout << "[ 1 / 5 ]  Loading dataset...\n";
    auto full_data = dataset::make_synthetic_news_dataset();

    // Try to load a user-supplied CSV if provided as file data/custom.csv
    try {
        auto extra = dataset::load_csv("data/custom.csv");
        full_data.insert(full_data.end(), extra.begin(), extra.end());
        std::cout << "           Loaded " << extra.size()
                  << " additional samples from data/custom.csv\n";
    } catch (...) { /* no custom file — that's fine */ }

    auto [train, test] = dataset::train_test_split(full_data, 0.2, 42);
    dataset::print_stats(train, "Train");
    dataset::print_stats(test,  "Test ");

    // ── 2. Train ──────────────────────────────────────────────────────
    std::cout << "\n[ 2 / 5 ]  Training Naive Bayes classifier...\n";
    NaiveBayes model(/*k=*/1.0, /*stemming=*/true, /*rm_stopwords=*/true);
    model.train(train);
    std::cout << "           Vocab size  : " << model.vocab_size()  << " tokens\n";
    std::cout << "           Classes     : " << model.num_classes() << "\n";
    std::cout << "           Train docs  : " << model.total_docs()  << "\n";

    // ── 3. Evaluate ───────────────────────────────────────────────────
    std::cout << "\n[ 3 / 5 ]  Evaluating on test set...\n";
    auto result = benchmark::evaluate(model, test);
    benchmark::print_report(result, "News-Topic Test Set");

    // ── 4. Live prediction demo ───────────────────────────────────────
    std::cout << "[ 4 / 5 ]  Running prediction demos...\n\n";
    demo_predictions(model);
    demo_top_words(model);

    // ── 5. Hyperparameter sweep ───────────────────────────────────────
    std::cout << "[ 5 / 5 ]  Hyperparameter sweep...\n\n";
    demo_hyperparameter_sweep(train, test);

    std::cout << "Done.\n\n";
    return 0;
}
