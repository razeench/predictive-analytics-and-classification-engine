#include "naive_bayes.h"
#include "benchmark.h"
#include "dataset.h"
#include <cassert>
#include <iostream>
#include <cmath>

// ─────────────────────────────────────────────
//  Unit Tests
//  Run with: ./tests
// ─────────────────────────────────────────────

int passed = 0, failed = 0;

#define TEST(name, expr) \
    do { \
        if (expr) { ++passed; std::cout << "  [PASS] " << name << "\n"; } \
        else      { ++failed; std::cout << "  [FAIL] " << name << "\n"; } \
    } while(0)

// ── NLP Utils ────────────────────────────────
void test_nlp() {
    std::cout << "\n── NLP Preprocessing ──\n";

    auto tok = nlp::preprocess("Running runs quickly!", true, false);
    // "running" stems to "runn" or similar — just check count
    TEST("tokenize non-empty",  !tok.empty());

    auto clean = nlp::preprocess("THE QUICK BROWN FOX", false, false);
    for (auto& t : clean) TEST("lowercase", t == nlp::to_lower(t));

    // Stopwords removed
    auto no_stop = nlp::preprocess("the cat sat on the mat", false, true);
    for (auto& t : no_stop)
        TEST("stopword removed", t != "the" && t != "on");

    // Stemming
    std::string w1 = nlp::stem("running");
    std::string w2 = nlp::stem("runner");
    TEST("stem removes -ing", w1 != "running");
    (void)w2;

    // Punctuation stripped
    auto punc = nlp::preprocess("Hello, world! It's great.", false, false);
    for (auto& t : punc)
        TEST("no punctuation", t.find(',') == std::string::npos);
}

// ── Classifier ───────────────────────────────
void test_classifier() {
    std::cout << "\n── Naive Bayes Classifier ──\n";

    std::vector<NaiveBayes::TrainingSample> train = {
        {"buy cheap discount sale offer", "spam"},
        {"buy more products now discount", "spam"},
        {"lowest prices free offer", "spam"},
        {"meet for lunch tomorrow at noon", "ham"},
        {"dinner reservation tonight please", "ham"},
        {"can we reschedule the meeting", "ham"},
        {"project deadline update status report", "ham"},
    };

    NaiveBayes model(1.0);
    model.train(train);

    TEST("vocab > 0",      model.vocab_size() > 0);
    TEST("2 classes",      model.num_classes() == 2);
    TEST("correct doc cnt", model.total_docs() == (int)train.size());

    auto p_spam = model.predict("cheap discount buy offer now");
    TEST("predict spam",   p_spam.label == "spam");
    TEST("confidence 0-1", p_spam.confidence > 0.0 && p_spam.confidence <= 1.0);

    auto p_ham  = model.predict("lunch meeting schedule tomorrow");
    TEST("predict ham",    p_ham.label == "ham");

    // Untrained model throws
    NaiveBayes empty;
    bool threw = false;
    try { empty.predict("hello"); } catch (...) { threw = true; }
    TEST("untrained throws", threw);

    // Batch prediction
    auto batch = model.predict_batch({"cheap sale", "meeting tomorrow"});
    TEST("batch size == 2", batch.size() == 2);
    TEST("batch spam",      batch[0].label == "spam");
    TEST("batch ham",       batch[1].label == "ham");

    // Top words
    auto tw = model.top_words("spam", 3);
    TEST("top_words count", tw.size() <= 3);
    TEST("top_words probs > 0", !tw.empty() && tw[0].second > 0.0);
}

// ── Benchmarking ─────────────────────────────
void test_benchmark() {
    std::cout << "\n── Benchmarking ──\n";

    std::vector<NaiveBayes::TrainingSample> train = {
        {"cat meow purr feline",   "cat"},
        {"cat meow kitten feline", "cat"},
        {"dog bark woof canine",   "dog"},
        {"dog bark puppy canine",  "dog"},
    };
    std::vector<NaiveBayes::TrainingSample> test = {
        {"cat meow feline", "cat"},
        {"dog bark canine", "dog"},
        {"cat kitten",      "cat"},
        {"dog puppy woof",  "dog"},
    };

    NaiveBayes model;
    model.train(train);
    auto res = benchmark::evaluate(model, test);

    TEST("accuracy in [0,1]",   res.accuracy >= 0.0 && res.accuracy <= 1.0);
    TEST("macro_f1 in [0,1]",   res.macro_f1 >= 0.0 && res.macro_f1 <= 1.0);
    TEST("total samples == 4",  res.total_samples == 4);
    TEST("latency > 0",         res.latency_ms > 0.0);
    TEST("per-class cat exists", res.per_class.count("cat") > 0);
    TEST("per-class dog exists", res.per_class.count("dog") > 0);

    // Sanity: perfect on distinguishable vocab
    TEST("perfect accuracy",    res.accuracy == 1.0);
}

// ── Dataset utilities ────────────────────────
void test_dataset() {
    std::cout << "\n── Dataset Utilities ──\n";

    auto ds = dataset::make_synthetic_news_dataset();
    TEST("synthetic size >= 100", ds.size() >= 100);

    auto [train, test] = dataset::train_test_split(ds, 0.2, 42);
    double ratio = static_cast<double>(test.size()) / ds.size();
    TEST("split ratio ~0.2",  ratio > 0.15 && ratio < 0.25);
    TEST("train + test == ds", train.size() + test.size() == ds.size());

    // Same seed → same split
    auto [t1, v1] = dataset::train_test_split(ds, 0.2, 99);
    auto [t2, v2] = dataset::train_test_split(ds, 0.2, 99);
    TEST("deterministic split", t1.size() == t2.size() && v1.size() == v2.size());
}

int main() {
    std::cout << "═══════════════════════════════════════\n";
    std::cout << "  Naive Bayes Classifier — Unit Tests  \n";
    std::cout << "═══════════════════════════════════════\n";

    test_nlp();
    test_classifier();
    test_benchmark();
    test_dataset();

    std::cout << "\n───────────────────────────────────────\n";
    std::cout << "  Results: " << passed << " passed, " << failed << " failed\n";
    std::cout << "───────────────────────────────────────\n\n";

    return failed == 0 ? 0 : 1;
}
