#ifndef DATASET_H
#define DATASET_H

#include "naive_bayes.h"
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <random>
#include <algorithm>
#include <iostream>

// ─────────────────────────────────────────────
//  Dataset Utilities
//  CSV loading, train/test splitting,
//  and a built-in synthetic dataset for demo
// ─────────────────────────────────────────────

namespace dataset {

using Sample  = NaiveBayes::TrainingSample;
using Dataset = std::vector<Sample>;

// Load CSV with header: label,text  (or text,label — auto-detected)
// Supports quoted fields.
Dataset load_csv(const std::string& path,
                 int text_col  = 1,
                 int label_col = 0,
                 bool has_header = true) {
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Cannot open: " + path);

    Dataset samples;
    std::string line;
    if (has_header) std::getline(file, line); // skip header

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::vector<std::string> fields;
        std::string field;
        bool in_quotes = false;
        for (char c : line) {
            if (c == '"')        { in_quotes = !in_quotes; }
            else if (c == ',' && !in_quotes) { fields.push_back(field); field.clear(); }
            else                 { field += c; }
        }
        fields.push_back(field);

        int ncols = static_cast<int>(fields.size());
        if (text_col >= ncols || label_col >= ncols) continue;
        samples.push_back({fields[text_col], fields[label_col]});
    }
    return samples;
}

// Shuffle and split into train / test sets
std::pair<Dataset,Dataset> train_test_split(
    Dataset data, double test_ratio = 0.2, unsigned seed = 42)
{
    std::mt19937 rng(seed);
    std::shuffle(data.begin(), data.end(), rng);
    size_t test_n = static_cast<size_t>(data.size() * test_ratio);
    Dataset test(data.begin(), data.begin() + test_n);
    Dataset train(data.begin() + test_n, data.end());
    return {train, test};
}

// ── Built-in Synthetic News-Topic Dataset ────
// 5 categories, 120 samples — realistic enough to demo the full pipeline.
Dataset make_synthetic_news_dataset() {
    // Each entry: {text, label}
    // Categories: politics, sports, technology, health, entertainment
    return {
        // ── POLITICS ─────────────────────────────────────────────────────
        {"The senator proposed new legislation to address climate change and carbon emissions", "politics"},
        {"Congress passed the bipartisan infrastructure bill after weeks of debate", "politics"},
        {"The president signed an executive order expanding healthcare access", "politics"},
        {"Political analysts predict a tight race in the upcoming midterm elections", "politics"},
        {"The governor announced tax reform policies targeting middle-class families", "politics"},
        {"Diplomatic negotiations between the two nations resumed in Geneva", "politics"},
        {"Lawmakers debated immigration reform for hours before adjourning", "politics"},
        {"The prime minister faced a vote of no confidence in parliament", "politics"},
        {"Election officials reported record voter turnout in the primary", "politics"},
        {"The opposition party criticized the administration budget proposal", "politics"},
        {"Foreign policy experts weighed in on the new trade agreement", "politics"},
        {"Senate hearings on judicial nominations began this week", "politics"},
        {"The mayor announced new public safety initiatives for the city", "politics"},
        {"Campaign finance laws are being challenged in federal court", "politics"},
        {"International sanctions were imposed on the regime", "politics"},
        {"The White House press secretary briefed reporters on the summit", "politics"},
        {"Legislation to expand voting rights passed the lower chamber", "politics"},
        {"The cabinet secretary resigned amid ethics investigation", "politics"},
        {"Both parties clashed over the debt ceiling negotiation deadline", "politics"},
        {"UN security council voted on a resolution condemning the attacks", "politics"},
        {"The referendum on independence drew massive turnout across the region", "politics"},
        {"Congressional budget office released its annual deficit projections", "politics"},
        {"The government announced a new foreign aid package for allies", "politics"},
        {"The supreme court agreed to hear the landmark civil rights case", "politics"},

        // ── SPORTS ───────────────────────────────────────────────────────
        {"The basketball team won the championship game in overtime", "sports"},
        {"The quarterback threw three touchdowns in the victory", "sports"},
        {"The soccer club signed a new striker for a record transfer fee", "sports"},
        {"Sprinters broke world records at the international track meet", "sports"},
        {"The tennis star reached the final after a grueling five-set match", "sports"},
        {"The baseball pitcher threw a no-hitter in last night's game", "sports"},
        {"The cycling team dominated the mountain stage of the tour", "sports"},
        {"Swimmers at the Olympic trials set national records in the 100m freestyle", "sports"},
        {"The football coach announced he would retire at the end of the season", "sports"},
        {"The team's leading scorer was sidelined with a knee injury", "sports"},
        {"The golf tournament was won by two shots at under par", "sports"},
        {"The boxing champion defended his title in a unanimous decision", "sports"},
        {"Rookie of the year candidates are being evaluated after strong performances", "sports"},
        {"The league announced expansion franchises in two new cities", "sports"},
        {"The marathon runner set a course record in brutal heat", "sports"},
        {"The team traded three players and a draft pick for a veteran center", "sports"},
        {"Penalty shootout drama decided the World Cup quarterfinal", "sports"},
        {"The wrestler captured gold after pinning the defending champion", "sports"},
        {"Fans packed the stadium for the rivalry game despite heavy rain", "sports"},
        {"The game ended in a tie after neither team scored in extra time", "sports"},
        {"The swimmer won back to back gold medals in butterfly events", "sports"},
        {"The coach was fired following the team's worst season in a decade", "sports"},
        {"The player signed a five year extension worth one hundred million dollars", "sports"},
        {"The Formula One driver clinched the constructor championship this weekend", "sports"},

        // ── TECHNOLOGY ───────────────────────────────────────────────────
        {"The tech giant unveiled its latest smartphone with AI-powered camera features", "technology"},
        {"Researchers developed a neural network that outperforms humans on the benchmark", "technology"},
        {"The startup raised two hundred million dollars in a series C funding round", "technology"},
        {"Quantum computing researchers achieved a new milestone in error correction", "technology"},
        {"The social media platform introduced new privacy controls for user data", "technology"},
        {"Self-driving vehicles completed a thousand mile test drive without incident", "technology"},
        {"The open source project released version 3.0 with major performance improvements", "technology"},
        {"Cybersecurity researchers discovered a critical vulnerability in the software library", "technology"},
        {"The cloud provider announced a new data center region in Asia Pacific", "technology"},
        {"Artificial intelligence tools are transforming how software developers write code", "technology"},
        {"The chipmaker announced its next generation processor built on a smaller node", "technology"},
        {"Renewable energy startup uses machine learning to optimize grid management", "technology"},
        {"The robotics company demonstrated a humanoid robot performing household tasks", "technology"},
        {"Augmented reality glasses are being tested for industrial maintenance applications", "technology"},
        {"The programming language gained popularity among data scientists and engineers", "technology"},
        {"A new compression algorithm reduces video streaming bandwidth requirements", "technology"},
        {"The satellite network now provides broadband internet to remote regions", "technology"},
        {"Blockchain technology is being adopted for supply chain verification", "technology"},
        {"The browser update includes stronger protection against tracking cookies", "technology"},
        {"Researchers unveiled a battery that charges in under ten minutes", "technology"},
        {"Large language models are being deployed in customer service applications", "technology"},
        {"The company open sourced its deep learning framework to the community", "technology"},
        {"Wearable sensors can now detect irregular heart rhythms continuously", "technology"},
        {"The data center now runs entirely on renewable energy sources", "technology"},

        // ── HEALTH ───────────────────────────────────────────────────────
        {"Clinical trials showed the vaccine to be highly effective against the virus", "health"},
        {"Researchers identified a new genetic marker linked to elevated cancer risk", "health"},
        {"The hospital system launched a telehealth platform for rural patients", "health"},
        {"A new surgical technique reduces recovery time for knee replacements", "health"},
        {"Mental health services are in high demand following the pandemic", "health"},
        {"The FDA approved a new treatment for drug-resistant infections", "health"},
        {"Nutritionists recommend reducing processed food intake to lower heart disease risk", "health"},
        {"The study found a strong correlation between sleep duration and cognitive decline", "health"},
        {"Doctors are warning about the rise of antibiotic-resistant bacteria", "health"},
        {"A new blood test can detect Alzheimer's disease years before symptoms appear", "health"},
        {"Exercise three times a week significantly lowers blood pressure in adults", "health"},
        {"The outbreak of food-borne illness has been traced to a processing facility", "health"},
        {"Childhood vaccination rates have improved following public education campaigns", "health"},
        {"The drug successfully reduced tumor size in early phase clinical trials", "health"},
        {"Mental wellness apps see record downloads as awareness campaigns increase", "health"},
        {"Researchers found that the Mediterranean diet lowers risk of stroke", "health"},
        {"The hospital reported a breakthrough in organ transplant rejection prevention", "health"},
        {"Long COVID symptoms persist in a significant portion of recovered patients", "health"},
        {"The WHO released updated guidelines on antibiotic prescribing practices", "health"},
        {"Gene therapy trials show promise for treating rare inherited disorders", "health"},
        {"Air quality improvements led to measurable reduction in asthma hospitalizations", "health"},
        {"Wearables are being used to monitor glucose levels in diabetic patients", "health"},
        {"The study linked high sugar consumption to increased depression risk", "health"},
        {"Nurses and physicians are calling for better mental health support resources", "health"},

        // ── ENTERTAINMENT ────────────────────────────────────────────────
        {"The film won three Academy Awards including best picture and director", "entertainment"},
        {"The streaming service released all episodes of the new drama series overnight", "entertainment"},
        {"The pop star announced a world tour starting in the spring", "entertainment"},
        {"The video game sold ten million copies in its opening weekend", "entertainment"},
        {"Critics praised the debut novel for its vivid characters and prose style", "entertainment"},
        {"The animated movie delighted audiences of all ages with its humor", "entertainment"},
        {"The television ratings broke records for the season finale broadcast", "entertainment"},
        {"The band reunited for a limited run of sold-out concerts", "entertainment"},
        {"The comedian's new special on the streaming platform is getting rave reviews", "entertainment"},
        {"The music album debuted at number one in thirty countries simultaneously", "entertainment"},
        {"The actress received her fourth nomination for the prestigious drama award", "entertainment"},
        {"The graphic novel adaptation was praised for staying true to the source material", "entertainment"},
        {"The podcast became the most downloaded show in the history of the platform", "entertainment"},
        {"The director's latest thriller kept audiences on the edge of their seats", "entertainment"},
        {"The play received a standing ovation on its opening night in the theater", "entertainment"},
        {"The reality show format was revived with a new cast and modern twists", "entertainment"},
        {"The rock band released a surprise album with no prior announcement", "entertainment"},
        {"The video essay on film history went viral with millions of views", "entertainment"},
        {"The dance competition finale drew the largest audience of the season", "entertainment"},
        {"The sequel surpassed the original film in both box office and critical reception", "entertainment"},
        {"The celebrity chef opened a new restaurant in the city to long queues", "entertainment"},
        {"The children's book series is being adapted into an animated television show", "entertainment"},
        {"The museum exhibit on ancient civilizations attracted record visitor numbers", "entertainment"},
        {"The rapper collaborated with an orchestra for an unexpected genre-blending album", "entertainment"},
    };
}

// Print dataset stats
void print_stats(const Dataset& ds, const std::string& name = "Dataset") {
    std::unordered_map<std::string,int> counts;
    for (const auto& s : ds) ++counts[s.label];
    std::cout << "\n[" << name << "] " << ds.size() << " samples\n";
    std::vector<std::string> labels;
    for (auto& [l,_] : counts) labels.push_back(l);
    std::sort(labels.begin(), labels.end());
    for (auto& l : labels)
        std::cout << "  " << std::setw(16) << std::left << l << counts[l] << "\n";
}

} // namespace dataset

#endif // DATASET_H
