// Included in sampler_t9.cpp. Use its pinned library chain, recorded rows and
// candidate comparison so that the control and the card test share the oracle.
void check_cuda(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

struct Logits {
    int dev;
    float* x = nullptr;
    explicit Logits(int d) : dev(d) {
        check_cuda(cudaSetDevice(dev));
        check_cuda(cudaMalloc(&x, kVocab * sizeof(float)));
    }
    sp::LogitPart put(const float* src, int n) {
        check_cuda(cudaSetDevice(dev));
        check_cuda(cudaMemcpy(x, src, n * sizeof(float), cudaMemcpyHostToDevice));
        return {x, n, dev};
    }
    ~Logits() { cudaSetDevice(dev); cudaFree(x); }
};

void filter_cases(const Ref& ref, const std::vector<std::vector<float>>& data) {
    Logits a(0), b(1);
    sp::CardFilter f;
    std::vector<sp::TokenData> cur;
    auto run = [&](sp::Settings s, int tail, const std::vector<std::vector<float>>& input) {
        sp::Chain host(s), card(s);
        Ref::Sampler* oracle = ref.chain(s);
        Ref::Sampler* before_draw = ref.chain(s, false);
        expect(f.begin(s), "eligible unsorted min_p");
        for (auto& row : input) {
            const int n = kVocab - tail;
            const auto one = a.put(row.data(), n);
            const auto two = tail ? b.put(row.data() + n, tail) : sp::LogitPart{};
            const bool ok = f.collect(one, two);
            const auto expected = host.filter(row.data(), kVocab);
            expect(same_candidates(expected, ref.run(before_draw, row.data(), cur)), "host candidates vs pinned reference");
            expect(ok == !expected.sorted, "only the min_keep fallback needs sorting");
            auto got = f.take();
            expect(!f.take().size, "a row cannot be consumed twice");
            if (ok) {
                auto copy = std::vector<sp::TokenData>(got.data, got.data + got.size);
                sp::Candidates test{copy.data(), copy.size(), -1, false};
                sp::detail::temp(&test, s.temperature);
                expect(same_candidates(test, expected), "all surviving IDs and logit bits in order");
                ++filters_compared;
            } else {
                expect(!got.size, "fallback leaves no candidates");
            }
            int device = -1;
            check_cuda(cudaGetDevice(&device));
            expect(device == (tail ? 1 : 0), "restore the current device");
            const int picked = ok ? card.select_survivors(got) : card.select(row.data(), kVocab);
            const int control = host.select(row.data(), kVocab);
            auto other = ref.run(oracle, row.data(), cur);
            expect(picked == control && same_selection(picked, other), "draw, host and reference " + describe(s));
            ++selections_compared;
        }
        ref.free_(before_draw);
        ref.free_(oracle);
    };

    sp::Settings maker;
    maker.seed = 42;
    maker.temperature = 1.f;
    maker.min_p = 0.005f;
    run(maker, 0, data);
    run(maker, 62976, data);
    for (int tail : {1, 50176, 62976, 75776, 91648, kVocab - 1}) {
        const int boundary = kVocab - tail;
        const float cut = 3.f + logf(maker.min_p);
        std::vector<float> edge(kVocab, -100.f);
        edge[boundary - 1] = edge[boundary] = 3.f;
        for (int i = 0; i < 100; ++i) {
            int j = (boundary + 2 + i * 31) % kVocab;
            edge[j] = i & 1 ? cut : std::nextafter(cut, -INFINITY);
        }
        auto right = edge, left = edge;
        right[boundary] = 5.f;
        left[boundary - 1] = 5.f;
        auto flat = std::vector<float>(kVocab, -0.f);
        flat[boundary] = 0.f;
        auto s = maker;
        run(s, tail, {edge, right, left, flat, edge});
        s.min_keep = 65;
        run(s, tail, {edge, right, flat});
        s.min_keep = 0;
        s.temperature = 0;
        run(s, tail, {edge, left, right});
        s.temperature = .7f;
        s.min_p = 1.f;
        run(s, tail, {edge, flat});
    }
    sp::Settings other = maker;
    other.top_p = .95f;
    expect(!f.begin(other), "top_p precedes min_p");
    other = maker;
    other.top_k = 1;
    expect(!f.begin(other), "top_k precedes min_p");
    other = maker;
    other.min_p = 0.f;
    expect(!f.begin(other), "min_p off");
    auto bad = data.front();
    f.begin(maker);
    bad.back() = NAN;
    auto first = a.put(bad.data(), kVocab - 1);
    auto last = b.put(&bad.back(), 1);
    expect(!f.collect(first, last) && !f.take().size, "nonfinite on the second card");
    // Discard a speculative row, then commit a prefix and retry on the same RNG.
    sp::Chain clean(maker), retry(maker);
    for (size_t i = 0; i < 16; ++i) {
        auto row = a.put(data[i % data.size()].data(), kVocab);
        expect(f.collect(row), "pending row");
        f.begin(maker);
        expect(!f.take().size, "cancel clears pending survivors");
        const auto saved = retry;
        expect(f.collect(row), "proposal");
        const int proposal = retry.select_survivors(f.take());
        retry = saved;
        expect(f.collect(row), "retry");
        int token = retry.select_survivors(f.take());
        expect(token == proposal && token == clean.select(data[i % data.size()].data(), kVocab), "RNG after rollback");
    }
    expect(f.rows() > data.size() && filters_compared && selections_compared, "no card comparisons");
    std::printf("T9 card: %ld candidate rows, %ld draws, %llu collections\n", filters_compared, selections_compared,
                (unsigned long long)f.rows());
}
