#include "placement.hpp"
#include "model.hpp"
#include "cpu_experts.hpp"
#include "cuda_experts.cuh"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace strata::comet {
namespace {

constexpr int layers = 89, experts = 256, selected = 22, width = 1024, host = 2;
constexpr size_t mib = 1024 * 1024;
using Byte = unsigned char;

void check(cudaError_t result, const char* action) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("Comet placement ") + action + ": " + cudaGetErrorString(result));
}

struct Restore {
    bool active = true;
    void finish() {
        check(cudaSetDevice(0), "restore primary device");
        active = false;
    }
    ~Restore() { if (active) cudaSetDevice(0); }
};

struct Candidate {
    int layer, id;
    size_t bytes;
    uint64_t hits;
};

size_t expert_bytes(const Block& b) {
    return (b.up.bytes + b.down.bytes) / experts;
}

std::vector<Candidate> priorities(const Model& model, const std::string& profile) {
    std::vector<uint64_t> hits(layers * experts);
    if (!profile.empty()) {
        std::ifstream input(profile);
        if (!input) throw std::runtime_error("cannot open Comet profile " + profile);
        std::string line;
        size_t number = 0, records = 0;
        while (std::getline(input, line)) {
            ++number;
            std::istringstream row(line);
            row >> std::ws;
            if (row.eof() || row.peek() == '#') continue;
            auto invalid = [&]() {
                return std::runtime_error("invalid Comet profile " + profile + " line " + std::to_string(number));
            };
            int layer;
            if (!(row >> layer) || layer < 0 || layer >= layers || !model.blocks[layer].up.host)
                throw invalid();
            bool seen[experts]{};
            for (int i = 0; i < selected; ++i) {
                int id;
                if (!(row >> id) || id < 0 || id >= experts || seen[id]) throw invalid();
                seen[id] = true;
                ++hits[layer*experts + id];
            }
            row >> std::ws;
            if (!row.eof()) throw invalid();
            ++records;
        }
        if (input.bad() || !records) throw std::runtime_error("unreadable or empty Comet profile " + profile);
    }

    // Stable ties cycle through layers before moving to the next expert ID.
    std::vector<Candidate> order;
    for (int id = 0; id < experts; ++id) {
        for (int layer = 0; layer < layers; ++layer) {
            const auto& b = model.blocks[layer];
            if (b.up.host) order.push_back({layer, id, expert_bytes(b), hits[layer*experts + id]});
        }
    }
    if (!profile.empty())
        std::stable_sort(order.begin(), order.end(), [](const Candidate& a, const Candidate& b) {
            return double(a.hits) / a.bytes > double(b.hits) / b.bytes;
        });
    return order;
}

struct Input {
    float latent[width];
    int ids[selected];
};

struct Buffers {
    Input input;
    float output[selected * width];
};

struct Tables {
    const void* up[layers][experts];
    const void* down[layers][experts];
};

struct Workspace {
    Tables tables;
    Buffers io;
    expert_detail::Scratch scratch;
};

struct Batch {
    int count = 0;
    int ids[selected], ranks[selected];
    void add(int id, int rank) {
        ids[count] = id;
        ranks[count++] = rank;
    }
    void scatter(const float* rows, float* outputs) const {
        for (int i = 0; i < count; ++i)
            std::memcpy(outputs + width*ranks[i], rows + width*i, width*sizeof(float));
    }
};

// Own resources before the first fallible allocation. If construction of
// the second device fails the first device's allocations are released too.
struct Card {
    int index = -1;
    cudaStream_t stream = nullptr;
    Byte* arena = nullptr;
    Workspace* work = nullptr;
    Buffers* pinned = nullptr;

    ~Card() {
        if (index < 0) return;
        Restore restore;
        cudaSetDevice(index);
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (arena) cudaFree(arena);
        if (work) cudaFree(work);
        if (pinned) cudaFreeHost(pinned);
    }

    void allocate(int device, size_t bytes) {
        check(cudaSetDevice(device), "select device");
        index = device;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        size_t available, total;
        check(cudaMemGetInfo(&available, &total), "query memory");
        constexpr size_t reserve = 128*mib;
        if (bytes + sizeof(Workspace) + reserve > available)
            throw std::runtime_error("Comet GPU " + std::to_string(index) + " needs " +
                std::to_string(bytes + sizeof(Workspace) + reserve) +
                " free bytes including 128 MiB reserve, available " + std::to_string(available));
        check(cudaMalloc(&arena, bytes), "allocate resident weights");
        check(cudaMalloc(&work, sizeof(Workspace)), "allocate workspace");
        check(cudaHostAlloc(&pinned, sizeof(Buffers), cudaHostAllocDefault), "allocate staging");
    }

    void start(int block, int type, const float* latent, const Batch& batch) {
        check(cudaSetDevice(index), "select worker");
        std::memcpy(pinned->input.latent, latent, width*sizeof(float));
        std::memcpy(pinned->input.ids, batch.ids, batch.count*sizeof(int));
        auto& io = work->io;
        check(cudaMemcpyAsync(&io.input, &pinned->input, sizeof(Input), cudaMemcpyHostToDevice, stream),
              "upload activations");
        gpu_experts(work->tables.up[block], work->tables.down[block], type,
                    io.input.latent, io.input.ids, batch.count, io.output, &work->scratch, stream);
        check(cudaGetLastError(), "launch experts");
        check(cudaMemcpyAsync(pinned->output, io.output, batch.count*width*sizeof(float),
                              cudaMemcpyDeviceToHost, stream), "return expert rows");
    }

    void finish(const Batch& batch, float* outputs) {
        check(cudaSetDevice(index), "select worker");
        check(cudaStreamSynchronize(stream), "wait for experts");
        batch.scatter(pinned->output, outputs);
    }
};

} // namespace

struct Placement::Impl {
    Model& model;
    PlacementStats stats;
    Byte owner[layers][experts]{};
    Card cards[2];
    float cpu_rows[selected * width];

    Impl(Model& model_, int cache_mib, int peer_mib, const std::string& profile) : model(model_) {
        Restore restore;
        if (cache_mib < 0 || peer_mib < 0) throw std::invalid_argument("negative Comet cache budget");
        size_t left[] = {size_t(cache_mib)*mib, size_t(peer_mib)*mib};
        for (const auto& c : priorities(model, profile)) {
            const int where = c.bytes <= left[0] ? 0 : c.bytes <= left[1] ? 1 : host;
            if (where != host) left[where] -= c.bytes;
            owner[c.layer][c.id] = Byte(where);
            ++stats.resident[where];
            stats.resident_bytes[where] += c.bytes;
        }

        // Allocate on both cards before touching any expert pages. Upload
        // in file order within each matrix to keep host access sequential.
        for (int d = 0; d < host; ++d)
            if (stats.resident[d]) cards[d].allocate(d, stats.resident_bytes[d]);
        for (int d = 0; d < host; ++d) {
            if (!stats.resident[d]) continue;
            auto& card = cards[d];
            check(cudaSetDevice(d), "select upload device");
            auto tables = std::make_unique<Tables>();
            size_t offset = 0;
            for (int layer = 0; layer < layers; ++layer) {
                const auto& b = model.blocks[layer];
                if (!b.up.host) continue;
                auto upload = [&](const Weight& w, const void** table) {
                    const size_t size = w.bytes / experts;
                    for (int id = 0; id < experts; ++id) {
                        if (owner[layer][id] != d) continue;
                        const void* src = static_cast<const Byte*>(w.host) + id*size;
                        table[id] = card.arena + offset;
                        check(cudaMemcpy(card.arena + offset, src, size, cudaMemcpyHostToDevice),
                              "upload resident weights");
                        offset += size;
                    }
                };
                upload(b.up, tables->up[layer]);
                upload(b.down, tables->down[layer]);
            }
            if (offset != stats.resident_bytes[d]) throw std::logic_error("Comet cache size mismatch");
            check(cudaMemcpy(&card.work->tables, tables.get(), sizeof(Tables), cudaMemcpyHostToDevice),
                  "upload expert addresses");
            // Pageable host copies can return after staging. Join the default
            // stream before any worker uses its independent nonblocking stream.
            check(cudaStreamSynchronize(nullptr), "complete weight uploads");
        }
        restore.finish();
    }

    void run(int block, const float* latent, const int* ids, float* outputs) {
        Restore restore;
        if (block < 0 || block >= layers || !model.blocks[block].up.host || !latent || !ids || !outputs)
            throw std::invalid_argument("invalid Comet placement input");
        const auto& b = model.blocks[block];
        Batch batches[3];
        for (int i = 0; i < selected; ++i) {
            const int id = ids[i];
            if (id < 0 || id >= experts) throw std::out_of_range("invalid Comet expert id");
            batches[owner[block][id]].add(id, i);
        }
        const auto& cpu = batches[host];
        try {
            for (int d = 0; d < host; ++d)
                if (batches[d].count) cards[d].start(block, b.down.type, latent, batches[d]);
            if (cpu.count) {
                cpu_experts(b.up.host, b.down.host, b.down.type, latent, cpu.ids, cpu.count,
                            cpu.count == selected ? outputs : cpu_rows);
                if (cpu.count != selected) cpu.scatter(cpu_rows, outputs);
            }
            for (int d = 0; d < host; ++d)
                if (batches[d].count) cards[d].finish(batches[d], outputs);
            restore.finish();
        } catch (...) {
            // Do not let a retry overwrite staging still used by either stream.
            for (auto& card : cards)
                if (card.stream && cudaSetDevice(card.index) == cudaSuccess)
                    cudaStreamSynchronize(card.stream);
            throw;
        }
        ++stats.calls;
        for (int i = 0; i <= host; ++i) {
            stats.picks[i] += batches[i].count;
            stats.bytes[i] += batches[i].count * expert_bytes(b);
        }
    }
};

Placement::Placement(Model& model, int cache_mib, int peer_mib, const std::string& profile)
    : impl_(std::make_unique<Impl>(model, cache_mib, peer_mib, profile)) {}
Placement::~Placement() = default;
const PlacementStats& Placement::stats() const noexcept { return impl_->stats; }
void Placement::run(int block, const float* latent, const int* ids, float* outputs) {
    impl_->run(block, latent, ids, outputs);
}

} // namespace strata::comet
