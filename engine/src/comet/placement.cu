#include "placement.hpp"
#include "model.hpp"
#include "cpu_experts.hpp"
#include "cuda_experts.cuh"
#include "prompt_experts.cuh"
#include <type_traits>
#include <chrono>
#include <cstdio>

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
    // Each hit saves the matrix size in host reads and costs that same
    // size in device memory. Rank by expected saved bytes per byte.
    if (!profile.empty())
        std::stable_sort(order.begin(), order.end(), [](const Candidate& a, const Candidate& b) {
            return a.hits > b.hits;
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

struct PackedInput {
    int ids[max_expert_tokens * selected];
    float latent[max_expert_tokens * width];
};

struct PackedIO {
    PackedInput input;
    float output[max_expert_tokens * selected * width];
};

struct PackedWork {
    PackedIO io;
    expert_detail::Scratch scratch[max_expert_tokens];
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
    PackedWork* packed = nullptr;
    PackedIO* staging = nullptr;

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
        if (packed) cudaFree(packed);
        if (staging) cudaFreeHost(staging);
    }

    void allocate(int device, size_t bytes, bool batch) {
        check(cudaSetDevice(device), "select device");
        index = device;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        size_t available, total;
        check(cudaMemGetInfo(&available, &total), "query memory");
        constexpr size_t reserve = 128*mib;
        const size_t required = bytes + sizeof(Workspace) + reserve + (batch ? sizeof(PackedWork) : 0);
        if (required > available)
            throw std::runtime_error("Comet GPU " + std::to_string(index) + " needs " +
                std::to_string(required) +
                " free bytes including 128 MiB reserve, available " + std::to_string(available));
        check(cudaMalloc(&arena, bytes), "allocate resident weights");
        check(cudaMalloc(&work, sizeof(Workspace)), "allocate workspace");
        check(cudaHostAlloc(&pinned, max_expert_tokens*sizeof(Buffers), cudaHostAllocDefault), "allocate staging");
        if (batch) {
            check(cudaMalloc(&packed, sizeof(PackedWork)), "allocate packed experts");
            check(cudaHostAlloc(&staging, sizeof(PackedIO), cudaHostAllocDefault), "allocate packed staging");
        }
    }

    void start_tile(int block, int type, const float* latent, const Batch* batches, int tokens) {
        auto& input = staging->input;
        int count = 0;
        for (int t = 0; t < tokens; ++t)
            for (int i = 0; i < batches[t].count; ++i)
                input.ids[count++] = ((t*selected+i) << 8) | batches[t].ids[i];
        std::memcpy(input.latent, latent, tokens*width*sizeof(float));
        auto& io = packed->io;
        check(cudaMemcpyAsync(&io.input, &input, offsetof(PackedInput,latent)+tokens*width*sizeof(float),
                              cudaMemcpyHostToDevice, stream), "upload packed activations");
        expert_detail::packed_launch(work->tables.up[block], work->tables.down[block], type,
                                     io.input.latent, io.input.ids, tokens, count, io.output, packed->scratch, stream);
        check(cudaGetLastError(), "launch packed experts");
        check(cudaMemcpyAsync(staging->output, io.output, count*width*sizeof(float),
                              cudaMemcpyDeviceToHost, stream), "return packed expert rows");
    }

    void start(int block, int type, const float* latent, const Batch& batch, int token) {
        // Device buffers are reused in stream order. Separate pinned slots
        // keep all host inputs and outputs alive until the single final join.
        auto& slot = pinned[token];
        std::memcpy(slot.input.latent, latent, width*sizeof(float));
        std::memcpy(slot.input.ids, batch.ids, batch.count*sizeof(int));
        auto& io = work->io;
        check(cudaMemcpyAsync(&io.input, &slot.input, sizeof(Input), cudaMemcpyHostToDevice, stream),
              "upload activations");
        gpu_experts(work->tables.up[block], work->tables.down[block], type,
                    io.input.latent, io.input.ids, batch.count, io.output, &work->scratch, stream);
        check(cudaGetLastError(), "launch experts");
        check(cudaMemcpyAsync(slot.output, io.output, batch.count*width*sizeof(float),
                              cudaMemcpyDeviceToHost, stream), "return expert rows");
    }

    void finish(const Batch* batches, int tokens, float* outputs) {
        check(cudaSetDevice(index), "select worker");
        check(cudaStreamSynchronize(stream), "wait for experts");
        int offset = 0;
        for (int t = 0; t < tokens; ++t) {
            const float* rows = packed && tokens > 1 ? staging->output + offset : pinned[t].output;
            batches[t].scatter(rows, outputs + t*selected*width);
            offset += batches[t].count*width;
        }
    }
};

// Group token/rank pairs by expert. Entries of the same expert stay
// adjacent so consecutive blocks can reuse packed rows from L2. Each
// upload stream owns its own weight slots, reused strictly in stream order.
template<class Job>
struct PromptWork {
    using Scratch = expert_detail::Scratch;
    static constexpr int chunk = 16;
    static constexpr size_t max_body = 988*mib/experts;
    struct Stage {
        cudaStream_t stream = nullptr;
        cudaEvent_t copied = nullptr;
        Byte* pinned = nullptr;
        Byte* weights = nullptr;
        ~Stage() {
            if (stream) {
                cudaStreamSynchronize(stream);
                cudaStreamDestroy(stream);
            }
            if (copied) cudaEventDestroy(copied);
            if (pinned) cudaFreeHost(pinned);
            if (weights) cudaFree(weights);
        }
    };
    struct Times {
        cudaEvent_t start=nullptr, copied=nullptr, done=nullptr;
        void init() {
            check(cudaEventCreate(&start),"time copy start");
            check(cudaEventCreate(&copied),"time copy end");
            check(cudaEventCreate(&done),"time compute end");
        }
        void collect(PlacementStats& stats) const {
            float ms=0;
            check(cudaEventElapsedTime(&ms,start,copied),"time staged copy");
            stats.stage_copy_ms+=ms;
            check(cudaEventElapsedTime(&ms,copied,done),"time staged compute");
            stats.stage_compute_ms+=ms;
        }
        ~Times() {
            if (start) cudaEventDestroy(start);
            if (copied) cudaEventDestroy(copied);
            if (done) cudaEventDestroy(done);
        }
    };
    Stage stages[2];
    std::unique_ptr<Times[]> times;
    cudaEvent_t ready = nullptr;
    Job* jobs = nullptr;
    Scratch* work = nullptr;
    bool owns_work = false;
    std::vector<Job> plan;
    int capacity = 0;

    void allocate(int n,bool timing,float* shared) {
        if (n < 1 || n > 2048) throw std::invalid_argument("invalid Comet prefill capacity");
        capacity = n;
        if (timing) {
            times=std::make_unique<Times[]>(experts/chunk);
            for (int i=0;i<experts/chunk;i++) times[i].init();
        }
        plan.reserve(n * selected);
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "create prompt event");
        check(cudaMalloc(&jobs, n*selected*sizeof(Job)), "allocate prompt assignments");
        static_assert(sizeof(Scratch) <= (10240+8192)*sizeof(float));
        if (shared) work = reinterpret_cast<Scratch*>(shared);
        else {
            check(cudaMalloc(&work, n*sizeof(Scratch)), "allocate prompt scratch");
            owns_work = true;
        }
        for (auto& stage : stages) {
            check(cudaStreamCreateWithFlags(&stage.stream, cudaStreamNonBlocking), "create prompt stream");
            check(cudaMalloc(&stage.weights, chunk*max_body), "allocate prompt staging");
            check(cudaEventCreateWithFlags(&stage.copied, cudaEventDisableTiming), "create upload event");
            check(cudaHostAlloc(&stage.pinned, chunk*max_body, cudaHostAllocWriteCombined),
                  "allocate prompt DMA buffer");
        }
    }
    void drain() noexcept {
        for (auto& stage : stages) if (stage.stream) cudaStreamSynchronize(stage.stream);
    }
    ~PromptWork() {
        drain();
        if (ready) cudaEventDestroy(ready);
        if (jobs) cudaFree(jobs);
        if (owns_work) cudaFree(work);
    }
    void launch(int type, int first, int last, float* output, cudaStream_t stream) {
        if (last == first) return;
        namespace ed = expert_detail;
        if constexpr (std::is_same_v<Job,ed::TensorJob>) {
            ed::tc::launch(type,jobs+first,last-first,work,output,stream);
        } else {
            const dim3 up(ed::blocks,last-first), down(width/16,last-first);
            ed::up_kernel<true><<<up,256,0,stream>>>(nullptr,nullptr,work,jobs+first);
            if (type == 6)
                ed::down_kernel<true,true><<<down,128,0,stream>>>(nullptr,nullptr,work,output,jobs+first);
            else
                ed::down_kernel<false,true><<<down,128,0,stream>>>(nullptr,nullptr,work,output,jobs+first);
        }
        check(cudaGetLastError(), "launch prompt experts");
    }

    void run(const Block& b, int layer, int n, const float* latent, int stride, const int* ids,
             float* output, const Byte* owner, const Byte* slot, const Tables& tables, PlacementStats& stats,
             const Byte* layer_weights) {
        if (n < 1 || n > capacity || stride < width || !ids || !latent || !output)
            throw std::invalid_argument("invalid prompt expert batch");
        std::array<std::vector<int>,experts> slots;
        for (int i=0; i<n*selected; ++i) {
            if (ids[i]<0 || ids[i]>=experts) throw std::out_of_range("invalid prompt expert id");
            slots[ids[i]].push_back(i);
        }
        const size_t up = b.up.bytes / experts, down = b.down.bytes / experts;
        if (up+down > max_body) throw std::logic_error("oversize prompt expert");
        plan.clear();
        std::vector<int> missing;
        auto group=[&](int id,const Byte* a,const Byte* b) {
            const auto& picks=slots[id];
            for (size_t j=0;j<picks.size();j+=Job::batch) {
                Job job{a,b,{}};
                for (int k=0;k<Job::batch;k++)
                    job.slots[k]=j+k<picks.size() ? picks[j+k] : -1;
                plan.push_back(job);
            }
        };
        for (int id=0; id<experts; ++id) {
            if (slots[id].empty()) continue;
            if (layer_weights) group(id,layer_weights+id*up,layer_weights+b.up.bytes+id*down);
            else if (owner[id]) missing.push_back(id);
            else group(id,static_cast<const Byte*>(tables.up[layer][slot[id]]),
                       static_cast<const Byte*>(tables.down[layer][slot[id]]));
        }
        int first = int(plan.size());
        for (size_t j=0; j<missing.size(); ++j) {
            const auto* p = stages[j/chunk%2].weights + (j%chunk)*(up+down);
            group(missing[j],p,p+up);
        }
        // The default stream has completed the router. Both independent
        // staging streams must see the same quantized activation and job list.
        expert_detail::quantize_input<<<dim3(4,n),32>>>(latent,work,stride);
        check(cudaMemcpyAsync(jobs,plan.data(),plan.size()*sizeof(Job),cudaMemcpyHostToDevice),
              "upload prompt assignments");
        check(cudaEventRecord(ready), "record prompt inputs");
        launch(b.down.type,0,first,output,nullptr);
        try {
            for (size_t j=0; j<missing.size(); j+=chunk) {
                auto& stage = stages[j/chunk%2];
                if (j<2*chunk) check(cudaStreamWaitEvent(stage.stream,ready), "wait for prompt inputs");
                const size_t end = std::min(j+chunk,missing.size());
                int last = first;
                for (size_t k=j; k<end; ++k)
                    last += (int(slots[missing[k]].size())+Job::batch-1)/Job::batch;
                // Refill the host buffer while its previous device copy is
                // in use. Stream ordering protects the device buffer.
                using Clock=std::chrono::steady_clock;
                const auto before=times ? Clock::now() : Clock::time_point{};
                if (j>=2*chunk) check(cudaEventSynchronize(stage.copied), "wait for prompt DMA");
                const auto acquired=times ? Clock::now() : Clock::time_point{};
                stage_experts(b.up.host,b.down.host,up,down,missing.data()+j,int(end-j),stage.pinned);
                if (times) {
                    using Ms=std::chrono::duration<double,std::milli>;
                    stats.stage_wait_ms+=Ms(acquired-before).count();
                    stats.stage_pack_ms+=Ms(Clock::now()-acquired).count();
                    check(cudaEventRecord(times[j/chunk].start,stage.stream),"record staged copy start");
                }
                check(cudaMemcpyAsync(stage.weights,stage.pinned,(end-j)*(up+down),
                                      cudaMemcpyHostToDevice,stage.stream),"stream prompt experts");
                check(cudaEventRecord(stage.copied,stage.stream), "record prompt DMA");
                if (times) check(cudaEventRecord(times[j/chunk].copied,stage.stream),"record staged copy end");
                launch(b.down.type,first,last,output,stage.stream);
                if (times) check(cudaEventRecord(times[j/chunk].done,stage.stream),"record staged compute end");
                first = last;
            }
            for (auto& stage : stages)
                check(cudaStreamSynchronize(stage.stream), "join prompt stream");
        } catch (...) {
            drain();
            throw;
        }
        // The staging streams have already joined. These elapsed times
        // overlap each other and primary-resident work by design.
        if (times) for (size_t j=0;j<missing.size();j+=chunk) times[j/chunk].collect(stats);
        stats.prompt_upload_bytes += missing.size()*(up+down);
        stats.prompt_slots += n*selected;
    }
};

} // namespace

struct Placement::Impl {
    Model& model;
    SparseDown sparse{model.file.file_size()};
    PlacementStats stats;
    std::unique_ptr<PromptWork<expert_detail::Job>> prompt;
    std::unique_ptr<PromptWork<expert_detail::TensorJob>> tensor_prompt;
    Tables fixed[2]{};
    Byte slot[layers][experts]{};
    bool loaned[layers][experts]{};
    Byte owner[layers][experts]{};
    Card cards[2];
    size_t primary_bytes = 0, borrowed = 0;
    int current_layer = -1;
    float cpu_rows[selected * width];
    bool count_touched = false;
    int adapt_limit=0, windows=0;
    using Frequencies=std::array<float,experts>;
    std::vector<Frequencies> recent;

    struct Loan {
        int layer, id;
        size_t offset;
        Byte* ptr;
    };
    std::vector<Loan> loans;
    size_t active = 0;

    Impl(Model& model_, int cache_mib, int peer_mib, const std::string& profile,
         const std::vector<KvPlane>& planes, int prompt_capacity, bool tensor, bool timing, bool expert_batch, float* expert_work) : model(model_) {
        sparse.allow_pack(false);
        Restore restore;
        if (cache_mib < 0 || peer_mib < 0) throw std::invalid_argument("negative Comet cache budget");
        size_t left[] = {size_t(cache_mib)*mib, size_t(peer_mib)*mib};
        const auto order = priorities(model, profile);
        for (const auto& c : order) {
            const int where = c.bytes <= left[0] ? 0 : c.bytes <= left[1] ? 1 : host;
            if (where != host) left[where] -= c.bytes;
            owner[c.layer][c.id] = Byte(where);
            slot[c.layer][c.id] = Byte(c.id);
            ++stats.resident[where];
            stats.resident_bytes[where] += c.bytes;
        }

        // Pack less popular experts from the ends of the planes. Give the
        // most valuable loans the longest lifetime as the context grows.
        std::vector<size_t> ends;
        for (const auto& p : planes) ends.push_back(p.bytes);
        if (!ends.empty() && stats.resident[0]) {
            for (const auto& c : order) {
                if (owner[c.layer][c.id] != host) continue;
                auto end = std::max_element(ends.begin(), ends.end());
                if (*end < c.bytes) continue;
                auto* base = static_cast<Byte*>(planes[end - ends.begin()].data);
                // The V plane can start at a non-aligned address for odd capacities.
                const size_t padding = reinterpret_cast<uintptr_t>(base + *end - c.bytes) % 256;
                if (*end < c.bytes + padding) continue;
                *end -= c.bytes + padding;
                loans.push_back({c.layer, c.id, *end, base + *end});
                loaned[c.layer][c.id] = true;
            }
            std::sort(loans.begin(), loans.end(), [](const Loan& a, const Loan& b) {
                return a.offset > b.offset;
            });
        }

        if (prompt_capacity) {
            check(cudaSetDevice(0), "select primary for prompt");
            if (tensor) {
                tensor_prompt = std::make_unique<PromptWork<expert_detail::TensorJob>>();
                tensor_prompt->allocate(prompt_capacity,timing,expert_work);
            } else {
                prompt = std::make_unique<PromptWork<expert_detail::Job>>();
                prompt->allocate(prompt_capacity,timing,expert_work);
            }
        }

        primary_bytes=stats.resident_bytes[0];
        // Allocate on both cards before touching any expert pages. Upload
        // in file order within each matrix to keep host access sequential.
        for (int d = 0; d < host; ++d)
            if (stats.resident[d]) cards[d].allocate(d, stats.resident_bytes[d], expert_batch);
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
            // Addresses stay fixed. Only the host dispatcher decides whether
            // an address currently contains an expert or attention history.
            if (d == 0) for (const auto& slot : loans) {
                const auto& b = model.blocks[slot.layer];
                tables->up[slot.layer][slot.id] = slot.ptr;
                tables->down[slot.layer][slot.id] = slot.ptr + b.up.bytes / experts;
            }
            fixed[d] = *tables;
            check(cudaMemcpy(&card.work->tables, tables.get(), sizeof(Tables), cudaMemcpyHostToDevice),
                  "upload expert addresses");
            // Pageable host copies can return after staging. Join the default
            // stream before any worker uses its independent nonblocking stream.
            check(cudaStreamSynchronize(nullptr), "complete weight uploads");
        }
        restore.finish();
    }

    // One complete expert layer, followed by a device residual matrix.
    static constexpr size_t layer_bytes=988*mib;
    void stage_layer(int layer) {
        if (layer==current_layer) return;
        const auto& b=model.blocks[layer];
        if (!borrowed || b.up.bytes+b.down.bytes>layer_bytes)
            throw std::logic_error("invalid temporary expert layer");
        auto* base=cards[0].arena;
        check(cudaMemcpy(base,b.up.host,b.up.bytes,cudaMemcpyHostToDevice),"stage layer up");
        check(cudaMemcpy(base+b.up.bytes,b.down.host,b.down.bytes,cudaMemcpyHostToDevice),"stage layer down");
        stats.prompt_upload_bytes+=b.up.bytes+b.down.bytes;
        current_layer=layer;
    }

    void restore_primary() {
        if (!borrowed) return;
        using Clock=std::chrono::steady_clock;
        const auto start=Clock::now();
        check(cudaSetDevice(0),"select primary for restore");
        check(cudaStreamSynchronize(nullptr),"join layer processing");
        size_t bytes=0;
        // owner and slot also describe replacements made on earlier
        // requests. KV loans never point into the fixed arena.
        for (int i=0;i<layers;i++) {
            const auto& b=model.blocks[i];
            if (!b.up.host) continue;
            auto restore_matrix=[&](const Weight& w,const void* const* table) {
                const size_t size=w.bytes/experts;
                for (int id=0;id<experts;id++) {
                    if (owner[i][id]!=0 || loaned[i][id]) continue;
                    auto* dst=static_cast<const Byte*>(table[slot[i][id]]);
                    if (dst<cards[0].arena || dst>=cards[0].arena+primary_bytes)
                        throw std::logic_error("invalid resident address");
                    if (dst>=cards[0].arena+borrowed) continue;
                    const auto* src=static_cast<const Byte*>(w.host)+id*size;
                    check(cudaMemcpy(const_cast<Byte*>(dst),src,size,cudaMemcpyHostToDevice),
                          "restore resident expert");
                    bytes+=size;
                }
            };
            restore_matrix(b.up,fixed[0].up[i]);
            restore_matrix(b.down,fixed[0].down[i]);
        }
        check(cudaStreamSynchronize(nullptr),"publish restored primary cache");
        const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        stats.restored_bytes+=bytes;
        stats.restore_ms+=ms;
        std::fprintf(stderr,"comet_restore borrowed_bytes=%zu restored_bytes=%zu restore_ms=%.3f\n",
                     borrowed,bytes,ms);
        borrowed=0;
        current_layer=-1;
    }

    void transfer(const Loan& slot, int from, int to) {
        const auto bytes = expert_bytes(model.blocks[slot.layer]);
        owner[slot.layer][slot.id] = Byte(to);
        --stats.resident[from];
        ++stats.resident[to];
        stats.resident_bytes[from] -= bytes;
        stats.resident_bytes[to] += bytes;
        if (from == host) stats.loan_bytes += bytes;
        else stats.loan_bytes -= bytes;
    }

    void reset_loans() {
        if (active == loans.size()) return;
        check(cudaSetDevice(0), "select primary for loan reload");
        for (size_t i = active; i < loans.size(); ++i) {
            const auto& slot = loans[i];
            const auto& b = model.blocks[slot.layer];
            auto* dst = slot.ptr;
            for (const auto* w : {&b.up, &b.down}) {
                const auto size = w->bytes / experts;
                check(cudaMemcpy(dst, static_cast<const Byte*>(w->host) + slot.id * size,
                                 size, cudaMemcpyHostToDevice), "upload borrowed expert");
                dst += size;
            }
        }
        check(cudaStreamSynchronize(nullptr), "complete borrowed uploads");
        for (; active < loans.size(); ++active) {
            const auto& slot = loans[active];
            transfer(slot, host, 0);
            stats.loan_upload_bytes += expert_bytes(model.blocks[slot.layer]);
        }
    }

    void reserve_kv(size_t used) {
        // Every run joins its nonblocking streams before returning. Once
        // demoted, even a speculative rewind leaves a slot on CPU until reset.
        while (active && loans[active - 1].offset < used)
            transfer(loans[--active], 0, host);
    }

    void retune(int layer, int n, const int* ids, int limit) {
        if (layer<0 || layer>=layers || !model.blocks[layer].up.host || !ids ||
            n<256 || n>2048 || limit<1 || limit>128)
            throw std::invalid_argument("invalid Comet replacement request");
        Frequencies hits{};
        for (int j=0;j<n*selected;j++) {
            if (ids[j]<0 || ids[j]>=experts) throw std::out_of_range("invalid prompt expert id");
            ++hits[ids[j]];
        }
        replace(layer,hits,limit,false);
    }

    void replace(int layer,const Frequencies& hits,int limit,bool primary_only) {
        std::vector<int> old, incoming;
        auto* where=owner[layer];
        auto* physical=slot[layer];
        // A reclaimed loan may become resident again on reset. It must
        // never be an eviction victim or acquire a second permanent slot.
        for (int id=0;id<experts;id++) if (!loaned[layer][id]) {
            if (where[id]==host) {
                if (hits[id]) incoming.push_back(id);
            } else if (!primary_only || where[id]==0) old.push_back(id);
        }
        std::stable_sort(old.begin(),old.end(),[&](int a,int b){return hits[a]<hits[b];});
        std::stable_sort(incoming.begin(),incoming.end(),[&](int a,int b){return hits[a]>hits[b];});
        const auto& b=model.blocks[layer];
        const auto up=b.up.bytes/experts, down=b.down.bytes/experts;
        const int count=std::min({limit,int(old.size()),int(incoming.size())});
        Restore restore;
        for (int d=0;d<host;d++) {
            if (!cards[d].arena || (primary_only && d!=0)) continue;
            check(cudaSetDevice(d),"select replacement device");
            for (int j=0;j<count;j++) {
                const int src=incoming[j], dst=old[j];
                if (hits[src]<=hits[dst]+(primary_only ? 2 : 0)) break;
                if (where[dst]!=d) continue;
                // No decode work can overlap a replacement.
                // On an error leave both IDs on the host. A retry must
                // never observe a partially overwritten expert.
                where[dst]=host;
                const int address=physical[dst];
                const auto stream=cards[d].stream;
                check(cudaMemcpyAsync(const_cast<void*>(fixed[d].up[layer][address]),
                                 static_cast<const Byte*>(b.up.host)+src*up,up,cudaMemcpyHostToDevice,stream),
                      "replace expert up");
                check(cudaMemcpyAsync(const_cast<void*>(fixed[d].down[layer][address]),
                                 static_cast<const Byte*>(b.down.host)+src*down,down,cudaMemcpyHostToDevice,stream),
                      "replace expert down");
                check(cudaStreamSynchronize(stream),"publish replacement");
                physical[src]=Byte(address);
                where[src]=Byte(d);
                sparse.promoted(static_cast<const Byte*>(b.down.host)+src*down);
                ++stats.replacements;
                stats.replacement_bytes+=up+down;
            }
        }
        restore.finish();
    }

    void before_verify() {
        if (!adapt_limit || ++windows<=32) return;
        windows=1;
        using Clock=std::chrono::steady_clock;
        const auto start=Clock::now();
        const auto before=stats.replacement_bytes;
        for (int layer=0;layer<88;layer++) if (model.blocks[layer].up.host) {
            auto& hits=recent[layer];
            replace(layer,hits,adapt_limit,true);
            for (float& v:hits) v=v<0.25f ? 0.0f : v*0.5f;
        }
        stats.adapted_bytes+=stats.replacement_bytes-before;
        stats.adapt_ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }

    void run(int block, int tokens, const float* latent, const int* ids, float* outputs, bool paired_up=false) {
        Restore restore;
        if (block < 0 || block >= layers || !model.blocks[block].up.host || !latent || !ids || !outputs ||
            tokens < 1 || tokens > max_expert_tokens)
            throw std::invalid_argument("invalid Comet placement input");
        const auto& b = model.blocks[block];
        Batch batches[host][max_expert_tokens];
        Batch cpu;
        int tile_ids[max_expert_tokens*selected];
        int picks[3]{}, distinct[3]{};
        bool seen[experts]{};
        uint64_t touched = 0;
        auto* counter = count_touched ? &touched : nullptr;
        for (int i = 0; i < selected*tokens; ++i) {
            const int id = ids[i];
            if (id < 0 || id >= experts) throw std::out_of_range("invalid Comet expert id");
            const int where = owner[block][id];
            ++picks[where];
            if (!seen[id]) {
                seen[id]=true;
                ++distinct[where];
                if (adapt_limit && block!=88) ++recent[block][id];
            }
            if (where != host) batches[where][i / selected].add(slot[block][id], i % selected);
            else if (tokens == 1) cpu.add(id, i);
            tile_ids[i] = where == host ? id : -1;
        }
        try {
            for (int d = 0; d < host; ++d) {
                if (!picks[d]) continue;
                check(cudaSetDevice(d), "select worker");
                if (cards[d].packed && tokens > 1) {
                    cards[d].start_tile(block, b.down.type, latent, batches[d], tokens);
                    continue;
                }
                for (int t = 0; t < tokens; ++t) {
                    const auto& batch = batches[d][t];
                    if (batch.count) cards[d].start(block, b.down.type, latent + t*width, batch, t);
                }
            }
            // Block 88 proposes one token at a time. Route its host rows through
            // the same bounded packed cache, using tile_ids to preserve GPU slots.
            if (cpu.count && !(block == 88 && sparse.use_for_draft())) {
                cpu_experts(b.up.host, b.down.host, b.down.type, latent, cpu.ids, cpu.count,
                            cpu.count == selected ? outputs : cpu_rows, counter);
                if (cpu.count != selected) cpu.scatter(cpu_rows, outputs);
            } else if (picks[host]) {
                cpu_experts_batch(b.up.host, b.down.host, b.down.type, latent, tile_ids, tokens, outputs, &sparse, paired_up, counter);
            }
            for (int d = 0; d < host; ++d)
                if (picks[d]) cards[d].finish(batches[d], tokens, outputs);
            restore.finish();
        } catch (...) {
            // Do not let a retry overwrite staging still used by either stream.
            for (auto& card : cards)
                if (card.stream && cudaSetDevice(card.index) == cudaSuccess)
                    cudaStreamSynchronize(card.stream);
            throw;
        }
        stats.calls += tokens;
        for (int i = 0; i <= host; ++i) {
            stats.picks[i] += picks[i];
            stats.bytes[i] += picks[i] * expert_bytes(b);
            stats.distinct_bytes[i] += distinct[i] * expert_bytes(b);
        }
        stats.host_touched_bytes += touched;
    }
};

Placement::Placement(Model& model, int cache_mib, int peer_mib, const std::string& profile,
                     const std::vector<KvPlane>& planes, int prompt_capacity, bool tensor, bool timing, bool expert_batch, float* expert_work)
    : impl_(std::make_unique<Impl>(model, cache_mib, peer_mib, profile, planes, prompt_capacity, tensor, timing, expert_batch, expert_work)) {}
void Placement::run_prompt(int block, int tokens, const float* latent, int stride, const int* ids, float* outputs) {
    auto& p = *impl_;
    if ((!p.prompt && !p.tensor_prompt) || block<0 || block>=layers || !p.model.blocks[block].up.host)
        throw std::invalid_argument("invalid Comet prompt placement");
    if (p.borrowed) p.stage_layer(block);
    auto submit=[&](auto& plan) {
        plan->run(p.model.blocks[block],block,tokens,latent,stride,ids,outputs,
                  p.owner[block],p.slot[block],p.fixed[0],p.stats,p.borrowed ? p.cards[0].arena : nullptr);
    };
    if (p.tensor_prompt) submit(p.tensor_prompt);
    else submit(p.prompt);
}
void Placement::retune(int block,int n,const int* ids,int limit) {
    require_restored();
    impl_->retune(block,n,ids,limit);
}
void Placement::begin_decode(int limit) {
    if (limit<0 || limit>32) throw std::invalid_argument("invalid Comet adaptation limit");
    if (limit) impl_->recent.assign(layers,{});
    impl_->windows=0;
    impl_->adapt_limit=limit;
}
void Placement::before_verify(int remaining) {
    require_restored();
    // Keep serving hits but avoid building a cold cache on short requests.
    impl_->sparse.allow_pack(remaining >= 256);
    if (impl_->adapt_limit && remaining >= 64) impl_->before_verify();
}
void Placement::end_decode() {
    impl_->adapt_limit=0;
    // Compact prefill also uses host batches. Never inherit a previous
    // response's admission policy. Existing packed weights remain usable.
    impl_->sparse.allow_pack(false);
}
void Placement::count_touched_bytes() { impl_->count_touched=true; }
void Placement::reset_loans() { impl_->reset_loans(); }
void Placement::reserve_kv(size_t used) { impl_->reserve_kv(used); }
void Placement::require_restored() const {
    if (impl_->borrowed) throw std::runtime_error("primary expert cache was not restored");
}
void Placement::with_layers(int rows,const std::function<void(float*)>& fn) {
    require_restored();
    auto& p=*impl_;
    const size_t bytes=Impl::layer_bytes+size_t(rows)*4096*sizeof(float);
    if (rows<1 || rows>131072 || !p.tensor_prompt || bytes>p.primary_bytes)
        throw std::invalid_argument("insufficient primary cache for Comet layer reuse");
    p.borrowed=bytes;
    try {
        fn(reinterpret_cast<float*>(p.cards[0].arena+Impl::layer_bytes));
    } catch (...) {
        p.restore_primary();
        throw;
    }
    p.restore_primary();
}
Placement::~Placement() = default;
const PlacementStats& Placement::stats() const noexcept { return impl_->stats; }
void Placement::run(int block, const float* latent, const int* ids, float* outputs) {
    require_restored();
    impl_->run(block, 1, latent, ids, outputs);
}
void Placement::run_batch(int block, int count, const float* latent, const int* ids, float* outputs, bool paired_up) {
    require_restored();
    impl_->run(block, count, latent, ids, outputs, paired_up);
}

} // namespace strata::comet
