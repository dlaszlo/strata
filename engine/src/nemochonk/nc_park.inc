// Included by nc_engine.cu after the in-process checkpoint implementation.
// A local, private, replaceable prompt checkpoint. The old strata-nano format
// and checkpoints produced by other configurations are not interchangeable.
#ifdef __linux__
namespace {

struct ParkHash {
    // Word-at-a-time checksum for accidental corruption. Trust only private
    // files under an owner-only directory, never a downloaded checkpoint.
    uint64_t value = 14695981039346656037ULL;
    void word(uint64_t x) { value = (value ^ x) * 1099511628211ULL; }
    void bytes(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        word(n);
        while (n >= 8) {
            uint64_t x;
            std::memcpy(&x, p, 8);
            word(x);
            p += 8;
            n -= 8;
        }
        while (n--) word(*p++);
    }
    void text(const char* s) { bytes(s, std::strlen(s)); }
    template<class T> void vector(const std::vector<T>& v) { bytes(v.data(), v.size() * sizeof(T)); }
};

struct ParkFile {
    static constexpr uint64_t magic = 0x014B524150434EULL;  // NCPARK v1
    static constexpr uint64_t image_magic = 0x024B524150434EULL;  // includes BF16 image rows
    int dir = -1, fd = -1, writer = -1;
    std::string name, temporary;
    bool writing = false, pending = false, device_error = false;
    ParkHash checksum;
    uint64_t remaining = UINT64_MAX;
    bool managed = false;

    ~ParkFile() {
        if (fd >= 0) ::close(fd);
        if (pending) ::unlinkat(dir, temporary.c_str(), 0);
        if (writer >= 0) ::close(writer);
        if (dir >= 0) ::close(dir);
    }

    bool open_private(const std::string& path, bool save, std::string& err) {
        writing = save;
        std::filesystem::path file(path);
        name = file.filename().string();
        if (name.empty() || name == "." || name == "..") { err = "invalid filename"; return false; }
        auto parent = file.parent_path();
        dir = ::open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW);
        struct stat st{};
        if (dir < 0 || ::fstat(dir, &st) || st.st_uid != ::geteuid() || (st.st_mode & 0077)) {
            err = "need a private directory";
            return false;
        }
        // Readers pin a complete old or new snapshot by fd. Serialize only
        // writers for this name, independently of any session directory lock.
        if (save) {
            writer = ::openat(dir, (name + ".lock").c_str(),
                              O_RDWR | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600);
            if (writer < 0 || ::fstat(writer, &st) || !S_ISREG(st.st_mode) ||
                st.st_uid != ::geteuid() || (st.st_mode & 0077) || st.st_nlink != 1 ||
                st.st_size != 0 || ::flock(writer, LOCK_EX | LOCK_NB)) {
                err = "checkpoint writer lock unavailable";
                return false;
            }
        }
        fd = ::openat(dir, name.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) {
            if (errno != ENOENT) err = "cannot open private checkpoint";
            if (!save || !err.empty()) return false;
        } else {
            uint64_t tag = 0;
            if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
                (st.st_mode & 0077) || st.st_nlink != 1 ||
                ::pread(fd, &tag, sizeof(tag), 0) != sizeof(tag) || (tag != magic && tag != image_magic)) {
                err = "not a private native checkpoint";
                return false;
            }
            if (!save) return true;
            ::close(fd);
            fd = -1;
        }
        // A killed writer leaves no partial prompt on disk. Fail closed
        // on filesystems without support for anonymous temporary files.
        fd = ::openat(dir, ".", O_WRONLY | O_CLOEXEC | O_TMPFILE, 0600);
        if (fd < 0) { err = "cannot create anonymous checkpoint (O_TMPFILE)"; return false; }
        return true;
    }

    bool io(void* data, size_t n) {
        if (n > remaining) return false;
        remaining -= n;
        auto* p = static_cast<uint8_t*>(data);
        for (size_t off = 0; off < n;) {
            const ssize_t sent = writing ? ::write(fd, p + off, n - off) : ::read(fd, p + off, n - off);
            if (sent < 0 && errno == EINTR) continue;
            if (sent < 0 && !writing) throw std::runtime_error("checkpoint read unavailable");
            if (sent <= 0) return false;
            off += (size_t)sent;
        }
        checksum.bytes(data, n);
        return true;
    }

    template<class T> bool vector(std::vector<T>& v, size_t n) {
        if (!writing) v.resize(n);
        return v.size() == n && io(v.data(), n * sizeof(T));
    }

    bool device(void* memory, size_t n, std::vector<uint8_t>& scratch) {
        for (size_t off = 0; off < n;) {
            const size_t count = std::min(n - off, scratch.size());
            auto* p = static_cast<uint8_t*>(memory) + off;
            if (!writing && !io(scratch.data(), count)) return false;
            const auto code = writing ? cudaMemcpy(scratch.data(), p, count, cudaMemcpyDeviceToHost)
                                      : cudaMemcpy(p, scratch.data(), count, cudaMemcpyHostToDevice);
            if (code != cudaSuccess) { device_error = true; return false; }
            if (writing && !io(scratch.data(), count)) return false;
            off += count;
        }
        return true;
    }

    // Lengths come from the loaded model and bounded position, never a
    // serialized buffer size. Keep only a small part of the DSA history in RAM.
    template<class Checkpoint, class Engine>
    bool state(Checkpoint& cp, Engine& engine, const NcConfig& cfg) {
        if (!writing) cp.gdp.resize((size_t)cfg.num_gdp_layers);
        if (cp.gdp.size() != (size_t)cfg.num_gdp_layers) return false;
        for (auto& g : cp.gdp) {
            if (!vector(g.q_conv, (size_t)cfg.gdp_q_dim() * 3 * 2) ||
                !vector(g.k_conv, (size_t)cfg.gdp_k_dim() * 3 * 2) ||
                !vector(g.v_conv, (size_t)cfg.gdp_v_dim() * 3 * 2) ||
                !vector(g.ssm, (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * sizeof(float))) return false;
        }
        if (!vector(cp.saved_last_h, cfg.dim)) return false;
        std::vector<uint8_t> scratch(4 << 20);
        for (const auto& bw : engine.blocks) {
            if (bw.spec.mixer == MixerKind::GDP) continue;
            auto& g = engine.gpus[(size_t)bw.gpu_slot];
            auto& ds = engine.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (cudaSetDevice(g.dev_id) != cudaSuccess || cudaStreamSynchronize(g.stream) != cudaSuccess) {
                device_error = true;
                return false;
            }
            const size_t kv = (size_t)cp.pos * nc_kv_row_bytes(cfg.head_dim, ds.kv_type);
            if (!device(ds.k_cache, kv, scratch) || !device(ds.v_cache, kv, scratch) ||
                !device(ds.idx_k_cache, (size_t)cp.pos * cfg.dsa_head_dim * 2, scratch)) return false;
        }
        uint64_t expected = checksum.value, stored = expected;
        if (!io(&stored, sizeof(stored)) || stored != expected) return false;
        uint8_t extra;
        if (writing) return true;
        const auto trailing = ::read(fd, &extra, 1);
        if (trailing < 0) throw std::runtime_error("checkpoint read unavailable");
        return trailing == 0;
    }

    bool publish() {
        if (::fsync(fd)) return false;
        // Only a complete, synced file ever has a name. The proc fd form
        // of linkat works without CAP_DAC_READ_SEARCH on older kernels.
        const auto src = std::filesystem::path("/") / "proc/self/fd" / std::to_string(fd);
        // Managed slots are empty on publication. Link atomically without
        // a named temporary, including when a process dies during shutdown.
        if (managed) return !::linkat(AT_FDCWD, src.c_str(), dir, name.c_str(), AT_SYMLINK_FOLLOW) && !::fsync(dir);
        for (int attempt = 0; attempt < 16; ++attempt) {
            temporary = name + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(attempt);
            if (::linkat(AT_FDCWD, src.c_str(), dir, temporary.c_str(), AT_SYMLINK_FOLLOW) == 0) {
                pending = true;
                break;
            }
            if (errno != EEXIST) return false;
        }
        if (!pending || ::renameat(dir, temporary.c_str(), dir, name.c_str())) return false;
        pending = false;
        return ::fsync(dir) == 0;
    }
};

}  // namespace

uint64_t NcEngine::park_identity() const {
    if (!impl_->is_gguf || !opts_.deterministic || opts_.elastic || opts_.promote_thresh ||
        impl_->mtp.loaded || opts_.lookup_min_match || opts_.kv_type != NcKvType::BF16) return 0;
    ParkHash hash;
    auto stamp = [&](const char* path) {
        struct stat st{};
        if (::stat(path, &st) || !S_ISREG(st.st_mode)) return false;
        hash.word(st.st_dev); hash.word(st.st_ino); hash.word(st.st_size);
        hash.word(st.st_mtim.tv_sec); hash.word(st.st_mtim.tv_nsec);
        hash.word(st.st_ctim.tv_sec); hash.word(st.st_ctim.tv_nsec);
        return true;
    };
    if (!stamp((std::filesystem::path("/") / "proc/self/exe").c_str())) return 0;
    for (const auto& path : impl_->gguf.shard_paths()) if (!stamp(path.c_str())) return 0;
    int driver = 0, runtime = 0;
    if (cudaDriverGetVersion(&driver) != cudaSuccess ||
        cudaRuntimeGetVersion(&runtime) != cudaSuccess) return 0;
    hash.word(driver); hash.word(runtime);
#ifndef STRATA_USE_HIP
    int blas = 0;
    if (impl_->gpus.empty() ||
        cublasGetVersion(impl_->gpus.front().cublas, &blas) != CUBLAS_STATUS_SUCCESS) return 0;
    hash.word(blas);
#endif
    hash.word(opts_.max_ctx); hash.word(opts_.max_chunk);
    hash.word(opts_.fixed_slots); hash.word(opts_.fixed_peer_slots);
    hash.word(opts_.shortcut_overlap); hash.word(impl_->seg_graphs_on);
    hash.word(impl_->cpu_pool->num_threads()); hash.text(active_mxfp4_cpu_isa());
    hash.word(impl_->peer_direct_signal); hash.word(impl_->peer.dev_id);
    hash.word(impl_->peer.sm_version); hash.text(impl_->peer.dev_name.c_str());
    hash.word(placement_.eprof_loaded); hash.vector(impl_->eprof_counts);
    for (const auto& g : impl_->gpus) {
        hash.word(g.dev_id); hash.word(g.sm_version); hash.text(g.dev_name.c_str());
        hash.word(g.cold.fixed_identity());   // where cold experts are really computed; the variable below is only the wish
    }
    for (const auto& bw : impl_->blocks) {
        hash.word(bw.gpu_slot);
        hash.vector(bw.moe.expert_to_slot);
        hash.vector(bw.moe.peer_expert_to_slot);
    }
    for (const char* key : {"CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
                            "STRATA_NC_GDP_WY_MIN_T", "STRATA_PCIE_COLD_PREFILL", "NCX_TOPK_WARP",
                            "NCX_WY_SEQ", "NCX_WY_JW", "NCX_WY_NW", "NCX_WY_V2", "NCX_WY_CHECK"}) {
        const char* value = std::getenv(key);
        hash.word(value != nullptr);
        if (value) hash.text(value);
    }
    return hash.value;
}

bool NcEngine::park_save(const std::string& path, int position, std::string& err, uint64_t budget) try {
    err.clear();
    if (gpu_failed() || !loaded_identity_ || loaded_identity_ != park_identity() ||
        position < 1 || position > cur_pos_ || (size_t)position > active_tokens_.size()) {
        err = "engine identity or position changed";
        return false;
    }
    auto& tracker = impl_->prefix_kv;
    int index = tracker.find_best_checkpoint_idx(active_tokens_.data(), position, false, impl_->checkpoints, true);
    if (index < 0 || impl_->checkpoints[(size_t)index].pos != position) {
        err = "prompt checkpoint unavailable";
        return false;
    }
    auto& cp = impl_->checkpoints[(size_t)index];
    const bool image = std::find(cp.tokens.begin(), cp.tokens.end(), -1) != cp.tokens.end();
    if (image && !cp.image.valid(cp.tokens, cfg_.dim)) {
        err = "image rows unavailable";
        return false;
    }
    ParkFile file;
    file.remaining = budget;
    file.managed = budget != UINT64_MAX;
    if (file.managed) {
        // Reject an over-budget checkpoint before staging any GPU memory.
        // io() also enforces the limit in case the format grows.
        uint64_t need = 4 * sizeof(uint64_t) + cp.tokens.size() * sizeof(int)
                        + cp.saved_last_h.size() * sizeof(uint16_t);
        if (image) need += cp.image.batches.size() * sizeof(int) + cp.image.rows.size() * sizeof(uint16_t);
        for (const auto& layer : cp.gdp)
            need += layer.q_conv.size() + layer.k_conv.size() + layer.v_conv.size() + layer.ssm.size();
        for (const auto& block : impl_->blocks) {
            if (block.spec.mixer == MixerKind::GDP) continue;
            const auto& ds = impl_->dsa_caches[(size_t)block.spec.dsa_idx];
            need += (uint64_t)position * (2 * nc_kv_row_bytes(cfg_.head_dim, ds.kv_type) + 2 * cfg_.dsa_head_dim);
        }
        if (need > budget) { err = "storage limit"; return false; }
    }
    if (!file.open_private(path, true, err)) return false;
    uint64_t header[] = {image ? ParkFile::image_magic : ParkFile::magic, loaded_identity_, (uint64_t)position};
    if (!file.io(header, sizeof(header)) || !file.vector(cp.tokens, position) ||
        (image && (!file.vector(cp.image.batches, cp.image.batches.size()) ||
                   !file.vector(cp.image.rows, cp.image.rows.size()))) ||
        !file.state(cp, *impl_, cfg_) || !file.publish()) {
        err = file.device_error ? "copying GPU state" : "writing private checkpoint";
        return false;
    }
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

// Only called on an empty engine. No partial DSA data becomes usable:
// the tracker and live position stay empty until the checksum and EOF pass.
int NcEngine::park_load(const std::string& path, const int* ids, int count, std::string& err,
                        const NcImagePrefix* image) try {
    err.clear();
    if (!impl_->check_gpu(err)) return -1;
    if (!ids || count <= 1 || count > opts_.max_ctx || cur_pos_ || !active_tokens_.empty() ||
        !impl_->checkpoints.empty() || !impl_->prefix_kv.kv_tokens.empty()) return 0;
    ParkFile file;
    if (!file.open_private(path, false, err)) return 0;
    uint64_t header[3];
    if (!file.io(header, sizeof(header)) || header[0] != (image ? ParkFile::image_magic : ParkFile::magic) ||
        !loaded_identity_ || header[1] != loaded_identity_ || loaded_identity_ != park_identity() ||
        header[2] == 0 || header[2] >= (uint64_t)count) {
        err = "incompatible checkpoint";
        return 0;
    }
    Impl::PrefixCheckpoint cp;
    cp.pos = (int)header[2];
    if (!file.vector(cp.tokens, cp.pos) || !std::equal(cp.tokens.begin(), cp.tokens.end(), ids) ||
        (!image && std::any_of(cp.tokens.begin(), cp.tokens.end(), [](int id) { return id < 0; }))) {
        err = "different prompt";
        return 0;
    }
    if (image) {
        // Bound both reads by the actual request. Compare the rows and their
        // positions before making a single GPU copy from a parked image.
        size_t batches, words;
        if (!image->sizes_at(cp.tokens, cfg_.dim, batches, words) ||
            !file.vector(cp.image.batches, batches) || !file.vector(cp.image.rows, words) ||
            !cp.image.matches(*image)) {
            err = "different image rows or layout";
            return 0;
        }
    }
    if (!file.state(cp, *impl_, cfg_)) {
        err = file.device_error ? "restoring GPU state" : "invalid checkpoint data";
        return file.device_error ? -1 : 0;
    }
    impl_->prefix_kv.kv_tokens = cp.tokens;
    impl_->checkpoints.push_back(std::move(cp));
    return reuse_prefix(ids, count, err, image);
} catch (const std::exception&) {
    err = "checkpoint read unavailable";
    impl_->checkpoints.clear();
    impl_->prefix_kv.clear();
    reset_state();
    return 0;
}

#else
uint64_t NcEngine::park_identity() const { return 0; }
bool NcEngine::park_save(const std::string&, int, std::string& err, uint64_t) { err = "requires Linux"; return false; }
int NcEngine::park_load(const std::string&, const int*, int, std::string& err, const NcImagePrefix*) {
    err = "requires Linux";
    return 0;
}
#endif
