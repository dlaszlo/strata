// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// strata-inkling's cold expert store (src/inkling2/ink_cold_store.hpp) on the host, with a small file of fake expert bodies (no GPU):
//   - unmapping a slot keeps a newer mapping of the same key to another slot (forget_mapping; the rule of Hy4's forget_slot)
//   - demand reads return the file's bytes, eviction through the LRU keeps every key readable and correct
//   - a failed read (the file shrinks under the store) unmaps the slot, and the next demand for the key reads it again correctly

#include "ink_cold_store.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

static int g_fail = 0;
#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

static void test_forget_mapping() {
    using S = ink2::InkColdStore;
    // the key now lives in slot 7: slot 3 (an older binding of the key) must not remove that mapping
    std::unordered_map<int, int> where{{42, 7}};
    int key3 = 42;
    S::forget_mapping(where, key3, 3);
    CHECK(key3 == -1);
    CHECK(where.size() == 1 && where.at(42) == 7);
    // the mapping that points at the slot goes
    int key7 = 42;
    S::forget_mapping(where, key7, 7);
    CHECK(key7 == -1);
    CHECK(where.empty());
    // a free slot changes nothing
    where = {{5, 1}};
    int free_key = -1;
    S::forget_mapping(where, free_key, 1);
    CHECK(free_key == -1 && where.size() == 1);
}

static uint8_t body_byte(int key, size_t i) { return static_cast<uint8_t>((key * 131 + static_cast<int>(i) * 7 + 3) & 0xFF); }

static bool body_ok(const uint8_t* p, int key, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (p[i] != body_byte(key, i)) return false;
    return true;
}

static void test_store_on_a_file() {
#ifdef _WIN32
    std::fprintf(stderr, "skip: the file part runs on POSIX hosts\n");
#else
    const char* tmp = std::getenv("TMPDIR");
    std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/ink_cold_store_test_XXXXXX";
    std::vector<char> name(path.begin(), path.end());
    name.push_back('\0');
    const int fd = ::mkstemp(name.data());
    CHECK(fd >= 0);
    if (fd < 0) return;
    path = name.data();

    // 40 experts of 6000 bytes, 8 KiB apart (unaligned bodies: the store reads whole sectors around them)
    const int n = 40;
    const uint32_t bytes = 6000;
    const uint64_t stride = 8192;
    std::vector<ink2::InkColdExpertDesc> descs(n);
    std::vector<uint8_t> file(static_cast<size_t>(stride) * n + 4096, 0);
    for (int k = 0; k < n; ++k) {
        descs[k].file_off = static_cast<uint64_t>(k) * stride + 100;
        descs[k].body_bytes = bytes;
        descs[k].dn_off = 4000;   // gate/up and down arrive as two spans
        for (size_t i = 0; i < bytes; ++i) file[descs[k].file_off + i] = body_byte(k, i);
    }
    CHECK(::write(fd, file.data(), file.size()) == static_cast<ssize_t>(file.size()));

    {
        ink2::InkColdStore store;
        std::string err;
        // the minimum ring (16 slots) for 40 experts: reading them all evicts
        CHECK(store.open(path, descs, bytes, 1, 2, err));
        CHECK(store.num_slots() == 16);
        for (int round = 0; round < 2; ++round) {
            for (int k = 0; k < n; ++k) {
                int slot = -1;
                const uint8_t* p = store.demand_wait(k, k / 8, 1, slot);
                CHECK(p != nullptr && slot >= 0);
                if (p) CHECK(body_ok(p, k, bytes));
                store.unpin_slot(slot);
            }
        }
        // a resident key is found again without a read
        int slot = -1;
        const uint64_t misses = store.misses();
        const uint8_t* p = store.try_pin_resident(n - 1, slot);
        CHECK(p != nullptr && body_ok(p, n - 1, bytes));
        store.unpin_slot(slot);
        CHECK(store.misses() == misses);

        // the file shrinks under the store: a read of an expert past the new end fails, the slot is unmapped (no stale hit)
        CHECK(::ftruncate(fd, static_cast<off_t>(stride * 2)) == 0);
        int bad = -1;
        const uint8_t* q = store.demand_wait(5, 0, 2, bad);
        CHECK(q == nullptr && bad == -1);
        // (the scheduler publishes the failure before its completion unmaps the slot: give the completion up to 2 s)
        const uint8_t* stale = nullptr;
        for (int i = 0; i < 2000; ++i) {
            int again = -1;
            stale = store.try_pin_resident(5, again);
            if (!stale) break;
            store.unpin_slot(again);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(stale == nullptr);
        // the file is whole again: the same key reads correctly from a fresh slot binding
        CHECK(::pwrite(fd, file.data(), file.size(), 0) == static_cast<ssize_t>(file.size()));
        int ok_slot = -1;
        const uint8_t* r = store.demand_wait(5, 0, 3, ok_slot);
        CHECK(r != nullptr && body_ok(r, 5, bytes));
        store.unpin_slot(ok_slot);
        // and the keys around it are still right
        for (int k = 0; k < n; ++k) {
            int s = -1;
            const uint8_t* b = store.demand_wait(k, k / 8, 4, s);
            CHECK(b != nullptr && body_ok(b, k, bytes));
            store.unpin_slot(s);
        }
        store.close();
    }
    ::close(fd);
    ::unlink(path.c_str());
#endif
}

int main() {
    test_forget_mapping();
    test_store_on_a_file();
    if (g_fail) {
        std::fprintf(stderr, "ink_cold_store_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ink_cold_store_test: ok\n");
    return 0;
}
