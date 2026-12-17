// The device evidence INFO lines (strata/core/device_evidence.hpp) that strata-inkling and the qwen35moe engine print
// before READY in a measured run: the keys the server's buildcheck.runtime_devices and effective.py read.  No GPU: the
// runtime's device count and bus ids are faked.
#include "strata/core/device_evidence.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what); }
}
namespace de = strata::core::device_evidence;

// two visible cards, ordinal 0 on bus 01, ordinal 1 on bus 05 (what CUDA_VISIBLE_DEVICES=0,1 shows on a two-card PC)
de::Report two_visible() {
    de::Report r;
    de::add_visible(r, [] { return 2; }, [](int d, char* b, int n) {
        std::snprintf(b, (size_t) n, d == 0 ? "0000:01:00.0" : "0000:05:00.0");
        return true;
    });
    return r;
}
}  // namespace

int main() {
    {   // one card, the whole model on it: bus id, stage 0, its layers and experts in one line
        de::Report r;
        de::add_visible(r, [] { return 1; }, [](int, char* b, int n) { std::snprintf(b, (size_t) n, "0000:01:00.0"); return true; });
        de::Card& c = de::card(r, 0);
        c.stage = 0;
        c.layer_first = 0;
        c.layer_last = 23;
        c.experts = 3072;
        check(de::info_lines(r) == "INFO device_pci_0=0000:01:00.0 device_stage_0=0 device_layers_0=0-23 device_experts_0=3072\n",
              "one card: pci, stage, layers, experts");
    }
    {   // a layer split over local ordinals 1 (primary) and 0: the keys carry the ordinal, the lines go in ordinal order
        de::Report r = two_visible();
        de::Card& a = de::card(r, 1);
        a.stage = 0; a.layer_first = 0; a.layer_last = 13; a.experts = 1792;
        de::Card& b = de::card(r, 0);
        b.stage = 1; b.layer_first = 14; b.layer_last = 23; b.experts = 1280;
        const std::string s = de::info_lines(r);
        check(s == "INFO device_pci_0=0000:01:00.0 device_stage_0=1 device_layers_0=14-23 device_experts_0=1280\n"
                   "INFO device_pci_1=0000:05:00.0 device_stage_1=0 device_layers_1=0-13 device_experts_1=1792\n",
              "layer split: two lines, ordinal order");
        check(s.find("device_pci_1=0000:05:00.0") != std::string::npos, "each ordinal keeps the runtime's own bus id");
    }
    {   // an expert tier asked for on ordinal 1 that got nothing: stage absent, experts 0 (a zero, not a missing key)
        de::Report r = two_visible();
        de::Card& p = de::card(r, 0);
        p.stage = 0; p.layer_first = 0; p.layer_last = 39; p.experts = 10240;
        de::asked_for(r, 1);
        const std::string s = de::info_lines(r);
        check(s.find("INFO device_pci_1=0000:05:00.0 device_experts_1=0\n") != std::string::npos, "an empty asked-for card reads as zero");
        check(s.find("device_stage_1") == std::string::npos, "and it has no stage");
    }
    {   // asked_for never overwrites a card that was given work
        de::Report r = two_visible();
        de::Card& p = de::card(r, 1);
        p.stage = 1; p.experts = 7000;
        de::asked_for(r, 1);
        check(de::card(r, 1).experts == 7000, "asked_for keeps a placed card's count");
    }
    {   // a visible card the engine does not use: its bus id only (the main engine reports every visible card too)
        de::Report r = two_visible();
        de::Card& p = de::card(r, 0);
        p.stage = 0; p.experts = 5;
        check(de::info_lines(r).find("INFO device_pci_1=0000:05:00.0\n") != std::string::npos, "an unused visible card: bus id alone");
    }
    {   // a bus id the runtime did not give, or one that would break the key=value tokens, is left out
        de::Report r;
        de::add_visible(r, [] { return 3; }, [](int d, char* b, int n) {
            if (d == 0) return false;
            std::snprintf(b, (size_t) n, d == 1 ? "0000:01:00.0 x" : "");
            return true;
        });
        check(r.cards.empty(), "failed or malformed bus ids add no card");
        de::card(r, 0).stage = 0;
        check(de::info_lines(r) == "INFO device_stage_0=0\n", "a card without a bus id still reports its stage");
        de::Report none;
        de::add_visible(none, [] { return -1; }, [](int, char*, int) { return true; });
        check(none.cards.empty() && de::info_lines(none).empty(), "a runtime that cannot count: nothing");
    }
    {   // the CUDA versions, as Hy4 and the main engine's manifest report them
        de::Report r;
        r.cuda_compile_version = 13000;
        r.cuda_runtime_version = 13000;
        check(de::info_lines(r) == "INFO cuda_compile_version=13000 cuda_runtime_version=13000\n", "versions line");
        r.cuda_runtime_version = 0;
        check(de::info_lines(r) == "INFO cuda_compile_version=13000\n", "no runtime version: the compile one alone");
    }
    {   // layers: only a valid inclusive range is printed
        de::Report r;
        de::Card& c = de::card(r, 0);
        c.stage = 1; c.layer_first = 5; c.layer_last = 4;
        check(de::info_lines(r) == "INFO device_stage_0=1\n", "an empty range is left out");
    }
    {   // the lines go in ordinal order whatever order the cards were added in (no add_visible here to put 0 first)
        de::Report r;
        de::card(r, 1).stage = 0;
        de::card(r, 0).stage = 1;
        check(de::info_lines(r) == "INFO device_stage_0=1\nINFO device_stage_1=0\n", "lines sorted by ordinal");
    }

    // ---- strata-inkling: place_inkling (the CUDA backend's device_report copies InkCudaModel's fields into it)
    {   // one card, every layer and its VRAM experts; the other visible card is named by its bus id alone
        de::Report r = two_visible();
        de::InklingPlacement p;
        p.primary_gpu = 0; p.n_layers = 24; p.vram_experts = 2900; p.requested = {0};
        de::place_inkling(r, p);
        check(de::info_lines(r) == "INFO device_pci_0=0000:01:00.0 device_stage_0=0 device_layers_0=0-23 device_experts_0=2900\n"
                                   "INFO device_pci_1=0000:05:00.0\n", "inkling: one card");
    }
    {   // --gpus 0,1 that the split planner brought down to one card: the second card reads 0 and gets no stage, although
        // peer_gpu still names it and n_peer_experts is whatever it is (EP2 is off)
        de::Report r = two_visible();
        de::InklingPlacement p;
        p.primary_gpu = 0; p.n_layers = 24; p.vram_experts = 2900; p.peer_gpu = 1; p.peer_experts = 700; p.requested = {0, 1};
        de::place_inkling(r, p);
        check(de::info_lines(r) == "INFO device_pci_0=0000:01:00.0 device_stage_0=0 device_layers_0=0-23 device_experts_0=2900\n"
                                   "INFO device_pci_1=0000:05:00.0 device_experts_1=0\n", "inkling: a card the planner dropped reads 0");
    }
    {   // a layer split over --gpus 1,0: stage 0 on ordinal 1, stage 1 on ordinal 0, the layer ranges inclusive
        de::Report r = two_visible();
        de::InklingPlacement p;
        p.layer_split = true;
        p.stage_gpu = {1, 0}; p.stage_l0 = {0, 14}; p.stage_l1 = {14, 24}; p.stage_experts = {1792, 1280};
        p.primary_gpu = 1; p.n_layers = 24; p.vram_experts = 1792; p.peer_gpu = 0; p.peer_experts = 1280; p.requested = {1, 0};
        de::place_inkling(r, p);
        check(de::info_lines(r) == "INFO device_pci_0=0000:01:00.0 device_stage_0=1 device_layers_0=14-23 device_experts_0=1280\n"
                                   "INFO device_pci_1=0000:05:00.0 device_stage_1=0 device_layers_1=0-13 device_experts_1=1792\n",
              "inkling: layer split, a line per stage");
    }
    {   // three cards asked for, the planner kept two stages: the one it left out reads 0 with no stage
        de::Report r;
        de::add_visible(r, [] { return 3; }, [](int d, char* b, int n) {
            std::snprintf(b, (size_t) n, "0000:0%d:00.0", d + 1);
            return true;
        });
        de::InklingPlacement p;
        p.layer_split = true;
        p.stage_gpu = {0, 2}; p.stage_l0 = {0, 16}; p.stage_l1 = {16, 24}; p.stage_experts = {2000, 1072};
        p.n_layers = 24; p.requested = {0, 1, 2};
        de::place_inkling(r, p);
        const std::string s = de::info_lines(r);
        check(s.find("INFO device_pci_1=0000:02:00.0 device_experts_1=0\n") != std::string::npos, "inkling: a dropped middle card reads 0");
        check(s.find("INFO device_pci_2=0000:03:00.0 device_stage_2=1 device_layers_2=16-23 device_experts_2=1072\n") != std::string::npos,
              "inkling: the kept later stage");
    }
    {   // a layer split whose stage 0 has no VRAM expert (its experts all on the host, run by the CPU): it reads 0, which a
        // check that wants experts on every card refuses (the safe side; the key counts what the card computes)
        de::Report r = two_visible();
        de::InklingPlacement p;
        p.layer_split = true;
        p.stage_gpu = {0, 1}; p.stage_l0 = {0, 20}; p.stage_l1 = {20, 24}; p.stage_experts = {0, 512};
        p.n_layers = 24; p.vram_experts = 0; p.requested = {0, 1};
        de::place_inkling(r, p);
        check(de::info_lines(r).find("INFO device_pci_0=0000:01:00.0 device_stage_0=0 device_layers_0=0-19 device_experts_0=0\n")
                  != std::string::npos, "inkling: a stage 0 without VRAM experts reads 0");
    }
    {   // the EP2 second-GPU expert mode: the peer is stage 1 with its experts and no layers, also when it got none
        de::Report r = two_visible();
        de::InklingPlacement p;
        p.primary_gpu = 0; p.n_layers = 24; p.vram_experts = 1572; p.ep2 = true; p.peer_gpu = 1; p.peer_experts = 1500;
        p.requested = {0, 1};
        de::place_inkling(r, p);
        check(de::info_lines(r) == "INFO device_pci_0=0000:01:00.0 device_stage_0=0 device_layers_0=0-23 device_experts_0=1572\n"
                                   "INFO device_pci_1=0000:05:00.0 device_stage_1=1 device_experts_1=1500\n", "inkling: EP2 peer");
        de::Report z = two_visible();
        p.peer_experts = 0;
        de::place_inkling(z, p);
        check(de::info_lines(z).find("INFO device_pci_1=0000:05:00.0 device_stage_1=1 device_experts_1=0\n") != std::string::npos,
              "inkling: an EP2 peer with no experts reads 0");
    }

    // ---- the qwen35moe engine: place_q36 (q36_engine.cu device_lines copies the Engine's fields into it)
    {   // one card: the primary with every main layer and its VRAM slots; no --peer-device, so the other card is named only
        de::Report r = two_visible();
        de::Q36Placement p;
        p.primary = 0; p.n_layers = 40; p.vram_slots = 2560;
        de::place_q36(r, p);
        check(de::info_lines(r) == "INFO device_pci_0=0000:01:00.0 device_stage_0=0 device_layers_0=0-39 device_experts_0=2560\n"
                                   "INFO device_pci_1=0000:05:00.0\n", "q36: one card");
    }
    {   // --peer-device 1 with a working tier: stage 1 and its resident experts, no layers
        de::Q36Placement p;
        p.primary = 0; p.n_layers = 40; p.vram_slots = 2560;
        p.peer_flag = 1; p.peer_device = 1; p.peer_compute = true; p.peer_resident = 1024; p.main_hybrid = true;
        check(de::q36_peer_works(p), "q36: a live tier works");
        de::Report r = two_visible();
        de::place_q36(r, p);
        check(de::info_lines(r).find("INFO device_pci_1=0000:05:00.0 device_stage_1=1 device_experts_1=1024\n") != std::string::npos,
              "q36: a live tier is stage 1 with its experts");
        // each condition alone makes the tier a card that computes nothing: 0 experts and no stage
        struct Case { const char* what; de::Q36Placement p; };
        std::vector<Case> idle;
        { Case c{"q36: tier not open", p}; c.p.peer_device = -1; idle.push_back(c); }
        { Case c{"q36: tier without compute buffers", p}; c.p.peer_compute = false; idle.push_back(c); }
        { Case c{"q36: tier holding no expert", p}; c.p.peer_resident = 0; idle.push_back(c); }
        { Case c{"q36: tier beside whole main layers (only the MTP block hybrid)", p}; c.p.main_hybrid = false; idle.push_back(c); }
        for (const Case& c : idle) {
            de::Report q = two_visible();
            de::place_q36(q, c.p);
            const std::string s = de::info_lines(q);
            check(!de::q36_peer_works(c.p) && s.find("INFO device_pci_1=0000:05:00.0 device_experts_1=0\n") != std::string::npos &&
                      s.find("device_stage_1") == std::string::npos, c.what);
        }
        // --peer-device off: a tier left over in the fields counts for nothing and the card gets no experts key
        de::Q36Placement off = p;
        off.peer_flag = -1;
        de::Report o = two_visible();
        de::place_q36(o, off);
        check(!de::q36_peer_works(off) && de::info_lines(o).find("INFO device_pci_1=0000:05:00.0\n") != std::string::npos,
              "q36: --peer-device off names the card only");
        check(o.cards.size() == 2, "q36: --peer-device off adds no entry for the flag's value");
    }
#if !defined(_WIN32)
    {   // measuring() is the manifest's own test: set and not empty
        unsetenv("STRATA_MANIFEST");
        check(!de::measuring(), "unset: off");
        setenv("STRATA_MANIFEST", "", 1);
        check(!de::measuring(), "empty: off");
        setenv("STRATA_MANIFEST", "/tmp/x.json", 1);
        check(de::measuring(), "a file: on");
        unsetenv("STRATA_MANIFEST");
    }
#endif
    std::printf("device_evidence_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
