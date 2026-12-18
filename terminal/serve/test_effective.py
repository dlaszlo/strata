"""Offline tests of the startup evidence attached to engine placement."""

import unittest

from serve.server_parts.effective import observe_settings


LOG = "logs/engine-engine-01-0001.log"
PROTOCOL = "logs/protocol-engine-01-0001.log"
NATIVE = "logs/native-engine-01-0001-startup.json"

# The Qwen4 shakeout log's final allocations and stage plan, with its planning and loan lines.
QWEN4_PRIMARY = "strata generate: expert cache 2560 slots, 4.53 GiB of VRAM; policy is"
QWEN4_STAGE = ("strata generate: layer split: CUDA1 runs layers 10-39, expert cache 4610 slots "
               "(9.24 GiB), 4610 of its 7680 profiled pairs; slot 0 verified")
QWEN4_LOG = (
    "strata generate: expert cache auto: 6.03 GiB free, 512 MiB reserved (+0 MiB for the draft head, "
    "+256 MiB for what is allocated after the cache) -> 2560 slots",
    QWEN4_PRIMARY,
    "strata generate: layer split, CUDA1: 10.09 GiB free of 15.57, room for experts 9.24 GiB",
    QWEN4_STAGE,
    "strata generate: layer split: CUDA0 runs layers 0-9",
    "strata serve: the prompt path borrows 1464 CUDA0 cache slots (2.59 GiB)",
    "strata serve:   CUDA1 prompt path borrows 1295 of its 4610 slots (2.59 GiB)",
    "strata serve: layer split: layers 0-9 (CUDA0), 10-39 (CUDA1), one hand-off per window",
)


def observe(*lines, native=None, info=None, protocol=(), ready=None):
    values, _ = observe_settings(info or {}, ready, native, "\n".join(lines), protocol, LOG, PROTOCOL, NATIVE)
    return values


class LaunchEnvironment(unittest.TestCase):
    def test_preflight_sees_the_actual_child_environment(self):
        from unittest.mock import Mock, patch
        from serve import server

        measurement = Mock()
        env = {"HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "1"}
        with patch.object(server, "engine_args", return_value=["--serve"]), \
                patch.object(server, "child_env", side_effect=AssertionError("environment rebuilt")):
            server.measured_engine_args({"cwd": "."}, "engine", measurement, "replica-1", env)
        measurement.preflight.assert_called_once_with("engine", ".", env, role="replica-1")


class ExpertPlacementTests(unittest.TestCase):
    def assert_counts(self, values, counts, *evidence):
        feature = values["placement.expert_counts"]
        self.assertEqual(feature["effective"], counts)
        self.assertEqual(feature["evidence"], list(evidence))

    def test_qwen4_layer_split_records_both_cards_with_their_lines(self):
        native = {"engine": {"device_stage_0": "0", "device_stage_1": "1"},
                  "budgets": {"expert_slots_primary": 2560, "expert_slots_all": 7170}, "paths": []}
        for manifest in (None, native):
            with self.subTest(manifest=manifest is not None):
                values = observe(*QWEN4_LOG, native=manifest)
                self.assert_counts(values, {"CUDA0": 2560, "CUDA1": 4610}, f"{LOG}:2", f"{LOG}:4")
                self.assertEqual(values["placement.stages"]["evidence"], [f"{LOG}:8"])

    def test_single_gpu_defaults_to_cuda0(self):
        self.assert_counts(observe(QWEN4_PRIMARY), {"CUDA0": 2560}, f"{LOG}:1")

    def test_native_helper_caches_use_reported_ordinals(self):
        values = observe(QWEN4_PRIMARY, QWEN4_STAGE,
                         "strata generate: CUDA3: 850 additional experts, 1.50 GiB; results return through pinned host rows")
        self.assert_counts(values, {"CUDA0": 2560, "CUDA1": 4610, "CUDA3": 850}, f"{LOG}:1", f"{LOG}:2", f"{LOG}:3")

    def test_native_peer_uses_its_ordinal_and_the_primary_override(self):
        values = observe("strata generate: primary device from STRATA_PRIMARY_DEVICE: CUDA2", QWEN4_PRIMARY,
                         "strata generate: peer GPU 3: 850 experts, 1.50 GiB (filled in 1.0 s); with the primary's "
                         "2560 that is 3410 of 10240 on the GPUs")
        self.assert_counts(values, {"CUDA2": 2560, "CUDA3": 850}, f"{LOG}:2", f"{LOG}:3")

    def test_native_primary_zero_has_structured_evidence_even_without_a_cache_line(self):
        native = {"engine": {"device_stage_2": "0", "device_stage_3": "1", "device_stage_4": "2"},
                  "budgets": {"expert_slots_primary": 0, "expert_slots_all": 4610}, "paths": []}
        self.assert_counts(observe(native=native), {"CUDA2": 0}, NATIVE)
        self.assert_counts(observe(info={"expert_slots_primary": 0, "expert_slots": 4610},
                                   protocol=["INFO expert_slots_primary=0 expert_slots=4610\n"]),
                           {"CUDA0": 0}, f"{PROTOCOL}:1")

    def test_hy4_multi_gpu_keeps_zero_expert_devices(self):
        values = observe("[load] peer GPU3 free 0.75 GiB <= required reserve 1.00 GiB (chunk=2048); placing 0 experts on GPU3",
                         "[load] multi-GPU experts (3 GPUs): total 3180 in VRAM (8.00 GB: GPU2=1080/3.00GB, "
                         "GPU3=0/0.00GB, GPU0=2100/5.00GB), 16000 in RAM (40.00 GB), 1812 on SSD (5.00 GB), 6.0 s")
        self.assert_counts(values, {"CUDA2": 1080, "CUDA3": 0, "CUDA0": 2100}, f"{LOG}:2")

    def test_hy4_four_tier_counts_primary_static_and_adaptive_slots(self):
        values = observe("[load] experts 4-tier: 0 static VRAM (0.00 GB) + 850 adaptive VRAM slots (1.50 GB) = "
                         "1.50 GB VRAM, 16000 in RAM (CPU) (40.00 GB), 4142 on SSD (5.00 GB), 6.0 s",
                         info={"device_stage_2": 0})
        self.assert_counts(values, {"CUDA2": 850}, f"{LOG}:1")

    def test_hy4_explicit_zero_messages(self):
        values = observe("[load] low-VRAM GPU (3.0 GiB free): trunk (2.20 GB) in pinned mapped host RAM -> 0 VRAM expert slots",
                         "[load] peer GPU3 free 0.75 GiB <= required reserve 1.00 GiB (chunk=2048); placing 0 experts on GPU3",
                         info={"device_stage_2": 0})
        self.assert_counts(values, {"CUDA2": 0, "CUDA3": 0}, f"{LOG}:1", f"{LOG}:2")

    def test_inkling_layer_split_and_expert_parallel(self):
        split = ("[InkCUDA] Loaded model (build, fmt=gguf) [cuda-ls 3 stages]: trunk=3.00 GB (1.00s), "
                 "experts=500+2000 GPU / 500 host (2.00s, hyb=1): GPU2(L0..9,500exp) GPU3(L10..29,2000exp) GPU1(L30..39,0exp)")
        parallel = ("[InkCUDA] Loaded model (build, fmt=gguf): trunk=3.00 GB (1.00s), "
                    "experts=2000 GPU2 + 0 GPU3 / 1000 host (2.00s, ep2=1, p2p=1, hyb=1), sm120_tc=1")
        self.assert_counts(observe(split), {"CUDA2": 500, "CUDA3": 2000, "CUDA1": 0}, f"{LOG}:1")
        self.assert_counts(observe(parallel), {"CUDA2": 2000, "CUDA3": 0}, f"{LOG}:1")
        self.assert_counts(observe(parallel.replace("GPU3", "GPU-1")), {"CUDA2": 2000}, f"{LOG}:1")

    def test_qwen36_primary_protocol_and_peer_lines(self):
        protocol = ["INFO expert_slots=2048 experts=10240 expert_cache_mib=3200\n"]
        for line in (
            "strata-q36: CUDA2: 1024 experts, 1.58 GiB on the second card "
            "(32 of 320 per layer, 512 MiB kept free there, after card 0's first 64)",
            "strata-q36: expert split: 64 of 320 slots per layer on card 0, 32 on card 2 "
            "(1024 pairs, 1.58 GiB, 512 MiB kept free there), 224 on the CPU pool",
            "strata-q36: tier: card 0 64 experts per layer resident (3.13 GiB), card 2 32 per layer "
            "(1.58 GiB, 1024 pairs); P2P yes (0->2 1, 2->0 1)",
        ):
            with self.subTest(line=line):
                self.assert_counts(observe(line, protocol=protocol), {"CUDA0": 2048, "CUDA2": 1024},
                                   f"{LOG}:1", f"{PROTOCOL}:1")
        # only the MTP block hybrid: the tier stays closed beside whole main layers
        self.assert_counts(observe("strata-q36: CUDA2: card 0 holds every main layer's expert (the tier serves main layers "
                                   "only), nothing to place on the second card",
                                   protocol=["INFO expert_slots=10240 experts=10240 expert_cache_mib=16000\n"]),
                           {"CUDA0": 10240, "CUDA2": 0}, f"{LOG}:1", f"{PROTOCOL}:1")
        self.assert_counts(observe("strata-q36: CUDA2: card 0 holds every expert, nothing to place on the second card",
                                   protocol=["INFO expert_slots=10240 experts=10240 expert_cache_mib=16000\n"]),
                           {"CUDA0": 10240, "CUDA2": 0}, f"{LOG}:1", f"{PROTOCOL}:1")

    def test_inkling_native_single_card_load_names_the_primary(self):
        line = ("[InkCUDA] Loaded /m/Inkling-2-Mini-SQv2-20.strata (sq20): trunk=2.10 GB (1.00s), experts=2900 VRAM / 172 host "
                "(3.00s, hyb=1, promo=0, pf_buf=64MB), sm120_tc=0, screen=1")
        self.assert_counts(observe(line), {"CUDA0": 2900}, f"{LOG}:1")
        self.assert_counts(observe(line, info={"device_stage_1": 0}), {"CUDA1": 2900}, f"{LOG}:1")

    def test_estimates_and_unassigned_totals_do_not_supply_counts(self):
        values = observe(QWEN4_LOG[0], QWEN4_LOG[2], *QWEN4_LOG[4:],
                         "strata generate: layer split, CUDA1 expert cache: out of memory; trying 900 of 1000 slots (try 1 of 3)",
                         native={"engine": {}, "budgets": {"expert_slots_all": 7170}, "paths": []})
        self.assertNotIn("placement.expert_counts", values)

    def test_vision_logs_do_not_supply_expert_placement(self):
        self.assertNotIn("placement.expert_counts", observe(*QWEN4_LOG, ready={"vision_reader": "other"}))


class EngineReportedCardTests(unittest.TestCase):
    """strata-inkling and the qwen35moe engine report their cards in INFO lines before READY (measured runs)."""

    INKLING_SPLIT = [
        "INFO device_pci_0=0000:05:00.0 device_stage_0=1 device_layers_0=14-23 device_experts_0=1280\n",
        "INFO device_pci_1=0000:01:00.0 device_stage_1=0 device_layers_1=0-13 device_experts_1=1792\n",
    ]
    INKLING_SPLIT_INFO = {"device_pci_0": "0000:05:00.0", "device_stage_0": 1, "device_layers_0": "14-23",
                          "device_experts_0": 1280, "device_pci_1": "0000:01:00.0", "device_stage_1": 0,
                          "device_layers_1": "0-13", "device_experts_1": 1792}

    def test_inkling_layer_split_counts_and_stages_from_info(self):
        values = observe(info=self.INKLING_SPLIT_INFO, protocol=self.INKLING_SPLIT)
        self.assertEqual(values["placement.expert_counts"]["effective"], {"CUDA0": 1280, "CUDA1": 1792})
        self.assertEqual(values["placement.expert_counts"]["evidence"], [f"{PROTOCOL}:1", f"{PROTOCOL}:2"])
        self.assertEqual(values["placement.stages"]["effective"], [
            {"stage": 0, "layer_start": 0, "layer_end": 13, "engine_ordinal": 1},
            {"stage": 1, "layer_start": 14, "layer_end": 23, "engine_ordinal": 0}])
        self.assertEqual(values["placement.stages"]["evidence"], [f"{PROTOCOL}:2", f"{PROTOCOL}:1"])

    def test_reported_counts_win_over_log_lines_and_keep_zeros(self):
        # the qwen35moe peer whose compute buffers did not fit: the log names its resident experts, the engine reports 0
        log = ("strata-q36: CUDA1: 1024 experts, 1.58 GiB on the second card "
               "(32 of 256 per layer, 600 MiB kept free there, after card 0's first 64)")
        protocol = ["INFO expert_slots=2560 experts=10240 expert_cache_mib=4000\n",
                    "INFO device_pci_0=0000:01:00.0 device_stage_0=0 device_layers_0=0-39 device_experts_0=2560\n",
                    "INFO device_pci_1=0000:05:00.0 device_experts_1=0\n"]
        info = {"expert_slots": 2560, "experts": 10240, "expert_cache_mib": 4000, "device_pci_0": "0000:01:00.0",
                "device_stage_0": 0, "device_layers_0": "0-39", "device_experts_0": 2560,
                "device_pci_1": "0000:05:00.0", "device_experts_1": 0}
        values = observe(log, info=info, protocol=protocol)
        self.assertEqual(values["placement.expert_counts"]["effective"], {"CUDA0": 2560, "CUDA1": 0})
        # (the log line named CUDA1 first; the reported value replaced it in place)
        self.assertEqual(values["placement.expert_counts"]["evidence"], [f"{PROTOCOL}:3", f"{PROTOCOL}:2"])
        self.assertNotIn("placement.stages", values)   # one card runs layers: no split plan

    def test_counts_from_the_native_manifest_keys_too(self):
        native = {"engine": {"device_stage_0": "0", "device_experts_0": "7", "device_experts_2": "0"},
                  "budgets": {}, "paths": []}
        values = observe(native=native)
        self.assertEqual(values["placement.expert_counts"]["effective"], {"CUDA0": 7, "CUDA2": 0})
        self.assertEqual(values["placement.expert_counts"]["evidence"], [NATIVE])

    def test_malformed_counts_are_ignored(self):
        values = observe(info={"device_experts_0": "-3", "device_experts_1": "many", "device_experts_x": 4})
        self.assertNotIn("placement.expert_counts", values)
        # the server's own INFO parser stores "-3" as the int -3: a negative count is still no count
        values = observe(info={"device_experts_0": -3})
        self.assertNotIn("placement.expert_counts", values)

    def test_log_stage_plan_wins_over_reported_layers(self):
        values = observe(*QWEN4_LOG, info={"device_stage_0": 0, "device_layers_0": "0-4",
                                           "device_stage_1": 1, "device_layers_1": "5-39"})
        self.assertEqual(values["placement.stages"]["evidence"], [f"{LOG}:8"])
        self.assertEqual(values["placement.stages"]["effective"][0]["layer_end"], 9)


class DeviceStagePlanTests(unittest.TestCase):
    def parse(self, engine):
        from serve.server_parts.engines import parse_device_stages
        return parse_device_stages(engine)

    def test_two_and_three_stages(self):
        self.assertEqual(self.parse({"device_stage_1": 0, "device_layers_1": "0-13",
                                     "device_stage_0": "1", "device_layers_0": "14-23"}),
                         [{"stage": 0, "layer_start": 0, "layer_end": 13, "engine_ordinal": 1},
                          {"stage": 1, "layer_start": 14, "layer_end": 23, "engine_ordinal": 0}])
        three = {"device_stage_2": 0, "device_layers_2": "0-9", "device_stage_3": 1, "device_layers_3": "10-29",
                 "device_stage_1": 2, "device_layers_1": "30-39", "device_pci_1": "0000:01:00.0"}
        self.assertEqual([row["engine_ordinal"] for row in self.parse(three)], [2, 3, 1])

    def test_not_a_plan(self):
        for engine in (
            {},
            {"device_stage_0": 0, "device_layers_0": "0-23"},                                     # one card
            {"device_stage_0": 0, "device_layers_0": "0-9", "device_stage_1": 1, "device_layers_1": "11-23"},   # gap
            {"device_stage_0": 0, "device_layers_0": "0-9", "device_stage_1": 2, "device_layers_1": "10-23"},   # stage 1 missing
            {"device_stage_0": 0, "device_layers_0": "0-9", "device_layers_1": "10-23"},          # no stage
            {"device_stage_0": 1, "device_layers_0": "10-23", "device_layers_1": "0-9"},          # no stage, the only defect
            {"device_stage_0": 0, "device_layers_0": "0-9", "device_stage_1": 1, "device_layers_1": "x"},       # no range
            {"device_stage_0": 0, "device_layers_0": "0-9", "device_stage_1": 1, "device_layers_1": "12-10"},   # backwards
            {"device_stage_0": 0, "device_layers_0": "1-9", "device_stage_1": 1, "device_layers_1": "10-23"},   # not from 0
        ):
            with self.subTest(engine=engine):
                self.assertIsNone(self.parse(engine))


class RuntimeDeviceInfoTests(unittest.TestCase):
    """The INFO lines as the server's own parser stores them, read by the runtime device check."""

    def info(self, *lines):
        from serve.server import StrataEngine

        holder = type("Holder", (), {"info": {}})()
        for line in lines:
            StrataEngine._update_info(holder, line.rstrip("\n"))
        return holder.info

    def test_inkling_two_card_split_maps_every_selected_ordinal(self):
        from serve.server_parts.buildcheck import runtime_devices

        info = self.info(*EngineReportedCardTests.INKLING_SPLIT, "INFO cuda_compile_version=13000 cuda_runtime_version=13000")
        self.assertEqual(info, {**EngineReportedCardTests.INKLING_SPLIT_INFO,
                                "cuda_compile_version": 13000, "cuda_runtime_version": 13000})
        self.assertEqual(runtime_devices(info, ["strata-inkling", "--gpus", "1,0", "--layer-split", "auto"]), [
            {"engine_index": 0, "pci_bus_id": "0000:05:00.0", "stage": 1, "role": "helper"},
            {"engine_index": 1, "pci_bus_id": "0000:01:00.0", "stage": 0, "role": "main"}])

    def test_qwen36_peer_without_work_is_visible_with_zero_experts(self):
        from serve.server_parts.buildcheck import runtime_devices

        lines = ("INFO device_pci_0=0000:01:00.0 device_stage_0=0 device_layers_0=0-39 device_experts_0=2560",
                 "INFO device_pci_1=0000:05:00.0 device_experts_1=0")
        info = self.info(*lines)
        self.assertEqual(runtime_devices(info, ["strata", "--native", "m.gguf", "--peer-device", "1"]), [
            {"engine_index": 0, "pci_bus_id": "0000:01:00.0", "stage": 0, "role": "main"},
            {"engine_index": 1, "pci_bus_id": "0000:05:00.0", "stage": None, "role": "visible"}])
        values = observe(info=info, protocol=[line + "\n" for line in lines])
        self.assertEqual(values["placement.expert_counts"]["effective"], {"CUDA0": 2560, "CUDA1": 0})
