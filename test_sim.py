"""Comprehensive unittest suite for TerraTwin (sim_core.py).

Verifies:
- Mulberry32 PRNG determinism & cross-language reference vectors
- Procedural terrain generation, presets, physical bounds, and friction noise
- Semantic perception confusion probabilities, entropy, and black-ice -> flat bias
- Quadruped gait trade-offs (crawl vs trot vs bound), mass energy scaling, FIFO latency
- Risk-aware safety controller adaptation (gait switching + speed modulation)
- Policy hierarchy (Oracle >= Risk-Aware > Baseline) under Sim2Real domain shift
- Monte Carlo batch reproducibility & Domain Gap JSON report export schema
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

import sim_core


class TestSeededRNG(unittest.TestCase):
    def test_determinism_and_divergence(self) -> None:
        r1 = sim_core.SeededRNG(2027)
        r2 = sim_core.SeededRNG(2027)
        r3 = sim_core.SeededRNG(2028)

        seq1 = [r1.next_u32() for _ in range(16)]
        seq2 = [r2.next_u32() for _ in range(16)]
        seq3 = [r3.next_u32() for _ in range(16)]

        self.assertEqual(seq1, seq2)
        self.assertNotEqual(seq1, seq3)

    def test_mulberry32_reference_values(self) -> None:
        # Exact 32-bit unsigned outputs verified identically in JavaScript index.html
        rng = sim_core.SeededRNG(1337)
        vals = [rng.next_u32() for _ in range(4)]
        self.assertEqual(vals, [792042790, 815997621, 3480950701, 2764880138])
        self.assertEqual(sim_core.derive_seed(2027, 0, 313), 3808655779)

    def test_derive_seed_distinct_and_deterministic(self) -> None:
        s0 = sim_core.derive_seed(42, 0, 101)
        s0_b = sim_core.derive_seed(42, 0, 101)
        self.assertEqual(s0, s0_b)
        seeds = {sim_core.derive_seed(42, i, 313) for i in range(200)}
        self.assertEqual(len(seeds), 200)

    def test_gauss_moments(self) -> None:
        rng = sim_core.SeededRNG(99)
        samples = [rng.gauss(2.0, 0.5) for _ in range(2000)]
        mean = sum(samples) / len(samples)
        var = sum((x - mean) ** 2 for x in samples) / len(samples)
        self.assertAlmostEqual(mean, 2.0, delta=0.06)
        self.assertAlmostEqual(math.sqrt(var), 0.5, delta=0.05)


class TestTerrainWorld(unittest.TestCase):
    def test_reproducible_world_generation(self) -> None:
        dr = sim_core.DomainRandomization()
        w1 = sim_core.TerrainWorld(seed=101, dr=dr, preset="mixed")
        w2 = sim_core.TerrainWorld(seed=101, dr=dr, preset="mixed")
        self.assertEqual(w1.terrain_ids, w2.terrain_ids)
        self.assertEqual(w1.real_mu, w2.real_mu)
        self.assertEqual(w1.waypoints, w2.waypoints)

    def test_physical_bounds_and_staging_pads(self) -> None:
        dr = sim_core.DomainRandomization(friction_noise=0.6)
        w = sim_core.TerrainWorld(seed=777, dr=dr, preset="mixed")
        self.assertEqual(w.sample_cell(*w.start)["terrain_name"], "flat")
        self.assertEqual(w.sample_cell(*w.goal)["terrain_name"], "flat")
        for mu in w.real_mu:
            self.assertGreaterEqual(mu, 0.06)
            self.assertLessEqual(mu, 1.15)
        dist = w.terrain_distribution()
        self.assertAlmostEqual(sum(dist.values()), 1.0, delta=0.01)
        # Mixed proving ground should include multiple distinct terrain classes
        present = [k for k, v in dist.items() if v > 0.0]
        self.assertGreaterEqual(len(present), 5)

    def test_friction_noise_perturbs_real_mu(self) -> None:
        w_nom = sim_core.TerrainWorld(seed=555, dr=sim_core.DomainRandomization.nominal_sim())
        w_noisy = sim_core.TerrainWorld(seed=555, dr=sim_core.DomainRandomization(friction_noise=0.7))

        diff_nom = sum(abs(a - b) for a, b in zip(w_nom.base_mu, w_nom.real_mu))
        diff_noisy = sum(abs(a - b) for a, b in zip(w_noisy.base_mu, w_noisy.real_mu))
        self.assertAlmostEqual(diff_nom, 0.0, places=9)
        self.assertGreater(diff_noisy, 50.0)

    def test_presets_have_distinct_terrain_profiles(self) -> None:
        dr = sim_core.DomainRandomization.nominal_sim()
        alpine = sim_core.TerrainWorld(seed=2027, dr=dr, preset="alpine").terrain_distribution()
        quarry = sim_core.TerrainWorld(seed=2027, dr=dr, preset="quarry").terrain_distribution()
        black_ice = sim_core.TerrainWorld(seed=2027, dr=dr, preset="black_ice").terrain_distribution()

        self.assertGreater(alpine["ice"] + alpine["slope"], quarry["ice"] + quarry["slope"] * 0.5)
        self.assertGreater(quarry["mud"], black_ice["mud"])
        self.assertGreater(black_ice["flat"], quarry["flat"])


class TestSemanticPerception(unittest.TestCase):
    def test_nominal_high_accuracy_low_entropy(self) -> None:
        dr_nom = sim_core.DomainRandomization.nominal_sim()
        world = sim_core.TerrainWorld(seed=2027, dr=dr_nom, preset="mixed")
        rng = sim_core.SeededRNG(10)
        correct = 0
        entropies = []
        total = 300
        for _ in range(total):
            x = rng.uniform(1.0, world.width - 1.0)
            y = rng.uniform(1.0, world.height - 1.0)
            p = sim_core.perceive_terrain(world, x, y, 0.8, dr_nom, rng)
            self.assertAlmostEqual(sum(p["probs"]), 1.0, places=6)
            if p["pred_id"] == p["true_id"]:
                correct += 1
            entropies.append(p["entropy"])

        self.assertGreater(correct / total, 0.95)
        self.assertLess(sum(entropies) / len(entropies), 0.25)

    def test_low_light_causes_confusion_and_black_ice_bias(self) -> None:
        dr_dark = sim_core.DomainRandomization(
            friction_noise=0.2, sensor_noise=0.35, lighting=0.18
        )
        world = sim_core.TerrainWorld(seed=2027, dr=dr_dark, preset="black_ice")
        rng = sim_core.SeededRNG(42)

        # Find all ice cells in world
        ice_coords = []
        for r in range(world.rows):
            for c in range(world.cols):
                if world.terrain_ids[r * world.cols + c] == sim_core.TERRAIN_INDEX["ice"]:
                    ice_coords.append(((c + 0.5) * world.cell_size, (r + 0.5) * world.cell_size))
        self.assertGreater(len(ice_coords), 20)

        mis_as_flat = 0
        mis_other = 0
        correct = 0
        entropies = []
        for x, y in ice_coords:
            p = sim_core.perceive_terrain(world, x, y, 1.5, dr_dark, rng)
            entropies.append(p["entropy"])
            if p["pred_id"] == sim_core.TERRAIN_INDEX["ice"]:
                correct += 1
            elif p["pred_id"] == sim_core.TERRAIN_INDEX["flat"]:
                mis_as_flat += 1
            else:
                mis_other += 1

        # Under low light + sensor noise, black ice has real confusion & mostly flips to flat
        self.assertLess(correct / len(ice_coords), 0.85)
        self.assertGreater(mis_as_flat, mis_other)
        self.assertGreater(sum(entropies) / len(entropies), 0.35)


class TestQuadrupedPhysicsAndPolicies(unittest.TestCase):
    def test_episode_reproducibility(self) -> None:
        dr = sim_core.DomainRandomization()
        w = sim_core.TerrainWorld(seed=88, dr=dr, preset="mixed")
        s1 = sim_core.QuadrupedSimulator(w, policy="risk_aware", episode_seed=123, record_trace=True)
        s2 = sim_core.QuadrupedSimulator(w, policy="risk_aware", episode_seed=123, record_trace=True)
        res1 = s1.run()
        res2 = s2.run()
        self.assertEqual(res1, res2)
        self.assertEqual(s1.trace, s2.trace)

    def test_latency_fifo_queue_length(self) -> None:
        w0 = sim_core.TerrainWorld(seed=1, dr=sim_core.DomainRandomization(latency_ms=0.0))
        w1 = sim_core.TerrainWorld(seed=1, dr=sim_core.DomainRandomization(latency_ms=100.0))
        w2 = sim_core.TerrainWorld(seed=1, dr=sim_core.DomainRandomization(latency_ms=200.0))
        self.assertEqual(sim_core.QuadrupedSimulator(w0).delay_steps, 0)
        self.assertEqual(sim_core.QuadrupedSimulator(w1).delay_steps, 2)
        self.assertEqual(sim_core.QuadrupedSimulator(w2).delay_steps, 4)

    def test_gait_tradeoff_crawl_safer_than_bound_on_ice(self) -> None:
        dr = sim_core.DomainRandomization(friction_noise=0.25, sensor_noise=0.1, latency_ms=50.0, lighting=0.8)
        crawl_falls = 0
        bound_falls = 0
        for i in range(25):
            w = sim_core.TerrainWorld(seed=sim_core.derive_seed(900, i, 7), dr=dr, preset="alpine")
            r_crawl = sim_core.QuadrupedSimulator(w, policy="baseline", episode_seed=i, manual_gait="crawl").run()
            r_bound = sim_core.QuadrupedSimulator(w, policy="baseline", episode_seed=i, manual_gait="bound").run()
            if r_crawl["fell"]:
                crawl_falls += 1
            if r_bound["fell"]:
                bound_falls += 1
        self.assertGreater(bound_falls, crawl_falls)

    def test_mass_increases_energy_consumption(self) -> None:
        dr_light = sim_core.DomainRandomization(friction_noise=0.0, sensor_noise=0.0, latency_ms=0.0, mass_scale=0.80, lighting=1.0)
        dr_heavy = sim_core.DomainRandomization(friction_noise=0.0, sensor_noise=0.0, latency_ms=0.0, mass_scale=1.50, lighting=1.0)
        w_light = sim_core.TerrainWorld(seed=404, dr=dr_light, preset="mixed")
        w_heavy = sim_core.TerrainWorld(seed=404, dr=dr_heavy, preset="mixed")
        res_l = sim_core.QuadrupedSimulator(w_light, policy="oracle", episode_seed=404, manual_gait="trot").run()
        res_h = sim_core.QuadrupedSimulator(w_heavy, policy="oracle", episode_seed=404, manual_gait="trot").run()
        self.assertTrue(res_l["success"])
        self.assertTrue(res_h["success"])
        self.assertGreater(res_h["energy_j"], res_l["energy_j"] * 1.25)

    def test_risk_aware_adapts_gait_under_domain_shift(self) -> None:
        dr_nom = sim_core.DomainRandomization.nominal_sim()
        dr_harsh = sim_core.DomainRandomization(
            friction_noise=0.40, sensor_noise=0.35, latency_ms=130.0, mass_scale=1.25, lighting=0.25
        )
        crawl_nom = []
        crawl_harsh = []
        for i in range(15):
            seed = sim_core.derive_seed(303, i, 11)
            r_n = sim_core.QuadrupedSimulator(
                sim_core.TerrainWorld(seed, dr_nom, "mixed"), policy="risk_aware", episode_seed=i
            ).run()
            r_h = sim_core.QuadrupedSimulator(
                sim_core.TerrainWorld(seed, dr_harsh, "mixed"), policy="risk_aware", episode_seed=i
            ).run()
            crawl_nom.append(r_n["gait_fractions"]["crawl"])
            crawl_harsh.append(r_h["gait_fractions"]["crawl"])
        self.assertGreater(sum(crawl_harsh) / len(crawl_harsh), sum(crawl_nom) / len(crawl_nom) + 0.15)


class TestMonteCarloAndReportExport(unittest.TestCase):
    def test_policy_hierarchy_and_sim2real_gap(self) -> None:
        dr_real = sim_core.DomainRandomization(
            friction_noise=0.35,
            sensor_noise=0.30,
            latency_ms=115.0,
            mass_scale=1.22,
            lighting=0.32,
        )
        report = sim_core.evaluate_monte_carlo(
            master_seed=2027,
            episodes=60,
            dr=dr_real,
            preset="mixed",
            include_nominal_ref=True,
            nominal_ref_episodes=20,
        )
        res_b = report["policy_results"]["baseline"]
        res_r = report["policy_results"]["risk_aware"]
        res_o = report["policy_results"]["oracle"]

        # Nominal sim baseline should perform strongly
        nom_b_sr = report["nominal_sim_reference"]["policies"]["baseline"]["success_rate"]
        self.assertGreaterEqual(nom_b_sr, 0.70)

        # Under Sim2Real shift: Risk-Aware meaningfully improves over Baseline, Oracle is upper bound
        self.assertGreater(res_r["success_rate"], res_b["success_rate"] + 0.10)
        self.assertLess(res_r["fall_rate"], res_b["fall_rate"] - 0.10)
        self.assertGreaterEqual(res_o["success_rate"], res_r["success_rate"] - 0.05)

        gm = report["sim2real_gap_metrics"]
        self.assertGreater(gm["risk_aware_minus_baseline_success"], 0.10)
        self.assertGreater(gm["fall_rate_reduction"], 0.10)

    def test_monte_carlo_determinism_and_json_export(self) -> None:
        dr = sim_core.DomainRandomization(friction_noise=0.25, lighting=0.45)
        r1 = sim_core.evaluate_monte_carlo(master_seed=5150, episodes=12, dr=dr, include_nominal_ref=False)
        r2 = sim_core.evaluate_monte_carlo(master_seed=5150, episodes=12, dr=dr, include_nominal_ref=False)
        self.assertEqual(r1["policy_results"], r2["policy_results"])
        self.assertEqual(r1["episode_samples"], r2["episode_samples"])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "domain_gap_report.json")
            sim_core.export_report_json(r1, out_path)
            self.assertTrue(os.path.exists(out_path))
            with open(out_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            self.assertEqual(loaded["tool"], "TerraTwin")
            self.assertEqual(loaded["schema_version"], sim_core.SCHEMA_VERSION)
            self.assertEqual(loaded["config"]["episodes"], 12)
            self.assertIn("baseline", loaded["policy_results"])
            self.assertIn("risk_aware", loaded["policy_results"])
            self.assertIn("oracle", loaded["policy_results"])
            self.assertEqual(len(loaded["episode_samples"]), 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
