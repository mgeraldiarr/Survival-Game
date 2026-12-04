"""
Unit Testing untuk memverifikasi ke-4 algoritma Decision-Making NPC berjalan akurat
dalam berbagai skenario Survival Game (Bertahan Hidup, Menghadapi Musuh,
Mengelola Sumber Daya, dan Adaptasi Perubahan Lingkungan).
"""

from __future__ import annotations

import unittest

from ai import BehaviourTreeAI, DecisionTreeAI, FuzzyLogicAI, MarkovSystemAI
from core.game_state import ActionType, TimeOfDay, Weather, WorldPerception
from main import create_survival_world


def make_perception(**overrides) -> WorldPerception:
    base = dict(
        hp=85.0,
        hunger=25.0,
        stamina=85.0,
        food_count=2,
        medkit_count=1,
        material_count=1,
        ammo=5,
        nearest_enemy_dist=25.0,
        nearby_enemy_count=0,
        nearest_enemy_hp=0.0,
        nearest_food_dist=6.0,
        nearest_material_dist=6.0,
        shelter_dist=8.0,
        in_shelter=False,
        weather=Weather.CLEAR,
        time_of_day=TimeOfDay.DAY,
        tick=1,
    )
    base.update(overrides)
    return WorldPerception(**base)


class TestAutonomousNPCAlgorithms(unittest.TestCase):
    """Pengujian fungsional seluruh 4 algoritma AI secara mandiri."""

    def setUp(self) -> None:
        self.controllers = {
            "DecisionTree": DecisionTreeAI(),
            "BehaviourTree": BehaviourTreeAI(),
            "FuzzyLogic": FuzzyLogicAI(),
            "MarkovSystem": MarkovSystemAI(seed=42, stochastic=False),
        }

    def test_critical_hp_emergency_response(self) -> None:
        """Saat HP kritis dan punya medkit, seluruh algoritma harus memprioritaskan HEAL."""
        p = make_perception(hp=22.0, medkit_count=1, nearest_enemy_dist=4.0, nearby_enemy_count=1)
        for name, ai in self.controllers.items():
            res = ai.decide(p)
            self.assertEqual(
                res.action,
                ActionType.HEAL,
                msg=f"{name} gagal memilih HEAL saat HP kritis (memilih {res.action})",
            )

    def test_critical_hp_without_medkit_evades_enemy(self) -> None:
        """Saat HP kritis tanpa medkit dan ada musuh dekat, seluruh algoritma harus FLEE."""
        p = make_perception(hp=20.0, medkit_count=0, nearest_enemy_dist=3.5, nearby_enemy_count=1)
        for name, ai in self.controllers.items():
            res = ai.decide(p)
            self.assertEqual(
                res.action,
                ActionType.FLEE,
                msg=f"{name} gagal memilih FLEE saat sekarat tanpa medkit (memilih {res.action})",
            )

    def test_combat_attack_when_healthy_and_armed(self) -> None:
        """Saat HP tinggi, amunisi tersedia, dan musuh dekat, NPC harus berani ATTACK."""
        p = make_perception(
            hp=90.0, stamina=80.0, ammo=5, nearest_enemy_dist=3.0, nearby_enemy_count=1, nearest_enemy_hp=50.0
        )
        for name, ai in self.controllers.items():
            res = ai.decide(p)
            self.assertEqual(
                res.action,
                ActionType.ATTACK,
                msg=f"{name} gagal memilih ATTACK saat unggul melawan musuh (memilih {res.action})",
            )

    def test_starving_npc_eats_or_forages(self) -> None:
        """Saat kelaparan tinggi di area aman, NPC harus makan (EAT) jika punya stok makanan."""
        p = make_perception(hunger=85.0, food_count=2, nearest_enemy_dist=30.0)
        for name, ai in self.controllers.items():
            res = ai.decide(p)
            self.assertEqual(
                res.action,
                ActionType.EAT,
                msg=f"{name} gagal memilih EAT saat sangat lapar (memilih {res.action})",
            )

    def test_storm_adaptation_seeks_shelter(self) -> None:
        """Saat Badai terjadi dan aman dari musuh/kelaparan ekstrem, NPC harus SEEK_SHELTER."""
        p = make_perception(
            hp=62.0, hunger=25.0, stamina=55.0, weather=Weather.STORM, in_shelter=False, nearest_enemy_dist=30.0
        )
        for name, ai in self.controllers.items():
            res = ai.decide(p)
            self.assertEqual(
                res.action,
                ActionType.SEEK_SHELTER,
                msg=f"{name} gagal beradaptasi mencari shelter saat Badai (memilih {res.action})",
            )

    def test_resource_crafting_when_safe(self) -> None:
        """Saat aman, memiliki material >= 2, dan suplai tipis, NPC merakit suplai."""
        p = make_perception(
            hp=85.0,
            hunger=20.0,
            stamina=85.0,
            food_count=2,
            medkit_count=0,
            material_count=3,
            ammo=1,
            nearest_enemy_dist=30.0,
            weather=Weather.CLEAR,
            time_of_day=TimeOfDay.DAY,
        )
        for name, ai in self.controllers.items():
            res = ai.decide(p)
            self.assertEqual(
                res.action,
                ActionType.CRAFT_SUPPLIES,
                msg=f"{name} gagal merakit suplai saat material cukup (memilih {res.action})",
            )

    def test_markov_probabilities_sum_to_one(self) -> None:
        """Memastikan distribusi probabilitas transisi pada Markov System selalu berjumlah 1.0."""
        markov = MarkovSystemAI(seed=7)
        p = make_perception(weather=Weather.RAIN, nearest_enemy_dist=4.2, nearby_enemy_count=1)
        res = markov.decide(p)
        prob_sum = sum(v for k, v in res.metrics.items() if k.startswith("P_"))
        self.assertAlmostEqual(prob_sum, 1.0, places=3)

    def test_full_world_multi_tick_simulation(self) -> None:
        """Menjalankan simulasi dunia penuh selama 80 tick tanpa error."""
        world = create_survival_world(selected_algo="all", seed=42)
        for _ in range(80):
            world.step()
        self.assertEqual(world.tick, 80)
        self.assertEqual(len(world.npcs), 4)
        # Pastikan setidaknya mayoritas NPC mampu bertahan hidup berkat AI-nya
        alive_count = sum(1 for n in world.npcs if n.alive)
        self.assertGreaterEqual(alive_count, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
