"""
Implementasi Mandiri: DECISION TREE untuk Pengambilan Keputusan NPC Survival Game.
Tanpa library eksternal (100% Pure Python).

Arsitektur:
- TreeNode (kelas abstrak dasar)
- DecisionNode: mengevaluasi fungsi kondisi predikat f(perception) -> bool,
  lalu bercabang ke true_branch atau false_branch sambil mencatat jejak jalur (trace path).
- ActionLeafNode: simpul daun (leaf) yang menghasilkan ActionType final.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, List, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.game_state import (
    AIDecisionResult,
    ActionType,
    TimeOfDay,
    Weather,
    WorldPerception,
)


class TreeNode:
    """Simpul dasar pada struktur pohon keputusan."""

    def evaluate(self, perception: WorldPerception, trace: List[str]) -> ActionType:
        raise NotImplementedError


class ActionLeafNode(TreeNode):
    """Simpul daun (Leaf Node) yang mengembalikan keputusan aksi konkret."""

    def __init__(self, action: ActionType, label: str = "") -> None:
        self.action = action
        self.label = label or action.value

    def evaluate(self, perception: WorldPerception, trace: List[str]) -> ActionType:
        trace.append(f"[ACTION: {self.label}]")
        return self.action


class DecisionNode(TreeNode):
    """
    Simpul keputusan biner (Internal Branch Node).
    Mengevaluasi kondisi boolean terhadap persepsi dunia saat ini.
    """

    def __init__(
        self,
        question: str,
        condition_fn: Callable[[WorldPerception], bool],
        true_branch: TreeNode,
        false_branch: TreeNode,
    ) -> None:
        self.question = question
        self.condition_fn = condition_fn
        self.true_branch = true_branch
        self.false_branch = false_branch

    def evaluate(self, perception: WorldPerception, trace: List[str]) -> ActionType:
        result = self.condition_fn(perception)
        branch_label = "YA" if result else "TIDAK"
        trace.append(f"{self.question}? -> {branch_label}")
        if result:
            return self.true_branch.evaluate(perception, trace)
        return self.false_branch.evaluate(perception, trace)


class DecisionTreeAI:
    """
    Pengendali AI NPC berbasis Decision Tree (Pohon Keputusan Hirarkis).
    Prioritas pohon:
    1. Kondisi Darurat Nyawa (HP Kritis <= 35)
    2. Ancaman Musuh Terdekat (Jarak <= 5.5) -> Serang / Bertahan / Lari
    3. Kebutuhan Kelaparan Mendesak (Hunger >= 65) -> Makan / Cari Makan
    4. Adaptasi Cuaca Badai & Malam Hari -> Berlindung di Shelter
    5. Pemulihan Stamina & Persiapan Crafting Sumber Daya -> Istirahat / Rakit / Kumpul / Jelajah
    """

    def __init__(self) -> None:
        self.root: TreeNode = self._build_survival_tree()

    def _build_survival_tree(self) -> TreeNode:
        # --- Cabang 5: Manajemen Sumber Daya & Eksplorasi (Kondisi Aman) ---
        craft_or_gather_node = DecisionNode(
            question="Material >= 2 & butuh Medkit/Ammo",
            condition_fn=lambda p: p.material_count >= 2 and (p.medkit_count < 2 or p.ammo < 4),
            true_branch=ActionLeafNode(ActionType.CRAFT_SUPPLIES, "Rakit Obat/Amunisi"),
            false_branch=DecisionNode(
                question="Stok Makanan < 2",
                condition_fn=lambda p: p.food_count < 2 and p.nearest_food_dist < 100.0,
                true_branch=ActionLeafNode(ActionType.GATHER_FOOD, "Kumpulkan Makanan Cadangan"),
                false_branch=DecisionNode(
                    question="Stok Material < 3",
                    condition_fn=lambda p: p.material_count < 3 and p.nearest_material_dist < 100.0,
                    true_branch=ActionLeafNode(ActionType.GATHER_MATERIAL, "Kumpulkan Material"),
                    false_branch=ActionLeafNode(ActionType.EXPLORE, "Jelajahi Area"),
                ),
            ),
        )

        stamina_check_node = DecisionNode(
            question="Stamina rendah (< 28)",
            condition_fn=lambda p: p.stamina < 28.0,
            true_branch=ActionLeafNode(ActionType.REST, "Istirahat Pulihkan Stamina"),
            false_branch=craft_or_gather_node,
        )

        # --- Cabang 4: Adaptasi Perubahan Lingkungan (Badai / Malam) ---
        environment_hazard_node = DecisionNode(
            question="Cuaca Badai atau Malam Hari",
            condition_fn=lambda p: p.weather == Weather.STORM
            or (p.time_of_day == TimeOfDay.NIGHT and p.hp < 75.0),
            true_branch=DecisionNode(
                question="Sudah di dalam Shelter",
                condition_fn=lambda p: p.in_shelter,
                true_branch=DecisionNode(
                    question="Bisa merakit suplai di Shelter",
                    condition_fn=lambda p: p.material_count >= 2 and (p.medkit_count < 2 or p.ammo < 6),
                    true_branch=ActionLeafNode(ActionType.CRAFT_SUPPLIES, "Rakit Suplai di Shelter"),
                    false_branch=ActionLeafNode(ActionType.REST, "Bertahan & Istirahat di Shelter"),
                ),
                false_branch=ActionLeafNode(ActionType.SEEK_SHELTER, "Cari Shelter Berlindung"),
            ),
            false_branch=stamina_check_node,
        )

        # --- Cabang 3: Kebutuhan Kelaparan (Hunger Management) ---
        hunger_node = DecisionNode(
            question="Lapar tinggi (Hunger >= 65)",
            condition_fn=lambda p: p.hunger >= 65.0,
            true_branch=DecisionNode(
                question="Punya Makanan di Inventori",
                condition_fn=lambda p: p.food_count > 0,
                true_branch=ActionLeafNode(ActionType.EAT, "Makan dari Inventori"),
                false_branch=ActionLeafNode(ActionType.GATHER_FOOD, "Cari Sumber Makanan Darurat"),
            ),
            false_branch=environment_hazard_node,
        )

        # --- Cabang 2: Menghadapi Musuh (Combat Decision Subtree) ---
        combat_subtree = DecisionNode(
            question="HP kuat (>= 55) & Stamina cukup (>= 25)",
            condition_fn=lambda p: p.hp >= 55.0 and p.stamina >= 25.0,
            true_branch=DecisionNode(
                question="Punya Amunisi atau Musuh sekarat",
                condition_fn=lambda p: p.ammo > 0 or p.nearest_enemy_hp <= 25.0,
                true_branch=DecisionNode(
                    question="Dikeroyok banyak musuh (>= 3)",
                    condition_fn=lambda p: p.nearby_enemy_count >= 3 and p.hp < 80.0,
                    true_branch=ActionLeafNode(ActionType.FLEE, "Mundur Taktis (Kalah Jumlah)"),
                    false_branch=ActionLeafNode(ActionType.ATTACK, "Serang Musuh"),
                ),
                false_branch=DecisionNode(
                    question="Musuh sangat dekat (<= 1.8)",
                    condition_fn=lambda p: p.nearest_enemy_dist <= 1.8,
                    true_branch=ActionLeafNode(ActionType.DEFEND, "Bertahan & Tangkis Serangan"),
                    false_branch=ActionLeafNode(ActionType.FLEE, "Menjauh (Tanpa Amunisi)"),
                ),
            ),
            false_branch=DecisionNode(
                question="Punya Medkit saat terdesak",
                condition_fn=lambda p: p.medkit_count > 0 and p.hp < 50.0,
                true_branch=ActionLeafNode(ActionType.HEAL, "Gunakan Medkit Saat Tempur"),
                false_branch=ActionLeafNode(ActionType.FLEE, "Lari Menyelamatkan Diri"),
            ),
        )

        enemy_threat_node = DecisionNode(
            question="Ada Musuh Dekat (Jarak <= 5.5)",
            condition_fn=lambda p: p.nearest_enemy_dist <= 5.5,
            true_branch=combat_subtree,
            false_branch=hunger_node,
        )

        # --- Cabang 1 (Akar): Keselamatan Nyawa Kritis ---
        root_node = DecisionNode(
            question="HP Kritis (<= 35)",
            condition_fn=lambda p: p.hp <= 35.0,
            true_branch=DecisionNode(
                question="Punya Medkit",
                condition_fn=lambda p: p.medkit_count > 0,
                true_branch=ActionLeafNode(ActionType.HEAL, "Obati Diri Darurat"),
                false_branch=DecisionNode(
                    question="Musuh mengancam (<= 7.0)",
                    condition_fn=lambda p: p.nearest_enemy_dist <= 7.0,
                    true_branch=ActionLeafNode(ActionType.FLEE, "Kabur Darurat (HP Kritis)"),
                    false_branch=ActionLeafNode(ActionType.SEEK_SHELTER, "Menuju Shelter Pemulihan"),
                ),
            ),
            false_branch=enemy_threat_node,
        )

        return root_node

    def decide(self, perception: WorldPerception) -> AIDecisionResult:
        trace: List[str] = []
        action = self.root.evaluate(perception, trace)
        reason_str = " -> ".join(trace)
        return AIDecisionResult(
            action=action,
            reason=reason_str,
            metrics={"tree_depth": float(len(trace) - 1)},
        )


if __name__ == "__main__":
    # Demo mandiri Decision Tree pada beberapa skenario kondisi permainan
    dt = DecisionTreeAI()
    scenarios: List[Tuple[str, WorldPerception]] = [
        (
            "Skenario 1: HP Kritis & Ada Musuh, Punya Medkit",
            WorldPerception(
                hp=25, hunger=40, stamina=60, food_count=1, medkit_count=1,
                material_count=1, ammo=3, nearest_enemy_dist=3.2, nearby_enemy_count=1,
                nearest_enemy_hp=50, nearest_food_dist=8.0, nearest_material_dist=6.0,
                shelter_dist=10.0, in_shelter=False, weather=Weather.CLEAR,
                time_of_day=TimeOfDay.DAY, tick=1,
            ),
        ),
        (
            "Skenario 2: HP Sehat, Musuh Dekat, Punya Amunisi",
            WorldPerception(
                hp=85, hunger=30, stamina=75, food_count=2, medkit_count=1,
                material_count=1, ammo=5, nearest_enemy_dist=3.0, nearby_enemy_count=1,
                nearest_enemy_hp=45, nearest_food_dist=9.0, nearest_material_dist=5.0,
                shelter_dist=12.0, in_shelter=False, weather=Weather.CLEAR,
                time_of_day=TimeOfDay.DAY, tick=5,
            ),
        ),
        (
            "Skenario 3: Aman dari Musuh, Cuaca Badai di Luar Shelter",
            WorldPerception(
                hp=78, hunger=35, stamina=65, food_count=2, medkit_count=1,
                material_count=2, ammo=4, nearest_enemy_dist=25.0, nearby_enemy_count=0,
                nearest_enemy_hp=0, nearest_food_dist=5.0, nearest_material_dist=4.0,
                shelter_dist=6.5, in_shelter=False, weather=Weather.STORM,
                time_of_day=TimeOfDay.DUSK, tick=16,
            ),
        ),
    ]

    print("=" * 72)
    print("DEMO MANDIRI: DECISION TREE SURVIVAL AI")
    print("=" * 72)
    for title, perc in scenarios:
        res = dt.decide(perc)
        print(f"\n{title}")
        print(f"  Keputusan : {res.action.value}")
        print(f"  Jalur Tree: {res.reason}")
