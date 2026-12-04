"""
Implementasi Mandiri: BEHAVIOUR TREE (BT) untuk Pengambilan Keputusan NPC Survival Game.
Tanpa library eksternal (100% Pure Python).

Komponen Arsitektur Behaviour Tree yang dikembangkan mandiri:
- NodeStatus: SUCCESS, FAILURE, RUNNING
- Blackboard: memori bersama (shared memory) antar node untuk menyimpan state & komitmen tugas
- Composite Nodes:
    * Selector ([?]): mengeksekusi anak dari kiri ke kanan sampai ada yang SUCCESS / RUNNING
    * Sequence ([->]): mengeksekusi anak berurutan selama semuanya SUCCESS
- Decorator Nodes:
    * Inverter ([!]): membalik SUCCESS <-> FAILURE (RUNNING tetap RUNNING)
    * CooldownDecorator: membatasi frekuensi eksekusi sub-cabang tertentu
- Leaf Nodes:
    * ConditionNode: memeriksa kondisi persepsi dunia/blackboard
    * BTActionNode: menetapkan aksi NPC & mendukung status multi-tick RUNNING
"""

from __future__ import annotations

import sys
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.game_state import (
    AIDecisionResult,
    ActionType,
    TimeOfDay,
    Weather,
    WorldPerception,
)


class NodeStatus(Enum):
    """Status kembalian standar setiap simpul Behaviour Tree."""
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RUNNING = "RUNNING"


class Blackboard:
    """Memori kerja internal (Blackboard) milik satu agen Behaviour Tree."""

    def __init__(self) -> None:
        self.data: Dict[str, Any] = {
            "selected_action": ActionType.EXPLORE,
            "active_branch": "Idle",
            "running_node": None,
            "running_ticks": 0,
            "trace": [],
            "cooldowns": {},
        }

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value


class BTNode:
    """Kelas dasar seluruh simpul pada Behaviour Tree."""

    def __init__(self, name: str) -> None:
        self.name = name

    def tick(self, perception: WorldPerception, bb: Blackboard) -> NodeStatus:
        raise NotImplementedError


class Selector(BTNode):
    """
    Composite Fallback / Selector Node [?].
    Mencoba setiap child secara berurutan (prioritas tertinggi di kiri).
    Berhenti dan mengembalikan SUCCESS atau RUNNING segera saat salah satu child berhasil/berjalan.
    """

    def __init__(self, name: str, children: List[BTNode]) -> None:
        super().__init__(name)
        self.children = children

    def tick(self, perception: WorldPerception, bb: Blackboard) -> NodeStatus:
        for child in self.children:
            status = child.tick(perception, bb)
            if status in (NodeStatus.SUCCESS, NodeStatus.RUNNING):
                bb.data["trace"].append(f"[? {self.name} -> {child.name}:{status.value}]")
                return status
        return NodeStatus.FAILURE


class Sequence(BTNode):
    """
    Composite Sequence Node [->].
    Menjalankan semua child dari kiri ke kanan.
    Langsung gagal (FAILURE) jika ada satu child gagal, atau tertunda (RUNNING) jika masih berjalan.
    """

    def __init__(self, name: str, children: List[BTNode]) -> None:
        super().__init__(name)
        self.children = children

    def tick(self, perception: WorldPerception, bb: Blackboard) -> NodeStatus:
        for child in self.children:
            status = child.tick(perception, bb)
            if status != NodeStatus.SUCCESS:
                if status == NodeStatus.RUNNING:
                    bb.data["trace"].append(f"[-> {self.name} (RUNNING pada {child.name})]")
                return status
        bb.data["trace"].append(f"[-> {self.name}:SUCCESS]")
        return NodeStatus.SUCCESS


class Inverter(BTNode):
    """Decorator Node yang membalik hasil SUCCESS menjadi FAILURE dan sebaliknya."""

    def __init__(self, name: str, child: BTNode) -> None:
        super().__init__(name)
        self.child = child

    def tick(self, perception: WorldPerception, bb: Blackboard) -> NodeStatus:
        status = self.child.tick(perception, bb)
        if status == NodeStatus.SUCCESS:
            return NodeStatus.FAILURE
        if status == NodeStatus.FAILURE:
            return NodeStatus.SUCCESS
        return NodeStatus.RUNNING


class CooldownDecorator(BTNode):
    """Decorator Node untuk mencegah eksekusi berulang sebelum jeda tick berakhir."""

    def __init__(self, name: str, cooldown_ticks: int, child: BTNode) -> None:
        super().__init__(name)
        self.cooldown_ticks = cooldown_ticks
        self.child = child

    def tick(self, perception: WorldPerception, bb: Blackboard) -> NodeStatus:
        cooldowns: Dict[str, int] = bb.data["cooldowns"]
        ready_tick = cooldowns.get(self.name, -999)
        if perception.tick < ready_tick:
            return NodeStatus.FAILURE

        status = self.child.tick(perception, bb)
        if status == NodeStatus.SUCCESS:
            cooldowns[self.name] = perception.tick + self.cooldown_ticks
        return status


class ConditionNode(BTNode):
    """Leaf Node yang memeriksa kondisi sensor lingkungan/internal NPC."""

    def __init__(self, name: str, predicate: Callable[[WorldPerception, Blackboard], bool]) -> None:
        super().__init__(name)
        self.predicate = predicate

    def tick(self, perception: WorldPerception, bb: Blackboard) -> NodeStatus:
        if self.predicate(perception, bb):
            return NodeStatus.SUCCESS
        return NodeStatus.FAILURE


class BTActionNode(BTNode):
    """
    Leaf Node pengeksekusi aksi.
    Mendukung status RUNNING selama `duration_ticks` atau sampai kondisi selesai terpenuhi,
    namun tetap reaktif (dapat diinterupsi cabang prioritas lebih tinggi pada Selector utama).
    """

    def __init__(
        self,
        name: str,
        action: ActionType,
        duration_ticks: int = 1,
        completion_check: Optional[Callable[[WorldPerception], bool]] = None,
    ) -> None:
        super().__init__(name)
        self.action = action
        self.duration_ticks = duration_ticks
        self.completion_check = completion_check

    def tick(self, perception: WorldPerception, bb: Blackboard) -> NodeStatus:
        bb.set("selected_action", self.action)
        bb.set("active_branch", self.name)

        if self.duration_ticks <= 1:
            bb.set("running_node", None)
            bb.set("running_ticks", 0)
            bb.data["trace"].append(f"Action({self.name} -> {self.action.name}:SUCCESS)")
            return NodeStatus.SUCCESS

        # Multi-tick RUNNING behaviour
        if bb.get("running_node") != self.name:
            bb.set("running_node", self.name)
            bb.set("running_ticks", 1)
        else:
            bb.set("running_ticks", bb.get("running_ticks", 0) + 1)

        done_by_goal = self.completion_check(perception) if self.completion_check else False
        done_by_time = bb.get("running_ticks", 0) >= self.duration_ticks

        if done_by_goal or done_by_time:
            bb.set("running_node", None)
            bb.set("running_ticks", 0)
            bb.data["trace"].append(f"Action({self.name} -> {self.action.name}:SUCCESS)")
            return NodeStatus.SUCCESS

        bb.data["trace"].append(
            f"Action({self.name} -> {self.action.name}:RUNNING {bb.get('running_ticks')}/{self.duration_ticks})"
        )
        return NodeStatus.RUNNING


class BehaviourTreeAI:
    """
    Pengendali Otonom NPC menggunakan Arsitektur Behaviour Tree Reaktif.
    Urutan prioritas cabang utama pada Root Selector:
    1. Emergency Survival Sequence (Heal saat kritis / Kabur saat sekarat)
    2. Tactical Combat Selector (Serang jika unggul, Bertahan jarak dekat, atau Mundur taktis)
    3. Vital Hunger & Stamina Sequence (Makan, Cari Makan multi-tick RUNNING, Istirahat)
    4. Dynamic Environment Adaptation (Masuk Shelter saat Badai/Malam & Rakit Suplai)
    5. Proactive Resource & Exploration Selector (Rakit Obat/Amunisi, Kumpul Material, Patroli)
    """

    def __init__(self) -> None:
        self.blackboard = Blackboard()
        self.root: BTNode = self._construct_behaviour_tree()

    def _construct_behaviour_tree(self) -> BTNode:
        # 1. Cabang Darurat Keselamatan (Emergency Survival)
        emergency_heal = Sequence(
            "Darurat_Obati_Diri",
            [
                ConditionNode("HP_Sangat_Rendah", lambda p, _: p.hp <= 38.0),
                ConditionNode("Punya_Medkit", lambda p, _: p.medkit_count > 0),
                CooldownDecorator("Cooldown_Heal", 2, BTActionNode("Pakai_Medkit", ActionType.HEAL)),
            ],
        )

        emergency_flee = Sequence(
            "Darurat_Lari",
            [
                ConditionNode("HP_Kritis", lambda p, _: p.hp <= 35.0),
                ConditionNode("Musuh_Mengancam", lambda p, _: p.nearest_enemy_dist <= 7.5),
                BTActionNode("Kabur_Darurat", ActionType.FLEE, duration_ticks=2),
            ],
        )

        emergency_branch = Selector("Prioritas_1_Darurat", [emergency_heal, emergency_flee])

        # 2. Cabang Pertempuran Taktis (Combat Engagement)
        engage_attack = Sequence(
            "Serang_Agresif",
            [
                ConditionNode("HP_Cukup_Tempur", lambda p, _: p.hp >= 50.0),
                ConditionNode("Stamina_Cukup", lambda p, _: p.stamina >= 22.0),
                ConditionNode(
                    "Unggul_Senjata_Atau_Musuh_Lemah",
                    lambda p, _: p.ammo > 0 or p.nearest_enemy_hp <= 28.0,
                ),
                Inverter(
                    "Tidak_Dikeroyok_Parah",
                    ConditionNode("Kalah_Jumlah", lambda p, _: p.nearby_enemy_count >= 3 and p.hp < 75.0),
                ),
                BTActionNode("Eksekusi_Serang", ActionType.ATTACK),
            ],
        )

        close_defend = Sequence(
            "Tangkis_Jarak_Dekat",
            [
                ConditionNode("Musuh_Menempel", lambda p, _: p.nearest_enemy_dist <= 1.8),
                ConditionNode("HP_Masih_Kuat", lambda p, _: p.hp >= 42.0),
                BTActionNode("Bertahan_Aktif", ActionType.DEFEND),
            ],
        )

        tactical_retreat = BTActionNode("Mundur_Taktis", ActionType.FLEE, duration_ticks=2)

        combat_branch = Sequence(
            "Prioritas_2_Hadapi_Musuh",
            [
                ConditionNode("Musuh_Dalam_Radius", lambda p, _: p.nearest_enemy_dist <= 5.8),
                Selector("Pilih_Taktik_Tempur", [engage_attack, close_defend, tactical_retreat]),
            ],
        )

        # 3. Cabang Pemenuhan Kebutuhan Vital (Kelaparan & Kelelahan)
        eat_now = Sequence(
            "Makan_Langsung",
            [
                ConditionNode("Lapar_Tinggi", lambda p, _: p.hunger >= 60.0),
                ConditionNode("Ada_Stok_Makanan", lambda p, _: p.food_count > 0),
                BTActionNode("Konsumsi_Makanan", ActionType.EAT),
            ],
        )

        forage_urgent = Sequence(
            "Cari_Makan_Mendesak",
            [
                ConditionNode("Lapar_Tanpa_Stok", lambda p, _: p.hunger >= 58.0 and p.food_count == 0),
                ConditionNode("Ada_Makanan_Di_Peta", lambda p, _: p.nearest_food_dist < 100.0),
                BTActionNode(
                    "Berburu_Makanan",
                    ActionType.GATHER_FOOD,
                    duration_ticks=3,
                    completion_check=lambda p: p.food_count >= 1,
                ),
            ],
        )

        recover_stamina = Sequence(
            "Pulihkan_Stamina",
            [
                ConditionNode("Stamina_Kritis", lambda p, _: p.stamina <= 24.0),
                BTActionNode("Istirahat_Sejenak", ActionType.REST, duration_ticks=2),
            ],
        )

        vital_needs_branch = Selector(
            "Prioritas_3_Kebutuhan_Vital", [eat_now, forage_urgent, recover_stamina]
        )

        # 4. Cabang Adaptasi Lingkungan (Badai & Malam Hari)
        shelter_craft_or_rest = Selector(
            "Aktivitas_Dalam_Shelter",
            [
                Sequence(
                    "Rakit_Saat_Berlindung",
                    [
                        ConditionNode("Bahan_Cukup", lambda p, _: p.material_count >= 2),
                        ConditionNode("Butuh_Suplai", lambda p, _: p.medkit_count < 2 or p.ammo < 6),
                        BTActionNode("Rakit_Di_Shelter", ActionType.CRAFT_SUPPLIES),
                    ],
                ),
                BTActionNode("Istirahat_Aman_Shelter", ActionType.REST),
            ],
        )

        env_adaptation_branch = Sequence(
            "Prioritas_4_Adaptasi_Cuaca_Malam",
            [
                ConditionNode(
                    "Cuaca_Ekstrem_Atau_Malam",
                    lambda p, _: p.weather == Weather.STORM
                    or (p.time_of_day == TimeOfDay.NIGHT and (p.hp < 80.0 or p.stamina < 60.0)),
                ),
                Selector(
                    "Cek_Posisi_Shelter",
                    [
                        Sequence(
                            "Sudah_Di_Shelter",
                            [
                                ConditionNode("Di_Dalam_Shelter", lambda p, _: p.in_shelter),
                                shelter_craft_or_rest,
                            ],
                        ),
                        BTActionNode(
                            "Menuju_Shelter",
                            ActionType.SEEK_SHELTER,
                            duration_ticks=3,
                            completion_check=lambda p: p.in_shelter,
                        ),
                    ],
                ),
            ],
        )

        # 5. Cabang Manajemen Sumber Daya Proaktif & Eksplorasi
        proactive_craft = Sequence(
            "Rakit_Persediaan",
            [
                ConditionNode("Material_Siap", lambda p, _: p.material_count >= 2),
                ConditionNode("Suplai_Kurang", lambda p, _: p.medkit_count < 2 or p.ammo < 5),
                BTActionNode("Rakit_Suplai", ActionType.CRAFT_SUPPLIES),
            ],
        )

        stockpile_food = Sequence(
            "Stok_Cadangan_Makanan",
            [
                ConditionNode("Cadangan_Makan_Tipis", lambda p, _: p.food_count < 2),
                ConditionNode("Makanan_Tersedia", lambda p, _: p.nearest_food_dist < 100.0),
                BTActionNode(
                    "Kumpul_Makanan",
                    ActionType.GATHER_FOOD,
                    duration_ticks=2,
                    completion_check=lambda p: p.food_count >= 2,
                ),
            ],
        )

        stockpile_material = Sequence(
            "Stok_Cadangan_Material",
            [
                ConditionNode("Cadangan_Material_Tipis", lambda p, _: p.material_count < 3),
                ConditionNode("Material_Tersedia", lambda p, _: p.nearest_material_dist < 100.0),
                BTActionNode(
                    "Kumpul_Material",
                    ActionType.GATHER_MATERIAL,
                    duration_ticks=2,
                    completion_check=lambda p: p.material_count >= 3,
                ),
            ],
        )

        patrol_explore = BTActionNode("Patroli_Area", ActionType.EXPLORE)

        resource_and_explore_branch = Selector(
            "Prioritas_5_Manajemen_Sumber_Daya",
            [proactive_craft, stockpile_food, stockpile_material, patrol_explore],
        )

        return Selector(
            "Root_Survival_BT",
            [
                emergency_branch,
                combat_branch,
                vital_needs_branch,
                env_adaptation_branch,
                resource_and_explore_branch,
            ],
        )

    def decide(self, perception: WorldPerception) -> AIDecisionResult:
        self.blackboard.data["trace"] = []
        status = self.root.tick(perception, self.blackboard)
        chosen_action: ActionType = self.blackboard.get("selected_action", ActionType.EXPLORE)
        trace_list: List[str] = self.blackboard.get("trace", [])
        # Urutan trace dalam BT muncul dari daun ke root, balik agar mudah dibaca dari Root -> Leaf
        readable_trace = " => ".join(reversed(trace_list))
        return AIDecisionResult(
            action=chosen_action,
            reason=f"[{status.value}] {readable_trace}",
            metrics={"running_ticks": float(self.blackboard.get("running_ticks", 0))},
        )


if __name__ == "__main__":
    bt = BehaviourTreeAI()
    sample = WorldPerception(
        hp=72, hunger=62, stamina=68, food_count=0, medkit_count=1,
        material_count=2, ammo=4, nearest_enemy_dist=18.0, nearby_enemy_count=0,
        nearest_enemy_hp=0, nearest_food_dist=5.4, nearest_material_dist=7.0,
        shelter_dist=9.0, in_shelter=False, weather=Weather.RAIN,
        time_of_day=TimeOfDay.DAY, tick=10,
    )
    print("=" * 72)
    print("DEMO MANDIRI: BEHAVIOUR TREE SURVIVAL AI (MULTI-TICK RUNNING)")
    print("=" * 72)
    for step_i in range(1, 4):
        sample.tick = 10 + step_i
        res = bt.decide(sample)
        print(f"Tick {sample.tick}: {res.action.value}")
        print(f"  Trace: {res.reason}")
