"""
Engine Dunia Survival Game & Status Otonom NPC.
Seluruh kode dibangun menggunakan Python Standard Library murni tanpa library eksternal.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class ActionType(Enum):
    """Daftar aksi otonom yang dapat dieksekusi oleh NPC."""
    EXPLORE = "Explore (Jelajah)"
    GATHER_FOOD = "Forage Food (Cari Makan)"
    GATHER_MATERIAL = "Gather Material (Kumpul Bahan)"
    CRAFT_SUPPLIES = "Craft Supplies (Rakit Obat/Amunisi)"
    EAT = "Eat Food (Makan)"
    HEAL = "Use Medkit (Obati Diri)"
    REST = "Rest (Istirahat)"
    SEEK_SHELTER = "Seek Shelter (Berlindung)"
    ATTACK = "Attack Enemy (Serang Musuh)"
    DEFEND = "Defend/Guard (Bertahan)"
    FLEE = "Flee/Evade (Melarikan Diri)"


class Weather(Enum):
    """Kondisi cuaca dinamis di dunia permainan."""
    CLEAR = "Cerah"
    RAIN = "Hujan"
    STORM = "Badai"


class TimeOfDay(Enum):
    """Siklus waktu permainan."""
    DAY = "Siang"
    DUSK = "Senja"
    NIGHT = "Malam"


@dataclass
class WorldPerception:
    """
    Data sensor/persepsi yang diterima oleh algoritma AI NPC pada setiap tick.
    Digunakan oleh Decision Tree, Behaviour Tree, Fuzzy Logic, dan Markov Systems.
    """
    # Atribut internal NPC (skala 0.0 - 100.0 untuk metrik utama)
    hp: float
    hunger: float          # 0 = sangat kenyang, 100 = kelaparan kritis
    stamina: float         # 0 = kelelahan total, 100 = bugar penuh
    food_count: int        # stok makanan di inventori
    medkit_count: int      # stok obat di inventori
    material_count: int    # bahan mentah (herba/kayu/batu) untuk crafting
    ammo: int              # amunisi/ketahanan senjata

    # Persepsi lingkungan & musuh
    nearest_enemy_dist: float    # jarak ke musuh terdekat (999.0 jika tidak ada)
    nearby_enemy_count: int      # jumlah musuh dalam radius deteksi (<= 8 tile)
    nearest_enemy_hp: float      # HP musuh terdekat
    nearest_food_dist: float     # jarak ke sumber makanan terdekat di peta
    nearest_material_dist: float # jarak ke sumber material terdekat di peta
    shelter_dist: float          # jarak ke shelter terdekat
    in_shelter: bool             # apakah NPC sudah berada di dalam shelter

    # Kondisi dunia global
    weather: Weather
    time_of_day: TimeOfDay
    tick: int

    @property
    def is_hazardous_env(self) -> bool:
        """Lingkungan berbahaya jika sedang Badai atau Malam hari."""
        return self.weather == Weather.STORM or self.time_of_day == TimeOfDay.NIGHT


@dataclass
class ResourceNode:
    """Titik sumber daya di peta (Makanan atau Material)."""
    x: float
    y: float
    kind: str  # "food" atau "material"
    amount: int = 2
    active: bool = True
    respawn_timer: int = 0


@dataclass
class Enemy:
    """Entitas musuh/predator di dalam Survival Game."""
    enemy_id: int
    x: float
    y: float
    hp: float = 60.0
    max_hp: float = 60.0
    damage: float = 12.0
    speed: float = 0.85

    @property
    def alive(self) -> bool:
        return self.hp > 0


@dataclass
class AIDecisionResult:
    """Hasil keputusan dari algoritma AI beserta jejak penalarannya (reasoning trace)."""
    action: ActionType
    reason: str
    metrics: Dict[str, float] = field(default_factory=dict)


class NPC:
    """
    Karakter Non-Player (NPC) Otonom dalam Survival Game.
    Dapat dikendalikan oleh salah satu dari 4 arsitektur AI:
    Decision Tree, Behaviour Tree, Fuzzy Logic, atau Markov Systems.
    """

    def __init__(
        self,
        name: str,
        ai_name: str,
        controller,
        x: float,
        y: float,
        color: str = "#4CAF50",
    ) -> None:
        self.name = name
        self.ai_name = ai_name
        self.controller = controller
        self.x = x
        self.y = y
        self.color = color

        # Status vital (0 - 100)
        self.hp: float = 100.0
        self.hunger: float = 20.0   # Semakin tinggi semakin lapar
        self.stamina: float = 90.0

        # Inventori Sumber Daya
        self.food_count: int = 2
        self.medkit_count: int = 1
        self.material_count: int = 2
        self.ammo: int = 5

        # Statistik performa survival
        self.alive: bool = True
        self.survived_ticks: int = 0
        self.enemies_defeated: int = 0
        self.resources_gathered: int = 0
        self.items_crafted: int = 0
        self.damage_taken: float = 0.0

        # Log keputusan terakhir
        self.last_action: ActionType = ActionType.EXPLORE
        self.last_reason: str = "Inisialisasi NPC"
        self.last_metrics: Dict[str, float] = {}
        self.explore_target: Tuple[float, float] = (x, y)

    def decide(self, perception: WorldPerception) -> AIDecisionResult:
        """Memanggil algoritma AI pengendali untuk menentukan aksi pada tick saat ini."""
        if not self.alive:
            return AIDecisionResult(ActionType.REST, "NPC telah gugur.")
        result = self.controller.decide(perception)
        self.last_action = result.action
        self.last_reason = result.reason
        self.last_metrics = result.metrics
        return result


class SurvivalWorld:
    """
    Lingkungan simulasi 2D Survival Game yang mengelola:
    - Peta berukuran width x height beserta lokasi Shelter
    - Siklus waktu (Siang -> Senja -> Malam) & Cuaca dinamis (Cerah, Hujan, Badai)
    - Spawning & pergerakan musuh
    - Regenerasi sumber daya (Makanan & Material)
    - Eksekusi fisik aksi NPC
    """

    def __init__(
        self,
        width: int = 30,
        height: int = 20,
        seed: Optional[int] = 42,
    ) -> None:
        self.width = width
        self.height = height
        self.rng = random.Random(seed)
        self.tick: int = 0

        # Lokasi Shelter di tengah peta & sudut aman
        self.shelters: List[Tuple[float, float]] = [
            (width * 0.5, height * 0.5),
            (width * 0.2, height * 0.2),
            (width * 0.8, height * 0.8),
        ]

        self.weather: Weather = Weather.CLEAR
        self.time_of_day: TimeOfDay = TimeOfDay.DAY

        self.npcs: List[NPC] = []
        self.enemies: List[Enemy] = []
        self.resources: List[ResourceNode] = []
        self._next_enemy_id: int = 1
        self.event_log: List[str] = []

        self._init_world_entities()

    def _init_world_entities(self) -> None:
        """Menebar sumber daya awal dan beberapa musuh di peta."""
        for _ in range(12):
            self.resources.append(
                ResourceNode(
                    x=self.rng.uniform(2, self.width - 2),
                    y=self.rng.uniform(2, self.height - 2),
                    kind="food",
                    amount=2,
                )
            )
        for _ in range(10):
            self.resources.append(
                ResourceNode(
                    x=self.rng.uniform(2, self.width - 2),
                    y=self.rng.uniform(2, self.height - 2),
                    kind="material",
                    amount=2,
                )
            )
        for _ in range(4):
            self.spawn_enemy()

    def add_npc(self, npc: NPC) -> None:
        self.npcs.append(npc)

    def spawn_enemy(self, x: Optional[float] = None, y: Optional[float] = None) -> Enemy:
        if x is None or y is None:
            # Spawn di tepi peta agar adil
            edge = self.rng.choice(["top", "bottom", "left", "right"])
            if edge == "top":
                x, y = self.rng.uniform(1, self.width - 1), 1.5
            elif edge == "bottom":
                x, y = self.rng.uniform(1, self.width - 1), self.height - 1.5
            elif edge == "left":
                x, y = 1.5, self.rng.uniform(1, self.height - 1)
            else:
                x, y = self.width - 1.5, self.rng.uniform(1, self.height - 1)

        enemy = Enemy(enemy_id=self._next_enemy_id, x=x, y=y)
        self._next_enemy_id += 1
        self.enemies.append(enemy)
        self._log(f"[Musuh] Predator #{enemy.enemy_id} muncul di ({enemy.x:.1f}, {enemy.y:.1f})")
        return enemy

    def spawn_resource_drop(self) -> None:
        """Menambahkan suplai makanan dan material baru di peta."""
        for kind in ("food", "material"):
            self.resources.append(
                ResourceNode(
                    x=self.rng.uniform(2, self.width - 2),
                    y=self.rng.uniform(2, self.height - 2),
                    kind=kind,
                    amount=3,
                )
            )
        self._log("[Lingkungan] Suplai sumber daya baru muncul di peta!")

    def _log(self, msg: str) -> None:
        self.event_log.append(f"[Tick {self.tick:03d}] {msg}")
        if len(self.event_log) > 80:
            self.event_log = self.event_log[-80:]

    @staticmethod
    def _dist(x1: float, y1: float, x2: float, y2: float) -> float:
        return math.hypot(x2 - x1, y2 - y1)

    def _nearest_shelter(self, x: float, y: float) -> Tuple[Tuple[float, float], float]:
        best = self.shelters[0]
        best_d = self._dist(x, y, best[0], best[1])
        for sx, sy in self.shelters[1:]:
            d = self._dist(x, y, sx, sy)
            if d < best_d:
                best, best_d = (sx, sy), d
        return best, best_d

    def _nearest_resource(self, x: float, y: float, kind: str) -> Tuple[Optional[ResourceNode], float]:
        active_nodes = [r for r in self.resources if r.active and r.kind == kind]
        if not active_nodes:
            return None, 999.0
        best = min(active_nodes, key=lambda r: self._dist(x, y, r.x, r.y))
        return best, self._dist(x, y, best.x, best.y)

    def _nearest_enemy(self, x: float, y: float) -> Tuple[Optional[Enemy], float, int]:
        alive_enemies = [e for e in self.enemies if e.alive]
        if not alive_enemies:
            return None, 999.0, 0
        nearby_count = sum(1 for e in alive_enemies if self._dist(x, y, e.x, e.y) <= 8.0)
        best = min(alive_enemies, key=lambda e: self._dist(x, y, e.x, e.y))
        return best, self._dist(x, y, best.x, best.y), nearby_count

    def get_perception(self, npc: NPC) -> WorldPerception:
        """Membentuk objek persepsi lengkap bagi satu NPC."""
        enemy, enemy_dist, enemy_count = self._nearest_enemy(npc.x, npc.y)
        _, food_dist = self._nearest_resource(npc.x, npc.y, "food")
        _, mat_dist = self._nearest_resource(npc.x, npc.y, "material")
        _, shelter_dist = self._nearest_shelter(npc.x, npc.y)

        return WorldPerception(
            hp=npc.hp,
            hunger=npc.hunger,
            stamina=npc.stamina,
            food_count=npc.food_count,
            medkit_count=npc.medkit_count,
            material_count=npc.material_count,
            ammo=npc.ammo,
            nearest_enemy_dist=enemy_dist,
            nearby_enemy_count=enemy_count,
            nearest_enemy_hp=enemy.hp if enemy else 0.0,
            nearest_food_dist=food_dist,
            nearest_material_dist=mat_dist,
            shelter_dist=shelter_dist,
            in_shelter=(shelter_dist <= 1.6),
            weather=self.weather,
            time_of_day=self.time_of_day,
            tick=self.tick,
        )

    def _move_towards(self, entity_x: float, entity_y: float, tx: float, ty: float, speed: float) -> Tuple[float, float]:
        dx, dy = tx - entity_x, ty - entity_y
        dist = math.hypot(dx, dy)
        if dist <= speed or dist < 1e-6:
            nx, ny = tx, ty
        else:
            nx = entity_x + (dx / dist) * speed
            ny = entity_y + (dy / dist) * speed
        nx = max(0.8, min(self.width - 0.8, nx))
        ny = max(0.8, min(self.height - 0.8, ny))
        return nx, ny

    def _update_environment(self) -> None:
        """Memperbarui siklus waktu, cuaca dinamis, respawn resource, dan spawn musuh."""
        # Siklus waktu 30 tick per hari: 0-14 Siang, 15-20 Senja, 21-29 Malam
        phase = self.tick % 30
        old_time = self.time_of_day
        if phase < 15:
            self.time_of_day = TimeOfDay.DAY
        elif phase < 21:
            self.time_of_day = TimeOfDay.DUSK
        else:
            self.time_of_day = TimeOfDay.NIGHT
        if self.time_of_day != old_time:
            self._log(f"[Waktu] Waktu berubah menjadi {self.time_of_day.value}")

        # Perubahan cuaca stokastik tiap 8 tick
        if self.tick > 0 and self.tick % 8 == 0:
            old_weather = self.weather
            roll = self.rng.random()
            if self.weather == Weather.CLEAR:
                self.weather = Weather.CLEAR if roll < 0.55 else (Weather.RAIN if roll < 0.85 else Weather.STORM)
            elif self.weather == Weather.RAIN:
                self.weather = Weather.CLEAR if roll < 0.35 else (Weather.RAIN if roll < 0.70 else Weather.STORM)
            else:
                self.weather = Weather.RAIN if roll < 0.50 else (Weather.CLEAR if roll < 0.80 else Weather.STORM)
            if self.weather != old_weather:
                self._log(f"[Cuaca] Cuaca berubah menjadi {self.weather.value}")

        # Respawn sumber daya yang habis
        for res in self.resources:
            if not res.active:
                res.respawn_timer -= 1
                if res.respawn_timer <= 0:
                    res.active = True
                    res.amount = 2
                    res.x = self.rng.uniform(2, self.width - 2)
                    res.y = self.rng.uniform(2, self.height - 2)

        # Menjaga populasi musuh tetap menantang (terutama saat Malam)
        alive_enemies = [e for e in self.enemies if e.alive]
        target_enemies = 5 if self.time_of_day == TimeOfDay.NIGHT else 3
        if len(alive_enemies) < target_enemies and self.rng.random() < 0.35:
            self.spawn_enemy()

    def _execute_npc_action(self, npc: NPC, action: ActionType) -> None:
        """Menerapkan konsekuensi mekanik dari aksi yang dipilih oleh AI NPC."""
        speed = 1.25 if npc.stamina > 20 else 0.75
        defending = False

        if action == ActionType.EAT:
            if npc.food_count > 0:
                npc.food_count -= 1
                npc.hunger = max(0.0, npc.hunger - 42.0)
                npc.hp = min(100.0, npc.hp + 5.0)
                npc.stamina = min(100.0, npc.stamina + 10.0)
            else:
                # Fallback otomatis mencari makanan jika stok kosong
                action = ActionType.GATHER_FOOD

        if action == ActionType.HEAL:
            if npc.medkit_count > 0:
                npc.medkit_count -= 1
                npc.hp = min(100.0, npc.hp + 45.0)
            else:
                action = ActionType.SEEK_SHELTER

        if action == ActionType.CRAFT_SUPPLIES:
            if npc.material_count >= 2:
                npc.material_count -= 2
                npc.items_crafted += 1
                # Prioritaskan medkit jika medkit habis atau HP turun, selain itu buat amunisi
                if npc.medkit_count == 0 or npc.hp < 70:
                    npc.medkit_count += 1
                    self._log(f"[{npc.name}] Merakit 1 Medkit dari material.")
                else:
                    npc.ammo += 4
                    self._log(f"[{npc.name}] Merakit +4 Amunisi dari material.")
                npc.stamina = max(0.0, npc.stamina - 4.0)
            else:
                action = ActionType.GATHER_MATERIAL

        if action == ActionType.GATHER_FOOD:
            node, dist = self._nearest_resource(npc.x, npc.y, "food")
            if node:
                if dist <= 1.5:
                    npc.food_count += 1
                    npc.resources_gathered += 1
                    node.amount -= 1
                    if node.amount <= 0:
                        node.active = False
                        node.respawn_timer = 14
                else:
                    npc.x, npc.y = self._move_towards(npc.x, npc.y, node.x, node.y, speed)
                npc.stamina = max(0.0, npc.stamina - 2.5)

        elif action == ActionType.GATHER_MATERIAL:
            node, dist = self._nearest_resource(npc.x, npc.y, "material")
            if node:
                if dist <= 1.5:
                    npc.material_count += 1
                    npc.resources_gathered += 1
                    node.amount -= 1
                    if node.amount <= 0:
                        node.active = False
                        node.respawn_timer = 16
                else:
                    npc.x, npc.y = self._move_towards(npc.x, npc.y, node.x, node.y, speed)
                npc.stamina = max(0.0, npc.stamina - 2.5)

        elif action == ActionType.SEEK_SHELTER:
            (sx, sy), dist = self._nearest_shelter(npc.x, npc.y)
            if dist > 1.2:
                npc.x, npc.y = self._move_towards(npc.x, npc.y, sx, sy, speed)
                npc.stamina = max(0.0, npc.stamina - 2.0)
            else:
                npc.stamina = min(100.0, npc.stamina + 12.0)
                npc.hp = min(100.0, npc.hp + 3.0)

        elif action == ActionType.REST:
            npc.stamina = min(100.0, npc.stamina + 18.0)
            npc.hp = min(100.0, npc.hp + 2.0)

        elif action == ActionType.ATTACK:
            enemy, dist, _ = self._nearest_enemy(npc.x, npc.y)
            if enemy:
                attack_range = 3.5 if npc.ammo > 0 else 1.8
                if dist <= attack_range:
                    if npc.ammo > 0:
                        npc.ammo -= 1
                        dmg = 28.0
                    else:
                        dmg = 14.0
                    enemy.hp -= dmg
                    npc.stamina = max(0.0, npc.stamina - 5.0)
                    if enemy.hp <= 0:
                        npc.enemies_defeated += 1
                        npc.material_count += 1  # Loot dari musuh
                        self._log(f"[{npc.name}] Mengalahkan Predator #{enemy.enemy_id}!")
                else:
                    npc.x, npc.y = self._move_towards(npc.x, npc.y, enemy.x, enemy.y, speed)
                    npc.stamina = max(0.0, npc.stamina - 3.0)

        elif action == ActionType.DEFEND:
            defending = True
            npc.stamina = min(100.0, npc.stamina + 5.0)

        elif action == ActionType.FLEE:
            enemy, dist, _ = self._nearest_enemy(npc.x, npc.y)
            (sx, sy), _ = self._nearest_shelter(npc.x, npc.y)
            if enemy and dist < 12.0:
                # Lari menjauhi musuh dengan sedikit bias menuju shelter
                vx = (npc.x - enemy.x) * 1.5 + (sx - npc.x) * 0.35
                vy = (npc.y - enemy.y) * 1.5 + (sy - npc.y) * 0.35
                tx, ty = npc.x + vx, npc.y + vy
                npc.x, npc.y = self._move_towards(npc.x, npc.y, tx, ty, speed * 1.25)
                npc.stamina = max(0.0, npc.stamina - 4.5)
            else:
                npc.x, npc.y = self._move_towards(npc.x, npc.y, sx, sy, speed)

        elif action == ActionType.EXPLORE:
            if self._dist(npc.x, npc.y, npc.explore_target[0], npc.explore_target[1]) < 2.0:
                npc.explore_target = (
                    self.rng.uniform(2.5, self.width - 2.5),
                    self.rng.uniform(2.5, self.height - 2.5),
                )
            npc.x, npc.y = self._move_towards(
                npc.x, npc.y, npc.explore_target[0], npc.explore_target[1], speed * 0.85
            )
            npc.stamina = max(0.0, npc.stamina - 1.5)

        npc._is_defending = defending  # Atribut sementara pada tick ini

    def _update_enemies(self) -> None:
        """Menggerakkan musuh aktif untuk mengejar atau menyerang NPC terdekat."""
        alive_npcs = [n for n in self.npcs if n.alive]
        for enemy in self.enemies:
            if not enemy.alive:
                continue
            if not alive_npcs:
                break

            # Cari NPC terdekat yang tidak bersembunyi aman di shelter (kecuali sangat dekat)
            target = min(alive_npcs, key=lambda n: self._dist(enemy.x, enemy.y, n.x, n.y))
            dist = self._dist(enemy.x, enemy.y, target.x, target.y)
            _, target_shelter_dist = self._nearest_shelter(target.x, target.y)
            in_shelter = target_shelter_dist <= 1.6

            detect_range = 10.5 if self.time_of_day == TimeOfDay.NIGHT else 7.5
            if dist <= detect_range and not in_shelter:
                if dist <= 1.6:
                    dmg = enemy.damage
                    if getattr(target, "_is_defending", False):
                        dmg *= 0.35  # Pengurangan damage signifikan saat bertahan
                        enemy.hp -= 6.0  # Counter-damage kecil
                        if enemy.hp <= 0:
                            target.enemies_defeated += 1
                            self._log(f"[{target.name}] Menangkis & menjatuhkan Predator #{enemy.enemy_id}!")
                    target.hp = max(0.0, target.hp - dmg)
                    target.damage_taken += dmg
                else:
                    enemy.x, enemy.y = self._move_towards(enemy.x, enemy.y, target.x, target.y, enemy.speed)
            else:
                # Patroli acak
                rx = enemy.x + self.rng.uniform(-1.2, 1.2)
                ry = enemy.y + self.rng.uniform(-1.2, 1.2)
                enemy.x, enemy.y = self._move_towards(enemy.x, enemy.y, rx, ry, enemy.speed * 0.6)

        # Bersihkan musuh yang sudah mati dari daftar aktif
        self.enemies = [e for e in self.enemies if e.alive]

    def _apply_metabolism_and_hazards(self, npc: NPC) -> None:
        """Metabolisme alami (lapar, cuaca buruk, malam hari) pada setiap tick."""
        npc.hunger = min(100.0, npc.hunger + 1.8)
        _, shelter_dist = self._nearest_shelter(npc.x, npc.y)
        in_shelter = shelter_dist <= 1.6

        # Penalti cuaca Badai atau Malam di luar shelter
        if self.weather == Weather.STORM and not in_shelter:
            npc.hp = max(0.0, npc.hp - 2.2)
            npc.stamina = max(0.0, npc.stamina - 2.5)
        elif self.weather == Weather.RAIN and not in_shelter:
            npc.stamina = max(0.0, npc.stamina - 1.0)

        if self.time_of_day == TimeOfDay.NIGHT and not in_shelter:
            npc.stamina = max(0.0, npc.stamina - 1.0)

        # Kerusakan akibat kelaparan ekstrem
        if npc.hunger >= 90.0:
            npc.hp = max(0.0, npc.hp - 3.5)
        elif npc.hunger >= 75.0:
            npc.stamina = max(0.0, npc.stamina - 1.5)

        if npc.hp <= 0.0:
            npc.hp = 0.0
            npc.alive = False
            self._log(f"[GUGUR] {npc.name} ({npc.ai_name}) gugur pada tick {self.tick}!")
        else:
            npc.survived_ticks += 1

    def step(self) -> None:
        """Menjalankan 1 siklus (tick) penuh dunia permainan."""
        self.tick += 1
        self._update_environment()

        # 1. Setiap NPC mengamati dunia & mengambil keputusan otonom
        for npc in self.npcs:
            if not npc.alive:
                continue
            perception = self.get_perception(npc)
            decision = npc.decide(perception)
            self._execute_npc_action(npc, decision.action)

        # 2. Pergerakan dan serangan musuh
        self._update_enemies()

        # 3. Efek metabolisme, kelaparan, dan bahaya cuaca
        for npc in self.npcs:
            if npc.alive:
                self._apply_metabolism_and_hazards(npc)
