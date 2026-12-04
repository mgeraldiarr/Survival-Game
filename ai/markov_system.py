"""
Implementasi Mandiri: MARKOV SYSTEMS untuk Pengambilan Keputusan NPC Survival Game.
Tanpa library eksternal seperti numpy / pomegranate / hmmlearn (100% Pure Python).

Arsitektur Markov System yang dikembangkan mandiri mencakup 2 komponen terpadu:
1. First-Order Markov Chain Predictor (Prediksi Cuaca & Risiko Lingkungan):
   Menggunakan matriks probabilitas transisi P (baris berjumlah 1.0) dan perkalian matriks
   manual P^k untuk memprediksi peluang Badai beberapa langkah ke depan.
2. Context-Adaptive Markov Decision System (Rantai Status Perilaku + Evaluasi Bellman MDP):
   - Ruang Status (State Space) S = {EXPLORE, FORAGE, GATHER_CRAFT, RECOVER, COMBAT, EVADE, SHELTER}
   - Matriks Transisi Dasar T_base[s][s'] menjaga kontinuitas/inersia status (sifat Markov:
     P(S_{t+1} | S_t)).
   - Modulasi Dinamis + Iterasi Nilai Bellman:
       V(s) = R(s) + gamma * sum_{s'} P(s' | s) * V(s')
     Menghasilkan distribusi probabilitas transisi P(S_{t+1} | S_t, persepsi) yang ternormalisasi
     (total peluang = 1.0) untuk menentukan transisi status NPC berikutnya.
"""

from __future__ import annotations

import math
import random
import sys
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.game_state import (
    AIDecisionResult,
    ActionType,
    TimeOfDay,
    Weather,
    WorldPerception,
)


class MarkovState(Enum):
    """Status perilaku tingkat tinggi dalam Markov System NPC."""
    EXPLORE = "EXPLORE"
    FORAGE = "FORAGE"
    GATHER_CRAFT = "GATHER_CRAFT"
    RECOVER = "RECOVER"
    COMBAT = "COMBAT"
    EVADE = "EVADE"
    SHELTER = "SHELTER"


def mat_vec_mul(vec: List[float], mat: List[List[float]]) -> List[float]:
    """Perkalian vektor distribusi baris (1 x N) dengan matriks transisi (N x N) secara manual."""
    n = len(vec)
    result = [0.0] * n
    for j in range(n):
        total = 0.0
        for i in range(n):
            total += vec[i] * mat[i][j]
        result[j] = total
    return result


def normalize_distribution(weights: Dict[MarkovState, float]) -> Dict[MarkovState, float]:
    """Menormalisasi bobot non-negatif menjadi distribusi probabilitas valid (jumlah = 1.0)."""
    total = sum(max(0.0, v) for v in weights.values())
    if total <= 1e-12:
        uniform = 1.0 / len(weights)
        return {k: uniform for k in weights}
    return {k: max(0.0, v) / total for k, v in weights.items()}


class MarkovSystemAI:
    """
    Pengendali AI NPC berbasis Markov System (Markov Chain Weather Forecast +
    Adaptive Markov State Transition & Bellman Value Iteration).
    """

    WEATHER_ORDER: List[Weather] = [Weather.CLEAR, Weather.RAIN, Weather.STORM]

    # Matriks transisi Markov cuaca P(Weather_{t+1} | Weather_t)
    WEATHER_TRANSITION_MATRIX: List[List[float]] = [
        # Ke: CLEAR, RAIN, STORM
        [0.55, 0.30, 0.15],  # Dari CLEAR
        [0.35, 0.35, 0.30],  # Dari RAIN
        [0.30, 0.50, 0.20],  # Dari STORM
    ]

    def __init__(self, seed: Optional[int] = 101, stochastic: bool = False) -> None:
        self.current_state: MarkovState = MarkovState.EXPLORE
        self.rng = random.Random(seed)
        self.stochastic = stochastic  # Jika True: sampling proporsional; False: transisi MAP optimal
        self.gamma: float = 0.75      # Faktor diskon masa depan Bellman

        # Matriks Transisi Dasar P_0(s' | s) yang merepresentasikan inersia perilaku alami NPC
        self.base_transitions: Dict[MarkovState, Dict[MarkovState, float]] = {
            MarkovState.EXPLORE: {
                MarkovState.EXPLORE: 0.30,
                MarkovState.FORAGE: 0.20,
                MarkovState.GATHER_CRAFT: 0.20,
                MarkovState.RECOVER: 0.05,
                MarkovState.COMBAT: 0.10,
                MarkovState.EVADE: 0.05,
                MarkovState.SHELTER: 0.10,
            },
            MarkovState.FORAGE: {
                MarkovState.EXPLORE: 0.18,
                MarkovState.FORAGE: 0.38,
                MarkovState.GATHER_CRAFT: 0.14,
                MarkovState.RECOVER: 0.10,
                MarkovState.COMBAT: 0.08,
                MarkovState.EVADE: 0.06,
                MarkovState.SHELTER: 0.06,
            },
            MarkovState.GATHER_CRAFT: {
                MarkovState.EXPLORE: 0.20,
                MarkovState.FORAGE: 0.15,
                MarkovState.GATHER_CRAFT: 0.38,
                MarkovState.RECOVER: 0.07,
                MarkovState.COMBAT: 0.08,
                MarkovState.EVADE: 0.05,
                MarkovState.SHELTER: 0.07,
            },
            MarkovState.RECOVER: {
                MarkovState.EXPLORE: 0.18,
                MarkovState.FORAGE: 0.15,
                MarkovState.GATHER_CRAFT: 0.12,
                MarkovState.RECOVER: 0.32,
                MarkovState.COMBAT: 0.08,
                MarkovState.EVADE: 0.07,
                MarkovState.SHELTER: 0.08,
            },
            MarkovState.COMBAT: {
                MarkovState.EXPLORE: 0.12,
                MarkovState.FORAGE: 0.06,
                MarkovState.GATHER_CRAFT: 0.06,
                MarkovState.RECOVER: 0.14,
                MarkovState.COMBAT: 0.42,
                MarkovState.EVADE: 0.15,
                MarkovState.SHELTER: 0.05,
            },
            MarkovState.EVADE: {
                MarkovState.EXPLORE: 0.08,
                MarkovState.FORAGE: 0.06,
                MarkovState.GATHER_CRAFT: 0.06,
                MarkovState.RECOVER: 0.24,
                MarkovState.COMBAT: 0.06,
                MarkovState.EVADE: 0.32,
                MarkovState.SHELTER: 0.18,
            },
            MarkovState.SHELTER: {
                MarkovState.EXPLORE: 0.16,
                MarkovState.FORAGE: 0.12,
                MarkovState.GATHER_CRAFT: 0.16,
                MarkovState.RECOVER: 0.14,
                MarkovState.COMBAT: 0.05,
                MarkovState.EVADE: 0.05,
                MarkovState.SHELTER: 0.32,
            },
        }

    def predict_storm_probability(self, current_weather: Weather, steps: int = 2) -> float:
        """
        Menghitung distribusi peluang cuaca `steps` siklus ke depan menggunakan Rantai Markov:
        pi_{t+k} = pi_t * P^k
        Mengembalikan peluang terjadinya Badai (STORM).
        """
        dist = [1.0 if w == current_weather else 0.0 for w in self.WEATHER_ORDER]
        for _ in range(steps):
            dist = mat_vec_mul(dist, self.WEATHER_TRANSITION_MATRIX)
        storm_idx = self.WEATHER_ORDER.index(Weather.STORM)
        return dist[storm_idx]

    def _compute_state_rewards(self, p: WorldPerception, storm_prob: float) -> Dict[MarkovState, float]:
        """Menghitung fungsi Reward R(s) instan untuk setiap status Markov berdasarkan kondisi dunia."""
        enemy_close = p.nearest_enemy_dist <= 5.8
        can_fight = p.hp >= 52.0 and p.stamina >= 22.0 and (p.ammo > 0 or p.nearest_enemy_hp <= 28.0)
        outnumbered = p.nearby_enemy_count >= 3 and p.hp < 78.0

        rewards: Dict[MarkovState, float] = {s: 1.0 for s in MarkovState}

        # Reward RECOVER (Obati diri / pulihkan stamina)
        if p.hp <= 38.0 and p.medkit_count > 0:
            rewards[MarkovState.RECOVER] = 15.0
        elif p.stamina <= 24.0 and not enemy_close:
            rewards[MarkovState.RECOVER] = 8.5
        elif p.hp < 60.0 and p.medkit_count > 0 and not enemy_close:
            rewards[MarkovState.RECOVER] = 6.5

        # Reward EVADE (Menghindar / melarikan diri dari bahaya fatal)
        if enemy_close and (p.hp <= 42.0 or outnumbered or not can_fight):
            rewards[MarkovState.EVADE] = 14.0 if p.medkit_count == 0 or p.hp <= 35.0 else 9.5
        else:
            rewards[MarkovState.EVADE] = 0.4

        # Reward COMBAT (Menghadapi musuh saat siap tempur)
        if enemy_close and can_fight and not outnumbered:
            rewards[MarkovState.COMBAT] = 12.5
        else:
            rewards[MarkovState.COMBAT] = 0.3

        # Reward FORAGE (Makan / mencari makanan)
        if p.hunger >= 62.0 and not enemy_close:
            rewards[MarkovState.FORAGE] = 11.5
        elif p.food_count < 2 and not enemy_close and p.nearest_food_dist < 100.0:
            rewards[MarkovState.FORAGE] = 5.8
        elif p.hunger >= 75.0:
            rewards[MarkovState.FORAGE] = 8.0

        # Reward SHELTER (Berlindung saat Badai/Malam atau prediksi risiko Badai tinggi)
        env_danger = (
            1.0 if p.weather == Weather.STORM else (0.65 if p.time_of_day == TimeOfDay.NIGHT else storm_prob)
        )
        if not enemy_close and (p.weather == Weather.STORM or (p.time_of_day == TimeOfDay.NIGHT and p.hp < 78.0)):
            rewards[MarkovState.SHELTER] = 10.5
        elif not enemy_close and env_danger >= 0.28 and p.hp < 65.0:
            rewards[MarkovState.SHELTER] = 6.0

        # Reward GATHER_CRAFT (Manajemen sumber daya: rakit medkit/ammo & kumpul material)
        if not enemy_close and not p.is_hazardous_env:
            if p.material_count >= 2 and (p.medkit_count < 2 or p.ammo < 5):
                rewards[MarkovState.GATHER_CRAFT] = 8.2
            elif p.material_count < 3 and p.nearest_material_dist < 100.0:
                rewards[MarkovState.GATHER_CRAFT] = 5.2

        # Reward EXPLORE (Jelajah area saat kondisi stabil)
        if not enemy_close and p.hp > 65.0 and p.hunger < 55.0 and not p.is_hazardous_env:
            rewards[MarkovState.EXPLORE] = 4.5

        return rewards

    def _compute_context_transition_matrix(
        self, rewards: Dict[MarkovState, float]
    ) -> Dict[MarkovState, Dict[MarkovState, float]]:
        """
        Membentuk matriks transisi adaptif P(s' | s, context) dengan menggabungkan
        probabilitas transisi dasar T_base[s][s'] dan eksponensial skala reward tujuan.
        Setiap baris dinormalisasi sehingga sum_{s'} P(s' | s) = 1.0.
        """
        matrix: Dict[MarkovState, Dict[MarkovState, float]] = {}
        for s_from in MarkovState:
            raw_row: Dict[MarkovState, float] = {}
            for s_to in MarkovState:
                prior_p = self.base_transitions[s_from][s_to]
                # Eksponensial terkendali (Boltzmann likelihood) agar transisi responsif terhadap urgensi
                likelihood = math.exp(rewards[s_to] * 0.42)
                raw_row[s_to] = prior_p * likelihood
            matrix[s_from] = normalize_distribution(raw_row)
        return matrix

    def _bellman_value_iteration(
        self,
        rewards: Dict[MarkovState, float],
        trans_matrix: Dict[MarkovState, Dict[MarkovState, float]],
        iterations: int = 8,
    ) -> Dict[MarkovState, float]:
        """
        Iterasi Nilai Bellman (Markov Decision Process Value Evaluation):
        V_{k+1}(s) = R(s) + gamma * sum_{s'} P(s' | s) * V_k(s')
        """
        values: Dict[MarkovState, float] = {s: rewards[s] for s in MarkovState}
        for _ in range(iterations):
            new_values: Dict[MarkovState, float] = {}
            for s in MarkovState:
                expected_future = sum(
                    trans_matrix[s][s_next] * values[s_next] for s_next in MarkovState
                )
                new_values[s] = rewards[s] + self.gamma * expected_future
            values = new_values
        return values

    @staticmethod
    def _map_state_to_action(state: MarkovState, p: WorldPerception) -> ActionType:
        """Menerjemahkan status Markov terpilih menjadi aksi konkret di SurvivalWorld."""
        if state == MarkovState.RECOVER:
            if p.medkit_count > 0 and p.hp < 80.0:
                return ActionType.HEAL
            return ActionType.REST

        if state == MarkovState.EVADE:
            if p.nearest_enemy_dist <= 1.7 and p.stamina < 18.0:
                return ActionType.DEFEND
            return ActionType.FLEE

        if state == MarkovState.COMBAT:
            if p.ammo == 0 and p.nearest_enemy_dist <= 1.8 and p.nearest_enemy_hp > 28.0:
                return ActionType.DEFEND
            return ActionType.ATTACK

        if state == MarkovState.FORAGE:
            if p.food_count > 0 and p.hunger >= 55.0:
                return ActionType.EAT
            if p.nearest_food_dist < 100.0:
                return ActionType.GATHER_FOOD
            return ActionType.EXPLORE

        if state == MarkovState.SHELTER:
            if not p.in_shelter:
                return ActionType.SEEK_SHELTER
            if p.material_count >= 2 and (p.medkit_count < 2 or p.ammo < 5):
                return ActionType.CRAFT_SUPPLIES
            return ActionType.REST

        if state == MarkovState.GATHER_CRAFT:
            if p.material_count >= 2 and (p.medkit_count < 2 or p.ammo < 5):
                return ActionType.CRAFT_SUPPLIES
            if p.nearest_material_dist < 100.0:
                return ActionType.GATHER_MATERIAL
            return ActionType.EXPLORE

        return ActionType.EXPLORE

    def decide(self, perception: WorldPerception) -> AIDecisionResult:
        prev_state = self.current_state
        storm_prob = self.predict_storm_probability(perception.weather, steps=2)
        rewards = self._compute_state_rewards(perception, storm_prob)
        trans_matrix = self._compute_context_transition_matrix(rewards)
        state_values = self._bellman_value_iteration(rewards, trans_matrix)

        # Distribusi transisi posterior dari current_state dengan bobot nilai Bellman
        row_probs = trans_matrix[prev_state]
        posterior_weights = {
            s: row_probs[s] * math.exp(state_values[s] * 0.15) for s in MarkovState
        }
        posterior_dist = normalize_distribution(posterior_weights)

        if self.stochastic:
            # Sampling stokastik sesuai distribusi probabilitas Markov
            roll = self.rng.random()
            cumulative = 0.0
            chosen_state = prev_state
            for s, prob in posterior_dist.items():
                cumulative += prob
                if roll <= cumulative:
                    chosen_state = s
                    break
        else:
            # Maximum A Posteriori (MAP) Markov state transition
            chosen_state = max(posterior_dist, key=lambda s: posterior_dist[s])

        self.current_state = chosen_state
        action = self._map_state_to_action(chosen_state, perception)

        top_probs: List[Tuple[MarkovState, float]] = sorted(
            posterior_dist.items(), key=lambda kv: kv[1], reverse=True
        )[:3]
        prob_str = ", ".join(f"{s.value}:{prob * 100:.1f}%" for s, prob in top_probs)
        reason = (
            f"State {prev_state.value} -> {chosen_state.value} "
            f"[P({prob_str}) | Prediksi Badai={storm_prob * 100:.0f}%]"
        )

        metrics = {f"P_{s.value}": round(prob, 4) for s, prob in posterior_dist.items()}
        metrics["V_chosen"] = round(state_values[chosen_state], 2)
        metrics["storm_forecast"] = round(storm_prob, 3)

        return AIDecisionResult(action=action, reason=reason, metrics=metrics)


if __name__ == "__main__":
    markov = MarkovSystemAI(stochastic=False)
    sample = WorldPerception(
        hp=76, hunger=28, stamina=80, food_count=2, medkit_count=1,
        material_count=2, ammo=5, nearest_enemy_dist=3.5, nearby_enemy_count=1,
        nearest_enemy_hp=50, nearest_food_dist=10.0, nearest_material_dist=7.0,
        shelter_dist=9.0, in_shelter=False, weather=Weather.RAIN,
        time_of_day=TimeOfDay.DAY, tick=12,
    )
    print("=" * 72)
    print("DEMO MANDIRI: MARKOV SYSTEMS SURVIVAL AI")
    print("=" * 72)
    res = markov.decide(sample)
    print(f"Keputusan Aksi  : {res.action.value}")
    print(f"Transisi Markov : {res.reason}")
    print("Distribusi Probabilitas Transisi P(S_{t+1} | S_t):")
    for k, v in res.metrics.items():
        if k.startswith("P_"):
            print(f"  - {k:16s}: {v:.4f}")
