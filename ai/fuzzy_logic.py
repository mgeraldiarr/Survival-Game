"""
Implementasi Mandiri: FUZZY LOGIC (Sistem Inferensi Mamdani) untuk NPC Survival Game.
Tanpa library eksternal seperti scikit-fuzzy / numpy (100% Pure Python).

Tahapan Mekanisme Fuzzy Logic yang dikembangkan mandiri:
1. Fuzzifikasi (Fuzzification):
   Mengubah nilai tegas (crisp input: HP, Hunger, Jarak Musuh, Amunisi, Cuaca/Waktu)
   menjadi derajat keanggotaan fuzzy [0.0 - 1.0] menggunakan fungsi Segitiga (trimf)
   dan Trapesium (trapmf).
2. Inferensi Aturan Fuzzy (Mamdani Rule Base):
   Mengevaluasi aturan IF-THEN menggunakan operator Zadeh:
   - AND -> min(a, b)
   - OR  -> max(a, b)
   - NOT -> 1.0 - a
   Lalu memotong (clipping /plikasi min) himpunan fuzzy output urgensi.
3. Agregasi (Aggregation):
   Menggabungkan seluruh himpunan output aturan pada tiap kategori perilaku dengan operator max.
4. Defuzzifikasi (Centroid / Center of Gravity):
   Menghitung titik berat kurva teragregasi pada domain [0, 100]:
       z* = sum(z * mu(z)) / sum(mu(z))
   Kategori perilaku dengan nilai tegas z* tertinggi dieksekusi oleh NPC.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.game_state import (
    AIDecisionResult,
    ActionType,
    TimeOfDay,
    Weather,
    WorldPerception,
)


def trimf(x: float, a: float, b: float, c: float) -> float:
    """Fungsi keanggotaan Segitiga (Triangular Membership Function)."""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b > a else 1.0
    return (c - x) / (c - b) if c > b else 1.0


def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Fungsi keanggotaan Trapesium (Trapezoidal Membership Function)."""
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a) if b > a else 1.0
    return (d - x) / (d - c) if d > c else 1.0


def f_and(*values: float) -> float:
    """Operator Fuzzy AND (Zadeh T-norm minimum)."""
    return min(values)


def f_or(*values: float) -> float:
    """Operator Fuzzy OR (Zadeh S-norm maximum)."""
    return max(values)


def f_not(value: float) -> float:
    """Operator Fuzzy NOT (Komplemen)."""
    return max(0.0, min(1.0, 1.0 - value))


class FuzzyLogicAI:
    """
    Pengendali AI NPC berbasis Logika Fuzzy Mamdani.
    Menghasilkan transisi keputusan yang halus dan adaptif ketika beberapa kondisi
    terjadi bersamaan (misal: agak lapar + musuh jarak sedang + cuaca mulai buruk).
    """

    # Himpunan linguistik output urgensi pada domain [0, 100]
    OUTPUT_DOMAIN: List[float] = [float(i) for i in range(0, 101, 2)]

    @staticmethod
    def _output_membership(level: str, z: float) -> float:
        """Kurva keanggotaan variabel output Urgensi [0..100]."""
        if level == "rendah":
            return trapmf(z, -1.0, 0.0, 18.0, 35.0)
        if level == "sedang":
            return trimf(z, 25.0, 50.0, 75.0)
        if level == "tinggi":
            return trimf(z, 60.0, 78.0, 92.0)
        if level == "sangat_tinggi":
            return trapmf(z, 80.0, 90.0, 100.0, 101.0)
        return 0.0

    def fuzzify(self, p: WorldPerception) -> Dict[str, Dict[str, float]]:
        """Tahap 1: Fuzzifikasi seluruh variabel persepsi menjadi derajat keanggotaan [0..1]."""
        # Skor ancaman musuh kontinu [0..100] dari jarak & kerumunan musuh
        dist_score = max(0.0, 100.0 - (p.nearest_enemy_dist * 11.5))
        crowd_bonus = min(25.0, max(0, p.nearby_enemy_count - 1) * 12.0)
        threat_val = min(100.0, dist_score + crowd_bonus)

        # Skor kesiapan tempur & sumber daya [0..100]
        ammo_score = min(100.0, p.ammo * 18.0)
        supply_score = min(100.0, p.food_count * 22.0 + p.medkit_count * 28.0 + p.ammo * 8.0)

        # Skor bahaya cuaca & waktu [0..100]
        env_val = 10.0
        if p.weather == Weather.RAIN:
            env_val += 30.0
        elif p.weather == Weather.STORM:
            env_val += 65.0
        if p.time_of_day == TimeOfDay.DUSK:
            env_val += 15.0
        elif p.time_of_day == TimeOfDay.NIGHT:
            env_val += 35.0
        env_val = min(100.0, env_val)

        return {
            "hp": {
                "kritis": trapmf(p.hp, -1.0, 0.0, 25.0, 48.0),
                "sedang": trimf(p.hp, 32.0, 58.0, 82.0),
                "sehat": trapmf(p.hp, 68.0, 85.0, 100.0, 101.0),
            },
            "hunger": {
                "kenyang": trapmf(p.hunger, -1.0, 0.0, 25.0, 48.0),
                "lapar": trimf(p.hunger, 35.0, 58.0, 80.0),
                "sangat_lapar": trapmf(p.hunger, 65.0, 82.0, 100.0, 101.0),
            },
            "stamina": {
                "lelah": trapmf(p.stamina, -1.0, 0.0, 20.0, 40.0),
                "cukup": trimf(p.stamina, 28.0, 55.0, 80.0),
                "bugar": trapmf(p.stamina, 65.0, 82.0, 100.0, 101.0),
            },
            "threat": {
                "aman": trapmf(threat_val, -1.0, 0.0, 15.0, 38.0),
                "waspada": trimf(threat_val, 25.0, 52.0, 78.0),
                "bahaya": trapmf(threat_val, 62.0, 80.0, 100.0, 101.0),
            },
            "ammo": {
                "kosong": trapmf(ammo_score, -1.0, 0.0, 10.0, 28.0),
                "cukup": trimf(ammo_score, 18.0, 50.0, 82.0),
                "banyak": trapmf(ammo_score, 65.0, 85.0, 100.0, 101.0),
            },
            "supply": {
                "kurang": trapmf(supply_score, -1.0, 0.0, 28.0, 52.0),
                "cukup": trimf(supply_score, 40.0, 65.0, 88.0),
                "melimpah": trapmf(supply_score, 75.0, 90.0, 100.0, 101.0),
            },
            "env": {
                "nyaman": trapmf(env_val, -1.0, 0.0, 20.0, 42.0),
                "rawan": trimf(env_val, 30.0, 55.0, 80.0),
                "ekstrem": trapmf(env_val, 65.0, 82.0, 100.0, 101.0),
            },
        }

    def evaluate_rules(self, mf: Dict[str, Dict[str, float]]) -> Dict[str, List[Tuple[str, float]]]:
        """
        Tahap 2: Evaluasi Basis Aturan Fuzzy (Rule Base) untuk 5 kategori perilaku:
        - survival_escape  (Obati diri / Melarikan diri)
        - combat_offense   (Serang / Tangkis musuh)
        - nutrition_need   (Makan / Cari makan)
        - shelter_rest     (Berlindung / Istirahat)
        - resource_gather  (Rakit / Kumpul bahan / Jelajah)
        Setiap elemen list berupa tuple (nama_himpunan_output, derajat_aktivasi_alpha).
        """
        hp = mf["hp"]
        hu = mf["hunger"]
        st = mf["stamina"]
        th = mf["threat"]
        am = mf["ammo"]
        su = mf["supply"]
        ev = mf["env"]

        rules: Dict[str, List[Tuple[str, float]]] = {
            "survival_escape": [
                # R1: JIKA HP kritis DAN Ancaman bahaya MAKA penyelamatan diri SANGAT TINGGI
                ("sangat_tinggi", f_and(hp["kritis"], f_or(th["bahaya"], th["waspada"]))),
                # R2: JIKA HP kritis (meski aman) MAKA penyelamatan diri TINGGI
                ("tinggi", hp["kritis"]),
                # R3: JIKA Ancaman bahaya DAN Amunisi kosong DAN HP sedang MAKA penyelamatan diri TINGGI
                ("tinggi", f_and(th["bahaya"], am["kosong"], f_or(hp["sedang"], st["lelah"]))),
                # R4: JIKA HP sehat DAN Ancaman aman MAKA penyelamatan diri RENDAH
                ("rendah", f_and(hp["sehat"], th["aman"])),
            ],
            "combat_offense": [
                # R5: JIKA Ancaman bahaya DAN HP sehat DAN Amunisi cukup/banyak MAKA tempur SANGAT TINGGI
                ("sangat_tinggi", f_and(th["bahaya"], hp["sehat"], f_or(am["cukup"], am["banyak"]))),
                # R6: JIKA Ancaman waspada/bahaya DAN HP sedang DAN Amunisi cukup/banyak DAN Stamina tidak lelah -> TINGGI
                ("tinggi", f_and(f_or(th["bahaya"], th["waspada"]), hp["sedang"], f_not(am["kosong"]), f_not(st["lelah"]))),
                # R7: JIKA Ancaman bahaya DAN HP sehat (walau amunisi tipis) -> SEDANG
                ("sedang", f_and(th["bahaya"], hp["sehat"], am["kosong"])),
                # R8: JIKA Ancaman aman ATAU HP kritis -> RENDAH
                ("rendah", f_or(th["aman"], hp["kritis"])),
            ],
            "nutrition_need": [
                # R9: JIKA Sangat lapar DAN Ancaman tidak bahaya -> SANGAT TINGGI
                ("sangat_tinggi", f_and(hu["sangat_lapar"], f_not(th["bahaya"]))),
                # R10: JIKA Lapar DAN Ancaman aman -> TINGGI
                ("tinggi", f_and(hu["lapar"], th["aman"])),
                # R11: JIKA Sangat lapar saat waspada -> TINGGI
                ("tinggi", f_and(hu["sangat_lapar"], th["waspada"])),
                # R12: JIKA Kenyang -> RENDAH
                ("rendah", hu["kenyang"]),
            ],
            "shelter_rest": [
                # R13: JIKA Lingkungan ekstrem DAN Ancaman tidak bahaya -> SANGAT TINGGI
                ("sangat_tinggi", f_and(ev["ekstrem"], f_not(th["bahaya"]))),
                # R14: JIKA Stamina lelah DAN Ancaman aman -> TINGGI
                ("tinggi", f_and(st["lelah"], th["aman"])),
                # R15: JIKA Lingkungan rawan DAN (HP sedang ATAU Stamina lelah) -> SEDANG
                ("sedang", f_and(ev["rawan"], f_or(hp["sedang"], st["lelah"]))),
                # R16: JIKA Lingkungan nyaman DAN Stamina bugar -> RENDAH
                ("rendah", f_and(ev["nyaman"], st["bugar"])),
            ],
            "resource_gather": [
                # R17: JIKA Ancaman aman DAN Lingkungan nyaman DAN Suplai kurang DAN tidak sangat lapar -> TINGGI
                ("tinggi", f_and(th["aman"], f_not(ev["ekstrem"]), su["kurang"], f_not(hu["sangat_lapar"]))),
                # R18: JIKA Ancaman aman DAN HP sehat DAN Kenyang -> SEDANG (aktif eksplorasi/kumpul)
                ("sedang", f_and(th["aman"], hp["sehat"], hu["kenyang"])),
                # R19: JIKA Ancaman bahaya ATAU HP kritis -> RENDAH
                ("rendah", f_or(th["bahaya"], hp["kritis"])),
            ],
        }
        return rules

    def defuzzify_centroid(self, activated_rules: List[Tuple[str, float]]) -> float:
        """
        Tahap 3 & 4: Agregasi (MAX) dan Defuzzifikasi Centroid (Center of Gravity).
        z* = sum(z * mu_agg(z)) / sum(mu_agg(z))
        """
        numerator = 0.0
        denominator = 0.0

        for z in self.OUTPUT_DOMAIN:
            # Agregasi seluruh aturan pada titik z menggunakan max dari clipping min(alpha, mu(z))
            mu_agg = 0.0
            for out_label, alpha in activated_rules:
                if alpha <= 0.0:
                    continue
                clipped = min(alpha, self._output_membership(out_label, z))
                if clipped > mu_agg:
                    mu_agg = clipped
            numerator += z * mu_agg
            denominator += mu_agg

        if denominator <= 1e-9:
            return 0.0
        return numerator / denominator

    @staticmethod
    def _resolve_concrete_action(best_category: str, p: WorldPerception) -> ActionType:
        """Memetakan kategori pemenang defuzzifikasi ke ActionType spesifik di dunia game."""
        if best_category == "survival_escape":
            if p.medkit_count > 0 and p.hp < 65.0:
                return ActionType.HEAL
            if p.nearest_enemy_dist <= 8.0:
                return ActionType.FLEE
            return ActionType.SEEK_SHELTER

        if best_category == "combat_offense":
            if p.ammo == 0 and p.nearest_enemy_dist <= 1.8 and p.nearest_enemy_hp > 25.0:
                return ActionType.DEFEND
            return ActionType.ATTACK

        if best_category == "nutrition_need":
            if p.food_count > 0:
                return ActionType.EAT
            return ActionType.GATHER_FOOD

        if best_category == "shelter_rest":
            if p.is_hazardous_env and not p.in_shelter:
                return ActionType.SEEK_SHELTER
            if p.in_shelter and p.material_count >= 2 and (p.medkit_count < 2 or p.ammo < 5):
                return ActionType.CRAFT_SUPPLIES
            return ActionType.REST

        # Kategori resource_gather
        if p.material_count >= 2 and (p.medkit_count < 2 or p.ammo < 5):
            return ActionType.CRAFT_SUPPLIES
        if p.food_count < 2 and p.nearest_food_dist < 100.0:
            return ActionType.GATHER_FOOD
        if p.material_count < 3 and p.nearest_material_dist < 100.0:
            return ActionType.GATHER_MATERIAL
        return ActionType.EXPLORE

    def decide(self, perception: WorldPerception) -> AIDecisionResult:
        mf = self.fuzzify(perception)
        rule_activations = self.evaluate_rules(mf)

        crisp_scores: Dict[str, float] = {}
        for category, rules in rule_activations.items():
            crisp_scores[category] = round(self.defuzzify_centroid(rules), 2)

        best_category = max(crisp_scores, key=lambda k: crisp_scores[k])
        action = self._resolve_concrete_action(best_category, perception)

        sorted_scores = sorted(crisp_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_summary = ", ".join(f"{k}={v:.1f}" for k, v in sorted_scores[:3])
        reason = f"Centroid Urgency [{top_summary}] -> Pilih '{best_category}' ({action.name})"

        return AIDecisionResult(
            action=action,
            reason=reason,
            metrics=crisp_scores,
        )


if __name__ == "__main__":
    fuzzy = FuzzyLogicAI()
    test_perc = WorldPerception(
        hp=42, hunger=70, stamina=55, food_count=1, medkit_count=1,
        material_count=2, ammo=2, nearest_enemy_dist=4.5, nearby_enemy_count=1,
        nearest_enemy_hp=55, nearest_food_dist=6.0, nearest_material_dist=8.0,
        shelter_dist=7.0, in_shelter=False, weather=Weather.RAIN,
        time_of_day=TimeOfDay.DUSK, tick=18,
    )
    print("=" * 72)
    print("DEMO MANDIRI: FUZZY LOGIC (MAMDANI + CENTROID DEFUZZIFICATION)")
    print("=" * 72)
    res = fuzzy.decide(test_perc)
    print(f"Keputusan Aksi : {res.action.value}")
    print(f"Penalaran Fuzzy: {res.reason}")
    print("Seluruh Skor Centroid [0-100]:")
    for k, v in res.metrics.items():
        print(f"  - {k:18s}: {v:.2f}")
