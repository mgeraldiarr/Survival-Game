"""
Entry Point Utama: Survival Game — Autonomous NPC Decision-Making AI
Universitas Esa Unggul — Tugas Game AI Developer

Seluruh 4 algoritma pengambilan keputusan dikembangkan secara mandiri
menggunakan Python murni (tanpa library AI/Decision-Making eksternal):
1. Decision Tree   (ai/decision_tree.py)
2. Behaviour Tree  (ai/behaviour_tree.py)
3. Fuzzy Logic     (ai/fuzzy_logic.py)
4. Markov Systems  (ai/markov_system.py)

Cara Menjalankan:
- Mode Visual 2D Arena (Default):
    python main.py
- Mode Simulasi Terminal / CLI (Komparasi Semua Algoritma):
    python main.py --cli --ticks 40
- Mode Uji Satu Algoritma Spesifik di CLI:
    python main.py --cli --algo dt
    python main.py --cli --algo bt
    python main.py --cli --algo fuzzy
    python main.py --cli --algo markov
"""

from __future__ import annotations

import argparse
from typing import Optional

from ai import BehaviourTreeAI, DecisionTreeAI, FuzzyLogicAI, MarkovSystemAI
from core.game_state import NPC, SurvivalWorld


def create_survival_world(selected_algo: str = "all", seed: int = 42) -> SurvivalWorld:
    """Membangun dunia Survival Game beserta NPC sesuai pilihan algoritma."""
    world = SurvivalWorld(width=30, height=20, seed=seed)

    roster = [
        ("dt", NPC("Alpha", "Decision Tree", DecisionTreeAI(), x=8.0, y=6.0, color="#38BDF8")),
        ("bt", NPC("Bravo", "Behaviour Tree", BehaviourTreeAI(), x=22.0, y=6.0, color="#A855F7")),
        ("fuzzy", NPC("Charlie", "Fuzzy Logic", FuzzyLogicAI(), x=8.0, y=14.0, color="#22C55E")),
        ("markov", NPC("Delta", "Markov Systems", MarkovSystemAI(seed=seed), x=22.0, y=14.0, color="#F97316")),
    ]

    for key, npc in roster:
        if selected_algo in ("all", key):
            world.add_npc(npc)

    return world


def run_cli_simulation(ticks: int = 35, algo: str = "all", seed: int = 42, log_every: int = 5) -> None:
    """Menjalankan simulasi di terminal lengkap dengan log penalaran AI & tabel hasil akhir."""
    world = create_survival_world(selected_algo=algo, seed=seed)

    print("=" * 88)
    print("SURVIVAL GAME — SIMULASI OTONOM NPC DECISION-MAKING (PURE PYTHON)")
    print(f"Algoritma Aktif : {algo.upper()}  |  Durasi Tick: {ticks}  |  Seed: {seed}")
    print("=" * 88)

    for t in range(1, ticks + 1):
        world.step()
        if t == 1 or t % log_every == 0 or t == ticks:
            print(
                f"\n--- [TICK {world.tick:03d}] Waktu: {world.time_of_day.value:5s} | "
                f"Cuaca: {world.weather.value:5s} | Musuh Aktif: {len(world.enemies)} ---"
            )
            for npc in world.npcs:
                status = "HIDUP" if npc.alive else "GUGUR"
                print(
                    f"  [{npc.ai_name:14s}] {npc.name:7s} ({status}) | "
                    f"HP:{npc.hp:5.1f}  Lapar:{npc.hunger:5.1f}  Stam:{npc.stamina:5.1f} | "
                    f"Food:{npc.food_count} Med:{npc.medkit_count} Mat:{npc.material_count} Ammo:{npc.ammo}"
                )
                print(f"      -> Aksi     : {npc.last_action.value}")
                print(f"      -> Penalaran: {npc.last_reason}")

    print("\n" + "=" * 88)
    print("RINGKASAN PERFORMA AKHIR NPC SURVIVAL AI")
    print("=" * 88)
    header = (
        f"{'NPC':8s} | {'Algoritma AI':15s} | {'Status':6s} | {'HP Akhir':8s} | "
        f"{'Tick Hidup':10s} | {'Musuh Kalah':11s} | {'Resource':8s} | {'Craft':5s}"
    )
    print(header)
    print("-" * len(header))
    for npc in world.npcs:
        status = "HIDUP" if npc.alive else "GUGUR"
        print(
            f"{npc.name:8s} | {npc.ai_name:15s} | {status:6s} | {npc.hp:7.1f}% | "
            f"{npc.survived_ticks:10d} | {npc.enemies_defeated:11d} | "
            f"{npc.resources_gathered:8d} | {npc.items_crafted:5d}"
        )
    print("=" * 88)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulasi Survival Game AI (Decision Tree, Behaviour Tree, Fuzzy Logic, Markov Systems)"
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Jalankan simulasi berbasis teks di Terminal/CLI (tanpa jendela GUI).",
    )
    parser.add_argument(
        "--algo",
        choices=["all", "dt", "bt", "fuzzy", "markov"],
        default="all",
        help="Pilih algoritma AI yang disimulasikan (default: all).",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=40,
        help="Jumlah siklus (tick) pada mode CLI (default: 40).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed untuk reproduksibilitas eksperimen (default: 42).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=5,
        help="Interval pencetakan log detail pada mode CLI (default: setiap 5 tick).",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.cli:
        run_cli_simulation(ticks=args.ticks, algo=args.algo, seed=args.seed, log_every=args.log_every)
        return

    try:
        from ui.gui_simulator import SurvivalGameGUI

        app = SurvivalGameGUI(lambda: create_survival_world(selected_algo=args.algo, seed=args.seed))
        app.run()
    except Exception as exc:
        print(f"[Info] Mode GUI tidak dapat dibuka ({exc}). Beralih otomatis ke mode CLI...")
        run_cli_simulation(ticks=args.ticks, algo=args.algo, seed=args.seed, log_every=args.log_every)


if __name__ == "__main__":
    main()
