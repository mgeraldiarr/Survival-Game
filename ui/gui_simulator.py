"""
Visual 2D Survival Game AI Simulator menggunakan Tkinter (Standard Library Python).
Menampilkan ke-4 NPC dengan masing-masing algoritma Decision-Making secara real-time:
1. Decision Tree
2. Behaviour Tree
3. Fuzzy Logic
4. Markov Systems
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

from core.game_state import SurvivalWorld, TimeOfDay, Weather


class SurvivalGameGUI:
    """Antarmuka Visual 2D Arena & Live AI Reasoning Inspector."""

    CELL_SCALE = 24  # piksel per unit koordinat dunia

    def __init__(self, world_factory: Callable[[], SurvivalWorld]) -> None:
        self.world_factory = world_factory
        self.world: SurvivalWorld = self.world_factory()
        self.running: bool = False
        self.delay_ms: int = 380

        self.root = tk.Tk()
        self.root.title("Survival Game AI — Autonomous NPC Decision-Making (Pure Python)")
        self.root.configure(bg="#12161F")
        self.root.geometry("1280x760")
        self.root.minsize(1120, 680)

        self._build_layout()
        self._render_all()

    def _build_layout(self) -> None:
        # Header Bar
        header = tk.Frame(self.root, bg="#1B2230", padx=14, pady=8)
        header.pack(fill=tk.X)

        title_lbl = tk.Label(
            header,
            text="SURVIVAL GAME — AUTONOMOUS NPC AI SIMULATOR",
            font=("Segoe UI", 13, "bold"),
            fg="#F8FAFC",
            bg="#1B2230",
        )
        title_lbl.pack(side=tk.LEFT)

        self.env_badge = tk.Label(
            header,
            text="Tick: 0 | Waktu: Siang | Cuaca: Cerah",
            font=("Consolas", 11, "bold"),
            fg="#38BDF8",
            bg="#1B2230",
        )
        self.env_badge.pack(side=tk.RIGHT)

        # Control Toolbar
        toolbar = tk.Frame(self.root, bg="#161C28", padx=12, pady=6)
        toolbar.pack(fill=tk.X)

        btn_cfg = {
            "font": ("Segoe UI", 9, "bold"),
            "bd": 0,
            "padx": 10,
            "pady": 5,
            "cursor": "hand2",
        }

        self.play_btn = tk.Button(
            toolbar,
            text="▶ Start Simulasi",
            bg="#10B981",
            fg="#FFFFFF",
            command=self.toggle_play,
            **btn_cfg,
        )
        self.play_btn.pack(side=tk.LEFT, padx=4)

        tk.Button(
            toolbar,
            text="⏭ Step 1 Tick",
            bg="#3B82F6",
            fg="#FFFFFF",
            command=self.step_once,
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            toolbar,
            text="🔄 Reset Dunia",
            bg="#475569",
            fg="#FFFFFF",
            command=self.reset_world,
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=4)

        # Intervensi Kondisi Permainan (untuk menguji adaptasi NPC)
        tk.Label(
            toolbar, text="  |  Uji Kondisi Dinamis:", fg="#94A3B8", bg="#161C28", font=("Segoe UI", 9)
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            toolbar,
            text="🐺 Spawn Musuh",
            bg="#EF4444",
            fg="#FFFFFF",
            command=self.force_spawn_enemy,
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            toolbar,
            text="📦 Drop Resource",
            bg="#F59E0B",
            fg="#111827",
            command=self.force_drop_resource,
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            toolbar,
            text="⛈ Ubah Cuaca",
            bg="#6366F1",
            fg="#FFFFFF",
            command=self.cycle_weather,
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            toolbar,
            text="🌙 Ubah Waktu",
            bg="#8B5CF6",
            fg="#FFFFFF",
            command=self.cycle_time,
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=3)

        # Speed Slider
        speed_frame = tk.Frame(toolbar, bg="#161C28")
        speed_frame.pack(side=tk.RIGHT)
        tk.Label(speed_frame, text="Kecepatan:", fg="#CBD5E1", bg="#161C28", font=("Segoe UI", 9)).pack(
            side=tk.LEFT, padx=4
        )
        self.speed_scale = ttk.Scale(
            speed_frame, from_=800, to=100, value=self.delay_ms, command=self._on_speed_change, length=110
        )
        self.speed_scale.pack(side=tk.LEFT)

        # Main Content Split: Left = 2D World Canvas + Log, Right = 4 AI Inspector Cards
        body = tk.Frame(self.root, bg="#12161F", padx=10, pady=8)
        body.pack(fill=tk.BOTH, expand=True)

        left_col = tk.Frame(body, bg="#12161F")
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)

        canvas_w = self.world.width * self.CELL_SCALE
        canvas_h = self.world.height * self.CELL_SCALE
        self.canvas = tk.Canvas(
            left_col,
            width=canvas_w,
            height=canvas_h,
            bg="#1A261E",
            highlightthickness=2,
            highlightbackground="#334155",
        )
        self.canvas.pack()

        # Legend
        legend = tk.Label(
            left_col,
            text="Legenda Peta:  🏠 Shelter (Biru)   🍎 Makanan (Hijau)   🪵 Material (Kuning)   🔺 Predator Musuh (Merah)",
            font=("Segoe UI", 9),
            fg="#CBD5E1",
            bg="#12161F",
            pady=4,
        )
        legend.pack(anchor="w")

        # Event Log Box
        log_frame = tk.LabelFrame(
            left_col,
            text=" Log Peristiwa Dunia ",
            fg="#94A3B8",
            bg="#161C28",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=4,
        )
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(2, 0))

        self.log_text = tk.Text(
            log_frame,
            height=7,
            bg="#0F141D",
            fg="#E2E8F0",
            font=("Consolas", 9),
            bd=0,
            state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

        # Right Column: 4 NPC AI Cards
        right_col = tk.Frame(body, bg="#12161F")
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 0))

        self.npc_cards = []
        for npc in self.world.npcs:
            card = tk.Frame(
                right_col,
                bg="#1B2230",
                highlightthickness=2,
                highlightbackground=npc.color,
                padx=10,
                pady=6,
            )
            card.pack(fill=tk.X, pady=(0, 8))

            top_row = tk.Frame(card, bg="#1B2230")
            top_row.pack(fill=tk.X)

            title = tk.Label(
                top_row,
                text=f"● {npc.name}  —  [{npc.ai_name}]",
                font=("Segoe UI", 10, "bold"),
                fg=npc.color,
                bg="#1B2230",
            )
            title.pack(side=tk.LEFT)

            action_lbl = tk.Label(
                top_row,
                text="Action: -",
                font=("Consolas", 9, "bold"),
                fg="#FDE047",
                bg="#0F172A",
                padx=6,
                pady=2,
            )
            action_lbl.pack(side=tk.RIGHT)

            stats_lbl = tk.Label(
                card,
                text="",
                font=("Consolas", 9),
                fg="#E2E8F0",
                bg="#1B2230",
                anchor="w",
                justify=tk.LEFT,
            )
            stats_lbl.pack(fill=tk.X, pady=(4, 2))

            reason_lbl = tk.Label(
                card,
                text="",
                font=("Consolas", 8),
                fg="#94A3B8",
                bg="#131924",
                anchor="w",
                justify=tk.LEFT,
                wraplength=480,
                padx=6,
                pady=4,
            )
            reason_lbl.pack(fill=tk.X)

            self.npc_cards.append((card, title, action_lbl, stats_lbl, reason_lbl))

    def _on_speed_change(self, val: str) -> None:
        self.delay_ms = int(float(val))

    def toggle_play(self) -> None:
        self.running = not self.running
        if self.running:
            self.play_btn.configure(text="⏸ Pause Simulasi", bg="#F59E0B")
            self._loop()
        else:
            self.play_btn.configure(text="▶ Start Simulasi", bg="#10B981")

    def _loop(self) -> None:
        if not self.running:
            return
        self.world.step()
        self._render_all()
        if all(not n.alive for n in self.world.npcs):
            self.toggle_play()
            return
        self.root.after(self.delay_ms, self._loop)

    def step_once(self) -> None:
        if self.running:
            self.toggle_play()
        self.world.step()
        self._render_all()

    def reset_world(self) -> None:
        if self.running:
            self.toggle_play()
        self.world = self.world_factory()
        self._render_all()

    def force_spawn_enemy(self) -> None:
        self.world.spawn_enemy()
        self._render_all()

    def force_drop_resource(self) -> None:
        self.world.spawn_resource_drop()
        self._render_all()

    def cycle_weather(self) -> None:
        order = [Weather.CLEAR, Weather.RAIN, Weather.STORM]
        idx = (order.index(self.world.weather) + 1) % len(order)
        self.world.weather = order[idx]
        self.world._log(f"[Intervensi User] Cuaca diubah ke {self.world.weather.value}")
        self._render_all()

    def cycle_time(self) -> None:
        order = [TimeOfDay.DAY, TimeOfDay.DUSK, TimeOfDay.NIGHT]
        idx = (order.index(self.world.time_of_day) + 1) % len(order)
        self.world.time_of_day = order[idx]
        # Sesuaikan tick offset agar selaras bila step berikutnya dijalankan
        if self.world.time_of_day == TimeOfDay.DAY:
            self.world.tick = (self.world.tick // 30) * 30 + 1
        elif self.world.time_of_day == TimeOfDay.DUSK:
            self.world.tick = (self.world.tick // 30) * 30 + 16
        else:
            self.world.tick = (self.world.tick // 30) * 30 + 22
        self.world._log(f"[Intervensi User] Waktu diubah ke {self.world.time_of_day.value}")
        self._render_all()

    def _get_arena_bg(self) -> str:
        if self.world.weather == Weather.STORM:
            return "#141824"
        if self.world.time_of_day == TimeOfDay.NIGHT:
            return "#0F1722"
        if self.world.time_of_day == TimeOfDay.DUSK:
            return "#231E24"
        if self.world.weather == Weather.RAIN:
            return "#18242C"
        return "#192A20"

    def _render_canvas(self) -> None:
        c = self.canvas
        s = self.CELL_SCALE
        c.delete("all")
        c.configure(bg=self._get_arena_bg())

        # Grid halus
        for gx in range(0, self.world.width + 1, 2):
            c.create_line(gx * s, 0, gx * s, self.world.height * s, fill="#22302A")
        for gy in range(0, self.world.height + 1, 2):
            c.create_line(0, gy * s, self.world.width * s, gy * s, fill="#22302A")

        # Gambar Shelter
        for sx, sy in self.world.shelters:
            px, py = sx * s, sy * s
            r = 1.6 * s
            c.create_oval(px - r, py - r, px + r, py + r, outline="#38BDF8", dash=(4, 3), width=2)
            c.create_rectangle(px - 10, py - 10, px + 10, py + 10, fill="#0284C7", outline="#BAE6FD")
            c.create_text(px, py - 18, text="SHELTER", fill="#7DD3FC", font=("Segoe UI", 7, "bold"))

        # Gambar Resource Nodes
        for res in self.world.resources:
            if not res.active:
                continue
            px, py = res.x * s, res.y * s
            if res.kind == "food":
                c.create_oval(px - 6, py - 6, px + 6, py + 6, fill="#22C55E", outline="#DCFCE7")
            else:
                c.create_rectangle(px - 6, py - 6, px + 6, py + 6, fill="#EAB308", outline="#FEF08A")

        # Gambar Musuh (Segitiga Merah)
        for enemy in self.world.enemies:
            if not enemy.alive:
                continue
            px, py = enemy.x * s, enemy.y * s
            c.create_polygon(
                px, py - 9, px - 8, py + 7, px + 8, py + 7, fill="#EF4444", outline="#FECACA", width=1.5
            )
            # HP Bar Musuh
            hp_ratio = max(0.0, enemy.hp / enemy.max_hp)
            c.create_rectangle(px - 10, py - 15, px + 10, py - 12, fill="#450A0A", outline="")
            c.create_rectangle(px - 10, py - 15, px - 10 + 20 * hp_ratio, py - 12, fill="#F87171", outline="")

        # Gambar NPC Otonom
        for npc in self.world.npcs:
            px, py = npc.x * s, npc.y * s
            if not npc.alive:
                c.create_text(px, py, text="✖", fill="#64748B", font=("Segoe UI", 12, "bold"))
                c.create_text(px, py + 12, text=f"{npc.name} (Gugur)", fill="#64748B", font=("Segoe UI", 7))
                continue

            # Lingkaran tubuh NPC
            c.create_oval(px - 10, py - 10, px + 10, py + 10, fill=npc.color, outline="#FFFFFF", width=2)
            # Label Nama & Aksi Singkat
            short_act = npc.last_action.name
            c.create_text(px, py + 17, text=f"{npc.name}:{short_act}", fill="#F8FAFC", font=("Consolas", 7, "bold"))
            # HP Bar NPC
            hp_ratio = max(0.0, npc.hp / 100.0)
            bar_color = "#22C55E" if npc.hp > 50 else ("#F59E0B" if npc.hp > 25 else "#EF4444")
            c.create_rectangle(px - 14, py - 18, px + 14, py - 14, fill="#1E293B", outline="")
            c.create_rectangle(px - 14, py - 18, px - 14 + 28 * hp_ratio, py - 14, fill=bar_color, outline="")

    def _render_all(self) -> None:
        self.env_badge.configure(
            text=(
                f"Tick: {self.world.tick:03d}  |  "
                f"Waktu: {self.world.time_of_day.value}  |  "
                f"Cuaca: {self.world.weather.value}  |  "
                f"Musuh Aktif: {len(self.world.enemies)}"
            )
        )
        self._render_canvas()

        # Update kartu masing-masing NPC
        for idx, npc in enumerate(self.world.npcs):
            card, title, action_lbl, stats_lbl, reason_lbl = self.npc_cards[idx]
            status_tag = "ALIVE" if npc.alive else "DEAD"
            title.configure(text=f"● {npc.name} [{npc.ai_name}] ({status_tag})")
            action_lbl.configure(text=npc.last_action.value)

            stats_lbl.configure(
                text=(
                    f"HP: {npc.hp:5.1f}% | Hunger: {npc.hunger:5.1f}% | Stamina: {npc.stamina:5.1f}%\n"
                    f"Inv -> Food:{npc.food_count}  Medkit:{npc.medkit_count}  "
                    f"Mat:{npc.material_count}  Ammo:{npc.ammo}  |  "
                    f"Kill:{npc.enemies_defeated}  Ticks:{npc.survived_ticks}"
                )
            )
            reason_text = npc.last_reason
            if len(reason_text) > 175:
                reason_text = reason_text[:172] + "..."
            reason_lbl.configure(text=f"Penalaran AI: {reason_text}")

        # Update Log Dunia
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        for line in self.world.event_log[-12:]:
            self.log_text.insert(tk.END, line + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def run(self) -> None:
        self.root.mainloop()
