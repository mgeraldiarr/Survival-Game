# Survival Game — Autonomous NPC Decision-Making AI

Implementasi mandiri sistem pengambilan keputusan (*Decision-Making*) untuk karakter Non-Player (**NPC**) otonom pada **Survival Game** menggunakan **100% Pure Python (Standard Library)** tanpa bantuan *library* AI/Decision-Making eksternal (tanpa `scikit-learn`, `py_trees`, `scikit-fuzzy`, `numpy`, maupun `hmmlearn`).

---

## 👤 Identitas Mahasiswa & Mata Kuliah

| Keterangan | Detail |
| :--- | :--- |
| **Nama Mahasiswa** | Muhamad Geraldi Arisyi |
| **NIM** | 20240801054 |
| **Mata Kuliah** | Game Development |
| **Dosen Pengampu** | TAUFIK RENDI ANGGARA, S.Si, M.T. |
| **Universitas** | Universitas Esa Unggul |

---

## 🎯 Latar Belakang & Kemampuan Otonom NPC

Dalam permainan *Survival Game* ini, setiap NPC ditempatkan pada dunia 2D dinamis dan harus mengambil keputusan secara otonom setiap *tick* untuk:
1. **Bertahan Hidup (*Survival*)**: Memantau kondisi nyawa (`HP`), tingkat kelaparan (`Hunger`), dan kebugaran (`Stamina`), serta menggunakan `Medkit`, `Food`, atau beristirahat tepat waktu.
2. **Menghadapi Musuh (*Combat & Tactical Evasion*)**: Mengevaluasi jarak musuh, jumlah kepungan predator, sisa `HP`, serta ketersediaan amunisi (`Ammo`) untuk memutuskan antara menyerang (`Attack`), menangkis serangan jarak dekat (`Defend`), atau melarikan diri ke tempat aman (`Flee`).
3. **Mengelola Sumber Daya (*Resource Management*)**: Mencari makanan di alam (`Forage Food`), mengumpulkan bahan baku (`Gather Material`), dan merakit obat/amunisi cadangan (`Craft Supplies`).
4. **Beradaptasi Terhadap Perubahan Kondisi Permainan (*Dynamic Adaptation*)**: Menyesuaikan perilaku terhadap pergantian siklus waktu (**Siang → Senja → Malam**) dan perubahan cuaca stokastik (**Cerah → Hujan → Badai**), seperti berlindung ke `Shelter` saat badai menerjang atau malam tiba.

---

## 🧠 Empat Pendekatan Algoritma Decision-Making

Keempat algoritma dikembangkan dari nol di dalam folder `ai/` dengan antarmuka seragam `decide(perception: WorldPerception) -> AIDecisionResult`:

```mermaid
flowchart TD
    W["SurvivalWorld (Cuaca, Waktu, Musuh, Resource)"] --> P["WorldPerception (Sensor NPC)"]
    P --> DT["1. Decision Tree (ai/decision_tree.py)"]
    P --> BT["2. Behaviour Tree (ai/behaviour_tree.py)"]
    P --> FL["3. Fuzzy Logic (ai/fuzzy_logic.py)"]
    P --> MS["4. Markov Systems (ai/markov_system.py)"]
    DT --> ACT["Eksekusi Aksi NPC (Attack, Defend, Flee, Heal, Eat, Craft, Gather, Shelter, Explore)"]
    BT --> ACT
    FL --> ACT
    MS --> ACT
    ACT --> W
```

### 1. Decision Tree (`ai/decision_tree.py`)
Dibangun mandiri menggunakan struktur pohon biner rekursif yang terdiri atas:
- **`DecisionNode`**: Mengevaluasi fungsi predikat boolean $f(\text{perception}) \in \{\text{True}, \text{False}\}$ dan meneruskan evaluasi ke `true_branch` atau `false_branch` sambil merekam jejak penalaran (*decision path*).
- **`ActionLeafNode`**: Simpul daun yang mengembalikan aksi konkret `ActionType`.
- **Urutan Hirarki Prioritas**:
  1. Keselamatan Nyawa Kritis (`HP <= 35`) $\rightarrow$ `Heal` atau `Flee` / `Seek Shelter`.
  2. Ancaman Musuh Terdekat (`Jarak <= 5.5`) $\rightarrow$ evaluasi `HP`, `Stamina`, `Ammo`, dan jumlah pengeroyokan untuk memilih `Attack`, `Defend`, atau `Flee`.
  3. Kelaparan Mendesak (`Hunger >= 65`) $\rightarrow$ `Eat` (jika ada stok) atau `Gather Food`.
  4. Bahaya Lingkungan (`Badai` atau `Malam`) $\rightarrow$ `Seek Shelter`, lalu merakit suplai atau beristirahat di dalam shelter.
  5. Manajemen Sumber Daya & Eksplorasi $\rightarrow$ `Craft Supplies`, `Gather Food`, `Gather Material`, `Rest`, atau `Explore`.

### 2. Behaviour Tree (`ai/behaviour_tree.py`)
Dibangun mandiri dengan siklus eksekusi berbasis *tick* yang mengembalikan tiga status standar (`SUCCESS`, `FAILURE`, `RUNNING`) serta memori bersama **`Blackboard`**:
- **Composite Nodes**:
  - `Selector` (`[?]`): Mengeksekusi *child* dari prioritas tertinggi (kiri ke kanan) hingga menemukan simpul yang mengembalikan `SUCCESS` atau `RUNNING`.
  - `Sequence` (`[->]`): Mengeksekusi *child* secara berurutan dan berhenti seketika apabila ada simpul yang `FAILURE` atau masih `RUNNING`.
- **Decorator Nodes**:
  - `Inverter`: Membalik status `SUCCESS` $\leftrightarrow$ `FAILURE`.
  - `CooldownDecorator`: Membatasi frekuensi aktivasi aksi tertentu dalam rentang *tick*.
- **Leaf Nodes**:
  - `ConditionNode` & `BTActionNode` dengan dukungan komitmen tugas multi-*tick* (`RUNNING`), namun tetap **reaktif** sehingga dapat diinterupsi kapan saja oleh cabang darurat/pertempuran di bagian kiri `Root Selector`.

### 3. Fuzzy Logic (`ai/fuzzy_logic.py`)
Mengimplementasikan **Sistem Inferensi Fuzzy Mamdani** secara penuh dari nol tanpa pustaka komputasi eksternal:
1. **Fuzzifikasi (*Fuzzification*)**: Memetakan nilai tegas (*crisp*: `HP`, `Hunger`, `Stamina`, `Threat`, `Ammo`, `Supply`, `Environment`) ke derajat keanggotaan $\mu \in [0, 1]$ menggunakan fungsi keanggotaan **Segitiga (`trimf`)** dan **Trapesium (`trapmf`)**.
2. **Evaluasi Basis Aturan (*Rule Base*)**: Mengevaluasi 19 aturan linguistik *IF–THEN* menggunakan operator Zadeh:
   - $\mu_{A \cap B} = \min(\mu_A, \mu_B)$ (`AND`)
   - $\mu_{A \cup B} = \max(\mu_A, \mu_B)$ (`OR`)
   - $\mu_{\neg A} = 1 - \mu_A$ (`NOT`)
3. **Agregasi & Defuzzifikasi *Centroid* (*Center of Gravity*)**: Menggabungkan kurva implikasi seluruh aturan pada tiap kategori perilaku dan menghitung titik berat numerik pada domain $[0, 100]$:
   $$z^* = \frac{\sum_{i} z_i \cdot \mu_{\text{agg}}(z_i)}{\sum_{i} \mu_{\text{agg}}(z_i)}$$
   Kategori perilaku dengan nilai urgensi tegas $z^*$ tertinggi dipilih untuk dieksekusi.

### 4. Markov Systems (`ai/markov_system.py`)
Menggabungkan dua mekanisme Markovian murni:
1. **Markov Chain Weather Predictor**: Memodelkan perubahan cuaca (`CLEAR`, `RAIN`, `STORM`) menggunakan matriks probabilitas transisi $P_W$ berukuran $3 \times 3$ dan perkalian vektor-matriks manual $\pi_{t+k} = \pi_t P_W^k$ untuk memprediksi peluang datangnya badai beberapa siklus ke depan.
2. **Context-Adaptive Markov State Transition & Bellman Value Evaluation**:
   - Ruang status perilaku $S = \{\text{EXPLORE}, \text{FORAGE}, \text{GATHER\_CRAFT}, \text{RECOVER}, \text{COMBAT}, \text{EVADE}, \text{SHELTER}\}$.
   - Matriks transisi dasar $T_0(s' \mid s)$ menjaga kontinuitas status (sifat rantai Markov $P(S_{t+1} \mid S_t)$), dimodulasi secara dinamis oleh fungsi *reward* kondisi permainan $R(s)$ serta dievaluasi menggunakan persamaan **Iterasi Nilai Bellman**:
     $$V_{k+1}(s) = R(s) + \gamma \sum_{s' \in S} P(s' \mid s) \, V_k(s')$$
   - Setiap baris distribusi posterior dinormalisasi sehingga $\sum_{s'} P(S_{t+1}=s' \mid S_t) = 1.0$.

---

## 📊 Perbandingan Karakteristik Keempat Algoritma

| Aspek | Decision Tree | Behaviour Tree | Fuzzy Logic | Markov Systems |
| :--- | :--- | :--- | :--- | :--- |
| **Sifat Keputusan** | Deterministik, biner tegas | Modular, reaktif & *stateful* (`RUNNING`) | Kontinu, halus (*smooth trade-off*) | Probabilistik, memiliki memori status & prediksi |
| **Penanganan Ketidakpastian** | Batas ambang (*threshold*) kaku | Komitmen tugas via `Blackboard` | Derajat keanggotaan $[0, 1]$ | Matriks peluang transisi & ekspektasi *reward* |
| **Kelebihan Utama di Game** | Sangat cepat & alur keputusan mudah diaudit | Standar industri Game AI, mudah diperluas | Sangat alami saat banyak kondisi berbenturan | Mampu memprediksi risiko cuaca & menjaga inersia aksi |

---

## 📂 Struktur Direktori

```text
Survival-Game/
├── main.py                      # Entry point utama (Mode Visual 2D GUI & Mode CLI)
├── core/
│   ├── __init__.py
│   └── game_state.py            # Engine dunia 2D, siklus cuaca/waktu, musuh, resource & NPC
├── ai/
│   ├── __init__.py
│   ├── decision_tree.py         # Implementasi mandiri Decision Tree
│   ├── behaviour_tree.py        # Implementasi mandiri Behaviour Tree + Blackboard
│   ├── fuzzy_logic.py           # Implementasi mandiri Fuzzy Logic Mamdani + Centroid
│   └── markov_system.py         # Implementasi mandiri Markov Chain & Bellman MDP
├── ui/
│   ├── __init__.py
│   └── gui_simulator.py         # Simulator Visual 2D interaktif (Tkinter bawaan Python)
└── tests/
    └── test_ai_algorithms.py    # Unit testing otomatis seluruh skenario keputusan NPC
```

---

## 🚀 Langkah-Langkah Cara Menjalankan Tugas

Program ini dibangun menggunakan **Python Standard Library murni**, sehingga **tidak memerlukan instalasi `pip install` atau *library* pihak ketiga apa pun**. Cukup pastikan **Python 3.9+** sudah terpasang di komputer.

### Langkah 1: Clone Repositori & Masuk ke Folder Proyek
Buka **Terminal / Command Prompt / PowerShell**, lalu jalankan perintah berikut:
```bash
git clone https://github.com/mgeraldiarr/Survival-Game.git
cd Survival-Game
```
*(Jika folder proyek sudah terbuka di komputer lokal, cukup arahkan terminal ke direktori proyek).*

### Langkah 2: Pastikan Python Sudah Terpasang
Cek versi Python yang aktif:
```bash
python --version
```

### Langkah 3: Menjalankan Mode Visual 2D Interaktif (GUI — Direkomendasikan)
Jalankan *file* utama tanpa argumen tambahan untuk membuka jendela simulasi visual 2D (`tkinter`):
```bash
python main.py
```
**Cara menggunakan jendela Simulator Visual 2D:**
1. Klik tombol **`▶ Start Simulasi`** untuk menjalankan pergerakan dan pengambilan keputusan ke-4 NPC secara *real-time* (`Alpha` = Decision Tree, `Bravo` = Behaviour Tree, `Charlie` = Fuzzy Logic, `Delta` = Markov Systems), atau klik **`⏭ Step 1 Tick`** untuk mengamati keputusan selangkah demi selangkah.
2. Gunakan tombol uji kondisi dinamis di bagian atas untuk menguji adaptasi AI secara langsung:
   - **`🐺 Spawn Musuh`**: Memunculkan predator baru di peta untuk melihat reaksi tempur (`Attack` / `Defend`) atau menghindar (`Flee`).
   - **`📦 Drop Resource`**: Menambahkan suplai makanan dan material di peta.
   - **`⛈ Ubah Cuaca`**: Mengganti cuaca (`Cerah` → `Hujan` → `Badai`) untuk menguji kepatuhan NPC mencari `Shelter`.
   - **`🌙 Ubah Waktu`**: Mengganti waktu (`Siang` → `Senja` → `Malam`).
   - **`🔄 Reset Dunia`**: Mengulang simulasi dari kondisi awal.
3. Perhatikan panel sebelah kanan untuk membaca **status vital, isi inventori, serta jejak penalaran (*AI Reasoning Trace*)** masing-masing algoritma pada setiap *tick*.

### Langkah 4: Menjalankan Mode Simulasi Terminal / CLI
Apabila ingin melihat log keputusan berbasis teks langsung di terminal beserta tabel komparasi hasil akhir tanpa membuka jendela GUI:
```bash
python main.py --cli --ticks 40
```

Anda juga dapat menjalankan dan menguji **satu algoritma spesifik saja** di mode CLI:
```bash
python main.py --cli --algo dt       # Menjalankan NPC Decision Tree saja
python main.py --cli --algo bt       # Menjalankan NPC Behaviour Tree saja
python main.py --cli --algo fuzzy    # Menjalankan NPC Fuzzy Logic saja
python main.py --cli --algo markov   # Menjalankan NPC Markov Systems saja
```

### Langkah 5: Menjalankan Demo Mandiri per File Algoritma
Setiap modul algoritma di dalam folder `ai/` memiliki skenario uji mandiri yang dapat langsung dijalankan satu per satu:
```bash
python ai/decision_tree.py
python ai/behaviour_tree.py
python ai/fuzzy_logic.py
python ai/markov_system.py
```

### Langkah 6: Menjalankan Pengujian Otomatis (*Unit Testing*)
Untuk memverifikasi bahwa keempat algoritma mengambil keputusan yang tepat pada seluruh skenario kritis (nyawa kritis, pertempuran, kelaparan, badai, manajemen *crafting*, dan validitas probabilitas Markov):
```bash
python -m unittest discover -s tests -v
```
