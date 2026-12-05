# Wordle Solver

An interactive Python CLI Wordle solver, full-dictionary simulator, and automated NYT word pool scraper powered by NumPy.

---

## Features

* **Interactive Live Solver (`g`):** Ranks the top five recommended guesses on every turn alongside their exact **Mean Words Eliminated**, handles tied ranks cleanly, and lets you select a recommendation by reference number or enter any custom 5-letter guess you played.
* **Full-Dictionary Simulator (`s`):** Benchmarks the solver across all **3,209** possible target answers and exports a full JSON report (`WordleSimulationResults.json`) with guess distributions and step-by-step logs.
* **Automated NYT Data Fetcher:** Scrapes the latest valid guess and target answer pools from NYT and compiles a fast base-3 lookup matrix (`FeedbackMatrix.npy`) for instant evaluation.
* **Trap-Breaking Strategy:** Evaluates all 14,855 valid guesses on every turn rather than restricting moves to remaining answers, allowing tactical "burner" words (such as `gowfs` or `pulis`) to resolve dense rhyme traps without running out of guesses.

---

## Setup & Usage

1. **Install NumPy** (the only external dependency):
   ```bash
   pip install numpy
   ```

2. **Run the solver**:
   ```bash
   python WordleSolver/WordleSolver.py
   ```
   * Enter **`g`** for **Game Mode** to solve a live puzzle. Input tile feedback as a 5-character string using `c` (correct/green), `p` (present/yellow), and `a` (absent/grey)—for example, `aaapc`.
   * Enter **`s`** for **Simulation Mode** to simulate all 3,209 answers and save detailed results to `WordleSimulationResults.json`.

3. *(Optional)* **Refresh Word Pools & Feedback Matrix**:
   The repository comes pre-populated with `WordleGuessPool.json`, `WordleAnswerPool.json`, and `FeedbackMatrix.npy`. To fetch fresh lists and rebuild the matrix:
   ```bash
   python WordleSolver/FetchWordleData.py
   ```

---

## How It Works

1. **Comparing Potential Guesses:**
   Potential guesses are compared using the **Mean Words Eliminated** metric. Guesses with a higher **Mean Words Eliminated** are selected for recommendation as they can be expected to more consistently eliminate a larger portion of the remaining possible answers.

2. **Calculating and Maximizing the Mean Words Eliminated:**
   When considering each potential guess, all $N$ remaining possible answers are grouped into $243$ possible feedback buckets. Letting $c_i$ denote the size of bucket $i$ for $i \in \{0, 1, \dots, 242\}$, the probability of landing in bucket $i$ (assuming each answer is equally likely) is $p_i = \frac{c_i}{N}$. The expected number of remaining answers after the guess is therefore:

   $$\sum_{i=0}^{242} c_i p_i = \sum_{i=0}^{242} \frac{c_i^2}{N}$$

   Subtracting this from $N$ gives the **Mean Words Eliminated** ($N - \sum_{i=0}^{242} \frac{c_i^2}{N}$), which can be maximized by minimizing the value of $\sum_{i=0}^{242} c_i^2$, or the sum of the squared bucket sizes.

3. **Exact Integer Tie-Breaking:**
   Ties in **Mean Words Eliminated** are resolved according to 3 priority tiers:
   * **Tier 1 (Highest Priority):** Currently possible answers (for an immediate winning chance)
   * **Tier 2 (Higher Priority):** Words in the original target answer pool
   * **Tier 3 (Lowest Priority):** All other valid 5-letter guesses
   
   If ties still exist after this resolution, recommendations are made based on the lexicographical ordering of the tied guesses.
4. **Feedback Precomputation and Optimisation:**
   Because the valid guess pool (`14,855` words) and target answer pool (`3,209` words) are fixed, every `(guess, answer)` pair always produces the exact same feedback pattern. Rather than recomputing string comparisons on every turn, `FetchWordleData.py` precomputes all `14,855 × 3,209` outcomes once and stores them in `FeedbackMatrix.npy`:
   * **Base-3 Encoding (`0`–`242`):** Each 5-tile feedback string is mapped to a unique 5-digit base-3 integer using `0` for absent/grey (`a`), `1` for present/yellow (`p`), and `2` for correct/green (`c`)—for example, `aaaaa` $\rightarrow 0$ and `ccccc` $\rightarrow 242$.
   * **Compact Memory Footprint (`uint8`):** Since every encoded ID fits within a single byte (`0`–`255`), the entire `47.6 million`-entry lookup table occupies only **~47.6 MB** on disk and in RAM.
   * **Vectorized Bucket Counting:** During gameplay and simulation, filtering remaining candidates becomes a single boolean array slice (`row == target_id`), and scoring all `14,855` candidates uses vectorized NumPy sorting and `bincount` operations in C rather than nested Python loops.


---

## Benchmark Results (based on data as of Dec 2026)

Simulated across all **3,209** target answers using the highest-ranked opening guess **`roate`**. These results can be obtained from running `WordleSolver` and entering `s` (for simulate) when first prompted:

| Metric | Result |
| :--- | :--- |
| **Opening Guess** | `roate` |
| **Total Answers Tested** | 3,209 |
| **Total Guesses Considered** | 14,855 |
| **Mean Guesses** | **3.6447** |
| **Win Rate (≤ 6 Guesses)** | **100.00%** |
| **Losses (> 6 Guesses)** | **0** |

### Guess Distribution

| Guesses | Words Solved | Percentage |
| :---: | :---: | :---: |
| **1** | 0 | 0.00% |
| **2** | 58 | 1.81% |
| **3** | 1,224 | 38.14% |
| **4** | 1,731 | 53.94% |
| **5** | 192 | 5.98% |
| **6** | 4 | 0.12% |
| **> 6** | **0** | **0.00%** |

---

## Project Structure

* **`WordleSolver.py`** — Interactive CLI solver (`g`) and full-dictionary simulator (`s`).
* **`FetchWordleData.py`** — Fetches guess/answer pools and builds `FeedbackMatrix.npy`.
* **`WordleGuessPool.json`** — Complete list of 14,855 valid Wordle guesses.
* **`WordleAnswerPool.json`** — Curated pool of 3,209 target solutions.
* **`FeedbackMatrix.npy`** — Precomputed `(14855, 3209)` `uint8` lookup table of encoded feedback patterns.
* **`WordleSimulationResults.json`** — Full JSON breakdown of benchmark stats and step-by-step game logs.
