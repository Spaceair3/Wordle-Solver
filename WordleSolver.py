from json import dump, load
import time
from pathlib import Path
import numpy as np
from sys import float_info

CURRENT_DIR = Path(__file__).resolve().parent

CHAR_TO_CODE = {"a": 0, "p": 1, "c": 2}
CODE_TO_CHAR = ["a", "p", "c"]
POWERS_OF_3 = np.array([81, 27, 9, 3, 1], dtype=np.int32)

with open(CURRENT_DIR / "WordleGuessPool.json", "r") as f:
    GUESS_POOL = load(f)
with open(CURRENT_DIR / "WordleAnswerPool.json", "r") as f:
    ANSWER_POOL = load(f)

FEEDBACK_MATRIX = np.load(CURRENT_DIR / "FeedbackMatrix.npy")
GUESS_TO_IDX = {w: i for i, w in enumerate(GUESS_POOL)}
ANSWER_TO_IDX = {w: i for i, w in enumerate(ANSWER_POOL)}
ANSWER_GUESS_INDICES = np.array([GUESS_TO_IDX[w] for w in ANSWER_POOL], dtype=np.int32)

_TURN1_RANKED = None

def feedback_str_to_id(fb_str):
    return sum(CHAR_TO_CODE[ch] * p for ch, p in zip(fb_str, POWERS_OF_3))

def feedback_id_to_str(fb_id):
    chars = []
    for p in POWERS_OF_3:
        chars.append(CODE_TO_CHAR[fb_id // p])
        fb_id %= p
    return "".join(chars)

def score_guess_idx(g_idx, active_ans_indices):
    total = len(active_ans_indices)
    if total <= 1:
        return 0, 0.0

    row = FEEDBACK_MATRIX[g_idx, active_ans_indices]
    counts = np.bincount(row, minlength=243)
    sum_sq = int(np.sum(counts * counts))
    mean_eliminated = total - sum_sq / total
    return sum_sq, float(mean_eliminated)

def rank_guesses(active_ans_indices):
    total = len(active_ans_indices)
    if total <= 2:
        return ANSWER_GUESS_INDICES[active_ans_indices].tolist()

    sub_matrix = FEEDBACK_MATRIX[:, active_ans_indices]
    sorted_rows = np.sort(sub_matrix, axis=1)
    changes = np.ones_like(sorted_rows, dtype=bool)
    changes[:, 1:] = sorted_rows[:, 1:] != sorted_rows[:, :-1]

    row_ids, col_starts = np.nonzero(changes)
    col_ends = np.empty_like(col_starts)
    col_ends[:-1] = np.where(row_ids[1:] == row_ids[:-1], col_starts[1:], total)
    col_ends[-1] = total

    bucket_sizes = col_ends - col_starts
    sum_sq = np.bincount(
        row_ids,
        weights=bucket_sizes * bucket_sizes,
        minlength=len(GUESS_POOL),
    ).astype(np.int64)

    # 3-Tier tie-breaker:
    # Tier 2 = still possible answer | Tier 1 = original answer pool | Tier 0 = other valid guess
    tier = np.zeros(len(GUESS_POOL), dtype=np.int8)
    tier[ANSWER_GUESS_INDICES] = 1
    tier[ANSWER_GUESS_INDICES[active_ans_indices]] = 2

    # Primary: lowest sum_sq; Secondary: highest tier (2 -> 1 -> 0); Tertiary: alphabetical
    return np.lexsort((np.arange(len(GUESS_POOL)), -tier, sum_sq)).tolist()

def get_turn1_ranked():
    global _TURN1_RANKED
    if _TURN1_RANKED is None:
        _TURN1_RANKED = rank_guesses(np.arange(len(ANSWER_POOL), dtype=np.int32))
    return list(_TURN1_RANKED)


def get_feedback(guess, answer):
    if guess in GUESS_TO_IDX and answer in ANSWER_TO_IDX:
        fb_id = int(FEEDBACK_MATRIX[GUESS_TO_IDX[guess], ANSWER_TO_IDX[answer]])
        return feedback_id_to_str(fb_id)
    feedback = ['a'] * len(guess)
    answer_list = list(answer)
    for i in range(len(guess)):
        if guess[i] == answer[i]:
            feedback[i] = 'c'
            answer_list[i] = None
    for i in range(len(guess)):
        if feedback[i] == 'a' and guess[i] in answer_list:
            feedback[i] = 'p'
            answer_list[answer_list.index(guess[i])] = None
    return "".join(feedback)


def update_answer_indices(guess, feedback_str, active_ans_indices):
    target_id = feedback_str_to_id(feedback_str)
    g_idx = GUESS_TO_IDX[guess]
    row = FEEDBACK_MATRIX[g_idx, active_ans_indices]
    return active_ans_indices[row == target_id]


def solve():
    active_ans_indices = np.arange(len(ANSWER_POOL), dtype=np.int32)
    ranked_guess_indices = get_turn1_ranked()
    guesses = 0
    sig_digits = int(-np.log10(np.finfo(float).eps))  # 15 significant digits

    print("Feedback Codes: c = correct/green, p = present/yellow, a = absent/grey")
    print("Enter feedback as a continuous string of characters (e.g. 'ccpaa')")

    while True:
        guesses += 1
        active_ans_set = set(ANSWER_GUESS_INDICES[active_ans_indices].tolist())
        top_5 = ranked_guess_indices[:5]

        print(f"\nGuess {guesses} | Possible Answers Remaining: {len(active_ans_indices)}")
        print("+------+-------+-----------------------+-----------------+")
        print("| Rank | Word  | Mean Words Eliminated | Possible Answer |")
        print("+------+-------+-----------------------+-----------------+")

        prev_rank_key = None
        current_rank = 1
        for ref, g_idx in enumerate(top_5, start=1):
            word = GUESS_POOL[g_idx]
            is_valid_answer = g_idx in active_ans_set
            current_sum_sq, display_score = score_guess_idx(g_idx, active_ans_indices)

            # Rank ties only when BOTH mean words eliminated AND valid-answer status match
            rank_key = (current_sum_sq, is_valid_answer)
            if prev_rank_key is not None and rank_key != prev_rank_key:
                current_rank = ref
            prev_rank_key = rank_key

            int_digits = len(str(int(display_score))) if display_score >= 1 else 1
            decimals = max(0, sig_digits - int_digits)

            is_answer_str = "Yes" if is_valid_answer else "No"
            print(f"| {current_rank:<4} | {word:<5} | {display_score:>21.{decimals}f} | {is_answer_str:<15} | [{ref}]")

        print("+------+-------+-----------------------+-----------------+")

        while True:
            user_guess = input(f"Word guessed: ").strip().lower()
            if not user_guess:
                print("Invalid input — enter a valid 5-letter Wordle word.")
                continue
            if user_guess.isdigit() and 1 <= int(user_guess) <= len(top_5):
                guess = GUESS_POOL[top_5[int(user_guess) - 1]]
                break
            if user_guess in GUESS_TO_IDX:
                guess = user_guess
                break
            print("Invalid input — enter a valid 5-letter Wordle word.")

        while True:
            feedback = input("Feedback: ").strip().lower()
            if not feedback:
                feedback = "ccccc"
            if len(feedback) == 5 and all(ch in "cpa" for ch in feedback):
                break
            print("Invalid feedback — enter 5 characters using only c, p, or a.")

        if feedback == "ccccc":
            print(f"\nSolved '{guess}' in {guesses} guesses!")
            break

        active_ans_indices = update_answer_indices(guess, feedback, active_ans_indices)
        if len(active_ans_indices) == 0:
            print("\nNo matching answers left! Double-check that your word and feedback were entered accurately.")
            break

        ranked_guess_indices = rank_guesses(active_ans_indices)


def simulate():
    total_games = len(ANSWER_POOL)
    turn1_ranked = get_turn1_ranked()
    turn1_g_idx = turn1_ranked[0]
    turn1_guess = GUESS_POOL[turn1_g_idx]

    guess_counts = []
    game_logs = []
    start_time = time.time()
    print(f"Starting simulation across {total_games} answers...")

    for ans_idx in range(total_games):
        active_ans_indices = np.arange(total_games, dtype=np.int32)
        g_idx = turn1_g_idx
        guess = turn1_guess
        guesses = 1

        fb_id = int(FEEDBACK_MATRIX[g_idx, ans_idx])
        feedback = feedback_id_to_str(fb_id)
        steps = [{"guess": guess, "feedback": feedback}]

        while fb_id != 242:  # 242 == "ccccc"
            active_ans_indices = active_ans_indices[FEEDBACK_MATRIX[g_idx, active_ans_indices] == fb_id]
            ranked = rank_guesses(active_ans_indices)
            g_idx = ranked[0]
            guess = GUESS_POOL[g_idx]
            guesses += 1

            fb_id = int(FEEDBACK_MATRIX[g_idx, ans_idx])
            feedback = feedback_id_to_str(fb_id)
            steps.append({"guess": guess, "feedback": feedback})

        guess_counts.append(guesses)
        game_logs.append({
            "answer": ANSWER_POOL[ans_idx],
            "total_guesses": guesses,
            "solved": guesses <= 6,
            "steps": steps,
        })

        if (ans_idx + 1) % 500 == 0 or (ans_idx + 1) == total_games:
            print(f"  Progress: {ans_idx + 1}/{total_games} games ({time.time() - start_time:.1f}s)")

    guess_np = np.array(guess_counts)
    average = float(np.mean(guess_np))
    greater_than_6 = int(np.count_nonzero(guess_np > 6))
    win_rate = float((total_games - greater_than_6) / total_games * 100)

    unique_counts, freq = np.unique(guess_np, return_counts=True)
    distribution = {int(k): int(v) for k, v in zip(unique_counts, freq)}

    results_data = {
        "opening_guess": turn1_guess,
        "total_games": total_games,
        "mean_guesses": round(average, 12),
        "win_rate_percent": round(win_rate, 2),
        "losses": greater_than_6,
        "guess_distribution": distribution,
        "guess_counts_array": guess_np.tolist(),
        "games": game_logs,
    }

    with open(CURRENT_DIR / "WordleSimulationResults.json", "w") as json_file:
        dump(results_data, json_file, indent=4)

    print(f"\nSimulation complete in {time.time() - start_time:.1f}s!")
    print(f"Mean Guesses: {average:.12f} | Win Rate: {win_rate:.2f}% | Losses (>6): {greater_than_6}")
    print(f"All results saved to 'WordleSimulationResults.json'")

print("Wordle Solver!")
simulation = input("Do you want to run a simulation of all possible answers (s) or solve a specific Wordle game (g)?\n> ")
while simulation.lower() not in ['s', 'g']:
    simulation = input("Invalid input. Please enter 's' for simulation or 'g' for game mode.\n> ")

if simulation.lower() == "s":
    simulate()
elif simulation.lower() == "g":
    solve()