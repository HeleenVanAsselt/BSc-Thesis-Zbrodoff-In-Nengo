import nengo
import nengo_spa as spa
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import defaultdict

s = spa.sym

D = 256
N = 50
SEED = 1234
SIM_TIME = 100.0
WAIT_DUR = 0.30
LOAD_DUR = 0.10
PES_LEARNING_RATE= 5e-4
RETRIEVAL_CONFIDENCE_THRESHOLD = 0.5
random.seed(SEED)

problem_index      = [0]
reset_start        = [-1.0]
done_was_high      = [False]
pending_next_index = [-1]
all_done           = [False]

answer_snapshot = [np.zeros(D)]

current_trial_start = [0.0]
done_events = []

rt_data       = {'counting': defaultdict(list), 'retrieval': defaultdict(list)}
accuracy_data = {'counting': [0, 0], 'retrieval': [0, 0]}

num_memory_items = [
    'NA*ZERO+NB*ONE',
    'NA*ONE+NB*TWO',
    'NA*TWO+NB*THREE',
    'NA*THREE+NB*FOUR',
    'NA*FOUR+NB*FIVE',
]

let_memory_items = [
    'A*LA+B*LB',
    'A*LB+B*LC',
    'A*LC+B*LD',
    'A*LD+B*LE',
    'A*LE+B*LF',
    'A*LF+B*LG',
    'A*LG+B*LH',
    'A*LH+B*LI',
    'A*LI+B*LJ',
    'A*LJ+B*LK',
]


base_problems = [
    ('LA', 'TWO', 'LC'), # = YES
    ('LA', 'TWO', 'LD'), # = NO
	('LB', 'THREE', 'LE'), # = YES
	('LB', 'THREE', 'LF'), # = NO
	('LC', 'FOUR', 'LG'), # = YES
	('LC', 'FOUR', 'LH'), # = NO
	('LD', 'TWO', 'LF'), # = YES
	('LD', 'TWO', 'LG'), # = NO
	('LE', 'THREE', 'LH'), # = YES
	('LE', 'THREE', 'LI'), # = NO
	('LF', 'FOUR', 'LJ'), # = YES
	('LF', 'FOUR', 'LK'), # = NO
]

_problem_specs = []
for rep in range(8):
    problems = base_problems.copy()
    _problem_specs.extend(problems)

random.shuffle(_problem_specs)

letter_chain = {}
for item in let_memory_items:
    parts = item.split('+')
    src = parts[0].split('*')[1]
    dst = parts[1].split('*')[1]
    letter_chain[src] = dst

number_to_steps = {
    'ZERO': 0, 'ONE': 1, 'TWO': 2,
    'THREE': 3, 'FOUR': 4, 'FIVE': 5,
}

def get_answer(letter, number_str, compare_answer):
    steps = number_to_steps[number_str]
    cur = letter
    for _ in range(steps):
        cur = letter_chain[cur]
    return 'YES' if cur == compare_answer else 'NO'

correct_answer_vecs = {}

print("Problem answers:")
for (letter, number, compare_answer) in set(_problem_specs):
    problem_answer = get_answer(letter, number, compare_answer)
    print(f"  {letter}+{number}={compare_answer} -> {problem_answer}")

model = spa.Network(seed=SEED)

letter_mapping = ['LA', 'LB', 'LC', 'LD', 'LE', 'LF', 'LG', 'LH', 'LI', 'LJ', 'LK']
number_mapping = ['ZERO', 'ONE', 'TWO', 'THREE', 'FOUR', 'FIVE']
yes_no_mapping = ['YES', 'NO']

with model:
    goal    = spa.State(D)

    eq_answer = spa.WTAAssocMem(
        threshold=0.3, input_vocab=D,
        mapping=letter_mapping,
        function=lambda x: x > 0, n_neurons=1000,
    )

    nengo.Connection(eq_answer.output, eq_answer.input, synapse=None, transform=0.35)

    answer = spa.ThresholdingAssocMem(
        threshold=0.5, input_vocab=D,
        mapping=yes_no_mapping,
        function=lambda x: x > 0,
    )

    wm_num  = spa.State(D, feedback=0.3)
    wm_let  = spa.State(D, feedback=0.3)

    wm_num_clean = spa.ThresholdingAssocMem(
        threshold=0.3, input_vocab=D,
        mapping=number_mapping,
        function=lambda x: x > 0,
    )
    wm_num >> wm_num_clean

    wm_let_clean = spa.ThresholdingAssocMem(
        threshold=0.3, input_vocab=D,
        mapping=letter_mapping,
        function=lambda x: x > 0,
    )
    wm_let >> wm_let_clean

    num_memory = spa.WTAAssocMem(
        threshold=0, input_vocab=D,
        mapping=num_memory_items, function=lambda x: x > 0,
        n_neurons=1000,
    )

    let_memory = spa.WTAAssocMem(
        threshold=0, input_vocab=D,
        mapping=let_memory_items, function=lambda x: x > 0,
        n_neurons=1000,
    )

    learn = spa.WTAAssocMem(
        threshold=0.3, input_vocab=D,
        mapping=letter_mapping,
        function=lambda x: x > 0, n_neurons=1000,
    )
    nengo.Connection(learn.output, learn.input, synapse=None, transform=0.4)

    eq_answer >> learn

    learn_in  = nengo.Ensemble(n_neurons=D * N, dimensions=D,
                               intercepts=[0.1] * (D * N))
    learn_out = nengo.Ensemble(n_neurons=D * N, dimensions=D)

    pes_conn = nengo.Connection(
        learn_in, learn_out, synapse=None,
        learning_rule_type=nengo.PES(learning_rate=PES_LEARNING_RATE),
    )

    retrieval = spa.State(D, neurons_per_dimension=50)
    nengo.Connection(learn_out, retrieval.input, synapse=None)

    retrieval_clean = spa.ThresholdingAssocMem(
        threshold=RETRIEVAL_CONFIDENCE_THRESHOLD, input_vocab=D,
        mapping=letter_mapping,
        function=lambda x: x > 0,
    )
    retrieval >> retrieval_clean

    error = nengo.Ensemble(n_neurons=D * N, dimensions=D)
    nengo.Connection(learn_out,     error, synapse=None)
    nengo.Connection(learn.output, error, synapse=None, transform=-1)
    nengo.Connection(error, pes_conn.learning_rule, synapse=None)

    def learning_gate_fn(t):
        if reset_start[0] >= 0:
            elapsed = t - reset_start[0]
            if elapsed < WAIT_DUR:
                return 0.0
        return -30.0

    learning_gate = nengo.Node(learning_gate_fn, size_out=1)
    nengo.Connection(
        learning_gate, error.neurons,
        transform=np.ones((error.n_neurons, 1)),
        synapse=None,
    )

    def answer_monitor_fn(t, x):
        answer_snapshot[0] = x.copy()
        return 0.0

    answer_monitor = nengo.Node(answer_monitor_fn, size_in=D, size_out=1)
    nengo.Connection(answer.output, answer_monitor, synapse=0.05)

    action = spa.Network()

    with action:
        is_done      = spa.dot(goal * ~s.END, wm_num_clean)
        is_zero      = spa.dot(wm_num_clean, s.ZERO)
        yes_no_vocab = s.YES + s.NO
        num_vocab    = s.ZERO + s.ONE + s.TWO + s.THREE + s.FOUR + s.FIVE
        letter_vocab = s.LA + s.LB + s.LC + s.LD + s.LE + s.LF + s.LG + s.LH + s.LI + s.LJ + s.LK

        retrieval_mode = spa.dot(retrieval_clean, letter_vocab) * is_zero
        eq_answered = spa.dot(eq_answer, letter_vocab)
        is_answered = spa.dot(yes_no_vocab, answer)
        answer_true = spa.dot(goal * ~s.ANSWER, eq_answer)
        answer_false = 1 - spa.dot(goal * ~s.ANSWER, eq_answer)

        with spa.ActionSelection() as action_sel:
            spa.ifmax(
                spa.dot(wm_num_clean, num_vocab) - 2 * is_done,
                wm_let_clean * s.A >> let_memory,
                let_memory * ~s.B >> wm_let,
                wm_num_clean * s.NA >> num_memory,
                num_memory * ~s.NB >> wm_num,
            )
            spa.ifmax(
                2 * is_done - 3 * retrieval_mode,
                10 * wm_let_clean >> eq_answer,
            )
            spa.ifmax(
                2 * retrieval_mode - 2 * eq_answered,
                8 * retrieval_clean >> eq_answer,
            )
            spa.ifmax(
                2 * eq_answered * answer_true,
                s.YES >> answer,
            )
            spa.ifmax(
                2 * eq_answered * answer_false,
                s.NO >> answer,
            )

    
    vocab = model.vocabs[D]

    answer_vecs = np.array([vocab.parse(k).v for k in yes_no_mapping])

    for (letter, number, compare_answer) in set(_problem_specs):
        problem_answer = get_answer(letter, number, compare_answer)
        correct_answer_vecs[(letter, number, compare_answer)] = vocab.parse(problem_answer).v

    def decode_answer():
        v    = answer_snapshot[0]
        sims = answer_vecs @ v
        best_idx = int(np.argmax(sims))
        return yes_no_mapping[best_idx], float(sims[best_idx])

    def update_accuracy_and_latch(completed_problem_idx):
        prob_type = _problem_specs[completed_problem_idx]
        letter, number_str, compare_answer = prob_type
        correct_answer = get_answer(letter, number_str, compare_answer)
        best_answer, best_sim = decode_answer()
        correct = (best_answer == correct_answer) and (best_sim > 0.3)

        print(
            f"  [accuracy] {prob_type} → answer={best_answer} "
            f"correct_answer={correct_answer} "
            f"(correct={correct}, sim={best_sim:.2f})"
        )

    def goal_fn(t):
        start_key, end_key, answer_key = _problem_specs[problem_index[0]]
        return (
            vocab.parse(f"START*{start_key}").v
            + vocab.parse(f"END*{end_key}").v
            + vocab.parse(f"ANSWER*{answer_key}").v
        )

    goal_node = nengo.Node(goal_fn, size_out=D)
    nengo.Connection(goal_node, goal.input, synapse=None)

    def load_letter_fn(t):
        boot = t < LOAD_DUR
        if reset_start[0] >= 0:
            elapsed = t - reset_start[0]
            reload  = WAIT_DUR <= elapsed < WAIT_DUR + LOAD_DUR
        else:
            reload = False
        if boot or reload:
            current_trial_start[0] = t
            letter = _problem_specs[problem_index[0]][0]
            return vocab.parse(letter).v
        return np.zeros(D)

    letter_loader = nengo.Node(load_letter_fn, size_out=D)
    nengo.Connection(letter_loader, wm_let.input, synapse=None, transform=0.4)

    start_vec = vocab.parse("START").v
    end_vec   = vocab.parse("END").v

    def goal_to_probe_fn(t, goal_vec):
        unbound_start = np.fft.ifft(
            np.fft.fft(goal_vec) * np.conj(np.fft.fft(start_vec))
        ).real
        unbound_end = np.fft.ifft(
            np.fft.fft(goal_vec) * np.conj(np.fft.fft(end_vec))
        ).real
        bound = np.fft.ifft(
            np.fft.fft(unbound_start) * np.fft.fft(unbound_end)
        ).real
        return bound

    probe_node = nengo.Node(goal_to_probe_fn, size_in=D, size_out=D)
    nengo.Connection(goal_node,  probe_node, synapse=0.01)
    nengo.Connection(probe_node, learn_in,   synapse=None)

    zero_vec = vocab.parse("ZERO").v

    def load_number_fn(t):
        boot = t < LOAD_DUR
        if reset_start[0] >= 0:
            elapsed = t - reset_start[0]
            reload  = WAIT_DUR <= elapsed < WAIT_DUR + LOAD_DUR
        else:
            reload = False
        if boot or reload:
            return zero_vec
        return np.zeros(D)

    number_loader = nengo.Node(load_number_fn, size_out=D)
    nengo.Connection(number_loader, wm_num.input, synapse=None, transform=0.4)

    true_false_vocab_vec = vocab.parse('YES').v + vocab.parse('NO').v

    def done_detector_fn(t, x):
        sim_val = np.dot(x, true_false_vocab_vec)
        if sim_val > 0.4 and not done_was_high[0]:
            done_was_high[0]      = True
            reset_start[0]        = t
            completed_idx         = problem_index[0]
            next_idx              = (completed_idx + 1)
            done_events.append((
                t,
                completed_idx,
                current_trial_start[0],
            ))
            update_accuracy_and_latch(completed_idx)

            if next_idx >= len(_problem_specs):
                all_done[0] = True
                print(f"t={t:.3f}  problem {_problem_specs[completed_idx]} done, "
                      f"t={t:.3f}  all problems complete")
            else:
                pending_next_index[0] = next_idx
                print(f"t={t:.3f}  problem {_problem_specs[completed_idx]} done, "
                    f"next: {_problem_specs[next_idx]}")
        elif sim_val < 0.2:
            done_was_high[0] = False
        return 0.0

    done_detector = nengo.Node(done_detector_fn, size_in=D, size_out=1)
    nengo.Connection(answer.output, done_detector, synapse=0.05)

    def problem_advance_fn(t):
        if pending_next_index[0] >= 0 and reset_start[0] >= 0:
            elapsed = t - reset_start[0]
            if elapsed >= WAIT_DUR and problem_index[0] != pending_next_index[0]:
                problem_index[0] = pending_next_index[0]
        return 0.0

    nengo.Node(problem_advance_fn, size_out=1)

with model:
    p_letter    = nengo.Probe(wm_let_clean.output, synapse=0.03)
    p_num       = nengo.Probe(wm_num_clean.output,  synapse=0.03)
    p_learn     = nengo.Probe(learn.output,         synapse=0.03)
    p_retrieval = nengo.Probe(retrieval.output,      synapse=0.03)
    p_retrieval_clean = nengo.Probe(retrieval_clean.output, synapse=0.03)
    p_eq_answer = nengo.Probe(eq_answer.output, synapse=0.03)
    p_answer    = nengo.Probe(answer.output, synapse=0.03)
    p_action_sel = nengo.Probe(action_sel.thalamus.output, synapse=0.03)

with nengo.Simulator(model, dt=0.001, progress_bar=True) as sim:
    while not all_done[0] and sim.time < SIM_TIME:
        sim.run(0.5, progress_bar=False)

print(f"Stopped at t={sim.time:.3f}s")

times          = sim.trange()
answer_probe_data  = sim.data[p_answer]
action_sel_data    = sim.data[p_action_sel]


LOOK_BEFORE     = -0.05
LOOK_AFTER      = 0.05

MODE_CHECK_BACK = 0.05

yes_vec = vocab.parse('YES').v
no_vec  = vocab.parse('NO').v
yn_vecs = np.array([yes_vec, no_vec])

for (done_t, prob_idx, start_t) in done_events:
    prob_type = _problem_specs[prob_idx]
    letter, number_str, compare_answer = prob_type
    n_addends     = number_to_steps[number_str]
    correct_answer = get_answer(*prob_type)

    mode_mask = (times >= done_t - MODE_CHECK_BACK) & (times <= done_t)
    if mode_mask.sum() > 0:
        count_action_strength = float(action_sel_data[mode_mask, 1].mean())
        ret_action_strength   = float(action_sel_data[mode_mask, 2].mean())
    else:
        count_action_strength, ret_action_strength = 0.0, 0.0

    mode = 'retrieval' if ret_action_strength > count_action_strength else 'counting'

    t_start = done_t + LOOK_BEFORE
    t_end   = done_t + LOOK_AFTER
    mask    = (times >= t_start) & (times <= t_end)

    if mask.sum() > 0:
        window_data     = answer_probe_data[mask]
        peak_sims_per_t = window_data @ yn_vecs.T
        peak_magnitudes = peak_sims_per_t.max(axis=1)
        best_t_idx      = int(np.argmax(peak_magnitudes))
        best_vec        = window_data[best_t_idx]
    else:
        idx      = int(np.argmin(np.abs(times - t_start)))
        best_vec = answer_probe_data[idx]

    sims           = yn_vecs @ best_vec
    best_idx       = int(np.argmax(sims))
    best_answer    = yes_no_mapping[best_idx]
    best_sim       = float(sims[best_idx])
    answer_correct = (best_answer == correct_answer)

    rt = done_t - start_t
    rt_data[mode][n_addends].append(rt)
    accuracy_data[mode][1] += 1
    if answer_correct:
        accuracy_data[mode][0] += 1

    print(
        f"  [post-score] prob={prob_type} mode={mode} "
        f"(count_strength={count_action_strength:.2f}, ret_strength={ret_action_strength:.2f}) "
        f"n={n_addends} answer={best_answer} correct={correct_answer} "
        f"ok={answer_correct} sim={best_sim:.2f} RT={rt:.3f}s"
    )

print("\n=== Accuracy Summary ===")
for mode in ('counting', 'retrieval'):
    n_correct, n_total = accuracy_data[mode]
    print(f"{mode.capitalize()} accuracy: {n_correct}/{n_total}")

vocab = model.vocabs[D]

def decode_probe(sim_data, vocab, times, label):
    print(f"\n=== {label} ===")
    prev = None
    for t, v in zip(times, sim_data):
        sims  = {key: np.dot(vocab.parse(key).v, v) for key in vocab.keys()}
        best  = max(sims, key=sims.get)
        score = sims[best]
        if best != prev and score > 0.3:
            print(f"t={t:.3f} → {best} (sim={score:.2f})")
            prev = best

decode_probe(sim.data[p_answer], vocab, times, "Answer")

plots = [
    (p_letter,    letter_mapping, 'Letter WM (clean)'),
    (p_num,       number_mapping, 'Number WM (clean)'),
    (p_learn,     letter_mapping, 'Learn'),
    (p_eq_answer, letter_mapping, 'Equation answer'),
    (p_answer,    yes_no_mapping, "Answer"),
    (p_retrieval, letter_mapping, 'Retrieval'),
    (p_retrieval_clean, letter_mapping, 'Retrieval (clean)'),
]

fig, axes = plt.subplots(len(plots) + 1, 1, figsize=(24, 18), sharex=True)

for ax, (probe, keys, title) in zip(axes, plots):
    for key in keys:
        sims = sim.data[probe] @ vocab.parse(key).v
        ax.plot(times, sims, label=key)
    ax.axhline(0.3, color='k', linestyle='--', alpha=0.4)
    ax.set_title(title)
    ax.set_ylabel("Similarity")
    ax.legend(fontsize=7, ncol=4)
    ax.set_ylim(-0.3, 1.1)

axes[-1].plot(times, action_sel_data[:, 0], label='counting subaction', alpha=0.7)
axes[-1].plot(times, action_sel_data[:, 1], label='counting done', alpha=0.7)
axes[-1].plot(times, action_sel_data[:, 2], label='retrieval done', alpha=0.7)
axes[-1].plot(times, action_sel_data[:, 3], label='YES answer', alpha=0.7)
axes[-1].plot(times, action_sel_data[:, 4], label='NO answer', alpha=0.7)
axes[-1].set_title('Action Selection (thalamus output, ground truth)')
axes[-1].set_ylabel("Activation")
axes[-1].set_ylim(-0.1, 1.2)
axes[-1].legend(fontsize=7)
axes[-1].set_xlabel("Time (s)")

plt.suptitle(
    f"Zbrodoff — accuracy-based retrieval switching", fontsize=12
)
plt.tight_layout()
plt.savefig("zbrodoff_probes_full_model.png", dpi=150)
plt.close()
print("Plot saved.")

all_addends = sorted(
    set(list(rt_data['counting'].keys()) + list(rt_data['retrieval'].keys()))
)

count_means = []
count_x     = []
ret_means   = []
ret_x       = []

print("Average reaction times:")
print("-" * 40)

for n in all_addends:
    if rt_data['counting'][n]:
        count_mean = np.mean(rt_data['counting'][n])
        count_means.append(count_mean)
        count_x.append(n)

        print(f"Addends: {n:2d} | Counting  : {count_mean:.3f} s")

    if rt_data['retrieval'][n]:
        ret_mean = np.mean(rt_data['retrieval'][n])
        ret_means.append(ret_mean)
        ret_x.append(n)

        print(f"Addends: {n:2d} | Retrieval : {ret_mean:.3f} s")