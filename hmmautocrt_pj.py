import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


# ==========================================
# 3 HÀM LÕI HMM (Forward, Backward, Viterbi)
# ==========================================
def forward(T, E, pi_vec, obs):
    N = len(obs)
    alpha = np.zeros((len(pi_vec), N))
    alpha[:, 0] = E[obs[0], :] * pi_vec
    for t in range(1, N):
        alpha[:, t] = E[obs[t], :] * (T @ alpha[:, t - 1])
    P_O = np.sum(alpha[:, -1])
    return alpha, P_O


def backward(T, E, obs):
    N = len(obs)
    beta = np.ones((T.shape[0], N))
    for t in range(N - 2, -1, -1):
        beta[:, t] = T.T @ (E[obs[t + 1], :] * beta[:, t + 1])
    return beta


def viterbi(T, E, pi_vec, obs):
    N = len(obs)
    n_states = len(pi_vec)
    V = np.zeros((n_states, N))
    pointers = np.zeros((n_states, N), dtype=int)

    V[:, 0] = E[obs[0], :] * pi_vec
    for j in range(1, N):
        for i in range(n_states):
            probs = V[:, j - 1] * T[i, :] * E[obs[j], i]
            pointers[i, j] = np.argmax(probs)
            V[i, j] = np.max(probs)

    best_path = np.zeros(N, dtype=int)
    best_path[-1] = np.argmax(V[:, -1])
    best_prob = np.max(V[:, -1])
    for j in range(N - 1, 0, -1):
        best_path[j - 1] = pointers[best_path[j], j]
    return V, best_path, best_prob


# ==========================================
# EXERCISE 3: ĐỊNH LÝ BAYES
# ==========================================
P_prior = np.array([0.50, 0.20, 0.30])
P_lik = np.array([0.40, 0.10, 0.20])

P_Durham = np.sum(P_prior * P_lik)
P_Duke_Durham = (P_prior[0] * P_lik[0]) / P_Durham
print(f"Ex 3. P(Duke|Durham): {P_Duke_Durham:.6f}\n")


# ==========================================
# EXERCISE 5
# ==========================================
names_5 = ['Bullish', 'Bearish']
pi_5 = np.array([0.87, 0.13])
T_5 = np.array([[0.80, 0.50],
                [0.20, 0.50]])
E_5 = np.array([[0.75, 0.40],
                [0.25, 0.60]])
obs_5 = [1, 1, 0]  # Chuyển từ [2, 2, 1] của MATLAB sang index 0 của Python

alpha_5, P_O_5 = forward(T_5, E_5, pi_5, obs_5)
_, path_5, prob_5 = viterbi(T_5, E_5, pi_5, obs_5)

print("Ex 5. P(O1), P(O1:2), P(O):", [np.sum(alpha_5[:, 0]), np.sum(alpha_5[:, 1]), P_O_5])
print("Ex 5. Most likely state sequence:", [names_5[i] for i in path_5])
print("Ex 5. P(H*,O) and P(H*|O):", [prob_5, prob_5 / P_O_5])

H_all = np.array([
    [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
    [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]
])

total_p_brute = 0.0
max_p_brute = 0.0
print("\nExhaustive enumeration check:")
for i, h in enumerate(H_all):
    p = (pi_5[h[0]] * E_5[1, h[0]] *
         T_5[h[1], h[0]] * E_5[1, h[1]] *
         T_5[h[2], h[1]] * E_5[0, h[2]])
    total_p_brute += p
    max_p_brute = max(max_p_brute, p)
    print(f" Sequences {i + 1} ({h + 1}): P(H, O) = {p:.6f}")

print(f"-> TOTAL P(O) from 8 sequences   = {total_p_brute:.6f}")
print(f"-> MAX P(H*, O) from 8 sequences = {max_p_brute:.6f}\n")


# ==========================================
# EXERCISE 7
# ==========================================
names_dna = ['A', 'C', 'G', 'T']
pi_dna = np.array([0.25, 0.25, 0.25, 0.25])
T_dna = np.array([[0.400, 0.225, 0.400, 0.252],
                  [0.200, 0.325, 0.100, 0.223],
                  [0.150, 0.300, 0.200, 0.177],
                  [0.250, 0.150, 0.300, 0.348]])
obs_dna = [0, 3, 2]  # [1, 4, 3] trong MATLAB
alpha_dna, P_O_dna = forward(T_dna, T_dna, pi_dna, obs_dna)

print("Ex 7. Alpha:\n", alpha_dna)
print(f"Ex 7. P(O|lambda): {P_O_dna:.6f}\n")


# ==========================================
# CASE STUDY C1
# ==========================================
obs_c1 = [0, 1, 0, 0, 1]  # [1, 2, 1, 1, 2] trong MATLAB
alpha_c1, P_O_c1 = forward(T_5, E_5, pi_5, obs_c1)
beta_c1 = backward(T_5, E_5, obs_c1)
gamma_c1 = (alpha_c1 * beta_c1) / P_O_c1

print("C1. P(O) va gamma_1(Bullish):", [P_O_c1, gamma_c1[0, 0]])
print("C1. Forward matrix (ex 2.11):\n", alpha_c1)
print("C1. Backward matrix (ex 2.12):\n", beta_c1)
print("C1. Posterior probability (ex 2.13):\n", gamma_c1)

obs_c1_vit = [0, 1, 0]  # [1, 2, 1] trong MATLAB
V_c1, path_c1, prob_c1 = viterbi(T_5, E_5, pi_5, obs_c1_vit)
_, P_O_3days = forward(T_5, E_5, pi_5, obs_c1_vit)
cond_prob_c1 = prob_c1 / P_O_3days

print("C1. Viterbi matrix V (Ex 2.14):\n", V_c1)
print("C1. Most likely state sequence (Ex 2.14):", [names_5[i] for i in path_c1])
print("C1. Viterbi joint P(M,O) and conditional P(M|O) (Ex 2.14):", [prob_c1, cond_prob_c1], "\n")


# ==========================================
# CASE STUDY C2
# ==========================================
chars = ['a', 'e', 'l', 'r']
T_txt = np.array([[0.10, 0.29, 0.33, 0.21],
                  [0.17, 0.18, 0.40, 0.36],
                  [0.28, 0.21, 0.27, 0.29],
                  [0.45, 0.32, 0.00, 0.14]])
T2_txt = T_txt @ T_txt

idx3 = np.argmax(T_txt[:, 1])
idx4 = np.argmax(T2_txt[:, 1])
print("C2.1. Word completion for 'he':", f"he{chars[idx3]}{chars[idx4]}")

pi_auto = np.array([0.75, 0.125, 0.0, 0.125])
_, path_auto, prob_auto = viterbi(T_txt, T_txt, pi_auto, [0, 1, 3])  # 'a', 'e', 'r'
print("C2.2. Autocorrect 'aer' to:", "".join(chars[i] for i in path_auto))
print(f"C2.2. Viterbi probability P: {prob_auto:.6f}\n")


# ==========================================
# EXTENSION C3
# ==========================================
text = (
    "it is a truth universally acknowledged that a single man in possession of a good "
    "fortune must be in want of a wife however little known the feelings or views of such "
    "a man may be on his first entering a neighbourhood this truth is so well fixed in the "
    "minds of the surrounding families that he is considered the rightful property of some "
    "one or other of their daughters my dear mr bennet said his lady to him one day have "
    "you heard that netherfield park is let at last mr bennet replied that he had not "
    "but it is returned she for mrs long has just been here and she told me all about it "
    "mr bennet made no answer do you not want to know who has taken it cried his wife "
    "this was invitation enough why my dear you must know mrs long says that netherfield "
    "is taken by a young man of large fortune from the north of england that he came down "
    "on monday in a chaise and four to see the place and was so much delighted with it"
)

words = text.split()
alphabet = "abcdefghijklmnopqrstuvwxyz"
N = 26

start_count = np.zeros(N)
trans_count = np.zeros((N, N))

for word in words:
    first_pos = alphabet.index(word[0])
    start_count[first_pos] += 1
    for k in range(len(word) - 1):
        prev_pos = alphabet.index(word[k])
        next_pos = alphabet.index(word[k + 1])
        trans_count[next_pos, prev_pos] += 1

pi_vec = (start_count + 0.1) / np.sum(start_count + 0.1)
T = trans_count + 0.1
T = T / np.sum(T, axis=0, keepdims=True)

adj_keys = [
    'qwsz', 'vghn', 'xdfv', 'serfcx', 'wsdr', 'drtgvc', 'ftyhbv',
    'gyujnb', 'ujko', 'huikmn', 'jiolm', 'kop', 'njk', 'bhjm',
    'iklp', 'ol', 'wa', 'edft', 'awedxz', 'rfgy', 'yhji',
    'cfgb', 'qase', 'zsdc', 'tghu', 'asx'
]

E = np.zeros((N, N))
for j in range(N):
    for i in range(N):
        if i == j:
            E[i, j] = 0.80
        elif alphabet[i] in adj_keys[j]:
            E[i, j] = 0.04
        else:
            E[i, j] = 0.0005
    E[:, j] /= np.sum(E[:, j])

wrong_words = [
    'tge', 'wiyh', 'anf', 'hwr', 'ypu', 'frim', 'thiz',
    'hawe', 'knoa', 'saud', 'wabt', 'goos', 'dsar'
]
true_words = [
    'the', 'with', 'and', 'her', 'you', 'from', 'this',
    'have', 'know', 'said', 'want', 'good', 'dear'
]

correct_count = 0
print("C3. SPELLING CORRECTION RESULTS USING VITERBI:")

for misspelled, expected in zip(wrong_words, true_words):
    obs = [alphabet.index(c) for c in misspelled]
    exp_idx = [alphabet.index(c) for c in expected]

    _, pred_idx, best_path_prob = viterbi(T, E, pi_vec, obs)
    corrected_word = "".join(alphabet[i] for i in pred_idx)

    exp_prob = pi_vec[exp_idx[0]] * E[obs[0], exp_idx[0]]
    for t in range(1, len(misspelled)):
        exp_prob *= T[exp_idx[t], exp_idx[t - 1]] * E[obs[t], exp_idx[t]]

    if corrected_word == expected:
        correct_count += 1
        diffs = [f"{m} -> {c}" for m, c in zip(misspelled, corrected_word) if m != c]
        sub_str = f" | Substitute: {diffs[0]}" if diffs else ""
        print(f"{misspelled} -> {corrected_word} | Prob: {best_path_prob:.2e}{sub_str} | CORRECT")
    else:
        print(
            f"{misspelled} -> {corrected_word} | Prob: {best_path_prob:.2e} "
            f"| WRONG (Expected: {expected}, Prob: {exp_prob:.2e})"
        )

accuracy = (correct_count / len(wrong_words)) * 100
print(f"Total words corrected: {correct_count}/{len(wrong_words)} (Accuracy: {accuracy:.1f}%)")


# ==========================================
# VẼ ĐỒ THỊ CHUYỂN TIẾP TRẠNG THÁI (NetworkX + Matplotlib)
# ==========================================
G = nx.DiGraph()
for i, src in enumerate(chars):
    for j, dst in enumerate(chars):
        if T_txt[j, i] > 0:
            G.add_edge(src, dst, weight=round(T_txt[j, i], 2))

pos = nx.circular_layout(G)
plt.figure(figsize=(6, 5))
nx.draw(
    G,
    pos,
    with_labels=True,
    node_color='lightblue',
    node_size=1500,
    font_weight='bold',
    arrows=True
)
edge_labels = nx.get_edge_attributes(G, 'weight')
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
plt.title("Letter Transition Graph (Case Study C2)")
