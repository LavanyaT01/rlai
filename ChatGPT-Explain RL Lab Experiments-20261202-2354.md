# Explain RL Lab Experiments

**User:** Anonymous  
**Created:** 12/2/2026 23:37:33  
**Updated:** 12/2/2026 23:48:35  
**Exported:** 12/2/2026 23:54:28  
**Link:** [https://chatgpt.com/c/6b105e65-19c0-83ee-9762-45924823acdd](https://chatgpt.com/c/6b105e65-19c0-83ee-9762-45924823acdd)  

## Prompt:
12/2/2026, 11:37:44 PM

I am attaching my lab manual. For **each lab experiment**, explain everything in simple, beginner-friendly language using this format:

1. **Aim:** State the objective of the experiment.
2. **Theory:** Explain the concepts, principles, and logic behind the experiment, including what the lab is doing and why.
3. **Code Explanation:** Explain the complete code line by line in easy language, including what each statement does and why it is used.
4. **Libraries:** List every library used, explain its purpose, and describe important functions.
5. **Algorithm:** Give the step-by-step procedure in simple numbered points.
6. **Pseudocode:** Write separate pseudocode in a programming-style format using IF, ELSE, WHILE, FOR, INPUT, OUTPUT, etc. It must be different from the algorithm.

**Important:** Cover every experiment without skipping anything. Explain technical terms in simple words, assume I am a beginner, and make the explanations detailed enough for lab exams and viva preparation.

[Attachment: RLAI Lab Manual.pdf]

## Response:
12/2/2026, 11:37:46 PM · gpt-6

> **Planning the explanation**
>
> I’m preparing a comprehensive walkthrough, but the available material is too large for one concise response. I’ll organize the experiments into clear sections and explain each code block’s role without revealing hidden reasoning.
>
> **Read relevant files and document pages in five-page chunks**
>
> 
>
> Worked for 2m 13s

# Reinforcement Learning for Agentic AI - Complete Lab Manual Explanation

I have identified **6 experiments** in your uploaded RLAI Lab Manual (AIM4001P).

I'll follow your requested six-part format for every experiment. The explanations will use beginner-friendly language, while keeping the original technical terms, Python functions, algorithms and concepts from your manual.

## Experiments covered

1. First-Visit Monte Carlo (MC) Policy Evaluation using Blackjack.
2. Temporal Difference Learning - TD(0) and TD(λ).
3. SARSA and Q-Learning using ε-greedy and Softmax exploration.
4. Deep Q-Network (DQN) using Experience Replay and Target Network.
5. REINFORCE Algorithm with Baseline and Advantage Functions.
6. Actor-Critic Method for Reinforcement Learning.

For every experiment, I'll explain\:

1. **Aim** - What we are trying to achieve.
2. **Theory** - What the experiment does, how it works and why.
3. **Code Explanation** - What each code statement and important block does.
4. **Libraries** - Purpose of each imported library and important functions.
5. **Algorithm** - Numbered practical steps.
6. **Pseudocode** - Separate programming-style logic using IF, ELSE, FOR, WHILE, INPUT and OUTPUT.

I'll also explain important technical terms in simple language so you can understand the practical as well as answer viva questions.

# Experiment 1 - First-Visit Monte Carlo Policy Evaluation

Manual pages 10-14

## 1\. Aim

To implement First-Visit Monte Carlo (MC) policy evaluation using the Gymnasium Blackjack-v1 environment and analyze the estimated state-value function through a heatmap.

## 2\. Theory

### What is Reinforcement Learning?

Reinforcement Learning is a type of machine learning in which an agent learns by interacting with an environment. It performs actions and receives rewards or penalties based on its actions.

For example, in Blackjack, the agent decides whether to take another card or stop playing. It learns how good a particular game situation is by observing the final result.

### What is Monte Carlo (MC)?

Monte Carlo is a reinforcement learning method that learns by generating complete episodes and observing their final rewards.

An episode means one complete game, from starting until the game ends.

It calculates the total reward received from a particular state until the end of the episode. This total reward is called the **Return (G)**\.

### What is First-Visit Monte Carlo?

First-Visit Monte Carlo calculates the return only for the first time a particular state appears in an episode.

For example, if the same state appears three times in one game, First-Visit MC considers only its first occurrence.

The estimated state value is calculated as\:

$$
V(s)=\frac{\text{Sum of returns}}{\text{Number of first visits}}
$$

### What is Policy Evaluation?

Policy evaluation means finding how good a particular policy is by estimating the value of each state.

A policy is a set of rules that tells the agent which action to take.

### What is Blackjack-v1?

Blackjack is a card game in which the player tries to get a card sum close to 21 without exceeding 21.

The experiment uses two actions\:

- **HIT (1)\:** Take another card.
- **STICK (0)\:** Stop taking cards.

The fixed policy used in the experiment is\:

- If the player's card sum is less than 20, choose HIT.
- If the player's card sum is 20 or greater, choose STICK.

### What is a State?

A state represents the current situation of the game. In this experiment, it contains\:

- Player sum - Total value of the player's cards.
- Dealer card - Dealer's visible card.
- Usable Ace - Whether the player has an Ace that can be counted as 11 without exceeding 21.

### What is a Heatmap?

A heatmap is a graphical representation of values using different colours. Here, it shows the estimated state values for different player sums and dealer cards.

**Overall working\:** The program creates a Blackjack game, follows a fixed policy, generates 50,000 episodes, calculates returns, estimates state values using First-Visit MC and displays the results through a heatmap.

## 3\. Code Explanation

### A. Installing and importing libraries

```python
!pip install gymnasium

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
```

| Statement | Explanation |
|--------|--------|
| `!pip install gymnasium` | Installs the Gymnasium library in Google Colab. |
| `import gymnasium as gym` | Imports Gymnasium to create the Blackjack environment. |
| `import numpy as np` | Imports NumPy for mathematical operations and arrays. |
| `import matplotlib.pyplot as plt` | Imports Matplotlib for creating graphs and heatmaps. |
| `from collections import defaultdict` | Creates dictionaries that automatically assign default values to new keys. |

### B. Creating the environment

```python
env = gym.make("Blackjack-v1", sab=True)
state, info = env.reset()

print("Initial state:", state)
print("Action space:", env.action_space)
```

- `gym.make()` creates the Blackjack environment.
- `"Blackjack-v1"` specifies the game.
- `sab=True` selects the Sutton and Barto Blackjack rules.
- `env.reset()` starts a new game.
- `state` stores the initial game situation.
- `info` stores additional information.
- `env.action_space` displays the available actions.

### C. Defining the fixed policy

```python
def policy(state):
    player_sum, dealer_card, usable_ace = state

    if player_sum >= 20:
        return 0

    return 1
```

- `def policy(state)` creates a function named policy.
- The three variables extract the information from the current state.
- `if player_sum >= 20` checks whether the player's sum is 20 or more.
- `return 0` selects STICK.
- `return 1` selects HIT when the sum is below 20.

The policy is tested using\:

```python
print(policy((13, 5, False)))
print(policy((20, 7, False)))
```

The first output is `1` \(HIT), and the second is `0` \(STICK).

### D. Generating one complete episode

```python
def generate_episode(env, policy):
    episode = []
    state, info = env.reset()

    while True:
        action = policy(state)

        next_state, reward, terminated, truncated, info = env.step(action)

        episode.append((state, action, reward))

        if terminated or truncated:
            break

        state = next_state

    return episode
```

- `generate_episode()` creates a complete Blackjack game.
- `episode = []` creates an empty list to store game details.
- `env.reset()` starts a new game.
- `while True` repeats the game steps.
- `policy(state)` selects the action.
- `env.step(action)` performs the action and returns the next state, reward and game-ending information.
- `episode.append()` stores the current state, action and reward.
- `terminated` indicates that the game has naturally ended.
- `truncated` indicates that the episode has been stopped by a time or other limit.
- `break` stops the loop when the game ends.
- `return episode` returns the complete game record.

The following statements generate and display one game\:

```python
episode = generate_episode(env, policy)
print(episode)
```

### E. Calculating returns

```python
gamma = 1.0
G = 0.0
returns = [0.0] * len(episode)
```

- `gamma` is the discount factor.
- `1.0` means future rewards are not reduced.
- `G` stores the cumulative return.
- `returns` creates a list to store the return for every state.

```python
for t in reversed(range(len(episode))):
    state, action, reward = episode[t]
    G = reward + gamma * G
    returns[t] = G
```

- `reversed()` processes the episode from the last step to the first.
- `episode[t]` gets the current transition.
- `G = reward + gamma * G` calculates the current return using the immediate reward and future return.
- `returns[t] = G` stores the calculated return.

```python
for (state, action, reward), G in zip(episode, returns):
    print("State:", state, "Return:", G)
```

`zip()` combines the episode information and corresponding returns so they can be displayed together.

### F. First-Visit Monte Carlo implementation

```python
returns_sum = defaultdict(float)
visit_count = defaultdict(int)
num_episodes = 50000

gamma = 1.0
```

- `returns_sum` stores the total returns for every state.
- `visit_count` stores how many first visits each state has received.
- `num_episodes` specifies that 50,000 games will be generated.
- `gamma = 1.0` sets the discount factor.

```python
for _ in range(num_episodes):
    episode = generate_episode(env, policy)
    G = 0.0
    returns = [0.0] * len(episode)
```

- The loop repeats the experiment 50,000 times.
- A new episode is generated each time.
- `G` is initialized to zero.
- An empty return list is created for that episode.

```python
for t in reversed(range(len(episode))):
    G = episode[t][2] + gamma * G
    returns[t] = G
```

Calculates returns backward from the final reward.

```python
seen = set()

for t, (state, action, reward) in enumerate(episode):
    if state not in seen:
        returns_sum[state] += returns[t]
        visit_count[state] += 1
        seen.add(state)
```

- `seen = set()` creates an empty set to track visited states.
- `enumerate()` provides the position and transition of each episode step.
- `if state not in seen` checks whether this is the first occurrence of the state.
- `returns_sum[state]` adds its return.
- `visit_count[state]` increases the first-visit count.
- `seen.add(state)` records that the state has already been visited.

**This is the most important part of First-Visit Monte Carlo\:** repeated occurrences of the same state within one episode are ignored.

### G. Estimating the value function

```python
V = {
    s: returns_sum[s] / visit_count[s]
    for s in returns_sum
}
```

- `V` stores the estimated state values.
- Each state's total return is divided by its first-visit count.
- The result represents the average return for that state.

```python
for state in [(18, 10, False), (20, 10, False), (21, 10, True)]:
    if state in V:
        print(state, "Estimated V(s):", round(V[state], 3))
    else:
        print(state, "Not visited")

print("Number of evaluated states:", len(V))
```

- Checks three selected states.
- `if state in V` checks whether a state was visited.
- `round(V[state], 3)` displays its value up to three decimal places.
- `len(V)` displays the total number of evaluated states.

### H. Creating the heatmap

```python
values = np.full((10, 10), np.nan)
```

Creates a 10 × 10 array filled with NaN (Not a Number). It will store the estimated values for states without a usable Ace.

```python
for player_sum in range(12, 22):
    for dealer_card in range(1, 11):
        state = (player_sum, dealer_card, False)

        if state in V:
            values[player_sum - 12, dealer_card - 1] = V[state]
```

- The outer loop checks player sums from 12 to 21.
- The inner loop checks dealer cards from 1 to 10.
- `state` creates the corresponding Blackjack state.
- `if state in V` checks whether its value was estimated.
- The value is stored in the correct position of the array.

```python
plt.figure(figsize=(8, 5))

plt.imshow(values, origin="lower", aspect="auto",
           vmin=-1, vmax=1, cmap="coolwarm")

plt.colorbar(label="Estimated V(s)")
```

- `plt.figure()` creates the graph.
- `figsize` controls its dimensions.
- `plt.imshow()` displays the values as a heatmap.
- `origin="lower"` places the origin at the bottom.
- `aspect="auto"` adjusts the display proportions.
- `vmin` and `vmax` set the colour scale.
- `cmap="coolwarm"` selects the colour scheme.
- `plt.colorbar()` displays the colour scale.

```python
plt.xticks(range(10), range(1, 11))
plt.yticks(range(10), range(12, 22))

plt.xlabel("Dealer visible card")
plt.ylabel("Player sum")

plt.title("MC State Values: No Usable Ace")
plt.show()
```

- `xticks()` labels the dealer's visible card.
- `yticks()` labels the player's card sum.
- `xlabel()` and `ylabel()` provide axis names.
- `title()` gives the graph a heading.
- `show()` displays the final heatmap.

## 4\. Libraries

| Library | Purpose | Important functions |
|--------|--------|--------|
| Gymnasium | Creates and manages the Blackjack environment. | `gym.make()`, `env.reset()`, `env.step()` |
| NumPy | Performs numerical calculations and creates arrays. | `np.full()` |
| Matplotlib | Creates graphs and heatmaps. | `plt.figure()`, `plt.imshow()`, `plt.colorbar()`, `plt.show()` |
| Collections | Stores returns and visit counts using default values. | `defaultdict()` |

## 5\. Algorithm

1. Start Google Colab and install Gymnasium.
2. Import Gymnasium, NumPy, Matplotlib and defaultdict.
3. Create the Blackjack-v1 environment and initialize the game.
4. Define the fixed policy: HIT below 20 and STICK at 20 or above.
5. Generate a complete episode and store states, actions and rewards.
6. Calculate returns backward using discount factor γ = 1.
7. Generate 50,000 episodes using First-Visit Monte Carlo.
8. Consider only the first occurrence of each state in an episode.
9. Calculate the state-value function by averaging the accumulated returns.
10. Display selected state values and the number of evaluated states.
11. Create a heatmap for states without a usable Ace.
12. Analyze the heatmap and record the observations.

## 6\. Pseudocode

```text
START

IMPORT required libraries

CREATE Blackjack environment

DEFINE POLICY(state)
    IF player_sum >= 20
        RETURN STICK
    ELSE
        RETURN HIT
    END IF
END

INITIALIZE returns_sum and visit_count

FOR episode = 1 TO 50000

    RESET environment
    GENERATE complete episode

    CALCULATE returns backward

    CREATE empty SET called seen

    FOR each state in episode

        IF state NOT IN seen
            ADD return to returns_sum
            INCREASE visit_count
            ADD state to seen
        END IF

    END FOR

END FOR

FOR each visited state
    CALCULATE V(state)
    V(state) = returns_sum / visit_count
END FOR

DISPLAY estimated state values

CREATE heatmap using state values

DISPLAY heatmap

STOP
```

Important viva concept

**Remember\:** First-Visit Monte Carlo learns from complete episodes and uses only the first occurrence of each state within an episode to calculate its average return.

---

# Experiment 2 - Temporal Difference Learning (TD(0) and TD(λ))

Manual pages 15-19

## 1\. Aim

To implement Temporal Difference learning methods, including TD(0) and TD(λ), and compare their learning behaviour.

## 2\. Theory

### What is Temporal Difference Learning?

Temporal Difference (TD) Learning is a reinforcement learning method that learns state values by updating estimates after every step instead of waiting for the complete episode to finish.

It uses the immediate reward and the estimated value of the next state to update the current state value.

### What is TD(0)?

TD(0) is the simplest Temporal Difference method.

It updates only the value of the current state using the immediate reward and the estimated value of the next state.

Its formula is\:

$$
\delta = R+\gamma V(S')-V(S)
$$

$$
V(S)=V(S)+\alpha\delta
$$

Where\:

- $S$ \= Current state.
- $S'$ \= Next state.
- $R$ \= Immediate reward.
- $\gamma$ \= Discount factor.
- $\alpha$ \= Learning rate.
- $\delta$ \= TD error.

**TD error** means the difference between the new estimated target value and the current estimated value.

### What is TD(λ)?

TD(λ) is an extension of TD(0) that uses **Eligibility Traces**\.

Eligibility traces keep track of recently visited states. They allow the learning algorithm to update multiple previous states instead of updating only the current state.

The parameter λ controls how much importance is given to previous states.

- λ = 0 behaves like TD(0).
- Higher λ gives more importance to earlier visited states.

### What is a Random Walk?

A Random Walk is an environment in which an agent moves randomly between states.

This experiment uses five nonterminal states\:

The agent starts at C (state 3) and moves left or right randomly.

- States A-E are nonterminal states.
- States 0 and 6 are terminal states.
- The agent starts at state C (3).
- It moves LEFT or RIGHT with equal probability.
- Reaching the right terminal gives reward +1.
- Reaching the left terminal gives reward 0.

The theoretical values are\:

| State | True value |
|--------|--------|
| A | 1/6 |
| B | 2/6 |
| C | 3/6 |
| D | 4/6 |
| E | 5/6 |

### What is RMSE?

RMSE means Root Mean Square Error. It measures how far the estimated values are from the actual theoretical values.

$$
RMSE=\sqrt{\frac{1}{n}\sum(V_{\text{estimated}}-V_{\text{true}})^2}
$$

A lower RMSE means better estimation.

**Overall working\:** The program creates a five-state Random Walk, trains TD(0) and TD(λ), calculates RMSE and compares their learning performance using graphs.

## 3\. Code Explanation

### A. Importing libraries

```python
import numpy as np
import matplotlib.pyplot as plt
```

- NumPy is used for arrays and mathematical calculations.
- Matplotlib is used to display learning curves and state-value graphs.

### B. Setting parameters

```python
N = 5

TRUE_V = np.arange(1, 6) / 6.0

ALPHA, GAMMA, LAMBDA = 0.10, 1.0, 0.8

EPISODES, RUNS = 100, 30
```

- `N = 5` represents five nonterminal states.
- `np.arange(1, 6)` generates numbers 1 to 5.
- `/ 6.0` calculates the theoretical state values.
- `ALPHA = 0.10` sets the learning rate.
- `GAMMA = 1.0` sets the discount factor.
- `LAMBDA = 0.8` sets the eligibility trace parameter.
- `EPISODES = 100` specifies 100 episodes.
- `RUNS = 30` specifies 30 independent training runs.

### C. Generating a Random Walk episode

```python
def make_episode(rng):
    state = 3
    transitions = []

    while state not in (0, 6):
        step = rng.choice([-1, 1])
        next_state = state + step

        reward = 1.0 if next_state == 6 else 0.0

        transitions.append((state, reward, next_state))

        state = next_state

    return transitions
```

- `make_episode()` generates one Random Walk episode.
- `state = 3` starts the agent at C.
- `transitions = []` creates an empty list to store transitions.
- `while state not in (0, 6)` continues until a terminal state is reached.
- `rng.choice([-1, 1])` randomly selects left or right.
- `next_state = state + step` calculates the next state.
- The reward is 1 if the next state is 6, otherwise 0.
- `append()` stores the current state, reward and next state.
- `state = next_state` moves the agent.
- `return transitions` returns the complete episode.

### D. Implementing TD(0)

```python
def td0_episode(V, transitions, alpha=ALPHA):

    for s, r, s_next in transitions:

        next_value = 0.0 if s_next in (0, 6) else V[s_next]

        delta = r + GAMMA * next_value - V[s]

        V[s] += alpha * delta

    return V
```

- `td0_episode()` performs TD(0) learning for one episode.
- `V` stores the estimated state values.
- `transitions` contains the generated episode.
- `for` processes each transition.
- `next_value` is zero for terminal states; otherwise, it uses the estimated next-state value.
- `delta` calculates the TD error.
- `V[s] += alpha * delta` updates only the current state's value.
- `return V` returns the updated values.

**Important\:** TD(0) updates only the current state.

### E. Implementing TD(λ)

```python
def tdlambda_episode(V, transitions, alpha=ALPHA, lam=LAMBDA):

    e = np.zeros(7)

    for s, r, s_next in transitions:

        next_value = 0.0 if s_next in (0, 6) else V[s_next]

        delta = r + GAMMA * next_value - V[s]

        e *= GAMMA * lam

        e[s] += 1.0

        V[1:6] += alpha * delta * e[1:6]

    return V
```

- `tdlambda_episode()` implements TD(λ).
- `e = np.zeros(7)` creates eligibility traces for all seven states.
- `for` processes every transition.
- `next_value` obtains the next-state value.
- `delta` calculates the TD error.
- `e *= GAMMA * lam` decreases the eligibility of previously visited states.
- `e[s] += 1.0` increases the eligibility of the current state.
- `V[1:6]` selects only the five nonterminal states.
- `alpha * delta * e[1:6]` calculates the updates for those states.
- `return V` returns the updated values.

**Important\:** TD(λ) uses eligibility traces to update multiple recently visited states.

### F. Initializing RMSE arrays

```python
rmse_td0 = np.zeros((RUNS, EPISODES))
rmse_tdl = np.zeros((RUNS, EPISODES))
```

Creates two arrays to store the RMSE values for TD(0) and TD(λ).

Each array contains 30 runs and 100 episodes.

### G. Training both methods

```python
for run in range(RUNS):

    rng = np.random.default_rng(2026 + run)

    V0 = np.full(7, 0.5)
    Vl = np.full(7, 0.5)

    V0[0] = V0[6] = Vl[0] = Vl[6] = 0.0
```

- The outer loop performs 30 independent runs.
- `default_rng()` creates a random number generator.
- `np.full()` initializes all state values to 0.5.
- Terminal states 0 and 6 are fixed at zero.

```python
for ep in range(EPISODES):

    trajectory = make_episode(rng)

    td0_episode(V0, trajectory)

    tdlambda_episode(Vl, trajectory)
```

- The inner loop performs 100 episodes.
- `make_episode()` generates a Random Walk.
- `td0_episode()` trains TD(0).
- `tdlambda_episode()` trains TD(λ).
- Both methods use the same generated trajectory for a fair comparison.

```python
rmse_td0[run, ep] = np.sqrt(np.mean(
    (V0[1:6] - TRUE_V)**2))

rmse_tdl[run, ep] = np.sqrt(np.mean(
    (Vl[1:6] - TRUE_V)**2))
```

- Calculates the difference between estimated and theoretical values.
- Squares the differences.
- Calculates their average.
- Takes the square root.
- Stores the RMSE for each method.

```python
print('Final TD(0) values:', np.round(V0[1:6], 3))
print('Final TD(lambda) values:', np.round(Vl[1:6], 3))
```

Displays the final estimated values rounded to three decimal places.

### H. Plotting learning curves

```python
x = np.arange(1, EPISODES + 1)

plt.figure(figsize=(9, 5))

plt.plot(x, rmse_td0.mean(axis=0), label='TD(0)')

plt.plot(x, rmse_tdl.mean(axis=0),
         label='TD(lambda=0.8)')
```

- `np.arange()` creates episode numbers.
- `plt.figure()` creates the graph.
- `mean(axis=0)` calculates average RMSE across all 30 runs.
- `plt.plot()` draws both learning curves.

```python
plt.xlabel('Episode')
plt.ylabel('Average RMSE')
plt.title('TD(0) vs TD(lambda): Random Walk')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

Adds axis labels, title, legend and grid, then displays the graph.

```python
print('Mean final RMSE - TD(0):',
      round(rmse_td0[:,-1].mean(),4))

print('Mean final RMSE - TD(lambda):',
      round(rmse_tdl[:,-1].mean(),4))
```

Displays the average final RMSE of both methods.

### I. Plotting estimated state values

```python
states = ['A', 'B', 'C', 'D', 'E']

plt.figure(figsize=(8, 5))

plt.plot(states, TRUE_V, 'k--', label='True values')

plt.plot(states, V0[1:6], 'o-', label='TD(0)')

plt.plot(states, Vl[1:6], 's-',
         label='TD(lambda=0.8)')
```

- `states` stores the state names.
- `TRUE_V` plots theoretical values.
- `V0[1:6]` plots TD(0) estimates.
- `Vl[1:6]` plots TD(λ) estimates.
- Different line styles distinguish the three results.

```python
plt.xlabel('State')
plt.ylabel('Estimated value V(s)')
plt.title('State-Value Estimates (Final Run)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

Adds labels and displays the final state-value comparison graph.

## 4\. Libraries

| Library | Purpose | Important functions |
|--------|--------|--------|
| NumPy | Mathematical calculations and arrays. | `np.arange()`, `np.zeros()`, `np.full()`, `np.sqrt()`, `np.mean()` |
| Matplotlib | Creates learning curves and comparison graphs. | `plt.figure()`, `plt.plot()`, `plt.xlabel()`, `plt.legend()`, `plt.show()` |

## 5\. Algorithm

1. Open Google Colab and import NumPy and Matplotlib.
2. Define the five-state Random Walk environment with terminal states 0 and 6.
3. Start every episode from state C (3).
4. Generate random movements to the left or right with equal probability.
5. Assign reward +1 on reaching the right terminal and 0 otherwise.
6. Initialize theoretical state values and estimated values to 0.5.
7. Set α = 0.10, γ = 1.0, λ = 0.8, 100 episodes and 30 runs.
8. Implement TD(0) using TD error and update the current state.
9. Implement TD(λ) using eligibility traces to update visited states.
10. Train both methods using the same trajectories.
11. Calculate RMSE after every episode.
12. Plot the average RMSE learning curves and estimated state values.
13. Compare the learning accuracy and convergence of both methods.

## 6\. Pseudocode

```text
START

IMPORT NumPy and Matplotlib

SET theoretical state values
SET learning rate, discount factor and lambda

FOR each independent RUN

    INITIALIZE TD0 values to 0.5
    INITIALIZE TD_LAMBDA values to 0.5

    SET terminal state values to 0

    FOR each EPISODE

        SET current state = C
        GENERATE random LEFT or RIGHT movement

        WHILE state is NOT terminal

            CALCULATE next state
            CALCULATE reward

            STORE transition

            MOVE to next state

        END WHILE

        FOR each transition

            CALCULATE TD ERROR
            UPDATE current state using TD(0)

            DECAY eligibility traces
            INCREASE current state's eligibility
            UPDATE eligible states using TD(lambda)

        END FOR

        CALCULATE RMSE for both methods
        STORE RMSE values

    END FOR

END FOR

CALCULATE average RMSE

PLOT learning curves
PLOT estimated state values

DISPLAY comparison

STOP
```

## Understanding the result

According to the manual\:

- Both TD(0) and TD(λ) successfully learn the state values.
- Both methods show a reduction in RMSE.
- TD(0) achieves lower RMSE and more stable convergence than TD(λ = 0.8) under the selected parameters.
- The estimated values follow the trend of the theoretical values.

**Important viva concept\:** TD(0) updates only the current state, whereas TD(λ) uses eligibility traces to update multiple recently visited states.

---

---

# Experiment 3 - SARSA and Q-Learning using ε-Greedy and Softmax

Manual pages 20-26

## 1\. Aim

To implement and compare SARSA and Q-Learning using ε-greedy and Softmax exploration strategies.

## 2\. Theory

### What is SARSA?

SARSA is an on-policy reinforcement learning algorithm that learns the value of state-action pairs.

SARSA stands for\:

- S - Current State
- A - Current Action
- R - Reward
- S - Next State
- A - Next Action

It updates its Q-value using the next action actually selected by the current policy.

Formula\:

$$
Q(S,A)\leftarrow Q(S,A)+
\alpha[R+\gamma Q(S',A')-Q(S,A)]
$$

### What is Q-Learning?

Q-Learning is an off-policy reinforcement learning algorithm that learns the best possible action value by considering the maximum Q-value of the next state.

Formula\:

$$
Q(S,A)\leftarrow Q(S,A)+
\alpha[R+\gamma\max_a Q(S',a)-Q(S,A)]
$$

### Difference between SARSA and Q-Learning

| SARSA | Q-Learning |
|--------|--------|
| On-policy algorithm. | Off-policy algorithm. |
| Uses the next selected action. | Uses the maximum next-state Q-value. |
| Learns according to the actions followed by its policy. | Learns toward the greedy action value. |

### What is Q-Table?

A Q-Table stores the estimated value of taking a particular action in a particular state.

In this experiment, there are 48 states and 4 actions.

Therefore\:

$$
Q\text{-Table}=48\times4
$$

Initially, all Q-values are zero.

### What is Exploration and Exploitation?

- Exploration means trying different actions to discover better options.
- Exploitation means selecting the action that currently appears best.

The experiment compares two exploration methods.

**1\. ε-Greedy**

- With probability ε, select a random action.
- Otherwise, select the action with the highest Q-value.
- Here, ε = 0.1.

**2\. Softmax**

Softmax assigns probabilities to actions based on their Q-values.

An action with a higher Q-value generally receives a higher selection probability.

The temperature parameter τ controls randomness. Here, τ = 1.0.

### What is CliffWalking?

CliffWalking is an environment where an agent must move from a starting position to a goal while avoiding a dangerous cliff.

[![Reinforcement Learning — Cliff Walking Implementation | by Jeremy Zhang | TDS Archive | Medium](https://images.openai.com/static-rsc-4/Dy-C1rApo8CW1gCBLFWmVg4Vjeouqng0xXyEz2UC-iy0MVxweB16QjmvQORd_LxHyypXUKZ1wzJz1V61osnJjabbcbqletXvpfKEXsCyop11ILL6x3r3N5mPNePs7HlFWiFMc-P6TZg2LVRxddpIKOW7ALDiTQtXyRyDjuMdrTMUG49Gs6639IrYmYZrOK4G?purpose=fullsize)](https://medium.com/data-science/reinforcement-learning-cliff-walking-implementation-e40ce98418d4)

- Environment size: 4 × 12 grid.
- Total states: 48.
- Actions: 4 (up, down, left and right).
- The agent receives penalties while moving and a large penalty for falling off the cliff.
- The goal is to reach the destination safely.

**Overall working\:** The experiment trains SARSA and Q-Learning using both ε-greedy and Softmax, compares their rewards and displays the learned route.

## 3\. Code Explanation

### A. Installing and importing libraries

```python
!pip -q install gymnasium

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
```

- `pip install gymnasium` installs Gymnasium.
- `gymnasium` creates the CliffWalking environment.
- `numpy` performs numerical calculations.
- `matplotlib` displays learning graphs and routes.

### B. Creating the environment

```python
env = gym.make("CliffWalking-v1")

print("States:", env.observation_space.n)
print("Actions:", env.action_space.n)

state, info = env.reset(seed=7)

print("Initial state:", state)
```

- `gym.make()` creates CliffWalking.
- `observation_space.n` displays the total number of states (48).
- `action_space.n` displays the number of actions (4).
- `env.reset(seed=7)` initializes the environment using a fixed seed.
- `state` stores the starting state.

### C. Action selection using ε-Greedy and Softmax

```python
def select_action(q, state, strategy, rng,
                  epsilon=0.1, tau=1.0):

    values = q[state]

    if strategy == "epsilon":

        if rng.random() < epsilon:
            return int(rng.integers(len(values)))

        return int(rng.choice(np.flatnonzero(
            values == values.max())))

    z = (values - values.max()) / tau

    probs = np.exp(z)

    probs /= probs.sum()

    return int(rng.choice(len(values), p=probs))
```

**Line-by-line explanation\:**

- `select_action()` selects an action using the specified exploration strategy.
- `q[state]` gets the Q-values of all actions in the current state.
- `if strategy == "epsilon"` checks whether ε-greedy is selected.
- `rng.random()` generates a random number between 0 and 1.
- `if rng.random() < epsilon` checks whether to explore.
- `rng.integers()` selects a random action.
- `np.flatnonzero()` finds the actions having the maximum Q-value.
- `rng.choice()` selects one of those best actions.

For Softmax\:

- `z` calculates adjusted Q-values using temperature.
- `np.exp(z)` calculates exponential values.
- `probs /= probs.sum()` converts them into probabilities whose sum is 1.
- `rng.choice(..., p=probs)` selects an action using those probabilities.

### D. Training SARSA and Q-Learning

```python
def train(method, strategy, episodes=500,
          alpha=0.5, gamma=1.0, seed=7):

    rng = np.random.default_rng(seed)

    q = np.zeros((48, 4))

    rewards = []

    for ep in range(episodes):

        state, info = env.reset(seed=seed+ep)

        action = select_action(q, state, strategy, rng)

        total = 0
```

Explanation\:

- `train()` performs the learning process.
- `method` selects SARSA or Q-Learning.
- `strategy` selects ε-greedy or Softmax.
- `default_rng()` creates a random number generator.
- `np.zeros((48, 4))` initializes the Q-Table.
- `rewards = []` stores episode rewards.
- The `for` loop runs 500 episodes.
- `env.reset()` starts a new episode.
- `select_action()` selects the first action.
- `total` stores the total reward.

```python
for step in range(2000):

    nxt, reward, done, trunc, info = env.step(action)

    total += reward

    terminal = done or trunc
```

- The loop allows a maximum of 2,000 steps.
- `env.step(action)` executes the selected action.
- `nxt` stores the next state.
- `reward` stores the received reward.
- `done` and `trunc` indicate episode completion.
- `total += reward` adds the reward to the episode total.
- `terminal` checks whether the episode has ended.

```python
if terminal:
    target = reward

elif method == "SARSA":

    next_action = select_action(q, nxt, strategy, rng)

    target = reward + gamma*q[nxt, next_action]

else:

    target = reward + gamma*np.max(q[nxt])
```

This is the most important section.

- If the episode ends, the target is only the immediate reward.
- If the method is SARSA, it selects the next action and uses its Q-value.
- If the method is Q-Learning, it selects the maximum Q-value of the next state.

```python
q[state, action] += alpha*(target-q[state, action])
```

Updates the Q-Table using the learning rate and difference between the target and current Q-value.

```python
if terminal:
    break

state = nxt

action = (next_action if method == "SARSA"
          else select_action(q, state, strategy, rng))
```

- `break` ends the episode.
- `state = nxt` moves to the next state.
- SARSA uses the already selected next action.
- Q-Learning selects an action using the chosen exploration strategy.

```python
rewards.append(total)

return q, np.array(rewards)
```

Stores the episode reward and returns the learned Q-Table and reward array.

### E. Running all four combinations

```python
configs = [
    ("SARSA", "epsilon"),
    ("SARSA", "softmax"),
    ("Q-Learning", "epsilon"),
    ("Q-Learning", "softmax")
]

results = {}
```

Creates four combinations of algorithms and exploration strategies.

```python
for method, strategy in configs:

    q, rewards = train(method, strategy)

    results[(method, strategy)] = (q, rewards)

    print(method, strategy,
          "Last 50 avg reward:",
          round(rewards[-50:].mean(), 2))
```

- Runs all four combinations.
- Stores their Q-Tables and rewards in `results`\.
- Calculates the average reward of the last 50 episodes.
- Displays the results.

### F. Plotting learning curves

```python
plt.figure(figsize=(9, 5))

window = 20

for (method, strategy), (q, rewards) in results.items():

    smooth = np.convolve(
        rewards, np.ones(window)/window, mode="valid")

    plt.plot(np.arange(window, len(rewards)+1),
             smooth, label=f"{method} + {strategy}")
```

- `window = 20` defines a 20-episode moving average.
- `results.items()` accesses each trained combination.
- `np.ones(window)/window` creates averaging weights.
- `np.convolve()` calculates the moving average.
- `plt.plot()` draws each learning curve.

```python
plt.xlabel("Episode")
plt.ylabel("Mean reward (20-episode window)")
plt.title("SARSA vs Q-Learning: Training Returns")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

Displays the comparison graph with appropriate labels.

### G. Evaluating the greedy policy

```python
def evaluate(q, seed=123):

    state, info = env.reset(seed=seed)

    path = [state]

    total = 0

    for step in range(200):

        action = int(np.argmax(q[state]))

        state, reward, done, trunc, info = env.step(action)

        path.append(state)

        total += reward

        if done or trunc:
            break

    return total, path
```

- `evaluate()` tests the trained Q-Table.
- `env.reset()` starts a new game.
- `path` stores the visited states.
- `total` stores the total reward.
- `np.argmax(q[state])` selects the action with the highest Q-value.
- `env.step()` performs the action.
- `path.append()` records the next state.
- `total += reward` calculates total reward.
- `break` stops when the episode ends.
- Returns the total reward and visited route.

```python
for key, (q, rewards) in results.items():

    score, path = evaluate(q)

    print(key, "Greedy reward:", score,
          "Steps:", len(path)-1)
```

Evaluates all four trained combinations and displays their rewards and number of steps.

### H. Visualizing the learned route

```python
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
```

- `ListedColormap` creates a custom colour map.
- `mpatches` creates legend patches for the graph.

```python
q = results[("Q-Learning", "epsilon")][0]

score, path = evaluate(q)

grid = np.zeros((4, 12), dtype=int)

grid[3, 1:11] = 1
```

- Selects the Q-Table learned using Q-Learning and ε-greedy.
- Evaluates the route.
- Creates a 4 × 12 grid.
- Marks the cliff cells with value 1.

```python
for state in path:

    r, c = divmod(state, 12)

    if grid[r, c] == 0:
        grid[r, c] = 2

grid[3, 0], grid[3, 11] = 3, 4
```

- Loops through all visited states.
- `divmod()` converts the state number into row and column.
- Marks the visited route with value 2.
- Marks Start with 3 and Goal with 4.

```python
colors = ["#E9EEF3", "#F4A6A6", "#76B5F5",
          "#86D99A", "#FFE082"]
```

Defines colours for the grid.

```python
plt.figure(figsize=(12, 4))

plt.imshow(grid, cmap=ListedColormap(colors),
           vmin=-0.5, vmax=4.5)
```

Creates and displays the coloured grid.

```python
plt.xticks(range(12))
plt.yticks(range(4))

plt.xlabel("Column")
plt.ylabel("Row")

plt.title("Greedy Route: Q-Learning + Epsilon-Greedy")
```

Adds grid coordinates and title.

```python
labels = ["Normal", "Cliff", "Route", "Start", "Goal"]

patches = [
    mpatches.Patch(color=c, label=l)
    for c, l in zip(colors, labels)
]

plt.legend(handles=patches, loc="upper center",
           bbox_to_anchor=(0.5, -0.15), ncol=5)

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

Creates the colour legend and displays the route.

```python
print("Greedy reward:", score)
print("Steps:", len(path)-1)
print("Reached Goal:", path[-1] == 47)
print("Visited states:", path)

env.close()
```

- Displays total reward.
- Displays the number of steps.
- Checks whether the final state is 47 (Goal).
- Prints the complete route.
- `env.close()` closes the environment.

## 4\. Libraries

| Library | Purpose | Important functions |
|--------|--------|--------|
| Gymnasium | Creates CliffWalking environment. | `gym.make()`, `env.reset()`, `env.step()`, `env.close()` |
| NumPy | Q-Table, probabilities and mathematical calculations. | `np.zeros()`, `np.exp()`, `np.max()`, `np.argmax()`, `np.convolve()` |
| Matplotlib | Displays learning curves and route. | `plt.figure()`, `plt.plot()`, `plt.imshow()`, `plt.legend()`, `plt.show()` |
| Matplotlib Colors | Creates custom grid colours. | `ListedColormap()` |
| Matplotlib Patches | Creates graph legends. | `mpatches.Patch()` |

## 5\. Algorithm

1. Install Gymnasium and import the required libraries.
2. Create the CliffWalking environment.
3. Display the total number of states and actions.
4. Define an action-selection function using ε-greedy and Softmax.
5. Initialize a 48 × 4 Q-Table with zeros.
6. Set learning rate α = 0.5 and discount factor γ = 1.0.
7. Start training for 500 episodes.
8. Select and execute actions using the chosen exploration strategy.
9. Calculate the target using SARSA or Q-Learning.
10. Update the Q-Table after every transition.
11. Repeat training for all four combinations.
12. Plot the moving-average rewards.
13. Evaluate each trained model using a greedy policy.
14. Visualize the learned route and compare the results.

## 6\. Pseudocode

```text
START

IMPORT required libraries

CREATE CliffWalking environment

INITIALIZE Q-TABLE with zeros

DEFINE SELECT_ACTION(state, strategy)

    IF strategy is EPSILON

        GENERATE random number

        IF random number < epsilon
            SELECT random action
        ELSE
            SELECT action with maximum Q-value
        END IF

    ELSE

        CALCULATE Softmax probabilities
        SELECT action using probabilities

    END IF

    RETURN action

END

FOR each combination of SARSA and Q-LEARNING
    FOR each exploration strategy

        FOR episode = 1 TO 500

            RESET environment
            SELECT initial action

            WHILE episode is not finished

                EXECUTE action
                RECEIVE reward and next state

                IF terminal
                    TARGET = reward

                ELSE IF method is SARSA
                    SELECT next action
                    TARGET = reward + gamma * Q(next state, next action)

                ELSE
                    TARGET = reward + gamma * MAX Q(next state)
                END IF

                UPDATE Q-TABLE

                MOVE to next state

            END WHILE

            STORE total reward

        END FOR

    END FOR
END FOR

PLOT learning curves

EVALUATE greedy policies

DISPLAY rewards and routes

STOP
```

### Understanding the result

According to the manual\:

- All four combinations show improvement in training rewards.
- SARSA with Softmax achieves higher and more stable training rewards.
- Q-Learning with ε-greedy shows greater fluctuations.
- Q-Learning with ε-greedy learns a shortest safe route in 13 steps with a total reward of -13.

**Important viva concept\:** SARSA uses the next selected action, whereas Q-Learning uses the maximum Q-value of the next state.

---

# Experiment 4 - Deep Q-Network (DQN)

Manual pages 27-32

## 1\. Aim

To implement a Deep Q-Network (DQN) using Experience Replay and a Target Network for the CartPole-v1 reinforcement learning environment and evaluate its balancing performance.

## 2\. Theory

### What is Deep Q-Network?

Deep Q-Network (DQN) is a reinforcement learning algorithm that combines Q-Learning with a neural network.

Instead of storing Q-values in a table, it uses a neural network to predict Q-values for different actions.

In this experiment, the agent learns to balance a pole on a moving cart.

[![Introduction to value-based deep reinforcement learning | NullSpace](https://images.openai.com/static-rsc-4/k7GGY80B1gZqfLBBqPLiBweMj_V2ahpQBmDhpQ0IDMx6_l7IKLerW6qHGAXP3kESKQ9M7xoYPG5YP1HrHSUfAgjphBKkX0nN-Ka9Re2YU5NFmaCqpp8P4xxQHzleIjasBjvACubsG35nHtLAie544tXRaxK_70z-xyeH4YIe_vzcfAxmg4SiSTqNw5aOT-DN?purpose=fullsize)](https://aquietzero.github.io/2023/09/25/reading/grokking-deep-reinforcement-learning/2023-09-25-introduction-to-value-based-deep-reinforcement-learning/)

The agent receives four input features\:

1. Cart position.
2. Cart velocity.
3. Pole angle.
4. Pole angular velocity.

It has two possible actions: move left or move right.

### What is a Neural Network?

A neural network is a model that learns patterns from data using interconnected layers of artificial neurons.

In this experiment\:

- Input layer: 4 features.
- Hidden layer 1: 64 neurons.
- Hidden layer 2: 64 neurons.
- Output layer: 2 Q-values.

The output indicates the estimated value of each action.

### What is Experience Replay?

Experience Replay stores previous experiences in memory and randomly selects a batch of experiences for training.

An experience contains\:

$$
(S,A,R,S',Done)
$$

This means current state, action, reward, next state and terminal status.

**Why is it used?**

It allows the network to learn from past experiences and reduces dependence on consecutive, highly related training samples.

### What is a Target Network?

DQN uses two neural networks\:

- Online Network - Learns and updates its weights.
- Target Network - Provides stable target Q-values.

The target network periodically copies the weights of the online network.

This helps make the learning process more stable.

### What is ε-Greedy?

It is an action-selection strategy.

- With probability ε, the agent selects a random action.
- Otherwise, it selects the action with the highest Q-value.

### What is Bellman Target?

The Bellman target is the value used as the learning target for updating Q-values.

$$
Y=R+\gamma\max Q_{\text{target}}(S')
$$

For a terminal state, only the immediate reward is used.

### What is Loss?

Loss measures the difference between the predicted Q-value and the target Q-value.

This experiment uses Smooth L1 Loss to train the neural network.

### What is CartPole?

CartPole is a reinforcement learning environment in which the agent must balance a pole on a moving cart.

The objective is to keep the pole balanced for as long as possible.

The maximum possible episode reward is 500.

**Overall working\:** The agent interacts with CartPole, stores experiences, trains an online neural network using randomly sampled experiences and periodically updates the target network.

## 3\. Code Explanation

### A. Installing and importing libraries

```python
!pip -q install gymnasium[classic-control]

import random, copy, gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch import nn
import torch.nn.functional as F

from collections import deque
```

- Gymnasium installs the CartPole environment.
- `random` generates random numbers and actions.
- `copy` creates copies of model weights.
- `gymnasium` creates the environment.
- `numpy` handles numerical operations.
- `matplotlib` creates graphs.
- `torch` provides deep learning operations.
- `nn` provides neural network layers.
- `torch.nn.functional` provides loss functions.
- `deque` creates a memory buffer for experience replay.

### B. Setting random seeds and device

```python
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
```

Sets random seeds to 42 to make results more reproducible.

```python
device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)
```

Checks whether GPU is available.

- If CUDA is available, it uses GPU.
- Otherwise, it uses CPU.

### C. Creating the environment and DQN network

```python
env = gym.make('CartPole-v1')
```

Creates the CartPole environment.

```python
class DQN(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(4,64), nn.ReLU(),
            nn.Linear(64,64), nn.ReLU(),
            nn.Linear(64,2)
        )

    def forward(self, x):
        return self.net(x)
```

Explanation\:

- `class DQN(nn.Module)` creates a neural network class.
- `__init__()` initializes the network.
- `super().__init__()` initializes the parent PyTorch module.
- `nn.Sequential()` combines the layers.
- `nn.Linear(4,64)` takes four inputs and produces 64 outputs.
- `nn.ReLU()` adds a nonlinear activation function.
- The second `nn.Linear(64,64)` creates another hidden layer.
- `nn.Linear(64,2)` produces two action-value outputs.
- `forward()` defines how input data passes through the network.

### D. Creating online and target networks

```python
online, target = DQN().to(device), DQN().to(device)

target.load_state_dict(online.state_dict())
```

- Creates two DQN models.
- `.to(device)` moves them to CPU or GPU.
- `state_dict()` gets the model weights.
- `load_state_dict()` copies online-network weights into the target network.

### E. Initializing optimizer and replay memory

```python
optimizer = torch.optim.Adam(
    online.parameters(), lr=3e-4
)

memory = deque(maxlen=20000)
```

- Adam optimizer updates the neural network weights.
- `online.parameters()` provides trainable parameters.
- `lr=3e-4` sets the learning rate.
- `deque(maxlen=20000)` stores up to 20,000 experiences.

```python
GAMMA, BATCH, EPISODES = 0.99, 64, 600

EPS, EPS_MIN, EPS_DECAY = 1.0, 0.05, 0.992

rewards, eval_history, steps = [], [], 0

best_score = -float('inf')

best_weights = copy.deepcopy(online.state_dict())
```

- `GAMMA = 0.99` is the discount factor.
- `BATCH = 64` specifies the batch size.
- `EPISODES = 600` specifies training episodes.
- `EPS = 1.0` is the initial exploration probability.
- `EPS_MIN = 0.05` is the minimum exploration probability.
- `EPS_DECAY = 0.992` gradually reduces exploration.
- `rewards` stores training rewards.
- `eval_history` stores evaluation results.
- `steps` counts environment steps.
- `best_score` tracks the highest evaluation reward.
- `best_weights` stores the best model weights.

### F. Selecting actions

```python
def choose_action(state, epsilon):

    if random.random() < epsilon:
        return env.action_space.sample()

    with torch.no_grad():

        x = torch.tensor(
            state, dtype=torch.float32, device=device
        )[None]

        return int(online(x).argmax(1).item())
```

- `choose_action()` selects an action using ε-greedy.
- `random.random()` generates a random number.
- If the random number is below epsilon, a random action is selected.
- `torch.no_grad()` disables gradient calculation because this section only selects an action.
- `torch.tensor()` converts the state into a PyTorch tensor.
- `dtype=torch.float32` specifies the data type.
- `[None]` adds a batch dimension.
- `online(x)` predicts Q-values.
- `argmax(1)` selects the action with the highest Q-value.
- `.item()` converts the result into a normal Python value.

### G. Experience Replay and training update

```python
def train_step():

    if len(memory) < BATCH:
        return

    batch = random.sample(memory, BATCH)

    s, a, r, ns, terminal = zip(*batch)
```

- `train_step()` performs one training update.
- Checks whether memory contains at least 64 experiences.
- `random.sample()` selects 64 random experiences.
- `zip(*batch)` separates them into states, actions, rewards, next states and terminal values.

```python
s = torch.tensor(np.array(s),
                 dtype=torch.float32, device=device)

ns = torch.tensor(np.array(ns),
                  dtype=torch.float32, device=device)

a = torch.tensor(a, dtype=torch.long,
                 device=device)[:,None]

r = torch.tensor(r, dtype=torch.float32, device=device)

terminal = torch.tensor(terminal,
                        dtype=torch.float32, device=device)
```

Converts the sampled experiences into PyTorch tensors.

- `s` stores current states.
- `ns` stores next states.
- `a` stores selected actions.
- `r` stores rewards.
- `terminal` stores episode-ending information.

```python
q = online(s).gather(1,a).squeeze(1)
```

- `online(s)` predicts Q-values for the current states.
- `gather(1,a)` selects the Q-value of the action actually taken.
- `squeeze(1)` removes an unnecessary dimension.

```python
with torch.no_grad():

    y = r + GAMMA * (1-terminal) * target(ns).max(1).values
```

- Calculates the Bellman target.
- `target(ns)` predicts next-state Q-values using the target network.
- `.max(1).values` selects the maximum Q-value.
- `(1-terminal)` ensures that future rewards are ignored for terminal states.
- `torch.no_grad()` prevents gradient calculations for the target.

```python
loss = F.smooth_l1_loss(q,y)

optimizer.zero_grad()

loss.backward()

nn.utils.clip_grad_norm_(online.parameters(), 10.0)

optimizer.step()
```

- Calculates Smooth L1 Loss.
- `zero_grad()` clears previous gradients.
- `backward()` calculates gradients.
- `clip_grad_norm_()` limits gradient size to 10 to avoid excessively large updates.
- `optimizer.step()` updates the online-network weights.

### H. Greedy evaluation

```python
def evaluate(network, n=5, seed_start=2000):

    test_env = gym.make('CartPole-v1')

    scores = []

    network.eval()
```

- Creates a separate testing environment.
- `scores` stores the test rewards.
- `network.eval()` sets the model to evaluation mode.

```python
for k in range(n):

    state, _ = test_env.reset(seed=seed_start+k)

    total = 0
```

Runs the specified number of evaluation episodes.

```python
while True:

    with torch.no_grad():

        x = torch.tensor(
            state, dtype=torch.float32, device=device
        )[None]

        action = int(network(x).argmax(1).item())
```

- Predicts the Q-values.
- Selects the best action without exploration.

```python
state, reward, terminated, truncated, _ = test_env.step(action)

total += reward

if terminated or truncated:
    break
```

Executes the action, adds the reward and stops when the episode ends.

```python
scores.append(total)

test_env.close()

return float(np.mean(scores)), scores
```

Stores the rewards, closes the test environment and returns the average and individual rewards.

### I. Training and saving the best model

```python
for ep in range(EPISODES):

    state, _ = env.reset(seed=42+ep)

    total = 0
```

Starts 600 training episodes.

```python
while True:

    action = choose_action(state, EPS)

    ns, reward, terminated, truncated, _ = env.step(action)

    memory.append((state, action, reward, ns, terminated))

    train_step()

    steps += 1
```

- Selects an action.
- Executes it.
- Stores the experience in replay memory.
- Calls the training update.
- Increases the environment step count.

```python
if steps % 500 == 0:
    target.load_state_dict(online.state_dict())
```

Copies online-network weights to the target network every 500 environment steps.

```python
total += reward

state = ns

if terminated or truncated:
    break
```

Updates total reward and moves to the next state. Stops when the episode ends.

```python
rewards.append(total)

EPS = max(EPS_MIN, EPS*EPS_DECAY)
```

- Stores the episode reward.
- Reduces epsilon after each episode.
- `max()` ensures epsilon never goes below 0.05.

```python
if (ep+1) % 25 == 0:

    score, _ = evaluate(online, n=5, seed_start=3000)

    eval_history.append((ep+1, score))
```

Evaluates the online network every 25 episodes using five test episodes.

```python
if score > best_score:

    best_score = score

    best_weights = copy.deepcopy(online.state_dict())
```

If the evaluation score improves, saves a copy of the best model weights.

### J. Plotting training and evaluation graphs

```python
window = 20

moving = np.convolve(
    rewards, np.ones(window)/window, mode='valid'
)
```

Calculates the 20-episode moving average.

```python
plt.figure(figsize=(9,4))

plt.plot(rewards, alpha=.25, label='Episode reward')

plt.plot(range(window-1,len(rewards)), moving,
         label='20-episode moving average', linewidth=2)
```

Plots individual episode rewards and the moving average.

```python
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('DQN CartPole: Training Returns')
plt.legend()
plt.grid(alpha=.3)
plt.show()
```

Displays the training graph.

The following code displays periodic evaluation performance\:

```python
x, y = zip(*eval_history)

plt.figure(figsize=(9,4))

plt.plot(x, y, marker='o', label='Greedy evaluation')

plt.xlabel('Episode')
plt.ylabel('Mean reward (5 episodes)')

plt.title('DQN: Periodic Greedy Evaluation')

plt.legend()
plt.grid(alpha=.3)
plt.show()
```

### K. Comparing final and best models

```python
final_mean, final_returns = evaluate(
    online, n=10, seed_start=5000
)
```

Evaluates the final online network over ten episodes.

```python
best_model = DQN().to(device)

best_model.load_state_dict(best_weights)

best_mean, best_returns = evaluate(
    best_model, n=10, seed_start=5000
)
```

Creates another network, loads the best saved weights and evaluates it using the same test seeds.

```python
print('Final model returns:', final_returns)
print('Final mean reward:', round(final_mean,1))

print('Best checkpoint returns:', best_returns)
print('Best checkpoint mean:', round(best_mean,1))

print('Maximum possible reward: 500')
```

Displays the final and best model performance.

```python
torch.save(best_weights, 'cartpole_dqn_best.pt')

env.close()
```

- Saves the best model weights in a file named `cartpole_dqn_best.pt`\.
- Closes the environment.

## 4\. Libraries

| Library | Purpose | Important functions |
|--------|--------|--------|
| Gymnasium | Creates the CartPole environment. | `gym.make()`, `env.reset()`, `env.step()`, `env.close()` |
| NumPy | Numerical operations and moving averages. | `np.array()`, `np.mean()`, `np.convolve()` |
| PyTorch | Builds and trains the DQN. | `torch.tensor()`, `torch.no_grad()`, `torch.save()` |
| PyTorch NN | Creates neural network layers. | `nn.Module`, `nn.Linear()`, `nn.ReLU()`, `nn.Sequential()` |
| PyTorch Functional | Calculates loss. | `F.smooth_l1_loss()` |
| Random | Generates random actions and samples. | `random.random()`, `random.sample()` |
| Copy | Saves copies of model weights. | `copy.deepcopy()` |
| Collections | Stores previous experiences. | `deque()` |
| Matplotlib | Displays training and evaluation graphs. | `plt.plot()`, `plt.figure()`, `plt.show()` |

## 5\. Algorithm

1. Install Gymnasium and import the required libraries.
2. Set random seeds and select the available computing device.
3. Create the CartPole-v1 environment.
4. Define the DQN neural network with four inputs, two hidden layers and two outputs.
5. Create online and target networks and copy the initial weights.
6. Initialize Adam optimizer and replay memory.
7. Set hyperparameters, including discount factor, batch size and epsilon.
8. Select actions using ε-greedy exploration.
9. Store experiences in replay memory.
10. Randomly sample a batch of 64 experiences.
11. Calculate predicted Q-values and target Q-values.
12. Calculate Smooth L1 Loss and update the online network.
13. Update the target network every 500 environment steps.
14. Reduce epsilon after each episode.
15. Evaluate the network every 25 episodes and save the best weights.
16. Plot training rewards and evaluation performance.
17. Compare the final model with the best checkpoint.
18. Save the best model and close the environment.

## 6\. Pseudocode

```text
START

INSTALL Gymnasium

IMPORT required libraries

SET random seeds

CREATE CartPole environment

DEFINE DQN NETWORK
    INPUT = 4 features
    HIDDEN LAYER = 64 neurons
    HIDDEN LAYER = 64 neurons
    OUTPUT = 2 Q-values
END

CREATE ONLINE NETWORK
CREATE TARGET NETWORK

COPY online weights to target network

INITIALIZE replay memory
INITIALIZE optimizer

FOR episode = 1 TO 600

    RESET environment

    WHILE episode is NOT finished

        IF random number < epsilon
            SELECT random action
        ELSE
            SELECT action with maximum Q-value
        END IF

        EXECUTE action

        STORE experience in replay memory

        IF memory size >= batch size

            SAMPLE 64 random experiences

            CALCULATE predicted Q-values

            CALCULATE Bellman target using target network

            CALCULATE loss

            UPDATE online network

        END IF

        INCREASE environment steps

        IF steps MOD 500 = 0
            COPY online weights to target network
        END IF

        UPDATE current state

    END WHILE

    STORE episode reward

    DECREASE epsilon

    IF episode MOD 25 = 0

        EVALUATE online network

        IF score > best score
            SAVE best model weights
        END IF

    END IF

END FOR

PLOT training rewards

EVALUATE final model

EVALUATE best model

SAVE best model

STOP
```

### Understanding the result

The manual reports\:

| Evaluation | Mean reward |
|--------|--------|
| Final model | 102.0 |
| Best checkpoint | 479.1 |
| Maximum possible | 500 |

The best checkpoint performs much better than the final model in the reported run.

**Important viva concept\:** DQN uses a neural network to predict Q-values, Experience Replay to reuse previous experiences and a Target Network to provide more stable learning targets.

---

---

# Experiment 5 - REINFORCE Algorithm with Baseline and Advantage Functions

Manual pages 33-38

## 1\. Aim

To implement the REINFORCE algorithm with baseline and advantage functions using PyTorch or TensorFlow.

## 2\. Theory

### What is Policy Gradient?

Policy Gradient is a reinforcement learning approach that directly learns a policy instead of learning a Q-Table.

A policy decides which action the agent should take in a particular state.

The algorithm improves the policy by adjusting its parameters to increase the probability of actions that produce higher rewards.

### What is REINFORCE?

REINFORCE is a policy-gradient algorithm that learns from complete episodes.

It collects an episode, calculates the total discounted returns and updates the policy based on the rewards received.

It is also called a Monte Carlo Policy Gradient method because it waits until the episode finishes before calculating returns.

### What is a Policy Network?

A Policy Network is a neural network that decides which action the agent should take.

In this experiment, it takes the CartPole state as input and produces outputs representing action preferences.

### What is a Value Network?

A Value Network estimates how much total future reward can be expected from a particular state.

It acts as a baseline to help improve policy learning.

### What is Baseline?

A baseline is a reference value used to reduce the variation in policy-gradient updates.

In this experiment, the Value Network provides the baseline.

### What is Advantage Function?

The Advantage Function measures how much better an action performs compared to the expected value of the current state.

$$
A(s,a)=G_t-V(s)
$$

Where\:

- $G_t$ \= Discounted return.
- $V(s)$ \= Estimated state value.
- $A(s,a)$ \= Advantage.

If the advantage is positive, the action performed better than expected.

If it is negative, the action performed worse than expected.

### What is Discounted Return?

Discounted return is the total future reward, where future rewards are multiplied by the discount factor.

$$
G_t=R_{t+1}+\gamma G_{t+1}
$$

The experiment uses γ = 0.99.

### What is Categorical Distribution?

Categorical is a probability distribution used to select an action from a set of possible actions.

Here, the policy network produces action logits, and the Categorical distribution uses them to sample an action.

**Overall working\:** The agent plays CartPole, stores states, selected-action log probabilities and rewards, calculates discounted returns and advantages, updates the policy and value networks, and evaluates the trained policy.

## 3\. Code Explanation

### A. Installing and importing libraries

```python
!pip -q install gymnasium[classic-control]

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.distributions import Categorical
```

| Statement | Explanation |
|--------|--------|
| `gymnasium` | Creates the CartPole environment. |
| `numpy` | Performs mathematical calculations. |
| `torch` | Provides deep learning operations. |
| `torch.nn` | Creates neural network layers. |
| `torch.optim` | Provides optimization algorithms. |
| `matplotlib.pyplot` | Creates training graphs. |
| `Categorical` | Samples actions using probabilities generated by the policy network. |

```python
np.random.seed(7)
torch.manual_seed(7)
```

Sets random seeds to 7 for reproducibility.

### B. Creating the environment

```python
env = gym.make("CartPole-v1")

obs_dim = env.observation_space.shape[0]

n_actions = env.action_space.n
```

- Creates the CartPole environment.
- `obs_dim` stores the number of input features (4).
- `n_actions` stores the number of possible actions (2).

### C. Creating the neural network

```python
class Network(nn.Module):

    def __init__(self, output_dim):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.net(x)
```

Explanation\:

- `class Network(nn.Module)` defines a neural network.
- `__init__()` initializes the network.
- `super().__init__()` initializes the parent class.
- `nn.Sequential()` combines multiple layers.
- `nn.Linear(obs_dim, 64)` creates a layer with four inputs and 64 neurons.
- `nn.ReLU()` adds an activation function.
- `nn.Linear(64, output_dim)` produces the final output.
- `forward()` defines how input passes through the network.

The same network structure is used to create two separate networks.

```python
policy_net = Network(n_actions)

value_net = Network(1)
```

- `policy_net` produces two outputs for action selection.
- `value_net` produces one output representing the estimated state value.

```python
policy_opt = optim.Adam(
    policy_net.parameters(), lr=1e-3
)

value_opt = optim.Adam(
    value_net.parameters(), lr=1e-3
)
```

- Creates separate Adam optimizers for both networks.
- `parameters()` provides the trainable weights.
- `lr=1e-3` sets the learning rate to 0.001.

### D. Generating one episode

```python
def run_episode(env, policy_net):

    state, _ = env.reset()

    states, log_probs, rewards = [], [], []

    done = False
```

- `run_episode()` generates a complete CartPole episode.
- `env.reset()` starts the environment.
- `states` stores observed states.
- `log_probs` stores log probabilities of selected actions.
- `rewards` stores received rewards.
- `done` tracks whether the episode has ended.

```python
while not done:

    x = torch.tensor(state, dtype=torch.float32)

    dist = Categorical(logits=policy_net(x))

    action = dist.sample()
```

- `while not done` repeats until the episode finishes.
- `torch.tensor()` converts the state into a tensor.
- `policy_net(x)` produces action logits.
- `Categorical()` creates an action probability distribution.
- `dist.sample()` selects an action using the distribution.

```python
next_state, reward, term, trunc, _ = env.step(
    action.item()
)
```

Executes the selected action and returns the next state, reward and termination information.

```python
states.append(x)

log_probs.append(dist.log_prob(action))

rewards.append(reward)
```

Stores the current state, selected-action log probability and reward.

```python
state = next_state

done = term or trunc

return states, log_probs, rewards
```

Moves to the next state and stops when the episode ends. Finally, returns the stored information.

### E. Calculating discounted returns

```python
def discounted_returns(rewards, gamma=0.99):

    G = 0.0

    returns = []

    for reward in reversed(rewards):

        G = reward + gamma * G

        returns.append(G)

    returns.reverse()

    return torch.tensor(returns, dtype=torch.float32)
```

Explanation\:

- `discounted_returns()` calculates discounted returns.
- `gamma=0.99` sets the discount factor.
- `G = 0.0` initializes the return.
- `returns = []` creates an empty list.
- `reversed(rewards)` processes rewards from last to first.
- `G = reward + gamma * G` calculates the discounted return.
- `append(G)` stores the return.
- `reverse()` restores the original order.
- `torch.tensor()` converts returns into a PyTorch tensor.

The manual tests this function using\:

```python
print(discounted_returns([1, 1, 1], gamma=0.99))
```

It calculates the discounted returns for three rewards.

### F. Training one episode

```python
def train_one_episode():

    states, log_probs, rewards = run_episode(
        env, policy_net
    )

    returns = discounted_returns(rewards)
```

- Generates one episode.
- Calculates discounted returns.

```python
state_batch = torch.stack(states)

values = value_net(state_batch).squeeze(-1)

advantages = returns - values.detach()
```

- `torch.stack()` combines all state tensors into one batch.
- `value_net()` predicts the state values.
- `squeeze(-1)` removes an unnecessary dimension.
- `returns - values.detach()` calculates advantages.
- `detach()` prevents the policy update from changing the value network through this calculation.

```python
policy_loss = -(torch.stack(log_probs)
                * advantages).mean()
```

- Combines action log probabilities and advantages.
- Calculates the policy loss.
- The negative sign is used because the optimizer minimizes loss, while the policy objective is to maximize expected reward.

```python
value_loss = ((values - returns) ** 2).mean()
```

Calculates the mean squared error between estimated state values and actual returns.

```python
policy_opt.zero_grad()

policy_loss.backward()

policy_opt.step()
```

Updates the policy network.

- `zero_grad()` clears previous gradients.
- `backward()` calculates gradients.
- `step()` updates network weights.

```python
value_opt.zero_grad()

value_loss.backward()

value_opt.step()

return sum(rewards)
```

Updates the value network and returns the total episode reward.

### G. Training and plotting rewards

```python
num_episodes = 500

train_rewards = []
```

Sets 500 training episodes and creates an empty reward list.

```python
for episode in range(num_episodes):

    total = train_one_episode()

    train_rewards.append(total)
```

- Runs the training function 500 times.
- Stores the total reward of every episode.

```python
if (episode + 1) % 100 == 0:

    avg = np.mean(train_rewards[-100:])

    print(f"Episode {episode+1}: last-100 mean = {avg:.1f}")
```

- Checks every 100 episodes.
- `train_rewards[-100:]` selects the last 100 rewards.
- `np.mean()` calculates their average.
- Displays the average reward.

```python
window = 20

moving = np.convolve(
    train_rewards,
    np.ones(window) / window,
    mode="valid"
)
```

Calculates the 20-episode moving average.

```python
plt.figure(figsize=(9, 5))

plt.plot(train_rewards, alpha=0.3,
         label="Episode reward")

plt.plot(range(window-1, num_episodes), moving,
         label="20-episode moving average",
         linewidth=2)
```

Plots individual rewards and their moving average.

```python
plt.xlabel("Episode")
plt.ylabel("Total reward")

plt.title("REINFORCE with Baseline: CartPole")

plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

Adds graph labels, title, legend and displays the graph.

### H. Evaluating the trained policy

```python
eval_env = gym.make("CartPole-v1")

eval_rewards = []
```

Creates a separate testing environment and an empty list for evaluation rewards.

```python
for ep in range(20):

    state, _ = eval_env.reset(seed=1000 + ep)

    done, total = False, 0
```

Runs 20 evaluation episodes with different seeds.

```python
while not done:

    x = torch.tensor(state, dtype=torch.float32)

    with torch.no_grad():

        action = policy_net(x).argmax().item()
```

- Converts the current state into a tensor.
- Disables gradient calculation.
- Predicts action outputs.
- Selects the action with the highest output using `argmax()`\.

```python
state, reward, term, trunc, _ = eval_env.step(action)

total += reward

done = term or trunc

eval_rewards.append(total)
```

Executes the action, adds the reward and stores the final episode reward.

```python
print("Mean evaluation reward:",
      round(np.mean(eval_rewards), 2))

print("Min / Max:", min(eval_rewards), max(eval_rewards))

eval_env.close()

env.close()
```

- Displays average evaluation reward.
- Displays minimum and maximum rewards.
- Closes both environments.

## 4\. Libraries

| Library | Purpose | Important functions |
|--------|--------|--------|
| Gymnasium | Creates CartPole environment. | `gym.make()`, `env.reset()`, `env.step()` |
| NumPy | Calculates averages and moving averages. | `np.mean()`, `np.convolve()` |
| PyTorch | Builds and trains neural networks. | `torch.tensor()`, `torch.stack()`, `torch.no_grad()` |
| PyTorch NN | Defines neural network layers. | `nn.Module`, `nn.Linear()`, `nn.ReLU()`, `nn.Sequential()` |
| PyTorch Optimizer | Updates neural network weights. | `optim.Adam()` |
| Categorical | Creates a probability distribution for action selection. | `Categorical()`, `dist.sample()`, `dist.log_prob()` |
| Matplotlib | Displays training graphs. | `plt.plot()`, `plt.figure()`, `plt.show()` |

## 5\. Algorithm

1. Install Gymnasium and import the required libraries.
2. Set NumPy and PyTorch random seeds to 7.
3. Create the CartPole environment.
4. Find the observation dimension and number of actions.
5. Define a neural network with 64 hidden neurons and ReLU activation.
6. Create separate Policy and Value Networks.
7. Initialize separate Adam optimizers.
8. Generate a complete episode using the Policy Network.
9. Store states, action log probabilities and rewards.
10. Calculate discounted returns using γ = 0.99.
11. Calculate state values using the Value Network.
12. Calculate advantages using returns minus estimated values.
13. Calculate policy loss and value loss.
14. Update both networks using their optimizers.
15. Train for 500 episodes and store rewards.
16. Plot individual rewards and the 20-episode moving average.
17. Evaluate the trained policy for 20 episodes.
18. Display mean, minimum and maximum evaluation rewards.

## 6\. Pseudocode

```text
START

IMPORT required libraries

SET random seeds

CREATE CartPole environment

CREATE POLICY NETWORK
CREATE VALUE NETWORK

INITIALIZE separate optimizers

DEFINE RUN_EPISODE

    RESET environment

    WHILE episode is NOT finished

        CONVERT state into tensor

        GET action logits from policy network

        CREATE Categorical distribution

        SAMPLE action

        EXECUTE action

        STORE state
        STORE action log probability
        STORE reward

        MOVE to next state

    END WHILE

    RETURN states, log probabilities and rewards

END

DEFINE DISCOUNTED_RETURNS

    SET G = 0

    FOR each reward in REVERSE order

        G = reward + gamma * G

        STORE G

    END FOR

    REVERSE returns

    RETURN returns

END

FOR episode = 1 TO 500

    GENERATE episode

    CALCULATE discounted returns

    PREDICT state values

    CALCULATE advantages

    CALCULATE policy loss

    CALCULATE value loss

    UPDATE policy network

    UPDATE value network

    STORE total reward

END FOR

PLOT training rewards

CREATE evaluation environment

FOR 20 evaluation episodes

    SELECT action with maximum policy output

    EXECUTE action

    CALCULATE total reward

END FOR

DISPLAY mean, minimum and maximum rewards

STOP
```

### Understanding the result

According to the manual\:

- Training rewards gradually increase.
- The last-100-episode mean improves from 22.4 to 146.7.
- The moving-average curve shows an upward trend.
- Mean greedy evaluation reward is 478.65 out of 500.

**Important viva concept\:** REINFORCE learns a policy using complete episodes. The baseline reduces variation in policy updates, and the advantage function measures how much better an action performs than expected.

---

# Experiment 6 - Actor-Critic Method

Manual pages 39-47

## 1\. Aim

To implement an Actor-Critic method and evaluate its performance on a suitable reinforcement learning control task using the Gymnasium CartPole-v1 environment.

## 2\. Theory

### What is Actor-Critic?

Actor-Critic is a reinforcement learning method that combines Policy-Based and Value-Based learning.

It contains two separate neural networks\:

**1\. Actor**

The Actor decides which action the agent should take.

It learns the policy and selects actions based on the current state.

**2\. Critic**

The Critic evaluates how good the current state is.

It estimates the state value and helps the Actor improve its decisions.

### How does Actor-Critic work?

1. The Actor receives the current state.
2. The Actor selects an action.
3. The environment executes the action and provides a reward.
4. The Critic estimates the state value.
5. The algorithm calculates the advantage of the selected action.
6. The Actor and Critic networks are updated.
7. This process repeats until the agent learns a good policy.

### What is GAE?

GAE stands for Generalized Advantage Estimation.

It is a method used to estimate the advantage function more effectively.

It combines information from multiple future steps to estimate how much better an action performs than expected.

The experiment uses\:

$$
GAE\ Lambda=0.95
$$

### What is Entropy?

Entropy measures the randomness of the action-selection policy.

Higher entropy encourages the agent to explore different actions.

Lower entropy means the agent selects actions more consistently.

The experiment uses an entropy coefficient of 0.01 to encourage exploration.

### What is Batch Training?

Batch training means collecting multiple episodes and combining their experiences before updating the neural networks.

Here, five episodes are collected before updating the Actor and Critic.

### What is Checkpointing?

Checkpointing means saving the model parameters when the model achieves better evaluation performance.

The experiment evaluates the Actor every 50 episodes and saves the best-performing Actor and Critic networks.

### What is Greedy Evaluation?

Greedy evaluation means selecting the action with the highest predicted value instead of sampling randomly.

It is used to check how well the learned policy performs.

### What is CartPole?

CartPole is an environment where an agent must balance a pole on a moving cart.

The agent has two possible actions: move left or move right.

The objective is to keep the pole balanced for as long as possible.

**Overall working\:** The Actor selects actions, the Critic evaluates states, GAE calculates advantages, both networks are updated after every five episodes, and the best-performing model is saved and evaluated.

## 3\. Code Explanation

### A. Installing and importing libraries

```python
!pip -q install "gymnasium[classic-control]"

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.distributions import Categorical

import copy
```

| Library | Explanation |
|--------|--------|
| Gymnasium | Creates the CartPole environment. |
| NumPy | Performs mathematical calculations. |
| PyTorch | Builds and trains neural networks. |
| PyTorch NN | Provides neural network layers. |
| PyTorch Optimizer | Updates network weights. |
| Matplotlib | Creates training graphs. |
| Categorical | Samples actions from the Actor's probability distribution. |
| Copy | Saves copies of the best network parameters. |

```python
SEED = 42

np.random.seed(SEED)

torch.manual_seed(SEED)
```

Sets the random seed to 42 for reproducibility.

### B. Creating CartPole and setting hyperparameters

```python
env = gym.make("CartPole-v1")

env.action_space.seed(SEED)

state_dim = env.observation_space.shape[0]

action_dim = env.action_space.n
```

- Creates the CartPole environment.
- Sets the random seed for the action space.
- `state_dim` stores the number of state features (4).
- `action_dim` stores the number of possible actions (2).

**What are Hyperparameters?**

Hyperparameters are settings selected before training that control how the learning process works.

```python
GAMMA = 0.99

GAE_LAMBDA = 0.95

ACTOR_LR = 3e-4

CRITIC_LR = 1e-3

ENTROPY_COEF = 0.01

VALUE_COEF = 0.5

NUM_EPISODES = 1200

BATCH_EPISODES = 5

EVAL_INTERVAL = 50
```

| Parameter | Meaning |
|--------|--------|
| `GAMMA = 0.99` | Discount factor. |
| `GAE_LAMBDA = 0.95` | Controls GAE estimation. |
| `ACTOR_LR = 3e-4` | Actor learning rate. |
| `CRITIC_LR = 1e-3` | Critic learning rate. |
| `ENTROPY_COEF = 0.01` | Controls exploration through entropy. |
| `VALUE_COEF = 0.5` | Controls the importance of value loss. |
| `NUM_EPISODES = 1200` | Total training episodes. |
| `BATCH_EPISODES = 5` | Number of episodes collected before updating. |
| `EVAL_INTERVAL = 50` | Evaluation frequency. |

```python
print("State size:", state_dim)

print("Number of actions:", action_dim)
```

Displays the state dimension and number of actions.

### C. Defining Actor and Critic networks

**Actor Network**

```python
class Actor(nn.Module):

    def __init__(self, state_dim, action_dim):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)
```

Explanation\:

- `class Actor(nn.Module)` creates the Actor network.
- `__init__()` initializes the network.
- `super().__init__()` initializes the PyTorch module.
- `nn.Sequential()` combines all layers.
- `nn.Linear(state_dim, 64)` takes four state inputs and produces 64 outputs.
- `nn.Tanh()` applies the Tanh activation function.
- The second hidden layer contains 64 neurons.
- `nn.Linear(64, action_dim)` produces two action logits.
- `forward()` defines how the state passes through the network.

**Critic Network**

```python
class Critic(nn.Module):

    def __init__(self, state_dim):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)
```

Explanation\:

- Creates the Critic network.
- Takes the current state as input.
- Uses two hidden layers of 64 neurons.
- The final layer produces one state-value estimate.
- `squeeze(-1)` removes the unnecessary final dimension.

**Important difference\:**

- Actor produces action logits.
- Critic produces state-value estimates.

### D. Initializing models and optimizers

```python
actor = Actor(state_dim, action_dim)

critic = Critic(state_dim)
```

Creates separate Actor and Critic networks.

```python
actor_optimizer = optim.Adam(
    actor.parameters(), lr=ACTOR_LR
)

critic_optimizer = optim.Adam(
    critic.parameters(), lr=CRITIC_LR
)
```

Creates separate Adam optimizers for the two networks.

```python
best_actor_state = copy.deepcopy(actor.state_dict())

best_critic_state = copy.deepcopy(critic.state_dict())

best_eval_mean = -float("inf")
```

- `state_dict()` gets the network parameters.
- `deepcopy()` creates independent copies.
- `best_actor_state` stores the best Actor parameters.
- `best_critic_state` stores the best Critic parameters.
- `best_eval_mean` starts at negative infinity so the first evaluation can become the best checkpoint.

```python
print("Actor and Critic initialized")
```

Displays a confirmation message.

### E. Collecting one complete episode

```python
def collect_episode():

    state, _ = env.reset()

    states, actions, rewards, terminals = [], [], [], []

    done = False
```

- `collect_episode()` collects one complete episode.
- `env.reset()` starts a new episode.
- Four empty lists store states, actions, rewards and termination information.
- `done` tracks episode completion.

```python
while not done:

    s = torch.as_tensor(state, dtype=torch.float32)

    with torch.no_grad():

        dist = Categorical(logits=actor(s))

        action = int(dist.sample().item())
```

- Converts the current state into a tensor.
- `torch.no_grad()` disables gradient calculations during action selection.
- `actor(s)` produces action logits.
- `Categorical()` creates the probability distribution.
- `dist.sample()` selects an action.
- `.item()` converts the action into an integer.

```python
next_state, reward, terminated, truncated, _ = env.step(action)
```

Executes the selected action.

```python
states.append(state.copy())

actions.append(action)

rewards.append(float(reward))

terminals.append(bool(terminated))

state = next_state

done = terminated or truncated
```

- Stores the current state.
- Stores the selected action.
- Stores the reward.
- Stores the termination status.
- Moves to the next state.
- Stops when the episode terminates or is truncated.

```python
return states, actions, rewards, terminals, state
```

Returns all collected episode information and the final state.

### F. Computing GAE advantages and TD targets

```python
def compute_advantages(episode):

    states, actions, rewards, terminals, final_state = episode

    s = torch.as_tensor(
        np.asarray(states), dtype=torch.float32
    )
```

- `compute_advantages()` calculates advantages.
- Extracts the episode information.
- Converts the collected states into a tensor.

```python
with torch.no_grad():

    values = critic(s).numpy()

    next_value = float(
        critic(torch.as_tensor(
            final_state, dtype=torch.float32
        )).item()
    )
```

- Critic predicts the value of each state.
- `values` stores the estimated state values.
- `next_value` stores the estimated value of the final state.
- `no_grad()` prevents gradient calculation.

```python
advantages = np.zeros(len(rewards), dtype=np.float32)

gae = 0.0
```

Creates an empty advantage array and initializes GAE to zero.

```python
for t in reversed(range(len(rewards))):

    nonterminal = 0.0 if terminals[t] else 1.0

    delta = (
        rewards[t] + GAMMA * next_value * nonterminal
        - values[t]
    )

    gae = (
        delta + GAMMA * GAE_LAMBDA * nonterminal * gae
    )

    advantages[t] = gae

    next_value = values[t]
```

This is the most important section for GAE.

- `reversed()` processes the episode backward.
- `nonterminal` checks whether the state is terminal.
- `delta` calculates the TD error.
- `gae` calculates the Generalized Advantage Estimate.
- `advantages[t]` stores the calculated advantage.
- `next_value = values[t]` updates the value used for the previous step.

```python
targets = advantages + values
```

Calculates the target values by adding advantages to estimated state values.

```python
return s, torch.tensor(actions), torch.tensor(advantages), \
       torch.tensor(targets)
```

Returns states, actions, advantages and value targets as tensors.

### G. Updating Actor and Critic

```python
def update_models(episodes):

    parts = [compute_advantages(ep) for ep in episodes]
```

- `update_models()` updates both networks.
- Calculates advantages for every collected episode.

```python
states = torch.cat([p[0] for p in parts])

actions = torch.cat([p[1] for p in parts])

advantages = torch.cat([p[2] for p in parts])

targets = torch.cat([p[3] for p in parts])
```

Combines all episode information into a single batch.

- `states` combines state data.
- `actions` combines selected actions.
- `advantages` combines calculated advantages.
- `targets` combines value targets.
- `torch.cat()` joins tensors together.

```python
advantages = (
    advantages - advantages.mean()
) / (
    advantages.std(unbiased=False) + 1e-8
)
```

Normalizes the advantages so they have a more consistent scale.

- `mean()` calculates the average.
- `std()` calculates standard deviation.
- `1e-8` prevents division by zero.

```python
dist = Categorical(logits=actor(states))

actor_loss = -(
    dist.log_prob(actions) * advantages.detach()
).mean()
```

- Actor produces action logits.
- Categorical creates the action distribution.
- `log_prob()` calculates the log probability of the selected actions.
- `advantages.detach()` prevents unwanted gradient flow through the advantage.
- Calculates Actor loss.

```python
actor_loss -= ENTROPY_COEF * dist.entropy().mean()
```

Adds entropy regularization to encourage exploration.

```python
critic_loss = VALUE_COEF * (
    critic(states) - targets.detach()
).pow(2).mean()
```

- Critic predicts state values.
- Compares predicted values with target values.
- Squares the difference.
- Calculates the mean squared error.
- Multiplies it by the value coefficient.

```python
actor_optimizer.zero_grad()

actor_loss.backward()

nn.utils.clip_grad_norm_(actor.parameters(), 0.5)

actor_optimizer.step()
```

Updates the Actor network.

- Clears previous gradients.
- Calculates new gradients.
- Clips gradients to a maximum norm of 0.5.
- Updates network parameters.

```python
critic_optimizer.zero_grad()

critic_loss.backward()

nn.utils.clip_grad_norm_(critic.parameters(), 0.5)

critic_optimizer.step()
```

Performs the same update process for the Critic network.

### H. Evaluating the policy

```python
def evaluate_policy(model, seeds, greedy=True):

    scores = []

    for seed in seeds:

        test_env = gym.make("CartPole-v1")

        state, _ = test_env.reset(seed=seed)

        done, total = False, 0.0
```

- `evaluate_policy()` evaluates the trained Actor.
- `scores` stores episode rewards.
- The loop tests different random seeds.
- Creates a separate CartPole environment.
- Initializes the episode.

```python
while not done:

    with torch.no_grad():

        s = torch.as_tensor(
            state, dtype=torch.float32
        )

        dist = Categorical(logits=model(s))

        action = (
            torch.argmax(model(s)).item() if greedy
            else dist.sample().item()
        )
```

- Converts state into a tensor.
- Gets action logits from the Actor.
- If `greedy=True`, selects the action with the highest output.
- Otherwise, samples an action from the distribution.

```python
state, reward, terminated, truncated, _ = test_env.step(int(action))

total += reward

done = terminated or truncated
```

Executes the action, accumulates reward and checks whether the episode has ended.

```python
scores.append(total)

test_env.close()

return scores
```

Stores the total reward, closes the testing environment and returns all scores.

```python
validation_seeds = [1000, 1001, 1002, 1003, 1004]
```

Creates five fixed validation seeds for consistent checkpoint comparisons.

### I. Training Actor-Critic and saving the best model

```python
episode_rewards = []

evaluation_history = []

pending_episodes = []
```

Creates three empty lists\:

- `episode_rewards` stores training rewards.
- `evaluation_history` stores evaluation results.
- `pending_episodes` stores episodes waiting for batch training.

```python
for ep in range(1, NUM_EPISODES + 1):

    episode = collect_episode()

    pending_episodes.append(episode)

    episode_rewards.append(sum(episode[2]))
```

- Runs 1,200 episodes.
- Collects a complete episode.
- Stores it for batch training.
- Adds the total episode reward to the reward list.

```python
if len(pending_episodes) == BATCH_EPISODES:

    update_models(pending_episodes)

    pending_episodes.clear()
```

- Checks whether five episodes have been collected.
- Calls `update_models()` to update both networks.
- Clears the pending episodes after updating.

```python
if ep % EVAL_INTERVAL == 0:

    scores = evaluate_policy(actor, validation_seeds)

    mean_score = float(np.mean(scores))

    evaluation_history.append((ep, mean_score))
```

- Evaluates the Actor every 50 episodes.
- Calculates the average validation reward.
- Stores the episode number and evaluation score.

```python
if mean_score > best_eval_mean:

    best_eval_mean = mean_score

    best_actor_state = copy.deepcopy(actor.state_dict())

    best_critic_state = copy.deepcopy(critic.state_dict())
```

- Checks whether the current evaluation is better than the previous best.
- Updates the best evaluation score.
- Saves independent copies of Actor and Critic parameters.

```python
print(f"Episode {ep}: train(last 50)="
      f"{np.mean(episode_rewards[-50:]):.1f}, "
      f"validation={mean_score:.1f}, best={best_eval_mean:.1f}")
```

Displays training average, current validation score and best validation score.

### J. Plotting training and validation performance

```python
window = 20

moving_avg = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)
```

Calculates the 20-episode moving average.

```python
plt.figure(figsize=(10, 5))

plt.plot(episode_rewards, alpha=0.25,
         label="Episode reward")
```

Creates the graph and displays individual episode rewards.

```python
plt.plot(range(window, len(episode_rewards) + 1),
         moving_avg, linewidth=2,
         label="20-episode moving average")
```

Plots the moving-average reward.

```python
plt.plot(
    [x[0] for x in evaluation_history],
    [x[1] for x in evaluation_history],
    "o-", markersize=3,
    label="Greedy validation mean"
)
```

Plots the validation scores against episode numbers.

```python
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Actor-Critic: CartPole Training")

plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

Adds labels, title and legend, then displays the training graph.

### K. Restoring and evaluating the best model

```python
actor.load_state_dict(best_actor_state)

critic.load_state_dict(best_critic_state)
```

Restores the best saved Actor and Critic parameters.

```python
test_rewards = evaluate_policy(
    actor, range(2000, 2020)
)
```

Evaluates the best Actor using 20 independent test seeds (2000-2019).

```python
print("Mean evaluation reward:",
      round(float(np.mean(test_rewards)), 2))

print("Min / Max:", min(test_rewards), max(test_rewards))
```

Displays the average, minimum and maximum evaluation rewards.

```python
print("Final 20-episode training mean:",
      round(float(np.mean(episode_rewards[-20:])), 2))

print("Best validation checkpoint mean (5 seeds):",
      round(best_eval_mean, 2))
```

Displays the final training average and best validation score.

```python
env.close()
```

Closes the CartPole environment.

## 4\. Libraries

| Library | Purpose | Important functions |
|--------|--------|--------|
| Gymnasium | Creates CartPole environment. | `gym.make()`, `env.reset()`, `env.step()`, `env.close()` |
| NumPy | Numerical calculations and advantage estimation. | `np.random.seed()`, `np.zeros()`, `np.mean()`, `np.std()`, `np.convolve()` |
| PyTorch | Builds and trains neural networks. | `torch.tensor()`, `torch.as_tensor()`, `torch.no_grad()`, `torch.cat()` |
| PyTorch NN | Creates Actor and Critic networks. | `nn.Module`, `nn.Linear()`, `nn.Tanh()`, `nn.Sequential()` |
| PyTorch Optimizer | Updates neural network parameters. | `optim.Adam()` |
| Categorical | Creates probability distributions for action selection. | `Categorical()`, `dist.sample()`, `dist.log_prob()`, `dist.entropy()` |
| Copy | Saves independent copies of network parameters. | `copy.deepcopy()` |
| Matplotlib | Displays training and validation graphs. | `plt.figure()`, `plt.plot()`, `plt.legend()`, `plt.show()` |

## 5\. Algorithm

1. Install Gymnasium and import the required libraries.
2. Set NumPy and PyTorch random seeds to 42.
3. Create the CartPole-v1 environment.
4. Obtain the state dimension and number of actions.
5. Define the hyperparameters, including discount factor, GAE lambda and learning rates.
6. Define separate Actor and Critic neural networks with two hidden layers of 64 neurons.
7. Initialize both networks and their Adam optimizers.
8. Collect a complete episode using the Actor's categorical action distribution.
9. Store states, actions, rewards, termination information and final state.
10. Calculate state values using the Critic.
11. Calculate advantages using Generalized Advantage Estimation (GAE).
12. Calculate target values using advantages and estimated state values.
13. Collect five episodes and combine their data into one batch.
14. Normalize advantages.
15. Calculate Actor loss with entropy regularization and Critic value loss.
16. Update both networks using gradient clipping.
17. Train for 1,200 episodes and evaluate every 50 episodes.
18. Save the best-performing Actor and Critic parameters.
19. Plot episode rewards, moving-average rewards and validation performance.
20. Restore the best model and evaluate it on 20 independent test episodes.
21. Display the evaluation results and close the environment.

## 6\. Pseudocode

```text
START

IMPORT required libraries

SET random seeds

CREATE CartPole environment

SET hyperparameters

CREATE ACTOR NETWORK

CREATE CRITIC NETWORK

INITIALIZE separate optimizers

DEFINE COLLECT_EPISODE

    RESET environment

    WHILE episode is NOT finished

        GET current state

        GET action logits from ACTOR

        CREATE Categorical distribution

        SAMPLE action

        EXECUTE action

        STORE state, action, reward and terminal status

        MOVE to next state

    END WHILE

    RETURN episode data

END

DEFINE COMPUTE_ADVANTAGES

    PREDICT state values using CRITIC

    INITIALIZE GAE

    FOR each step in REVERSE order

        CALCULATE TD error

        CALCULATE GAE advantage

        STORE advantage

    END FOR

    CALCULATE target values

    RETURN advantages and targets

END

DEFINE UPDATE_MODELS

    COMBINE five episode batches

    NORMALIZE advantages

    CALCULATE ACTOR loss

    ADD entropy regularization

    CALCULATE CRITIC loss

    UPDATE ACTOR

    UPDATE CRITIC

END

FOR episode = 1 TO 1200

    COLLECT complete episode

    STORE episode reward

    IF five episodes are collected

        UPDATE ACTOR AND CRITIC

        CLEAR pending episodes

    END IF

    IF episode MOD 50 = 0

        EVALUATE ACTOR

        IF validation score > best score

            SAVE best ACTOR parameters

            SAVE best CRITIC parameters

        END IF

    END IF

END FOR

PLOT training rewards

PLOT moving average

PLOT validation performance

RESTORE best ACTOR and CRITIC

EVALUATE best ACTOR on 20 test episodes

DISPLAY evaluation results

CLOSE environment

STOP
```

### Understanding the result

According to the manual\:

| Evaluation | Result |
|--------|--------|
| Mean evaluation reward | 426.2 |
| Minimum reward | 294 |
| Maximum reward | 500 |
| Final 20-episode training mean | 219.15 |
| Best validation checkpoint mean | 467.4 |

The agent successfully learns to balance the pole. The moving-average reward increases during training, and the maximum reward reaches 500.

**Important viva concept\:** Actor selects actions, Critic evaluates states, and GAE calculates advantages. Both networks work together to improve the agent's policy.

---

# Final Revision - All 6 Experiments at a Glance

This table will help you quickly identify what each practical does during your lab exam.

| Experiment | Main concept | Environment | Main purpose |
|--------|--------|--------|--------|
| 1 | First-Visit Monte Carlo | Blackjack | Estimates state values using complete episodes. |
| 2 | TD(0) and TD(λ) | Five-State Random Walk | Compares temporal difference learning methods. |
| 3 | SARSA and Q-Learning | CliffWalking | Learns action values using different exploration strategies. |
| 4 | DQN | CartPole | Uses neural networks, replay memory and target network. |
| 5 | REINFORCE | CartPole | Learns policy using returns, baseline and advantages. |
| 6 | Actor-Critic | CartPole | Uses Actor and Critic networks together. |

## Most important differences for viva

### 1\. Monte Carlo vs Temporal Difference

| Monte Carlo | Temporal Difference |
|--------|--------|
| Waits until the complete episode ends. | Updates after every step. |
| Uses actual returns. | Uses immediate reward and estimated next-state value. |
| First-Visit MC is used in Experiment 1. | TD(0) and TD(λ) are used in Experiment 2. |

### 2\. TD(0) vs TD(λ)

| TD(0) | TD(λ) |
|--------|--------|
| Updates only the current state. | Uses eligibility traces to update multiple states. |
| Does not use eligibility traces. | Uses eligibility traces. |

### 3\. SARSA vs Q-Learning

| SARSA | Q-Learning |
|--------|--------|
| On-policy. | Off-policy. |
| Uses the next selected action. | Uses maximum next-state Q-value. |

### 4\. DQN vs REINFORCE vs Actor-Critic

| DQN | REINFORCE | Actor-Critic |
|--------|--------|--------|
| Value-based method. | Policy-based method. | Combines policy-based and value-based methods. |
| Learns Q-values. | Learns policy using complete episodes. | Actor learns policy and Critic estimates state value. |
| Uses online and target networks. | Uses policy and value networks in this experiment. | Uses separate Actor and Critic networks. |
| Uses experience replay. | Uses discounted returns and advantages. | Uses GAE and batch updates. |

## Important technical keywords to memorize

**Experiment 1**

---

**Experiment 2**

---

**Experiment 3**

---

**Experiment 4**

---

**Experiment 5**

---

**Experiment 6**

**My suggestion for lab exam preparation\:** First understand the theory and overall working of each experiment. Then memorize the algorithm and pseudocode. Finally, focus on the important code functions, because questions about what a particular function does are common in practical viva.

All six experiments above follow the uploaded manual. The numerical results are the results reported in the manual; actual results can vary when you execute the programs.



---
Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)