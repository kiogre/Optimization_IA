# Othello evolution

## Project overview

Project for the course Optimization for IA of University of Trieste.
The project consist in the training of a programm obtained through Genetic Programming (GP) to learn to play Othello/Reversi using different techniques and see which way would improve more the most the play of the bots.

## Framework

The framework for the othello simulation used here is taken from the github repository https://github.com/nathanbonada/Othello-Agents because this python implementation uses numba for a faster simulation

## Approaches

1. The first approach just uses the feature of the position and is basically doing a evaluation of the position, then it just chooses the move that would give the position with an higher value.
At beginning it was done with training against only a random bot with different starting positions, so that it could be analyzed through different possibilities.
The next upgrade consist in the coevolution, so the Othello bot plays against themselves and the ones that have a bigger winrate are the most probable to be selected, but it is prefered an approach where is solved the Nash equilibrium so we can otain a mixed strategy that sould be the best possible, the is obtained the expected payoff assigning values to the strategies (values that are $\le 0$).

2. Then the second part is consisting into making a cellular automata about the Othello position and evolve programs that obtain a set of rules to: what information to send, how update the state of a cell and then at the end how to evaluate which move is the best.
Like before, there is a version playing against the random bot and there is one with Nash-coevolution.
The neighbourhood considered for the cellular automata is the Moore neighbourhood, that can be expanded making a star-shape, like the moves of the queen in chess.

### Cellular Automata

Like said, there are 3 different functions learnt by the agent, one for aggregating the features to send (G), one about how to update the hidden state (F) and at the end one about how to evaluate the board (R). Are imposed some restrictions, for example the F function is $h = tanh(F(features...))$, the aggregation of the informations into a single value is represented as feature $a = \sum_{o=1}^{Neighbourhood} \cdot \tanh(G(features...)\big)$ and $R=\sum_{i=0}^{63}R(features...)$.
The hidden states were all initialized to 0 at the begininning but then was opted for a version with 1 if I have that cell, -1 if the opponent, 0 otherwise.

## Repository structure


```
Othello evolver
├── othello_rules
    ├── agents.py               # contains the agents for othello
    ├── bitboard_utils.py       # some utils for the simulation
    ├── othello_gui.py          # a gui for the othello game
    ├── othello_simulations.py  # a simulator of games
    ├── othello.py              # class of the othello game
├── simulation_ca.py         # simulate game between 2 bots
├── ca_analyzer.py           # let you play against a bot trained with Nash and see hidden states
├── first_start.py           # first GP program
├── matrix_payoff.py         # using coevolution
├── ca_gp.py                 # on the CA
├── ca_Nash_gp.py            # on the CA and using coevolution
└── requirements.txt         # Requirements
```

* `othello_rules/`: folder containing all the files regarding othello rules and simulations
* `first_start.py`: contain the first implementation of the GP for the othello bot
* `matrix_payoff.py`: the implementation using the Nash equilibrium approach for normal GP.
* `ca_gp.py`: file for implementing the GP version of the cellular automata approach.
* `ca_Nash_gp.py`: implementation of the cellular automata containing the Nash equilibrium approach too.

For each file of training there is a flag that let you play against a bot trained with that approach (ex. `python3 ca_Nash_gp.py --gui best_individual_CA_Nashp_GP.pkl`).

### Example of how to use the code

For obtaining a programm through GP for the CA implementation using coevolution:

`python3 ca_Nash_gp.py --pop 40 --ngen 30 --workers 4 --out best_individual_CA_Nash_GP_seed=42.pkl --features none`

For simulate the play between 2 bots obtained by Nash coevolution:

`python3 simulator_ca.py --p1 best_individual_CA_Nash_GP.pkl --p2 best_individual_CA_Nash_GP.pkl`

For playing with the bot and at the same time see what is happening:

`python3 ca_analyzer.py --pkl best_individual_CA_Nash_GP.pkl`

## Some considerations

The model trained with coevolution with $R=1$ and $T=3$ has been tested against himself with a different $T$ (higher and lower) to see if the bot has learnt a rule that could be improved or was limitating "its true potential". Every test was done using `simulator_ca.py`playing against a version obtained by the training and the same version with different $T$, but to decide if it should be about the first bot or the second it was made playing a game and I was varying either the loser and the winner. When I changed the "loser" one every time he lost, insted the "winner" one was able to win with $T$ from 3 up to 6.

Then it has been tested if upgrading the number of updates in the training to 7 could perform better, but the answer is negative, the other implementation (with $R=1$ and $T=3$) is stronger.

Same reasonining with the radius, tested with a radius of 7 but the performance dropped here too.