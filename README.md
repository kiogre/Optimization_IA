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
The hidden states are all initialized to 0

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