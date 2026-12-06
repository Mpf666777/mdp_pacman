MDP Pacman Agent

A Pacman agent that plans every move by solving a Markov Decision Process with value iteration. It was built for the Agent Reasoning & Decision-Making module of the MSc in Artificial Intelligence at King's College London.

The agent can't see the future and its moves are noisy: each move goes the intended way only 80% of the time. On every turn it rebuilds a reward map of the board, solves for the value of every cell and picks the move with the highest expected utility.

How it works MDP element Design States Every non-wall cell of the map Actions North, East, South, West Transitions 0.8 intended direction, 0.1 for each perpendicular direction; bumping into a wall means staying put Rewards Food +10, capsule +70, empty cell −5, dead-end cell −7, ghost penalty (below) Discount γ = 0.9

Ghost penalty. A breadth-first search from each ghost gives the real maze distance to every cell. Within a danger radius, the penalty runs from −1000 at the ghost down to 0 at the radius. The penalties from all ghosts are summed.

The danger radius scales with the map: ¾ of the average shortest-path distance between cells. Direction-aware: the BFS blocks the cell the ghost just came from, since ghosts can't reverse. Scared ghosts are ignored while they stay scared long enough to be safe.

Solving. Value iteration runs V(s) = R(s) + γ · max_a Σ T(s'|s,a) V(s') until the largest change is below 0.01 (at most 200 sweeps). Pacman then takes the legal move with the highest expected utility.

The reward function and γ are the same on every map. Nothing is tuned per layout.

Results

Averaged over 11 seeds of 25 games each:

Layout Win rate smallGrid ~72% (17.9 / 25) mediumClassic ~45% (11.3 / 25) mediumMaze (300 moves) 100% (11 / 11) Repository contents mdpAgents.py # the MDP agent (value iteration, rewards, ghost BFS) tune_gamma.py # sweeps γ across layouts and seeds, in parallel tune_params.py # grid search over ghost penalty, danger radius and direction-awareness Running it

This repo contains only my agent and tuning scripts. The Pacman game framework (UC Berkeley CS188) and the course's api.py aren't included. Put mdpAgents.py into a copy of that framework, then run:

bash python pacman.py -p MDPAgent -l mediumClassic -n 25 -q python tune_gamma.py --gammas 0.8 0.9 0.95 --seeds 1 5 10

Pure Python 3, standard library only (no NumPy).

Built with

Python · Value iteration · Breadth-first search · multiprocessing for parameter sweeps