#AI declaration: Gen AI was used for refinement of my own hand written comments on the MDP class and on the
# functions themselves, the ideas explained by these comments remain my own creation. Additionally, some code snippets
# and functions were passed through an LLM for readability and error correction. Gen AI was mainly used for educational 
# purposes: to understand the logic and mathematics behind some concepts like value iteration from first principles, and to 
# learn the implementation of BFS in python. All the definitions and ideas behind the solution and the MDP (states, reward 
# function with dynamic BFS etc) were my own. The CW definition file was never prompted into an LLM. 

from game import Directions
from game import Agent
from collections import deque
import api as api

class MDPAgent(Agent):
    
    """MDP agent for Pacman, solved with value iteration.

    The environment is modelled as an MDP using only the functions in api.py.
    States are the non-wall cells, actions are North, East, South and West and
    transitions follow the 0.8 / 0.1 / 0.1 model used by api.makeMove.

    Rewards are fixed for food, capsules and empty cells. Ghosts add a dynamic
    penalty: a BFS from each dangerous ghost measures maze distance to nearby
    cells, and the penalty fades linearly from its maximum at the ghost cell to
    zero at a cutoff of 3/4 the map's average cell-to-cell distance. Penalties 
    from several ghosts are summed.

    Each turn the rewards are rebuilt, value iteration is re-run, and Pacman
    takes the legal move with the highest expected utility. Although tuning
    per layout is now allowed, the reward function and gamma are deliberately
    kept the same on every map: scale-dependent values (such as the ghost range) 
    are derived from the map itself, so one general model adapts to any layout
    without being told which one it is playing.
    """
    
    def __init__(self):
        """Runs once when the agent is created, before any game starts.
        It sets the MDP parameters (discount factor, rewards, ghost penalty,
        value iteration limits) shared by every game in the run."""
        
        print("starting MDP agent")
        
        self.gamma = 0.9 # MDP discount factor, γ 
        
        # MDP reward function, R:
        self.rewardFood = 10  
        self.rewardCapsule = 70
        self.rewardEmpty = - 5
        self.rewardThreeWalls = - 7 # Penalise dead end points in the map
        self.ghostMaxReward = - 1000
        
        self.sweeps = 200  # Value iteration maximum number of sweeps
    
    def registerInitialState(self, state):
        """Runs once at the start of each game, when the game state is first accesible.

        Sets up everything that stays fixed during the game: Pacman's start
        position (initial state, μ), the wall and corner positions, the grid size,
        and the finite set of states S (every non-wall cell). It also computes the
        map's average maze distance between cells, using the breadth first search function 
        (bfsFrom), and sets the ghost-penalty cutoff (ghostRange) to 3/4 of that distance.
        """
        
        self.agentStartXY = api.whereAmI(state) # MDP initial distribution start state, μ
        self.walls = set(api.walls(state))  # Set() used for faster searching
        self.corners = api.corners(state)
        print ("I'm at ", self.agentStartXY)
        print("Corners are at", self.corners)
        self.gridHeight = max(y for x,y in self.corners) +1
        self.gridWidth = max(x for x,y in self.corners) +1
        
        # Build MDP's finite set of states, S
        self.cells = []  
        for x in range(self.gridWidth):
            for y in range(self.gridHeight):
                if (x, y) not in self.walls:
                    self.cells.append((x, y)) 
                    
        
        # Use BFSfrom to compute the map's average distance and set ghost-penalty cutoff at 3/4 of that distance
        total, count = 0, 0
        for cell in self.cells:
            dist = self.bfsFrom(cell, float('inf'))     
            total += sum(dist.values())
            count += len(dist) - 1                      
        self.avgDist = total / float(count)
        self.ghostRange = max(2, int(((self.avgDist) / 2)*1.5))
        
        self.wallCells = {cell: self.findCellWalls(cell) for cell in self.cells}
        
        self.lastGhost = {}
        self.prevGhost = {}
        
    
        
    def getAction(self, state):
        """Gets run every turn, each time Pacman has to chose a move. Builds this turn's MDP from what api.py
        reports, solves it using value iteration and returns the legal move with the highest expected utility"""
        
        # Read current world 
        agentXY = api.whereAmI(state)
        ghostStates = api.ghostStatesWithTimes(state)
        food = set(api.food(state)) # Set() used for faster searching
        capsules = set(api.capsules(state))
        
        # Legal moves from PAcman's current cell, Stop excluded so Pacman keeps on moving
        legal = api.legalActions(state) 
        if Directions.STOP in legal:
            legal.remove(Directions.STOP)
    
        # Build and solve the MDP
        rewards = self.setRewards(ghostStates, food, capsules)  # R(s) for every state
        V = self.valueIteration(rewards) # Utilities V(s) for every state

        # Policy extraction: chose move with highest expected utility
        scores = {d: self.expectedUtility(self.transitions(agentXY, d), V) for d in legal}
        best = max(scores, key=scores.get)
        
        # The decision comes only from the MDP solution
        return api.makeMove(best, legal)
    
    def final(self, state):
        """Gets run in between multiple games, not used for my agent"""
        print("Looks like the game just ended!")
        
        
    """Helper Functions Below"""
    
    def transitions(self, cell, direction):
        """MDP state-transition function T(s' | s, a). List of (probability, landing cell) given current 
        cell and direction intended. 0.8 intended, 0.1 each perpendicular; walls mean staying in the same 
        place (via nextCell). Info extracted from the noise model in api.py's makeMove function"""
        
        if direction == Directions.STOP:
            return [(1.0, cell)]
        else: 
            return [(0.8, self.nextCell(cell, direction)), (0.1, self.nextCell(cell, Directions.LEFT[direction])), (0.1, self.nextCell(cell, Directions.RIGHT[direction]))]
            
        
    def nextCell(self, cell, direction):
        """Cell reached by moving 'direction' from 'cell', with no noise.
        Returns 'cell' itself if the target is a wall or the move is Stop."""
        
        x,y = cell
        if direction == Directions.NORTH:
            target = (x, y + 1)
        elif direction == Directions.EAST:
            target = (x + 1, y)
        elif direction == Directions.SOUTH:
            target = (x, y - 1)
        elif direction == Directions.WEST:
            target = (x - 1, y)
        else:
            return cell
        
        if target in self.walls:
            return cell
        else: 
            return target
        
    def findCellWalls(self, cell):
        walls = 0
        x, y = cell
        if (x + 1, y) in self.walls:
            walls += 1
        if (x - 1, y) in self.walls:
            walls += 1
        if (x, y + 1) in self.walls:
            walls += 1
        if (x, y - 1) in self.walls:
            walls += 1
        return walls
                
    
    def setRewards(self, ghostStates, food, capsules):
        """ MDP reward function R(s) for every state, rebuilt each turn. Standard reward for food, capsule or empty 
        cell, a penalty for dead-end squares (unless cell access is strictly necessary) and a penalty from each dangerous 
        ghost within cutoff range (penalties from different ghosts add up)"""
        
        distances = self.ghostDistances(ghostStates) # one {cell: distance} per ghost
        rewards = {}
        for state in self.cells:
            
            if state in food:
                reward = self.rewardFood
            elif state in capsules:
                reward = self.rewardCapsule
            else:
                reward  = self.rewardEmpty

            if self.wallCells[state] == 3 and len(food) > 1:
                reward += self.rewardThreeWalls
            
            for dists in distances:    
                if state in dists:
                    reward += self.ghostPenalty(dists[state]) # add each ghost's penalty
                
            rewards[state] = reward
        return rewards
        
    
    
    def expectedUtility (self, transitionProbs, V):
        """Expected utility of an action: sum of p x V(s') over its possible
        landing cells: the Σ T(s'|s,a) V(s') term of the Bellman equation."""
    
        return sum(p * V[landing] for p, landing in transitionProbs)
            
        
    def valueIteration(self, rewards):
        """MDP solver: value iteration with the Bellman's equation V(s) = R(s) + γ· max_a Σ T(s'|s,a) V(s').
        Sweeps all states until values change by less than 0.01 (or maxSweeps is reached). Returns {cell: V(cell)}."""
        
        # MDP finite set of actions: N,E,S,W
        directions = [Directions.NORTH, Directions.EAST, Directions.SOUTH, Directions.WEST]
        
        # MDP finite set of states, S, values initialised at 0
        states = self.cells
        V = {}
        for state in states:
            V[state] = 0
            
        for sweep in range(self.sweeps):
            newV = {}    
            biggestChange = 0
            for state in states:
                expectedUs =[]
                for direction in directions:
                    transitionProbs = self.transitions(state, direction)
                    expectedU = self.expectedUtility(transitionProbs, V) # expected utility of each action from this cell
                    expectedUs.append(expectedU)
                newV[state] = rewards[state] + self.gamma * max(expectedUs) # Bellman update
                biggestChange = max(biggestChange, abs(newV[state] - V[state]))
            V = newV                    # next sweep uses these values
            if biggestChange < 0.01:    # converged, so stop early
                break
            
        return V
    
    
    def bfsFrom(self, start, maxDist, extraWalls=frozenset()):
        """Breadth first search from a start cell, through non-wall cells.
        Returns {cell: maze distance} for all cells within maxDist steps."""
        
        dist = {start: 0}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            d = dist[(x, y)]
            if d >= maxDist: # cutoff, don't expand further
                continue
            for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if nxt not in self.walls and nxt not in extraWalls and nxt not in dist:
                    dist[nxt] = d + 1
                    queue.append(nxt)
        return dist
                
    def ghostDistances(self, ghostStates):
        """List of {cell: distance}, one dictionary per dangerous ghost.
        Ghosts still scared for more than 4 moves are ignored."""
        
        allDists = []
        for i, ((gx, gy), timer) in enumerate(ghostStates):
            
            pos = (int(round(gx)), int(round(gy)))
            last = self.lastGhost.get(i)
            if last is not None and last != pos:
                if abs(last[0] - pos[0]) + abs(last[1] - pos[1]) == 1:
                    self.prevGhost[i] = last
                else:
                    self.prevGhost[i] = None
            self.lastGhost[i] = pos
            
            if timer > 4: # ghost safely scared, so ignore
                continue
            
            prev = self.prevGhost.get(i)
            blocked = {prev} if prev is not None else set()
            allDists.append(self.bfsFrom(pos, self.ghostRange, blocked))
        return allDists
                
                
    def ghostPenalty(self, d):
        """Penalty for a cell d steps from a ghost: ghostMaxReward is applied
        at d = 0 an dit fades linearly to 0 at ghostRange (and 0 beyond it too)."""
        
        if d is None or d >= self.ghostRange:
            return 0
        return self.ghostMaxReward * (1 - d / float(self.ghostRange))