


- problem 1: Agent was continously back tracking and had no idea where to go next - created very inefficent searching even though it was able to find the object and drop off point eventually. 
Added context to where the agent has explored, not explored, what the search grid is
- Added in information about the unsearched areas which greatly increased the rate at which it converged and reduced bad move attempts almost completely but wanted to make the model have to search and not have heuristic information 

- originally had it such that the agent would need to search for both the drop area (green) and the object then implement the mission, the robot kept on trying to pick up the object if it found it first and since logically it is better the robot can pick up the object then continue to be more effiecent this was adapted