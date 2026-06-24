Optimizes the control strategy of a stochasstic shortest path problem setup.
It first evaluates all transition probabilities expoliting independencies between some state variables,
then calls a solver to get an optimal policy. It uses value iteration for quick movements in the policy space, 
if it evaluates the current policy is "stalled", so the same up to a degree between enough iterations, it calls a 
policy iteration step to get to the true costs of such policy. These steps become faster once the policy stalls than
waiting for value iteration to converge to them. So it keeps jumping around between PI and VI until convergence.
