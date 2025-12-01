import numpy
import itertools
from Const import Const

state_space = []
M = Const.M

# Define fixed ranges
range_y = range(Const.Y)
range_v = range(-Const.V_max, Const.V_max + 1)
range_d1 = range(Const.X)
range_d_rest = [0, *range(Const.D_min, Const.X - 1)]
range_h = Const.S_h

for y in range_y:
    for v in range_v:
        for d1 in range_d1:
            for d_rest in itertools.product(range_d_rest, repeat=M-1):
                for h_combo in itertools.product(range_h, repeat=M):
                    
                    # Combine all into one tuple
                    state = (y, v, d1, *d_rest, *h_combo)

                    if Const.is_valid_state(state):
                        state_space.append(state)