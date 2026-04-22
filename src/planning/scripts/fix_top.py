import sys
path = "/home/hzh/catkin_ws/src/Fast-Perching/src/planning/scripts/ackermann_sim.py"
with open(path, "r") as f:
    lines = f.readlines()
lines.insert(6, "class AckermannSim:\n")
lines.insert(7, "    def __init__(self):\n")
with open(path, "w") as f:
    f.writelines(lines)
