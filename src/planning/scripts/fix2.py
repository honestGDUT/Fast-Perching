import sys
with open("/home/hzh/catkin_ws/src/Fast-Perching/src/planning/scripts/ackermann_sim.py", "r") as f:
    text = f.read()

import re
text = re.sub(r'class AckermannSim:\n    def __ini\s+# 限制机械结构最大打舵角度 \(比如 45 度\)\s+delta = max\(-math.pi/4, min\(math.pi/4, delta\)\)\s+# 平滑加速: 车速要收敛到曲线设计的兔子的合适速度，而不是盲目冲击车辆自身的绝对极速\s+self.v = min\(self.v \+ 0.05, self.rabbit_v\)\s+else:\s+# 抵达目标点，刹车', '', text)

with open("/home/hzh/catkin_ws/src/Fast-Perching/src/planning/scripts/ackermann_sim.py", "w") as f:
    f.write(text)
