# fov_detection

一个轻量的下视FOV检测节点：给定无人机位姿（odom）与目标小车位姿（odom），把目标点投影到下视相机平面，并判断是否在FOV内。

## 输入

## 输出
  - `point.x, point.y`：归一化像素坐标 $(u-c_x)/f_x,(v-c_y)/f_y$
  - `point.z`：相机坐标系深度（当前实现为 $x_{cam}$，即光轴方向距离）

## 参数
相机针孔内参：`width,height,fx,fy,cx,cy`。

外参（机体->相机）：`R_bc_roll/pitch/yaw`（弧度）与 `t_bc_x/y/z`（米）。

> 说明：当前代码默认相机坐标系为 `x forward, y left, z up`，与仓库中 `odom_visualization` 的FOV视锥定义一致。

 默认的 `fx` 和 `fy` 值分别为 `390.2439024390244` 和 `375.0`，与可视化FOV一致。
## 运行
仓库里提供了 `launch/down_fov_detector.launch`，可以直接启动：

```
roslaunch fov_detection down_fov_detector.launch
```

需要的话可改 remap/参数：

```
roslaunch fov_detection down_fov_detector.launch drone_odom_topic:=/drone0/odom target_odom_topic:=/target/odom
```
