# AeroNav 工程日志

## 2025-10-18 22:40 - STM32H743 飞控 Bring-up 与 SPI DMA 缓存一致性修复
- **完成内容**：拉通 ICM-42688-P 陀螺仪 4kHz SPI DMA 环形采样，排查出偶发丢帧错误 `ERR_SPI_DMA_OVR_0x42`。根因是 STM32H7 的 Cortex-M7 D-Cache 与 DMA 外设直接写入 SRAM 之间缺乏一致性维护，读取到旧缓存行。将 RX/TX 缓冲区按 32 字节对齐并放入 Non-Cacheable MPU 区域，同时在传输完成中断里显式调用 `SCB_InvalidateDCache_by_Addr`，4kHz 采样丢包率降为 0。
- **关键路径**：`firmware/drivers/imu_icm42688.c`, `firmware/Core/Src/mpu_config.c`
- **遗留与下一步**：接入 DShot600 电调协议。

## 2025-11-12 03:15 - 电调 DShot600 标定惊魂与上电互锁保护
- **完成内容**：半夜三点还在调电调PWM占空比差点把桨叶和无刷电机烧冒烟。定位发现 `TIM1` 高级定时器在上电初始化未完成前，互补输出通道默认极性反转拉高了约 120ms，导致 4 号电调误判满油门信号。加装 10k 硬件下拉电阻，并在固件里增加了启动自检状态机与软件解锁互锁（需遥控器最低油门持续 1.5 秒才使能 PWM 输出）。
- **关键路径**：`firmware/drivers/esc_dshot.c`
- **遗留与下一步**：上测试架做串级 PID 姿态调参。

## 2025-12-05 19:20 - 串级 PID 姿态控制与 15 维 ESKF 融合
- **完成内容**：把原来的互补滤波替换为 15 维误差状态扩展卡尔曼滤波（ESKF），解决室内空调侧风导致的偏航缓慢漂移。滚转/俯仰串级 PID 调至 `Kp_roll=4.2, Ki_roll=0.18, Kd_roll=0.065`。关键踩坑：原本直接对陀螺仪微分求 D 项会把高频电噪放大，电机悬停两分钟就烫手，后来在滚转轴 PID 的微分项前端串联了 85Hz 二阶巴特沃斯低通滤波器，电机温升下降了 14°C 且阶跃超调压到 4% 以内。
- **关键路径**：`firmware/control/attitude_pid.c`, `firmware/estimator/eskf_15state.cpp`
- **遗留与下一步**：接入光流与激光测距模块做无 GPS 定点悬停。

## 2026-01-22 21:05 - PMW3901 光流与 VL53L1X 测距悬停融合
- **完成内容**：在实验室光滑大理石地面测试定点悬停时，地面缺少纹理导致光流失效（`FLOW_QUALITY_LOW < 35`），飞机水平位置持续漂移。改进方案：一是根据 `squal` 质量因子动态放大量测协方差矩阵 `R_flow`，低于阈值自动切入激光 ToF 定高 + 姿态阻尼降级模式；二是在机身底部加装 1W 暖白 LED 向下补光灯，反光瓷砖与暗光走廊的悬停漂移半径收敛到 ±12cm。
- **关键路径**：`firmware/estimator/optical_flow_fusion.cpp`
- **遗留与下一步**：解决锂电池中后段压降导致的定高掉高问题。

## 2026-03-04 17:50 - 3S 锂电池电压前馈补偿与续航提升
- **完成内容**：3S 2200mAh LiPo 电池在悬停到第 8 分钟后，单节电压跌破 3.7V（总压 11.1V 以下），固定油门映射下推力明显衰减导致定高环积分饱和。引入低通滤波后的实时 ADC 电压采样与推力前馈补偿系数 `vbat_comp = clamp(12.6 / vbat_filtered, 1.0, 1.24)`，直接线性补偿电池压降，室内稳定悬停续航从 8.5 分钟提升到 12.2 分钟。
- **关键路径**：`firmware/control/thrust_mixer.c`
- **遗留与下一步**：补齐 ESP-NOW 轻量化数传与自动日志回放。

## 2026-04-19 20:10 - ESP-NOW MAVLink 轻量化遥测与测试密钥清理
- **完成内容**：完成 ESP-NOW 双向 MAVLink 遥测链路（50Hz 姿态回传，端到端延迟 6.4ms）和 Python 离线飞行日志回放脚本。代码审查时发现早期 `scripts/telemetry_upload.py` 硬编码过一个测试用 API Key（`sk-aeronav-test9876543210abcdef123456`），已立刻吊销并改为从本地 `.env` 环境变量读取，同时加入 pre-commit 密钥扫描钩子。
- **关键路径**：`tools/mavlink_bridge.py`, `tools/flight_replay.py`
- **遗留与下一步**：准备开源发布与演示视频录制。
