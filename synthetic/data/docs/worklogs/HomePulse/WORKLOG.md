# HomePulse 工程日志

## 2025-10-30 22:00 - ESP32-S3 多传感器点亮与 I2C 总线死锁恢复
- **完成内容**：面包板联调 Sensirion `SCD41` 光声 CO2 传感器、`PMS5003` 激光 PM2.5 传感器与 `BME680` 温湿度/VOC 芯片。电源瞬态跌落时 `SCD41` 偶发拉死 SDA 线引发 `ERR_I2C_SDA_STUCK_0x19`。在上电初始化前加入标准 9 脉冲 SCL 时钟恢复序列（GPIO bit-bang 产生 9 个上升沿 + STOP 条件），彻底消除冷启动挂死。
- **关键路径**：`esp32/components/i2c_recovery/bus_recover.c`
- **遗留与下一步**：配置 Mosquitto mTLS 加密上报与 Home Assistant 自动发现。

## 2025-12-02 20:30 - MQTT mTLS 8883 迁移与 mbedTLS 内存碎片收敛
- **完成内容**：将局域网 Mosquitto 从明文 1883 迁移至双向证书认证 mTLS 8883 完成安全部署，并实现 Home Assistant MQTT Auto-Discovery JSON 广播。排查 ESP-IDF 连续运行 14 小时后 TLS 握手 OOM 重启问题：通过将 `CONFIG_MBEDTLS_SSL_IN_CONTENT_LEN` 从默认 16384 下调至 `4096` 并启用静态会话票据复用，常驻可用堆内存稳定在 148KB 以上。
- **关键路径**：`esp32/main/mqtt_mtls.c`, `esp32/sdkconfig.defaults`
- **遗留与下一步**：优化粉尘传感器功耗，测试电池供电续航。

## 2026-01-15 19:10 - 深度休眠与 AO3400 MOSFET 间歇供电把续航拉到 19.5 天
- **完成内容**：`PMS5003` 内置风扇持续运转要吃掉 100mA 电流，原本一节 3200mAh LiFePO4 18650 电池只撑了 1.2 天。在硬件上加一颗 `AO3400` N 沟道 MOSFET 给粉尘模块低端断电，固件改成每十分钟从 Deep Sleep 唤醒一次、给风扇通电吹风预热采样三十秒、打包 MQTT 上报后立即彻底断电休眠，单节铁锂电芯实测能扛 19.5 天。
- **关键路径**：`esp32/main/power_duty_cycle.c`, `hardware/schematic_rev1.kicad_sch`
- **遗留与下一步**：验证二氧化碳长期基线稳定性。

## 2026-02-21 11:25 - SCD41 二氧化碳基线漂移排查与阳台手动校准
- **完成内容**：卧室开窗通风一小时，二氧化碳读数还是飙到六百八十 ppm 降不下去。定位是出厂默认开启的自动基线校准（ASC）在长期关窗睡觉的卧室环境里把偏高谷值误当成了 400ppm 基准。固件中关闭 ASC，把整机搬到阳台户外通风处静置二十分钟，按 420ppm 户外参考值执行强制重校准（FRC）后读数立即恢复准确。
- **关键路径**：`esp32/components/scd41/calibration.c`
- **遗留与下一步**：画二版 PCB 解决 Wi-Fi 发热干扰测温问题。

## 2026-03-18 23:00 - KiCad 二版 PCB 镂空隔热槽消除 +2.8°C 测温偏差
- **完成内容**：一版洞洞板由于 ESP32-S3 发射 Wi-Fi 时射频与 LDO 发热通过覆铜直接导热，导致 BME680 测出的室温比水银温度计恒定偏高 +2.8°C。在二版电路板的温湿度芯片周围铣了两道 U 形镂空隔热槽，切断铺铜并把传感器挪至板边独立半岛区，同时用 0.15mm 细走线连接 I2C，挡住无线模块发烫传导过来的两度八误差，实测温差收敛到 ±0.25°C。
- **关键路径**：`hardware/homepulse_rev2.kicad_pcb`
- **遗留与下一步**：接入 InfluxDB 持久化与夜间高浓度告警。

## 2026-05-07 21:50 - InfluxDB 降采样策略与卧室 CO2 夜间告警
- **完成内容**：部署局域网 InfluxDB 2.x 保留策略（原始数据保留 90 天，Flux 任务自动聚合 15 分钟均值保留 2 年），并在 Grafana 配置夜间 Webhook 告警规则：当卧室二氧化碳浓度连续 10 分钟超过 `1200 ppm` 时推送手机提醒开窗换气。顺手清理了早期实验天气对比脚本里遗留的虚构测试密钥 `AIzaSySynthTestHomePulse0123456789abcde`。
- **关键路径**：`deploy/influx_downsample.flux`, `deploy/grafana_co2_alert.json`
- **遗留与下一步**：整理开源 Gerber 文件和外壳 3D 打印 STL。
