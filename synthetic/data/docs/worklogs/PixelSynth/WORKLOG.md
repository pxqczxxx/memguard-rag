# PixelSynth 工程日志

## 2025-11-19 21:40 - WebGPU Vite 脚手架与 WGSL Uniform 16 字节对齐修复
- **完成内容**：基于 TypeScript + Vite 搭建 WebGPU 实时着色器游乐场并打通 WGSL 热重载。在 Chrome Dawn 后端触发校验报错 `ERR_WGSL_UNIFORM_ALIGN_16`：uniform 结构体里的 `vec3<f32>` 紧跟 `f32` 导致宿主侧 `Float32Array` 打包偏移与 WGSL std140 16 字节对齐规则不一致。统一改为显式 `vec4<f32>` 填充并补充字节偏移单元测试，跨平台校验全绿。
- **关键路径**：`src/gpu/uniform_layout.ts`, `shaders/common_uniforms.wgsl`
- **遗留与下一步**：实现 3D SDF 光线步进演示场景。

## 2025-12-20 23:25 - 3D SDF 光线步进与核显 1440p 稳 120 FPS 优化
- **完成内容**：写出支持平滑并集（`smin`）、软阴影步进和环境光遮蔽（AO）的 3D Signed Distance Field 光线步进着色器。为了让集成核显在 1440p 分辨率下稳住 120 FPS，做了三项关键优化：将最大步进上限压到 96 步、按射线距离采用自适应命中容差（`adaptive epsilon = 0.001 * t`）减少远景空转、并给复合几何体套上快速球形包围盒跳过无效求值。
- **关键路径**：`shaders/sdf_raymarch.wgsl`
- **遗留与下一步**：补充 Compute Shader 反应扩散仿真。

## 2026-02-04 20:15 - Gray-Scott Reaction-Diffusion Compute Shader
- **完成内容**：Implemented a 2D Gray-Scott reaction-diffusion simulation in WebGPU compute shaders (`@workgroup_size(16, 16)`) using ping-pong `rgba16float` storage textures (`tex_in` -> `tex_out`) with a 9-point Laplacian stencil. Fixed toroidal edge seam artifacts by replacing signed modulo wrapping with unsigned bitmask indexing `(coord + dim) & (dim - 1u)` on power-of-two grids (512x512 / 1024x1024).
- **关键路径**：`shaders/gray_scott_compute.wgsl`, `src/passes/reaction_diffusion.ts`
- **遗留与下一步**：接入 WebAudio 频谱实现音乐可视化联动。

## 2026-03-11 22:30 - WebAudio FFT 频谱驱动与低频平滑滤波
- **完成内容**：将浏览器 `AnalyserNode` 的 256-bin FFT 频谱每帧上传到 GPU Storage Buffer 驱动着色器形变。最初低音鼓点直接映射光照强度导致画面剧烈频闪，后来给音频低频能量加了一层指数滑动平均滤波（`EMA alpha=0.15`），不然画面跟着鼓点一闪一闪晃得人头晕，平滑后视觉节奏丝滑很多。
- **关键路径**：`src/audio/fft_bridge.ts`, `shaders/audio_reactive.wgsl`
- **遗留与下一步**：实现离线确定性视频帧导出。

## 2026-04-08 18:45 - Deterministic Fixed-Timestep Exporter & PCG PRNG
- **完成内容**：Built an offline WebM/PNG sequence exporter via `OffscreenCanvas` and `MediaRecorder` running in fixed-timestep mode (`dt = 1.0 / 60.0` instead of wall-clock `requestAnimationFrame` delta) paired with a stateless WGSL `pcg_hash(seed, frame_index)` PRNG. Guarantees frame-exact deterministic animation export with zero frame-drop jitter even on heavy raymarching passes.
- **关键路径**：`src/export/deterministic_recorder.ts`, `shaders/prng_pcg.wgsl`
- **遗留与下一步**：和苏晴联调节点式参数面板和 URL 预设分享。

## 2026-05-14 20:50 - 节点参数面板联调与压缩 URL 预设分享
- **完成内容**：按苏晴设计的深海石板灰配色与等宽数值滑块落地参数检查器 UI，支持把整套着色器参数与 WGSL 片段用 Deflate + Base64URL 编码进链接哈希直接分享给朋友秒开复现。
- **关键路径**：`src/ui/inspector_panel.tsx`, `src/share/url_preset.ts`
- **遗留与下一步**：准备线上静态演示页和一键容器化部署方案。
