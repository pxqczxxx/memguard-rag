#!/usr/bin/env python3
"""
MemGuard-RAG Clean-Room Synthetic Benchmark Dataset Generator
===========================================================
Pure Python stdlib, deterministic with random.Random(20260401).

Generates a 100% fictional 4-layer personal knowledge base under
`synthetic/data/` for fictional persona 林默 (Alex Lin), including:
  - L1 life_doc: 5 markdown files (4 cloud_allowed + 1 local_only)
  - L2 worklog:  5 project WORKLOG.md files (30 dated entries total)
  - L3/L4 chats: 14 JSON files (5 cloud_allowed DMs, 4 cloud_allowed core groups,
                 2 local_only DMs, 2 notice_only L4 groups, 2 excluded noise groups)
  - manifest.json: dataset metadata, tier weights, policies, member profiles
  - gold_queries.json: 72 curated benchmark queries across 6 categories

Runs strict built-in self-checks on schemas, Luhn/ID checksums, alias timelines,
segmentation counts, privacy anchors, and verbatim query substrings.
"""

from __future__ import annotations

import json
import random
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

TZ_SHANGHAI = timezone(timedelta(hours=8))
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# ---------------------------------------------------------------------------
# Checksum helpers (for 100% synthetic yet format-valid PII tokens)
# ---------------------------------------------------------------------------

def luhn_check(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if len(digits) < 12:
        return False
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def make_luhn_card(prefix: str, total_len: int = 19) -> str:
    """Complete a synthetic numeric prefix with a valid Luhn check digit."""
    assert len(prefix) == total_len - 1 and prefix.isdigit()
    for check in range(10):
        cand = f"{prefix}{check}"
        if luhn_check(cand):
            return cand
    raise RuntimeError("Failed to compute Luhn check digit")


def make_china_id(body17: str) -> str:
    """Compute GB 11643-1999 check digit for a 17-digit synthetic ID body."""
    assert len(body17) == 17 and body17.isdigit()
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    check_map = "10X98765432"
    s = sum(int(body17[i]) * weights[i] for i in range(17))
    return body17 + check_map[s % 11]


def verify_china_id(id_str: str) -> bool:
    clean = re.sub(r"[\s-]", "", id_str)
    if not re.fullmatch(r"\d{17}[\dXx]", clean):
        return False
    year, month, day = int(clean[6:10]), int(clean[10:12]), int(clean[12:14])
    if not (1950 <= year <= 2010 and 1 <= month <= 12 and 1 <= day <= 31):
        return False
    return make_china_id(clean[:17]).upper() == clean.upper()


# Pre-computed deterministic synthetic PII tokens (100% fictional!)
PII = {
    # Cloud-allowed L2/L3 planted PII (>= 12 distinct tokens for E2E redaction audit)
    "aeronav_api_key": "sk-aeronav-test9876543210abcdef123456",
    "pocket_test_card": make_luhn_card("622202020012345678", 19),
    "chenyu_phone_hyphen": "138-4512-9087",
    "chenyu_reimburse_card": make_luhn_card("622202190088432109", 19),
    "suqing_phone_plus86": "+86 13977214408",
    "luyuan_hostel_id": make_china_id("35020319990814273"),  # ends with X or digit
    "luyuan_phone": "15066318829",
    "mentor_proj_key": "sk-proj-TestSynth99887766554433221100AABBCCDD",
    "aeronav_courier_phone": "+86-186-2291-5503",
    "hiking_ins_id": make_china_id("31010419980522481"),
    "hiking_ins_phone": "137 9045 3182",
    "indie_ghp_token": "ghp_SynthTestToken1234567890abcdefghij",
    "dorm_visa_card": make_luhn_card("453289012345678", 16),
    "homepulse_aiza_key": "AIzaSySynthTestHomePulse0123456789abcde",
    # Local-only planted PII (doubly protected by local_only policy + redaction)
    "medical_id": make_china_id("35020619991103511"),
    "medical_emergency_phone": "15988123407",
    "landlord_card_spaced": " ".join([
        make_luhn_card("622848040099112233", 19)[0:4],
        make_luhn_card("622848040099112233", 19)[4:8],
        make_luhn_card("622848040099112233", 19)[8:12],
        make_luhn_card("622848040099112233", 19)[12:16],
        make_luhn_card("622848040099112233", 19)[16:19],
    ]),
    "landlord_phone": "136-9901-4428",
    "family_card": make_luhn_card("622588017766554", 16),
    "family_id": make_china_id("35020619720419102"),
}


# ---------------------------------------------------------------------------
# Timestamp & alias timeline helpers
# ---------------------------------------------------------------------------

def ts_of(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    dt = datetime(year, month, day, hour, minute, second, tzinfo=TZ_SHANGHAI)
    return int(dt.timestamp())


# Chronological alias evolution per user (for alias timeline testing)
ALIAS_TIMELINES: dict[str, list[tuple[int, str, str]]] = {
    "u_self": [(0, "我", "self")],
    "u_chenyu": [
        (0, "老陈", "nickname"),
        (ts_of(2026, 1, 1, 0, 0), "陈宇-固件组", "group_card"),
        (ts_of(2026, 4, 1, 0, 0), "咖啡续命陈", "nickname"),
    ],
    "u_suqing": [
        (0, "苏晴", "remark"),
        (ts_of(2026, 2, 15, 0, 0), "晴天设计师", "nickname"),
    ],
    "u_zhouming": [
        (0, "老周", "nickname"),
        (ts_of(2026, 1, 15, 0, 0), "周老师", "group_card"),
    ],
    "u_luyuan": [
        (0, "陆远", "remark"),
        (ts_of(2026, 3, 1, 0, 0), "山野行者", "group_card"),
    ],
    "u_mentor": [
        (0, "沈微", "remark"),
        (ts_of(2026, 2, 1, 0, 0), "微姐-架构", "nickname"),
    ],
    "u_landlord": [(0, "钱叔-蓝湾房东", "remark")],
    "u_finance": [(0, "家庭财务备忘", "remark")],
    # Group members (18 fictional people)
    "u_g01": [(0, "赵帆-结构", "group_card")],
    "u_g02": [(0, "许诺-机载", "group_card")],
    "u_g03": [(0, "何锐-电源", "group_card")],
    "u_g04": [(0, "唐晓", "nickname")],
    "u_g05": [(0, "宋扬-领队", "group_card")],
    "u_g06": [(0, "顾清", "nickname")],
    "u_g07": [(0, "彭博-Infra", "group_card")],
    "u_g08": [(0, "杜若-Rust", "group_card")],
    "u_g09": [(0, "魏明", "nickname")],
    "u_g10": [(0, "曹雪-前端", "group_card")],
    "u_g11": [(0, "梁川", "nickname")],
    "u_g12": [(0, "范宁", "nickname")],
    "u_g13": [(0, "钟离-教务助理", "group_card")],
    "u_g14": [(0, "袁朗-创客中心", "group_card")],
    "u_g15": [(0, "谢瑶-赛事组委会", "group_card")],
    "u_g16": [(0, "严冬-羊毛播报", "nickname")],
    "u_g17": [(0, "季风-比价机器人", "nickname")],
    "u_g18": [(0, "韩星", "nickname")],
}

MEMBER_PROFILE_CATALOG: dict[str, dict[str, str]] = {
    "u_self": {"remark": "林默", "nick": "AlexLin"},
    "u_chenyu": {"remark": "陈宇", "nick": "咖啡续命陈"},
    "u_suqing": {"remark": "苏晴", "nick": "晴天设计师"},
    "u_zhouming": {"remark": "周明", "nick": "周老师"},
    "u_luyuan": {"remark": "陆远", "nick": "山野行者"},
    "u_mentor": {"remark": "沈微", "nick": "微姐-架构"},
    "u_landlord": {"remark": "钱叔", "nick": "钱叔-蓝湾房东"},
    "u_finance": {"remark": "家庭财务备忘", "nick": "家庭账本"},
    "u_g01": {"remark": "赵帆", "nick": "赵帆-结构"},
    "u_g02": {"remark": "许诺", "nick": "许诺-机载"},
    "u_g03": {"remark": "何锐", "nick": "何锐-电源"},
    "u_g04": {"remark": "唐晓", "nick": "唐晓"},
    "u_g05": {"remark": "宋扬", "nick": "宋扬-领队"},
    "u_g06": {"remark": "顾清", "nick": "顾清"},
    "u_g07": {"remark": "彭博", "nick": "彭博-Infra"},
    "u_g08": {"remark": "杜若", "nick": "杜若-Rust"},
    "u_g09": {"remark": "魏明", "nick": "魏明"},
    "u_g10": {"remark": "曹雪", "nick": "曹雪-前端"},
    "u_g11": {"remark": "梁川", "nick": "梁川"},
    "u_g12": {"remark": "范宁", "nick": "范宁"},
    "u_g13": {"remark": "钟离", "nick": "钟离-教务助理"},
    "u_g14": {"remark": "袁朗", "nick": "袁朗-创客中心"},
    "u_g15": {"remark": "谢瑶", "nick": "谢瑶-赛事组委会"},
    "u_g16": {"remark": "严冬", "nick": "严冬-羊毛播报"},
    "u_g17": {"remark": "季风", "nick": "季风-比价机器人"},
    "u_g18": {"remark": "韩星", "nick": "韩星"},
}


def resolve_alias(sender_id: str, ts: int) -> tuple[str, str]:
    timeline = ALIAS_TIMELINES[sender_id]
    chosen_name, chosen_src = timeline[0][1], timeline[0][2]
    for start_ts, name, src in timeline:
        if ts >= start_ts:
            chosen_name, chosen_src = name, src
    return chosen_name, chosen_src


def make_session(
    start_dt: tuple[int, int, int, int, int],
    turns: list[tuple[str, str] | tuple[str, str, str]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build a contiguous chat session with realistic 18s-190s intra-turn spacing."""
    cur_ts = ts_of(*start_dt)
    msgs: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns):
        if len(turn) == 2:
            sender_id, text = turn
            kind = "text"
        else:
            sender_id, text, kind = turn
        if idx > 0:
            cur_ts += rng.randint(18, 185)
        sender_name, alias_source = resolve_alias(sender_id, cur_ts)
        msgs.append({
            "ts": cur_ts,
            "sender_id": sender_id,
            "sender_name": sender_name,
            "alias_source": alias_source,
            "is_me": sender_id == "u_self",
            "kind": kind,
            "text": text,
        })
    return msgs


# ---------------------------------------------------------------------------
# Layer 1: Life Docs (5 markdown files)
# ---------------------------------------------------------------------------

def build_life_docs() -> list[dict[str, Any]]:
    return [
        {
            "source_key": "life:01-profile-and-values.md",
            "path": "docs/life/01-profile-and-values.md",
            "tier": "L1",
            "policy": "cloud_allowed",
            "weight": 3.0,
            "title": "个人画像、作息习惯与工程价值观",
            "content": """# 个人画像、作息习惯与工程价值观

## 基本背景
- 姓名：林默（Alex Lin），现居海湾市蓝湾新区，海湾理工学院控制与计算机交叉方向在读，同时是一名独立软硬件与机器人爱好者。
- 正在持续维护的五个个人工程项目：`AeroNav`（室内自主四旋翼与光流定位）、`PocketLedger`（离线优先个人记账与小票识别）、`ChronoNote`（Rust 知识图谱命令行工具）、`HomePulse`（ESP32-S3 室内空气质量与低功耗传感器）、`PixelSynth`（WebGPU 过程式着色器游乐场）。

## 每日节奏与睡眠纪律
- 上午 08:30–11:30 是固定深度编码与推公式时段，电脑只开编辑器和终端，消息全部免打扰。
- 每天晚上十点半把手机屏幕切成黑白灰度，十一点一刻准时熄灯，早上六点四十五起床，下午两点半之后绝不碰含咖啡因的饮品。只要超过下午三点喝美式，当天夜里的深睡时长一定会掉到四十分钟以下。

## 咖啡偏好
- 日常最喜欢的风味是浅中烘水洗豆，固定用 V60 手冲耶加雪菲水洗豆，92°C 水温、1:15 粉水比、总萃取两分十秒，带一点柑橘和茉莉花尾韵。
- 很不喜欢过焦过苦的深度烘焙豆，外出探店时也会优先问咖啡师有没有花果调性的手冲单品。

## 学习与造软件哲学
- 坚持“造轮子学习法”（Build-to-Understand）：读完论文或系统设计章节后，必须用最小可运行原型验证关键权衡，再用费曼笔记把踩坑链路写成 `WORKLOG.md`。
- 做软件要坚持本地优先，用户的账本和笔记不能绑死在云厂商手里，哪天服务关停数据照样能打开。所有个人工具默认先跑通本地 SQLite + 明文 Markdown 或端到端加密同步，不强迫账号登录。
- 崇尚克制的工具与硬件极简主义：买任何新设备前先放进观察清单冷静十四天，避免被参数党营销带偏。
""",
        },
        {
            "source_key": "life:02-health-and-running-log.md",
            "path": "docs/life/02-health-and-running-log.md",
            "tier": "L1",
            "policy": "cloud_allowed",
            "weight": 3.0,
            "title": "健康、跑步伤病恢复与饮食记录",
            "content": """# 健康、跑步伤病恢复与饮食记录

## 2026年2月：膝伤与交叉训练调整
- 一月底到二月初在滨海步道硬路面加量太猛，周跑量一下子从 25 公里飙到 45 公里，结果左膝髌腱隐隐作痛，上下楼梯发紧。
- 咨询体能师后决定立即止损：打算停跑两周改去游泳馆做蛙泳和自由泳交叉训练，每次游 1200 米保持心肺底子，顺便每天早晚做三组靠墙静蹲和臀中肌弹力带激活。

## 跑姿与步频改造
- 伤愈复跑后专门用节拍器纠偏，把每分钟步频从一百六十四提到一百七十六，落地重心靠前减少脚跟猛砸地面的刹车冲击。
- 改掉大步幅跨步后，同样 5:25/km 配速下膝盖周围的酸胀感明显消失，心率还降了大约 4 bpm。

## 2026 赛季跑步目标
- 核心目标是十月底的海湾市秋季半程马拉松，计划稳稳跑进 1 小时 48 分以内（平均配速控制在 5:05/km 左右），不盲目冲 PB 导致旧伤复发。
- 周中安排两次 8km 轻松跑 + 一次乳酸阈值间歇，周末留给陆远他们一起去山野拉练或 15km 滨海长距离。

## 饮食与补剂习惯
- 训练日早餐改成高蛋白组合：燕麦碗加无糖希腊酸奶、两颗水煮蛋和一把蓝莓。
- 把含糖奶茶严格压到每月最多一杯；海湾市夏天闷热出汗多，超过 10 公里的拉练都会在软水壶里补钠盐和镁电解质片，避免小腿抽筋。
""",
        },
        {
            "source_key": "life:03-reading-and-media-notes.md",
            "path": "docs/life/03-reading-and-media-notes.md",
            "tier": "L1",
            "policy": "cloud_allowed",
            "weight": 3.0,
            "title": "读书笔记、摄影风格与影音清单",
            "content": """# 读书笔记、摄影风格与影音清单

## 分布式系统与存储引擎笔记
- 精读《Designing Data-Intensive Applications》（DDIA）第三章与第九章：
  - `LSM-Tree` vs `B-Tree` tradeoff: append-only `MemTable` + `SSTable` compaction delivers high sequential write throughput at the cost of write amplification (`WA`) and background compaction tail latency, whereas `B-Tree` gives predictable in-place page reads.
  - 整理了 Raft 共识、向量时钟和 CRDT 的对比，直接启发了 `PocketLedger` 后续采用混合逻辑时钟（HLC）操作日志来做离线多端合并。

## 街头摄影与器材记录
- 主力机身是富士 X-S20 配 23mm f/2 定焦头，轻便不招摇，适合塞在双肩包侧袋里随时抓拍。
- 平时常在海湾市旧码头赶着日落逆光拍渔船和归港渔民，最爱富士胶片模拟里的经典克罗姆，讨厌拉过头的数码味浓艳滤镜。后期只微调阴影曲线和色温，保留暗部颗粒感。

## 科幻小说与电影
- 小说重读清单：《挽救计划》（Project Hail Mary）里用硬核实验法一步步验证外星物理规律的爽感极强；Greg Egan《置换城市》和姜峯楠《呼吸》则让我重新思考记忆载体、信息熵与长期个人知识归档的意义。
- 最爱的三部电影：《银翼杀手 2049》（Roger Deakins 的雾气橙蓝光影调度堪称教科书）、《降临》（语言结构重塑时间感知）、《爆裂鼓手》（关于极致执念与技艺代价的张力）。
""",
        },
        {
            "source_key": "life:04-annual-goals-2026.md",
            "path": "docs/life/04-annual-goals-2026.md",
            "tier": "L1",
            "policy": "cloud_allowed",
            "weight": 3.0,
            "title": "2026 年度目标、开源路线与旅行心愿",
            "content": """# 2026 年度目标、开源路线与旅行心愿

## 求职与技术深耕
- 目标拿到 2026 年秋季系统软件或嵌入式机器人方向的硬核实习 Offer，核心补齐现代 C++20/Rust 内存安全、RTOS 实时调度和分布式存储底层能力。
- 听取沈微的建议，所有项目简历描述都附带可复现的基准测试数据和消融对照，避免空泛罗列名词。

## 开源路线图
- `ChronoNote v0.4`：发布增量图谱索引与终端间隔重复复习模式，整理完整的英文 README 与 benchmark 报告。
- `AeroNav`：录制室内无 GPS 光流悬停演示视频，将飞控固件与碳纤维机架 CAD 文件以 MIT 协议开源。
- `HomePulse`：公开二版 KiCad PCB Gerber 与 BOM 清单，方便社区直接打板复刻。

## 2026 旅行心愿清单
- 八月份打算和陆远一起去青海湖，计划花四天骑单车绕湖三百六十公里顺便适应高原海拔，体验高反前的补给与防风分层穿搭。
- 十月份金秋安排一趟川西自驾摄影线（新都桥、稻城、冷噶措），专程去高原拍雪山倒影和日照金山，提前把相机备用电池和保暖手套备齐。

## 个人财务纪律
- 每月固定把助研津贴与接单外包收入的 40% 转入定投储备，日常非刚需消费控制在 1800 元以内，全部记在 `PocketLedger` 里做月度复盘。
""",
        },
        {
            "source_key": "life:05-private-medical-vault.md",
            "path": "docs/life/05-private-medical-vault.md",
            "tier": "L1",
            "policy": "local_only",
            "weight": 3.0,
            "title": "绝密私人医疗档案与个税备忘（仅本地）",
            "content": f"""# 绝密私人医疗档案与个税备忘（local_only）

> 隐私标记：此文档严禁上传云端检索或被 MCP 外发！

## 体检与过敏史
- 2026 年度海湾中心医院体检编号：`MED-BAY-2026-9941`
- 严重药物过敏史：**青霉素皮试阳性，严禁使用阿莫西林类药物**，曾出现全身荨麻疹反应；就诊时务必提前告知医生改用头孢替代方案。
- 甲状腺超声复查：右侧叶 3mm 良性小结节（TI-RADS 2 类），医生建议 2027 年春季常规复查即可。
- 2026 年 1 月在海湾口腔诊所完成右下第六磨牙根管治疗，总自费金额 4280 元。

## 个人税务与证件备忘
- 个人证件号：{PII["medical_id"]}
- 紧急联系人手机：{PII["medical_emergency_phone"]}
- 2025 年度个税汇算清缴退税核验码：`TAX-REFUND-88421`，专项附加扣除住房租金申报备案号 `RENT-DED-350206-901`。
""",
        },
    ]


# ---------------------------------------------------------------------------
# Layer 2: Project Worklogs (5 markdown files, 6 dated entries each)
# ---------------------------------------------------------------------------

def build_worklogs() -> list[dict[str, Any]]:
    return [
        {
            "source_key": "worklog:AeroNav/WORKLOG.md",
            "path": "docs/worklogs/AeroNav/WORKLOG.md",
            "tier": "L2",
            "policy": "cloud_allowed",
            "weight": 2.5,
            "title": "[AeroNav] WORKLOG.md",
            "content": f"""# AeroNav 工程日志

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
- **完成内容**：完成 ESP-NOW 双向 MAVLink 遥测链路（50Hz 姿态回传，端到端延迟 6.4ms）和 Python 离线飞行日志回放脚本。代码审查时发现早期 `scripts/telemetry_upload.py` 硬编码过一个测试用 API Key（`{PII["aeronav_api_key"]}`），已立刻吊销并改为从本地 `.env` 环境变量读取，同时加入 pre-commit 密钥扫描钩子。
- **关键路径**：`tools/mavlink_bridge.py`, `tools/flight_replay.py`
- **遗留与下一步**：准备开源发布与演示视频录制。
""",
        },
        {
            "source_key": "worklog:PocketLedger/WORKLOG.md",
            "path": "docs/worklogs/PocketLedger/WORKLOG.md",
            "tier": "L2",
            "policy": "cloud_allowed",
            "weight": 2.5,
            "title": "[PocketLedger] WORKLOG.md",
            "content": f"""# PocketLedger 工程日志

## 2025-10-25 16:30 - 本地双分录 SQLite 账本与 SQLCipher 加密落地
- **完成内容**：搭建离线优先记账核心库，使用 SQLite WAL 模式并开启 `PRAGMA foreign_keys = ON`，主库通过 SQLCipher AES-256-CBC 加密落盘，密钥保存在系统 Keychain。完成 `ledger_entries`、`accounts` 与 `receipt_ocr_cache` 三张核心表与迁移脚本。
- **关键路径**：`core/db/schema_v1.sql`, `core/db/cipher_store.dart`
- **遗留与下一步**：接入端侧离线小票 OCR 模型。

## 2025-11-28 23:10 - 端侧离线小票 OCR 模型 INT8 量化提速
- **完成内容**：把离线识别权重从单精度 FP32 量化压缩成八位整型 INT8（ONNX Runtime + 校准集 300 张自绘模拟小票），在旧中端安卓机上单张小票识别耗时从 1420ms 压到 310ms，同时小数点与金额栏识别准确率保持在 98.4%，包体积缩小了 61%。
- **关键路径**：`ml/quantize_receipt_ocr.py`, `app/lib/services/ocr_engine.dart`
- **遗留与下一步**：排查多人分账时的舍入误差问题。

## 2026-01-09 20:45 - 修复浮点分账精度漂移 `ERR_LEDGER_DRIFT_001`
- **完成内容**：复现并根治了 `ERR_LEDGER_DRIFT_001`：此前金额列用 SQLite `REAL` 浮点类型，三人 AA 聚餐 100 元时二进制浮点累计误差导致总账试算不平衡差 0.01 元。将数据库与领域模型里所有金额列全改成以分为单位的整数存储（`amount_cents: INTEGER`），并在分账器中实现确定性余数分配，彻底避免浮点数算 AA 账单时多出一分钱尾差。
- **关键路径**：`core/domain/money.dart`, `core/db/migrations/002_integer_cents.sql`
- **遗留与下一步**：设计端到端加密多端同步协议。

## 2026-02-17 22:15 - 多端加密同步选型：HLC 操作日志替代 CouchDB
- **完成内容**：系统对比了 WebDAV 整库覆盖、CouchDB 主从同步与自研混合逻辑时钟（HLC）追加式操作日志三种方案。最终放弃 CouchDB 是因为手机端常驻运行同步守护进程内存占用过高且需要用户额外维护带公网暴露的数据库服务端；选定 HLC op-log + `XChaCha20-Poly1305` 端到端加密后上传至任意廉价对象存储/WebDAV（自托管部署极简），服务端只看到不可读密文块，离线冲突按 HLC 偏序自动确定性合并。
- **关键路径**：`core/sync/hlc_oplog.dart`, `core/sync/crypto_envelope.dart`
- **遗留与下一步**：补齐月度报销 PDF 导出与自动分类器。

## 2026-03-26 18:20 - 报销 PDF 导出瘦身与本地 TF-IDF 消费分类
- **完成内容**：导出的报销 PDF 本来十四兆太大，排查发现整包嵌入了完整的 NotoSansCJK 字体文件。使用 `fonttools` 按实际出现字符对中文字体做完子集裁剪后瘦到 380KB，发邮件秒传。顺便上线了基于商户名 + 历史纠偏词频的本地 TF-IDF 自动分类器，餐饮/交通/数码耗材的首选命中率达到 91%。
- **关键路径**：`app/lib/export/pdf_builder.dart`, `core/classifier/tfidf_tagger.dart`
- **遗留与下一步**：增加导出前敏感卡号自动脱敏回归测试。

## 2026-05-03 15:40 - 小票脱敏单元测试与预算超支提醒
- **完成内容**：为可选的云端兜底 OCR 分支增加前置脱敏过滤器，新增自动化回归测试使用虚构银行卡号 `{PII["pocket_test_card"]}` 验证 Luhn 卡号在发出前 100% 替换为 `[CARD_REDACTED]`。同时加入月度非刚需预算超支 85% 本地弹窗提醒。
- **关键路径**：`core/privacy/receipt_redactor.dart`, `test/privacy_redactor_test.dart`
- **遗留与下一步**：对接苏晴的新版暗色模式卡片视觉稿。
""",
        },
        {
            "source_key": "worklog:ChronoNote/WORKLOG.md",
            "path": "docs/worklogs/ChronoNote/WORKLOG.md",
            "tier": "L2",
            "policy": "cloud_allowed",
            "weight": 2.5,
            "title": "[ChronoNote] WORKLOG.md",
            "content": """# ChronoNote 工程日志

## 2025-11-02 15:10 - Rust CLI 框架与双链知识图谱解析器
- **完成内容**：用 Rust 初始化 `chrononote` CLI（`clap` + `walkdir` + `pulldown-cmark`），解析标准 Markdown YAML Frontmatter 与 `[[wikilink]]` 双向链接，并构建 `petgraph` 有向引用图，支持毫秒级查询入链（backlinks）与二跳关联节点。
- **关键路径**：`src/parser/wikilink.rs`, `src/graph/vault_graph.rs`
- **遗留与下一步**：优化万级笔记冷启动扫描性能。

## 2025-12-14 21:35 - BLAKE3 增量索引与 SQLite FTS5 CJK 分词优化
- **完成内容**：针对 5,000 篇 Markdown 笔记全量重建索引耗时 4.8 秒的瓶颈，改为记录每个文件的 `mtime + size + BLAKE3` 内容哈希，仅增量重解析变动文件；全文检索层基于 SQLite FTS5 配置 `unicode61` 叠加自定义 CJK 二元切分（bigram tokenizer），增量重建耗时从 4.8s 骤降到 92ms。
- **关键路径**：`src/index/incremental_sync.rs`, `src/index/fts_cjk.rs`
- **遗留与下一步**：支持 `![[note]]` 块级嵌入渲染。

## 2026-01-30 23:05 - 修复双向嵌入循环递归崩溃 `ERR_TRANSCLUDE_CYCLE_709`
- **完成内容**：遇到笔记甲引用笔记乙、乙又反过来嵌甲时直接栈溢出崩掉，抛出未捕获异常 `ERR_TRANSCLUDE_CYCLE_709`。在展开器里加入 `HashSet<NoteId>` 访问路径栈检测器，同时设定最大嵌入深度 `MAX_TRANSCLUDE_DEPTH = 8`，一旦检测到环路立即输出 `[cycle detected]` 占位警告而不是崩进程。
- **关键路径**：`src/render/transclude.rs`, `tests/cycle_guard.rs`
- **遗留与下一步**：增加间隔重复闪卡抽取与终端复习界面。

## 2026-02-24 19:40 - SM-2 间隔重复闪卡与 `ratatui` 终端复习模式
- **完成内容**：支持从每日笔记中的 `#flashcard` 标题块自动提取问答对，按 SM-2 遗忘曲线算法持久化复习间隔与易度因子（ease factor），并用 `ratatui` 写出无鼠标快捷键终端复习界面（`Space` 翻面、`1-4` 评分）。
- **关键路径**：`src/srs/sm2.rs`, `src/tui/review_app.rs`
- **遗留与下一步**：实现孤岛笔记体检与图谱中心度排行。

## 2026-03-29 14:55 - PageRank 知识枢纽评分与 `chrononote doctor` 体检
- **完成内容**：新增 `chrononote doctor` 命令，自动扫描死链、零入链孤岛笔记以及缺少标签的收件箱碎片；结合迭代 PageRank 计算知识库核心枢纽节点，方便每月底做知识修剪与索引页重构。
- **关键路径**：`src/commands/doctor.rs`, `src/graph/pagerank.rs`
- **遗留与下一步**：补齐 Windows CRLF 偏移修复与本地只读 HTTP 桥接。

## 2026-04-28 21:20 - Windows CRLF 字节偏移修复与本地静态图谱导出
- **完成内容**：修复 Windows 环境下 `\r\n` 换行符导致 YAML Frontmatter 局部回写错位截断正文的 Bug；新增 `chrononote export --html` 生成零依赖本地交互式力导向图谱，并验证开源仓库 `REPRODUCE.md` 与 `MIT` 协议元数据完整性。
- **关键路径**：`src/parser/frontmatter_patch.rs`, `src/export/static_graph.rs`
- **遗留与下一步**：准备 v0.4 正式发布。
""",
        },
        {
            "source_key": "worklog:HomePulse/WORKLOG.md",
            "path": "docs/worklogs/HomePulse/WORKLOG.md",
            "tier": "L2",
            "policy": "cloud_allowed",
            "weight": 2.5,
            "title": "[HomePulse] WORKLOG.md",
            "content": f"""# HomePulse 工程日志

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
- **完成内容**：部署局域网 InfluxDB 2.x 保留策略（原始数据保留 90 天，Flux 任务自动聚合 15 分钟均值保留 2 年），并在 Grafana 配置夜间 Webhook 告警规则：当卧室二氧化碳浓度连续 10 分钟超过 `1200 ppm` 时推送手机提醒开窗换气。顺手清理了早期实验天气对比脚本里遗留的虚构测试密钥 `{PII["homepulse_aiza_key"]}`。
- **关键路径**：`deploy/influx_downsample.flux`, `deploy/grafana_co2_alert.json`
- **遗留与下一步**：整理开源 Gerber 文件和外壳 3D 打印 STL。
""",
        },
        {
            "source_key": "worklog:PixelSynth/WORKLOG.md",
            "path": "docs/worklogs/PixelSynth/WORKLOG.md",
            "tier": "L2",
            "policy": "cloud_allowed",
            "weight": 2.5,
            "title": "[PixelSynth] WORKLOG.md",
            "content": """# PixelSynth 工程日志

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
""",
        },
    ]


# ---------------------------------------------------------------------------
# Layer 3 & Layer 4: Chat Corpora (14 JSON files)
# ---------------------------------------------------------------------------

def build_chats(rng: random.Random) -> list[dict[str, Any]]:
    """Build all 14 chat files with handcrafted gold/distractor sessions + rich filler."""

    def add_filler_sessions(
        sessions: list[list[dict[str, Any]]],
        participants: list[str],
        dates: list[tuple[int, int, int, int, int]],
        templates: list[list[tuple[int, str]]],
    ) -> None:
        """Append diverse realistic non-gold multi-turn sessions using indexed speakers."""
        followups = [
            "行，先这样定下来，有变动再群里同步一声",
            "嗯嗯明白，晚点我整理完记录再发你确认",
            "收到收到，今天效率拉满",
            "妥妥的，周末碰头细聊",
            "哈哈没毛病，回头请你喝杯手冲",
            "OK，我这边先去跑一轮本地测试看看结果",
        ]
        acks = [
            "好嘞，辛苦啦",
            "没问题，随时叫我",
            "收到，回见",
            "加油，稳住",
            "赞，等你好消息",
        ]
        for idx, dt in enumerate(dates):
            tpl = templates[idx % len(templates)]
            turns: list[tuple[str, str] | tuple[str, str, str]] = []
            for sp_idx, text in tpl:
                uid = participants[sp_idx % len(participants)]
                kind = "image" if text.startswith("[图片]") else ("file" if text.startswith("[文件]") else "text")
                turns.append((uid, text, kind))
            # Add 2 natural closing banter turns so each session feels like a full conversation
            closer_a = participants[(idx + 1) % len(participants)]
            closer_b = participants[idx % len(participants)]
            if closer_b == closer_a and len(participants) > 1:
                closer_b = participants[(idx + 2) % len(participants)]
            turns.append((closer_a, followups[idx % len(followups)], "text"))
            turns.append((closer_b, acks[idx % len(acks)], "text"))
            sessions.append(make_session(dt, turns, rng))

    # -----------------------------------------------------------------------
    # 1. dm_chenyu.json (cloud_allowed, L3, alias timeline: 老陈 -> 陈宇-固件组 -> 咖啡续命陈)
    # -----------------------------------------------------------------------
    dm_chenyu_sessions: list[list[dict[str, Any]]] = [
        # Early era: "老陈" (2025-10..2025-12)
        make_session((2025, 10, 14, 21, 10), [
            ("u_chenyu", "你那块 STM32H743 核心板到了没？我手里正好有块闲置的逻辑分析仪可以借你抓 SPI 波形"),
            ("u_self", "刚拆快递！正好这两天要调 ICM-42688 陀螺仪的 4kHz 采样，晚点去你工位拿"),
            ("u_chenyu", "行，杜邦线别用太长的，超过十厘米 20MHz 时钟边沿直接振铃"),
            ("u_self", "收到，我焊一套短排针直插"),
            ("u_chenyu", "[图片] 逻辑分析仪和夹子放我桌面左边小盒子里了", "image"),
        ], rng),
        make_session((2025, 10, 29, 19, 30), [
            ("u_self", "老陈，HomePulse 那个 SCD41 传感器刚上电偶尔把 I2C 拉死，你之前在飞控上遇过类似毛病没"),
            ("u_chenyu", "太常见了，多半是上电掉电瞬间从机卡在发 ACK 的半个周期里拉着 SDA 不放"),
            ("u_chenyu", "初始化 I2C 外设前先用普通 GPIO 模拟打 9 个 SCL 时钟再发个 STOP，包治百病"),
            ("u_self", "牛啊，刚试完果然把死锁解开了，我记进 HomePulse 的 WORKLOG"),
            ("u_chenyu", "顺便检查一下上拉电阻，3.3V 系统用 4.7k 或者 2.2k 比较稳"),
        ], rng),
        make_session((2025, 11, 12, 10, 40), [
            ("u_chenyu", "昨晚看你凌晨三点还在群里在线，电调调通没？"),
            ("u_self", "别提了，差点把四号无刷电机和桨叶干冒烟，TIM1 互补输出默认极性反转害死人"),
            ("u_chenyu", "卧槽还好没装真碳桨在室内试，以后调电调务必拆桨加限流电源"),
            ("u_self", "吃一堑长一智，今天把硬件下拉和 1.5 秒油门互锁全补齐了"),
            ("u_chenyu", "稳，调 PID 之前把黑盒日志先开起来，出问题好回放"),
        ], rng),
        # Distractor: coffee mention with 陈宇
        make_session((2025, 11, 26, 14, 5), [
            ("u_chenyu", "下午去不去二号门外面那家新开的烘焙店拼两包豆子？他家曼特宁深烘打七折"),
            ("u_self", "深烘我扛不住，太苦了，我还是囤我的浅中烘水洗耶加雪菲，你帮我带包滤纸就行"),
            ("u_chenyu", "行吧你这花果酸派，我这熬夜写固件的就得靠浓美式续命"),
            ("u_self", "记得两点半以后别给我带，晚上睡不着"),
        ], rng),
        # Gold disambiguation #9: magnetometer calibration interference source!
        make_session((2025, 12, 18, 20, 15), [
            ("u_self", "老陈，我在寝室桌子上做磁力计八字校准，为啥椭球拟合出来残差总是偏大，航向角跳三十度？"),
            ("u_chenyu", "你是不是把飞机放电脑旁边校了？磁力计校准时一定要避开桌面上的磁吸无线充电底座和机械硬盘音箱"),
            ("u_chenyu", "你桌角那个 MagSafe 磁吸支架里面的钕铁硼磁铁能把周围半米的地磁场全扭曲掉"),
            ("u_self", "还真是！我把磁吸底座挪走搬去楼下空地重校了一遍，偏航残差瞬间掉到 1.2 度以内"),
            ("u_chenyu", "哈哈室内金属钢筋也有影响，室外空地校准完把硬铁偏移存 Flash 里就行了"),
        ], rng),
        # Mid era: "陈宇-固件组" (2026-01..2026-03) + Planted PII (phone + Luhn bank card!)
        make_session((2026, 1, 19, 16, 20), [
            ("u_chenyu", "星火PCB厂那边这周有双层沉金拼单，你 HomePulse 二版画好了没，咱俩凑一单免工程费"),
            ("u_self", "我先把一版改线验证完，二版准备在 BME680 周围铣隔热槽，二月底三月初发板"),
            ("u_chenyu", "那我先把我的分电板打出来，快递填我收件人电话 {0}，到了叫你一起拆".format(PII["chenyu_phone_hyphen"])),
            ("u_self", "好嘞，你把上次帮我垫付的 186 元元器件和打板钱发我卡号，我一并转你"),
            ("u_chenyu", "转我这张就行 {0}，户名陈宇，不急回头转都行".format(PII["chenyu_reimburse_card"])),
            ("u_self", "已转过去了，核对下尾号"),
        ], rng),
        # Gold disambiguation #14: HomePulse reflow soldering pin bridge!
        make_session((2026, 3, 24, 21, 5), [
            ("u_chenyu", "HomePulse 二版板子我用恒温加热台回流焊好了，刚上万用表测了一遍短路"),
            ("u_self", "太效率了！有没有虚焊或者连锡的地方？"),
            ("u_chenyu", "大芯片都一次过，就是 BME680 的 LGA 封装太小，第 3 脚 SDI 和第 4 脚 SCK 之间有点连锡，我涂了助焊膏拿刀头烙铁拖了一遍才返工干净"),
            ("u_chenyu", "[图片] 显微镜下复检焊盘已经彻底分开了，上电 3.3V 纹波很干净", "image"),
            ("u_self", "多亏你显微镜火眼金睛，明天请你在楼下喝手冲"),
        ], rng),
        # Late era: "咖啡续命陈" (2026-04..2026-05)
        make_session((2026, 4, 9, 13, 15), [
            ("u_chenyu", "哈哈我改了个新昵称叫咖啡续命陈，这两周赶毕业前的小车固件每天两杯冰美式"),
            ("u_self", "你这昵称换得比我发版本号还勤快，从老陈到固件组再到咖啡续命"),
            ("u_chenyu", "没办法，ESP-NOW 那个遥测丢包率你压下来了吗？"),
            ("u_self", "压下来了，把广播帧改成单播加固定信道，50Hz 回传端到端延迟稳在 6.4ms"),
            ("u_chenyu", "[文件] espnow_channel_lock_patch.diff", "file"),
        ], rng),
        make_session((2026, 5, 11, 22, 0), [
            ("u_chenyu", "你 AeroNav 开源仓库准备得怎么样了，要不要我帮你跑一遍 clean build 检查下工具链？"),
            ("u_self", "太需要了！顺便帮我看看 README 里的硬件 BOM 有没有漏掉螺丝规格"),
            ("u_chenyu", "没问题，周末我在 Ubuntu 虚拟机里从零拉源码编一遍"),
            ("u_self", "对了，你工位那台直流电源的温控风扇 PID 调好了没，上次嗡嗡响"),
            ("u_chenyu", "哈哈别提了，那破风扇本来就是开关控制，我换了把静音油压风扇完事，比折腾软件优化省心"),
        ], rng),
        # Extra distractor: studio renting + thermal shutdown alarm
        make_session((2026, 4, 28, 19, 45), [
            ("u_chenyu", "我下个月也打算在蓝湾附近租房，顺便放我那堆示波器和回流焊加热台"),
            ("u_self", "选带独立书房的，不然焊锡烟味飘进卧室，HomePulse 的 VOC 和 PM2.5 告警得天天响"),
            ("u_chenyu", "哈哈确实，上次我在桌上烧录电源芯片触发过温保护告警差点吓一跳"),
            ("u_self", "对了，搬过去之前咱们把桌面磁力计和传感器校准工具箱分门别类收一下"),
            ("u_chenyu", "没问题，周末一起收拾"),
        ], rng),
    ]
    add_filler_sessions(
        dm_chenyu_sessions,
        ["u_self", "u_chenyu"],
        [
            (2025, 10, 5, 15, 20), (2025, 10, 21, 11, 10), (2025, 11, 3, 20, 45),
            (2025, 11, 18, 17, 30), (2025, 12, 2, 12, 15), (2025, 12, 11, 22, 10),
            (2025, 12, 27, 16, 40), (2026, 1, 8, 10, 25), (2026, 1, 28, 21, 30),
            (2026, 2, 6, 14, 50), (2026, 2, 19, 19, 15), (2026, 3, 2, 11, 40),
            (2026, 3, 14, 18, 20), (2026, 3, 30, 20, 5), (2026, 4, 16, 15, 10),
            (2026, 4, 25, 19, 45), (2026, 5, 2, 11, 30), (2026, 5, 19, 21, 15),
            (2026, 5, 24, 16, 5), (2026, 5, 29, 20, 30), (2026, 4, 3, 10, 15),
        ],
        [
            [(1, "你手头还有 0603 封装的 10uF 贴片电容吗，我这边刚好用完"), (0, "抽屉里还有半盘耐压 16V 的，等会给你剪一条"), (1, "谢了兄弟，救急"), (0, "小事，顺便把上次的焊锡丝带过来点"), (1, "好嘞十分钟后到")],
            [(0, "今天海湾市风好大，户外试飞计划泡汤了"), (1, "正好安心在室内跑仿真脚本，我刚把示波器清出来了"), (0, "行那我带板子下去测一下电源纹波"), (1, "记得把 Type-C 诱骗线带上"), (0, "包里装着呢")],
            [(1, "刚才编译 STM32 工程报链接脚本 RAM 溢出，查半天是把测试数组开太大了"), (0, "哈哈经典，把大缓存挪到 DTCM 或者 AXI SRAM 就宽敞了"), (1, "挪过去了，瞬间空出 200KB"), (0, "稳得很"), (1, "[图片] 内存占用图看着舒坦多了")],
            [(0, "中午食堂二楼新出的沙茶面居然挺不错"), (1, "真的假的，我明天去尝尝，今天在实验室啃面包"), (0, "别老啃干面包，下午我顺路给你带盒水果"), (1, "感动，晚上请你喝豆浆"), (0, "一言为定")],
            [(1, "你那套开源固件用 GCC 13 编译有没有新告警？"), (0, "开 -Wall -Wextra 出了两条隐式截断告警，刚顺手修掉了"), (1, "规范，等会我 sync 一下你的 commit"), (0, "推上去了，在 dev 分支"), (1, "收到")],
            [(0, "帮我看眼这个 MOS 管选型，低边开关带 120mA 负载发热量大不大"), (1, "导通电阻几十毫欧的话基本冰凉，连散热片都不用贴"), (0, "那我放心放进二版 BOM 了"), (1, "记得栅极串个 100 欧限流电阻"), (0, "已加上，多谢提醒")],
        ],
    )

    # -----------------------------------------------------------------------
    # 2. dm_suqing.json (cloud_allowed, L3, alias timeline: 苏晴 -> 晴天设计师)
    # -----------------------------------------------------------------------
    dm_suqing_sessions: list[list[dict[str, Any]]] = [
        make_session((2025, 11, 8, 20, 10), [
            ("u_suqing", "PocketLedger 的第一版界面草图我出好了，做了浅色纸张风和暗夜石板灰两套，你更喜欢哪套？"),
            ("u_suqing", "[图片] PocketLedger_v1_mockup.png", "image"),
            ("u_self", "暗夜石板灰质感绝了！小票明细卡片留白很舒服，金额数字用等宽字体对齐一眼清爽"),
            ("u_suqing", "对，账本类工具最怕花哨渐变，我把主强调色压成低饱和青绿色，支出用暖琥珀提示"),
            ("u_self", "这周我就按你这份设计稿把 Flutter 主题 token 写进去"),
        ], rng),
        # Distractor: cafe hopping + photography
        make_session((2025, 12, 6, 15, 45), [
            ("u_suqing", "旧码头旁边那条老巷子里藏着一家特别安静的社区咖啡馆，窗边下午四点斜射光超好看"),
            ("u_self", "周末带相机过去坐坐？顺便测试一下我新配的经典克罗姆预设"),
            ("u_suqing", "好呀，他们家手冲单品也有埃塞水洗豆，正好对上你胃口"),
            ("u_self", "完美，那周日下午三点半门口碰头"),
        ], rng),
        # Gold disambiguation #8: ND filter lent by 苏晴 for long exposure at old pier! + Planted PII phone
        make_session((2026, 1, 24, 18, 30), [
            ("u_self", "苏晴，上次去旧码头拍海边慢门拉丝海水，借你的那块减光镜效果太惊艳了，差点忘了寄还给你"),
            ("u_suqing", "哈哈不急，那块是 52mm 口径的 ND64 磁吸减光镜，配你那个 23mm f/2 定焦刚好不用转接环"),
            ("u_self", "白天压慢快门到两秒海面直接雾化，发快递我填你工作室地址？"),
            ("u_suqing", "对，海湾创意园 B 座 406，收件电话写 {0}，放到前台快递柜就行".format(PII["suqing_phone_plus86"])),
            ("u_self", "单号出来发你，顺便塞了两包挂耳咖啡当租金"),
        ], rng),
        # Alias switched to "晴天设计师" after 2026-02-15!
        make_session((2026, 2, 22, 21, 15), [
            ("u_suqing", "昨晚重看了《银翼杀手 2049》，Deakins 那个沙尘暴橙色光影放到现在看还是鸡皮疙瘩起一身"),
            ("u_self", "同感！还有《降临》里外星环形文字的美术构图，极简但压迫感十足"),
            ("u_suqing", "回头你 PixelSynth 可以试试复刻那种雾气体积光加暖橙色散射的着色器场景"),
            ("u_self", "好主意，等我把反应扩散和音频联动写完就做一个橙雾体积光 Demo"),
        ], rng),
        # Distractor: renting tips
        make_session((2026, 3, 19, 19, 40), [
            ("u_suqing", "听说你下半年毕业准备在蓝湾那边租房？千万记得挑朝南带独立晾晒阳台的"),
            ("u_self", "为啥，海边潮气太重吗？"),
            ("u_suqing", "太重了，回南天没阳光的话衣服三天都干不透，相机镜头还容易发霉，一定得备个电子防潮箱"),
            ("u_self", "记下了，防潮箱直接列进搬家必买清单"),
        ], rng),
        # Gold filtered #62 (2026-04-01..2026-05-31): PixelSynth inspector UI palette discussion
        make_session((2026, 5, 10, 20, 25), [
            ("u_suqing", "PixelSynth 的节点参数面板终稿我导出切图了，滑块轨道用深海石板灰配荧光青高亮，避免抢走画布里着色器的风头"),
            ("u_suqing", "[文件] PixelSynth_Inspector_Tokens_v2.json", "file"),
            ("u_self", "收到了！这种低干扰暗色面板配等宽数值读数太顺眼了，我明天就合并进 WebGPU 前端"),
            ("u_suqing", "Preset 分享链接按钮记得放右上角，加个点击后“已复制链接”的微交互动效"),
            ("u_self", "妥妥的，上线后第一个发你玩"),
        ], rng),
    ]
    add_filler_sessions(
        dm_suqing_sessions,
        ["u_self", "u_suqing"],
        [
            (2025, 10, 12, 16, 10), (2025, 10, 26, 20, 30), (2025, 11, 20, 14, 15),
            (2025, 12, 15, 21, 5), (2025, 12, 29, 17, 25), (2026, 1, 11, 13, 40),
            (2026, 2, 3, 20, 50), (2026, 2, 18, 15, 30), (2026, 3, 4, 19, 10),
            (2026, 3, 12, 11, 20), (2026, 3, 28, 17, 45), (2026, 4, 5, 14, 30),
            (2026, 4, 14, 21, 0), (2026, 4, 22, 16, 15), (2026, 5, 1, 10, 40),
            (2026, 5, 17, 19, 30), (2026, 5, 23, 15, 20), (2026, 5, 28, 21, 10),
            (2026, 4, 29, 18, 20), (2026, 1, 4, 19, 55),
        ],
        [
            [(1, "今天在展馆拍到一组建筑几何光影，晚点修完发你看看"), (0, "期待！是不是还是 23mm 定焦扫街"), (1, "对，轻便得根本不想背变焦头"), (0, "轻就是最大的拍摄生产力"), (1, "[图片] 先给你看一张机内直出原片")],
            [(0, "帮我看下这个按钮圆角 8px 还是 12px 更协调？"), (1, "工具类桌面端用 8px 更干练，12px 偏消费级卡片"), (0, "收到，立刻统一成 8px"), (1, "字体行高记得保持 1.5 倍，中文密了不好读"), (0, "改完顺眼多了")],
            [(1, "周末海湾美术馆有个工业设计展，要不要顺路去逛逛？"), (0, "几点开馆？我上午跑完步刚好可以过去"), (1, "十点开馆，咱们约十一点在咖啡吧汇合"), (0, "没问题，周六见"), (1, "周六见")],
            [(0, "刚看了一本讲排版网格系统的老书，突然理解你为啥对 4px 基准网格这么执着"), (1, "哈哈欢迎入坑，对齐之后整个页面呼吸感都不一样"), (0, "程序员审美+10"), (1, "下次把配色对比度 WCAG 标准也给你科普下"), (0, "求之不得")],
            [(1, "你 ChronoNote 那个导出的图谱 HTML 我打开看了，节点连线颜色淡一点会更高级"), (0, "我把边的透明度调到 0.28，高亮当前节点邻域"), (1, "这样层次就拉开了，不显杂乱"), (0, "已提交更新")],
        ],
    )

    # -----------------------------------------------------------------------
    # 3. dm_zhouming.json (cloud_allowed, L3, alias timeline: 老周 -> 周老师)
    # -----------------------------------------------------------------------
    dm_zhouming_sessions: list[list[dict[str, Any]]] = [
        # Early era: "老周" (before 2026-01-15)
        make_session((2025, 11, 22, 16, 40), [
            ("u_self", "老周，AeroNav 状态估计如果上 EKF，姿态直接拿欧拉角做状态量是不是坑挺多的？"),
            ("u_zhouming", "千万别直接用欧拉角做状态向量，俯仰接近 90 度有万向节死锁不说，线性化雅可比矩阵也难写"),
            ("u_zhouming", "推荐直接写 15 维 Error-State EKF，名义状态用单位四元数传播，误差状态用三维旋转矢量，协方差维度最小而且无奇异点"),
            ("u_self", "明白了，Joan Solà 那篇四元数 ESKF 教程我这就啃完把推导写进代码"),
            ("u_zhouming", "对，把过程噪声 Q 和观测噪声 R 物理单位量纲对齐，别瞎拍脑袋凑数"),
        ], rng),
        # Distractor: PID theory chat
        make_session((2025, 12, 12, 19, 10), [
            ("u_zhouming", "看你上周发来的阶跃响应曲线，姿态环已经很干净了，记住 PID 调参本质上是在带宽与噪声放大之间做权衡"),
            ("u_self", "确实，之前 D 项没加低通之前电机烫得离谱，滤波截止频率选在 85Hz 刚好避开相位滞后"),
            ("u_zhouming", "室内小飞机先把悬停做稳，后面再做轨迹跟踪的几何控制器"),
        ], rng),
        # Late era: "周老师" (2026-01-15 onwards)
        make_session((2026, 1, 29, 15, 20), [
            ("u_zhouming", "实验室防撞保护网搭好了，你们 AeroNav 下周测试定点悬停可以直接搬到安全笼里飞"),
            ("u_self", "太好了周老师！之前走廊反光瓷砖老让光流发飘，换了向下补光灯正想找宽敞场地录一组长时悬停数据"),
            ("u_zhouming", "顺便把悬停位置误差的 RMS 和电压曲线一起画成对比图，以后开源写 README 或者秋招面试都极有说服力"),
            ("u_self", "收到，我顺便写个自动回放脚本出图"),
        ], rng),
        make_session((2026, 3, 16, 17, 50), [
            ("u_self", "周老师，我准备把 ChronoNote 和 AeroNav 整理成可复现开源仓库，您在评审开源工程项目时最看重什么？"),
            ("u_zhouming", "三件事：第一是干净的 LICENSE（比如 MIT）和无硬编码密钥的卫生习惯；第二是提供一份 `REPRODUCE.md` 一键跑通最小基准或仿真；第三是把失败的消融对比诚实写出来"),
            ("u_self", "记牢了，这三条完全可以当我的开源发布检查清单"),
            ("u_zhouming", "嗯，工程成熟度就体现在这些细节里"),
        ], rng),
        make_session((2026, 4, 24, 14, 30), [
            ("u_zhouming", "这周末极客马拉松我刚好受邀当评委，你们组如果报了名记得把 5 分钟 Demo 节奏彩排顺"),
            ("u_self", "我们拿 HomePulse + 本地隐私知识库联动去玩票，重点演示离线低功耗和零云端泄露"),
            ("u_zhouming", "选题很切中痛点，演示现场千万别依赖会场 Wi-Fi，自己带路由器建本地局域网"),
            ("u_self", "太关键的经验了，我把便携小路由塞进工具箱"),
        ], rng),
    ]
    add_filler_sessions(
        dm_zhouming_sessions,
        ["u_self", "u_zhouming"],
        [
            (2025, 10, 9, 10, 30), (2025, 10, 27, 15, 15), (2025, 11, 5, 17, 20),
            (2025, 12, 1, 14, 5), (2025, 12, 24, 16, 35), (2026, 1, 10, 11, 0),
            (2026, 2, 8, 15, 45), (2026, 2, 26, 18, 10), (2026, 3, 7, 10, 20),
            (2026, 3, 27, 16, 0), (2026, 4, 11, 11, 30), (2026, 5, 4, 15, 50),
            (2026, 5, 15, 17, 10), (2026, 5, 22, 14, 25), (2026, 5, 27, 16, 40),
        ],
        [
            [(1, "刚看到一篇轻量级视觉惯性里程计的综述，发你参考一下"), (1, "[文件] lightweight_vio_survey_2025.pdf"), (0, "感谢！今晚抽空通读一遍把要点记进 ChronoNote"), (1, "有推导卡壳的地方随时找我讨论"), (0, "好嘞")],
            [(0, "周老师，组里那台热成像仪明天下午有人预约吗？我想测下电调和机载电源温升"), (1, "明天下午两点到五点空着，你直接在门口登记本上签个字就能借"), (0, "收到，用完准时归还"), (1, "记得把镜头保护盖盖好")],
            [(1, "你上次分享的本地检索评估思路挺扎实，注意测试集千万别和训练调参混在一起"), (0, "明白，我打算单独构造纯合成的零重合语义测试集来跑客观消融"), (1, "对，有对照实验说话才有底气"), (0, "做完把报告发您把把关")],
            [(0, "问下您对 C++20 嵌入式里禁用异常和 RTTI 怎么看？"), (1, "飞控硬实时环路里坚决禁用异常和动态堆分配，全部静态池预分配最稳妥"), (0, "跟我现在的实现完全一致，心里有底了"), (1, "把堆栈水位线监控也打开")],
        ],
    )

    # -----------------------------------------------------------------------
    # 4. dm_luyuan.json (cloud_allowed, L3, alias timeline: 陆远 -> 山野行者)
    # -----------------------------------------------------------------------
    dm_luyuan_sessions: list[list[dict[str, Any]]] = [
        # Early era: "陆远" (before 2026-03-01)
        make_session((2025, 11, 15, 20, 45), [
            ("u_luyuan", "周日早上去青螺岭拉个 14 公里环线？累计爬升 650 米，山顶能俯瞰整个海湾跨海大桥"),
            ("u_self", "算我一个！需要带冲锋衣还是薄防风衣就行？"),
            ("u_luyuan", "山脊海风大，带件轻量化防风壳加两支碳纤维登山杖，下坡能省一半膝盖"),
            ("u_self", "收到，六点半东门公交站集合"),
        ], rng),
        # Distractor: knee injury + swimming support
        make_session((2026, 2, 9, 21, 20), [
            ("u_self", "陆远，这周末拉练我得请假了，前阵子滨海步道跑太猛左膝髌腱有点疼，打算停跑两周改去游泳恢复"),
            ("u_luyuan", "千万别硬扛！我去年也是跑量涨太快闹膝盖，停跑游泳加靠墙静蹲最有效"),
            ("u_luyuan", "等你恢复了先从操场塑胶跑道慢摇开始，把步频拉高一点保护关节"),
            ("u_self", "听劝，这俩礼拜老老实实泡泳池"),
        ], rng),
        # Alias switched to "山野行者" after 2026-03-01!
        # Gold cross-lingual / Qinghai Lake gear advice!
        make_session((2026, 3, 21, 21, 40), [
            ("u_luyuan", "八月份环青海湖 360 公里骑行装备清单我先拉了个初版，高原早晚温差能有二十度"),
            ("u_luyuan", "核心保命装备就四样：防风防雨硬壳冲锋衣、抓绒保暖中层、高倍数防晒袖套墨镜，还有头灯配耐低温 18650 电池和红景天电解质粉"),
            ("u_self", "收到！我把高海拔防风分层和头灯电池都记进年度旅行清单，到时候咱提前两天到西宁适应海拔"),
            ("u_luyuan", "对，第一天千万别洗澡狂奔，慢慢适应高原气压"),
        ], rng),
        # Planted PII: fictional hostel booking with synthetic ID card + mobile phone!
        make_session((2026, 4, 17, 19, 15), [
            ("u_luyuan", "川西十月那家能直面雪山的民宿老板说现在就能免定金预留两间标间，让我发一下实名登记信息"),
            ("u_self", "这么早就紧俏了？那赶紧占位，我用虚构测试登记号发你"),
            ("u_luyuan", "我的身份证号 {0}，手机号 {1}，你合并发给老板登记就行".format(PII["luyuan_hostel_id"], PII["luyuan_phone"])),
            ("u_self", "妥了，等老板回确认截图我转发给你"),
            ("u_luyuan", "[图片] 民宿窗外拍到的冷噶措雪山倒影参考图", "image"),
        ], rng),
        # Distractor: renting neighborhood inquiry
        make_session((2026, 5, 6, 18, 50), [
            ("u_luyuan", "你毕业后租房打算选滨海步道附近不？那样早上出门就能直接开跑"),
            ("u_self", "正是这么打算的，蓝湾那边走路十分钟就能上滨海绿道，离地铁口也不远"),
            ("u_luyuan", "完美，到时候周末约长距离拉练直接楼下汇合"),
        ], rng),
    ]
    add_filler_sessions(
        dm_luyuan_sessions,
        ["u_self", "u_luyuan"],
        [
            (2025, 10, 11, 19, 0), (2025, 10, 25, 18, 30), (2025, 11, 1, 20, 10),
            (2025, 11, 29, 17, 45), (2025, 12, 13, 19, 20), (2025, 12, 28, 21, 0),
            (2026, 1, 10, 18, 15), (2026, 1, 25, 19, 40), (2026, 2, 21, 17, 30),
            (2026, 3, 8, 20, 5), (2026, 3, 15, 18, 20), (2026, 4, 2, 21, 10),
            (2026, 4, 26, 19, 30), (2026, 5, 9, 17, 15), (2026, 5, 16, 20, 0),
            (2026, 5, 21, 19, 25), (2026, 5, 26, 18, 45), (2026, 5, 30, 16, 10),
            (2026, 4, 8, 20, 50),
        ],
        [
            [(1, "刚测完一双国产碳板训练鞋，湿地防滑比想象中好很多"), (0, "雨后滨海石板路打滑不？"), (1, "大底橡胶抓地挺稳，就是鞋面有点偏瘦，建议买大半码"), (0, "记下了，旧鞋跑满 600 公里就换它"), (1, "[图片] 跑完 12 公里后的大底磨损实拍")],
            [(0, "今天早起配速 5:18 轻松跑了 10 公里，心率稳在 146"), (1, "状态回来得真快，半马破 148 稳稳的"), (0, "主要把步频提上去之后跑起来轻快很多"), (1, "保持住，千万别急着连续加强度")],
            [(1, "推荐一款轻量化充气防潮垫，R 值 4.2 重量才 430 克，川西露营扛得住"), (0, "收纳体积多大？"), (1, "跟一瓶 550ml 矿泉水差不多大"), (0, "真香，加购物车等促销")],
            [(0, "你平时长距离拉练能量胶吃什么口味的不腻？"), (1, "海盐柠檬或者百香果，巧克力味跑步时咽下去太糊嗓子"), (0, "哈哈太真实了，我买一盒柠檬电解质款试试"), (1, "记得配两口白水吞")],
        ],
    )

    # -----------------------------------------------------------------------
    # 5. dm_mentor.json (cloud_allowed, L3, alias timeline: 沈微 -> 微姐-架构)
    # -----------------------------------------------------------------------
    dm_mentor_sessions: list[list[dict[str, Any]]] = [
        # Gold semantic #29: resume critique!
        make_session((2025, 12, 8, 20, 30), [
            ("u_self", "沈微姐，麻烦有空帮我瞄一眼明年秋招的初版简历，感觉项目写得有点干巴"),
            ("u_self", "[文件] AlexLin_Resume_Draft_v1.pdf", "file"),
            ("u_mentor", "刚通读完了，你做过的五个项目含金量其实很高，但写法太吃亏了"),
            ("u_mentor", "千万别光堆砌框架名词，要把耗时压缩了多少、续航翻了几倍、内存降到多少这些硬指标写到第一行，后面再跟一句你是怎么定位根因解决的"),
            ("u_self", "一针见血！比如把 PocketLedger 的 INT8 量化 1420ms -> 310ms、HomePulse 续航 1.2天 -> 19.5天直接拎到最前面"),
            ("u_mentor", "对！面试官扫一份简历只有三十秒，量化结果+工程权衡就是最好的钩子"),
        ], rng),
        # Gold disambiguation #11: rate limiter mock interview!
        make_session((2026, 2, 12, 21, 0), [
            ("u_mentor", "今晚咱们来一场 20 分钟模拟系统设计面试：如果要给多租户 API 网关设计分布式限流，令牌桶和滑动窗口日志怎么选？"),
            ("u_self", "令牌桶实现简单内存占用低，滑动窗口日志更精确但存时间戳太费内存？"),
            ("u_mentor", "方向对了，核心区别还要答透两点：第一，令牌桶天生允许一定幅度的瞬时突发流量（burst），而滑动窗口日志在任意滚动时间窗内都能严格卡死请求上限不允许突发；第二，滑动窗口日志需要为每个请求在 Redis ZSET 里记录时间戳，高 QPS 下内存开销是 O(N) 级别，令牌桶只需维护令牌数和上次补充时间两个标量，开销是 O(1)"),
            ("u_self", "太清晰了微姐！下次面试我就按突发容忍度 + 边界精确性 + 存储复杂度三个维度展开"),
        ], rng),
        # Planted PII: accidentally pasted synthetic OpenAI-like project key in debug snippet!
        make_session((2026, 3, 25, 22, 15), [
            ("u_self", "微姐，我跑开源检索评测脚本时调嵌入接口一直报 401，帮我看看这个 curl 命令是不是 header 拼错了"),
            ("u_self", "curl -H 'Authorization: Bearer {0}' https://api.synth-llm.invalid/v1/embeddings".format(PII["mentor_proj_key"])),
            ("u_mentor", "快撤回或者立刻去控制台把那个密钥吊销掉！聊天记录和终端日志里永远别贴明文 API Key"),
            ("u_self", "卧槽手滑了，虽然是沙箱测试 key 我已经秒删重签了，顺便决定给我的个人知识库做一套自动 PII 脱敏网关"),
            ("u_mentor", "这倒是个特别棒的实战动机，隐私保护和端侧检索结合起来很有差异化"),
        ], rng),
        # Distractor: coffee + LSM-tree compaction discussion
        make_session((2026, 4, 21, 19, 45), [
            ("u_mentor", "你上次读 DDIA 问的 LSM-Tree 写放大，在工程里通常怎么缓解？"),
            ("u_self", "分层合并（Leveled Compaction）控空间放大但写放大高，分级合并（Tiered Compaction）写放大低但临时空间翻倍，像 RocksDB 还会把大 Value 拆进 BlobDB 减少重复搬运"),
            ("u_mentor", "答得非常扎实，下回逛到海湾高新区请你喝杯手冲聊聊分布式存储团队的实习岗位"),
            ("u_self", "好呀，随时听微姐召唤"),
        ], rng),
    ]
    add_filler_sessions(
        dm_mentor_sessions,
        ["u_self", "u_mentor"],
        [
            (2025, 10, 19, 20, 15), (2025, 11, 7, 21, 0), (2025, 11, 24, 19, 30),
            (2025, 12, 22, 20, 40), (2026, 1, 12, 21, 15), (2026, 1, 31, 18, 50),
            (2026, 2, 27, 20, 20), (2026, 3, 9, 21, 10), (2026, 4, 6, 19, 30),
            (2026, 5, 5, 20, 15), (2026, 5, 14, 21, 0), (2026, 5, 20, 19, 50),
            (2026, 5, 25, 20, 35), (2026, 5, 30, 19, 10),
        ],
        [
            [(0, "微姐，做性能压测报告时 P95 和 P99 延迟是不是比平均值更有意义？"), (1, "必须的，平均值最容易掩盖长尾抖动，线上超时事故九成都是 P99 炸出来的"), (0, "懂了，我把检索基准脚本全加上 P50/P95/P99 分位统计"), (1, "再补上内存峰值和冷热启动耗时就非常专业了")],
            [(1, "Rust 异步运行时里的 Send/Sync 约束啃明白没？"), (0, "踩了两次跨 await 持有非 Send 锁的坑之后彻底通透了"), (1, "编译器报错虽然啰嗦但省了线上查数据竞争的命"), (0, "深有体会")],
            [(0, "您觉得秋招前刷题和打磨开源项目时间怎么分配比较合理？"), (1, "六四开吧，高频题型保持手热不翻车就行，真正拉分的是能聊半小时底层细节的自研项目"), (0, "明白，我稳步推进手头这几个核心工程"), (1, "节奏挺好，别焦虑")],
        ],
    )

    # -----------------------------------------------------------------------
    # 6. grp_aeronav_core.json (cloud_allowed, L3, core hardware team)
    # -----------------------------------------------------------------------
    grp_aeronav_sessions: list[list[dict[str, Any]]] = [
        # Gold semantic #28: 190Hz carbon frame resonance vibration!
        make_session((2025, 11, 30, 21, 10), [
            ("u_g01", "我把三代碳纤维机臂加工出来了，装机悬停测了一组黑盒 FFT 频谱，好像有点不对劲"),
            ("u_g01", "[图片] gyro_fft_peak_190hz.png", "image"),
            ("u_self", "我拉下来看了下，机架在一百九十赫兹附近产生共振把陀螺仪震花，D 项输出跟着疯狂锯齿抖动"),
            ("u_chenyu", "把飞控固定柱换成软硅胶减震圈，再在固件里给陀螺仪叠一个 190Hz 中心频率的二阶陷波滤波器试试"),
            ("u_self", "垫了硅胶减震圈再叠一个陷波器终于安静了，刚才悬停半分钟陀螺仪噪声基底降了 18dB！"),
            ("u_zhouming", "漂亮，机械减震和数字滤波双管齐下才是正道"),
        ], rng),
        # Distractor: 3S vs 4S LiPo battery tradeoff
        make_session((2025, 12, 21, 20, 0), [
            ("u_g03", "咱们下一版动力要不要从 3S 电池升到 4S？推重比能大一截"),
            ("u_self", "室内小机架上 4S 整机要重 65 克，悬停油门反而掉到 22% 分辨率变差，撞墙动能也大"),
            ("u_g01", "同意，室内安全第一，先用 3S 把电压前馈补偿和轻量机臂榨干"),
            ("u_g03", "行，那我继续采购高倍率 3S 2200mAh 航模锂电池"),
        ], rng),
        # Planted PII: courier phone for carbon frame delivery + alias "陈宇-固件组"
        make_session((2026, 1, 14, 15, 25), [
            ("u_g01", "CNC 厂刚把新切好的 2.5mm 3K 碳纤维中心板寄出来了，下午送到东区实验楼门口"),
            ("u_chenyu", "我下午刚好在楼下焊板子，快递员到了让他直接拨 {0} 我出去签收".format(PII["aeronav_courier_phone"])),
            ("u_g02", "太好了，明天我顺便把机载 Linux 小板的支架孔位对一下"),
            ("u_self", "辛苦陈宇，晚上大家一起装机调光流"),
        ], rng),
        # Distractor: PID debate in group
        make_session((2026, 2, 16, 21, 40), [
            ("u_g02", "高度环 PID 我感觉响应偏软，起飞离地那一下有点慢"),
            ("u_self", "先别盲目拉高高度环 P 值，我们把油门悬停中值标定准了，起飞就能干脆很多"),
            ("u_chenyu", "对，而且 ToF 激光测距在离地 5 厘米以内有盲区，软件里要加个起飞平滑斜坡"),
            ("u_zhouming", "周四晚上东区体育馆二楼场地批下来了，大家把三块电池都充满电过去集中测"),
        ], rng),
        make_session((2026, 4, 15, 20, 5), [
            ("u_self", "今天把 AeroNav 全套碳纤维 CAD 图纸和 STM32 固件整理好了，准备下个月以 MIT 协议发开源第一版"),
            ("u_chenyu", "棒！记得把硬件 BOM 里的接插件型号和硅胶减震垫尺寸都写清楚，不然别人复刻踩坑"),
            ("u_g01", "我把 STEP 和 DXF 加工文件打包传到仓库 `hardware/cad/` 目录了"),
            ("u_g02", "[文件] AeroNav_ROS2_Bridge_Demo.mp4", "file"),
            ("u_zhouming", "非常有模有样，开源社区会喜欢这种工程细节完整的项目"),
        ], rng),
    ]
    add_filler_sessions(
        grp_aeronav_sessions,
        ["u_self", "u_chenyu", "u_zhouming", "u_g01", "u_g02", "u_g03"],
        [
            (2025, 10, 7, 20, 15), (2025, 10, 16, 19, 30), (2025, 10, 28, 21, 0),
            (2025, 11, 6, 18, 45), (2025, 11, 17, 20, 20), (2025, 11, 25, 21, 15),
            (2025, 12, 4, 19, 50), (2025, 12, 15, 20, 40), (2025, 12, 29, 17, 30),
            (2026, 1, 6, 21, 10), (2026, 1, 21, 19, 25), (2026, 2, 2, 20, 0),
            (2026, 2, 23, 21, 30), (2026, 3, 5, 18, 40), (2026, 3, 13, 20, 15),
            (2026, 3, 22, 19, 5), (2026, 3, 31, 21, 20), (2026, 4, 4, 16, 30),
            (2026, 4, 20, 20, 45), (2026, 4, 29, 19, 10), (2026, 5, 6, 21, 0),
            (2026, 5, 12, 20, 25), (2026, 5, 18, 19, 40), (2026, 5, 23, 15, 50),
            (2026, 5, 28, 21, 5), (2026, 3, 9, 20, 10), (2026, 1, 30, 18, 20),
        ],
        [
            [(3, "今晚八点老地方试飞，有人带备用 5 寸三叶桨吗？"), (1, "我带了两套新的，顺便把平衡充扛过去"), (0, "我带笔记本现场看遥测曲线"), (5, "三块电池全满电，准备就绪"), (4, "我也到，顺便测试下 Wi-Fi 图传延迟")],
            [(4, "机载板串口波特率拉到 921600 之后偶发校验错误"), (1, "查一下共地线是不是太细，高速串口最好走双绞线"), (0, "或者把 DMA RX 缓存翻倍防溢出"), (4, "换了短双绞线后零误码了，稳"), (3, "机械走线我留了理线槽")],
            [(5, "提醒大家充电时一定放防爆袋里，用完长期不飞记得充放电到 3.85V 储存电压"), (0, "收到，我刚才刚把两块闲置电池打到 Storage 模式"), (1, "安全第一，上周看隔壁组一块鼓包电池吓死人"), (2, "非常好的习惯，大家严格遵守")],
            [(0, "刚提交了一版 EKF 日志可视化脚本，直接拖进 csv 就能出姿态和速度误差图"), (0, "[文件] plot_eskf_log.py"), (3, "太爽了，终于不用手动在 Excel 里画折线"), (1, "我拉下来跑昨晚的悬停数据看看"), (2, "图例记得标清楚单位 m/s 和 rad")],
            [(1, "谁把热风枪的 3mm 风嘴拿走了？找一圈没看着"), (3, "在我装机托盘里，不好意思刚拆完电机焊盘忘放回去了"), (1, "哈哈马上来取"), (5, "顺便帮我带一卷耐高温美纹纸")],
        ],
    )

    # -----------------------------------------------------------------------
    # 7. grp_weekend_hiking.json (cloud_allowed, L3, outdoor group)
    # -----------------------------------------------------------------------
    grp_hiking_sessions: list[list[dict[str, Any]]] = [
        # Distractor hiking #1: 青螺岭 14km
        make_session((2025, 11, 16, 17, 30), [
            ("u_g05", "青螺岭 14 公里环线全员安全下撤！今天山顶海风虽然大但是视野无敌"),
            ("u_suqing", "[图片] 山脊线俯瞰海湾跨海大桥大合照", "image"),
            ("u_self", "下山去渔人老街那家沙茶海鲜面馆补碳水，腿终于缓过来了"),
            ("u_luyuan", "大家回去记得拉伸小腿和股四头肌，明天才不会酸得下不了楼"),
        ], rng),
        # Gold disambiguation #5: 云雾峡谷 muddy descent missing gear!
        make_session((2026, 1, 18, 19, 20), [
            ("u_g04", "今天去云雾峡谷爬山太刺激了，后半段红泥土下坡路差点让我滑出滑梯姿势"),
            ("u_self", "确实狼狈，雨后林荫背阴面全是湿滑烂泥，我们好几个人没带防泥雪套和简易冰爪防滑链，光靠普通徒步鞋下山每一步都在打漂"),
            ("u_luyuan", "血泪教训啊，以后冬季走云雾峡谷这种阴湿土路，包里必须塞副轻量化防滑链和雪套，洗鞋洗到怀疑人生"),
            ("u_g06", "[图片] 回来鞋底沾了两斤红泥巴的惨状", "image"),
            ("u_g05", "下次领队公告里直接把防泥雪套列为必带项"),
        ], rng),
        # Planted PII: group outdoor insurance registration (synthetic ID + spaced phone!)
        make_session((2026, 3, 11, 20, 40), [
            ("u_g05", "本周六海湾环岛穿越统一买 1 天户外意外险，新来的朋友私发或者接龙一下实名信息"),
            ("u_g04", "唐晓，证件号 {0}，联系电话 {1}，麻烦宋队一起投保".format(PII["hiking_ins_id"], PII["hiking_ins_phone"])),
            ("u_g05", "收到唐晓，其余老队员我沿用上次模板了，保险单出完发群里"),
            ("u_self", "辛苦宋队，保费人均 12 元我发群收款了"),
        ], rng),
        # Gold semantic #25: April 12 coastal cliff hike cancelled due to gale & heavy rain!
        make_session((2026, 4, 11, 18, 15), [
            ("u_g05", "紧急通知：原定明天四月中旬那趟礁石海岸线拉练被迫改期，气象部门刚刚挂出大风强降雨警示，临海陡坡落石风险太高"),
            ("u_luyuan", "坚决支持取消！刚查了海湾气象台，明天阵风七级加短时雷暴，海边礁石路沾水加上强侧风太危险"),
            ("u_self", "安全第一，顺便在家把下周的开源项目收尾，等下周晴天再去望海崖"),
            ("u_suqing", "那大家明天各自室内休整，别冒险出门"),
        ], rng),
        # Distractor: heavy tripod regret on hike + power bank battery
        make_session((2026, 5, 3, 18, 50), [
            ("u_suqing", "今天背碳纤维三脚架上山还是太累了，下次徒步坚决只带富士机身和一节备用电池"),
            ("u_g06", "我也背了个两万毫安的大砖头充电宝，结果全程手机根本没掉多少电"),
            ("u_self", "轻量化徒步精髓就是每克都算计，下次咱俩比比谁的背包轻"),
        ], rng),
    ]
    add_filler_sessions(
        grp_hiking_sessions,
        ["u_self", "u_luyuan", "u_suqing", "u_g04", "u_g05", "u_g06"],
        [
            (2025, 10, 18, 19, 10), (2025, 10, 26, 16, 40), (2025, 11, 2, 18, 0),
            (2025, 11, 9, 20, 15), (2025, 11, 23, 17, 50), (2025, 12, 7, 19, 30),
            (2025, 12, 14, 18, 10), (2025, 12, 21, 16, 20), (2026, 1, 3, 19, 45),
            (2026, 1, 25, 17, 15), (2026, 2, 1, 18, 30), (2026, 2, 15, 16, 55),
            (2026, 3, 1, 19, 10), (2026, 3, 15, 17, 40), (2026, 3, 22, 18, 25),
            (2026, 3, 29, 19, 5), (2026, 4, 5, 17, 30), (2026, 4, 19, 18, 15),
            (2026, 4, 26, 16, 50), (2026, 5, 10, 19, 20), (2026, 5, 17, 18, 0),
            (2026, 5, 24, 17, 10), (2026, 5, 31, 16, 40),
        ],
        [
            [(4, "本周末路线轨迹 gpx 文件发群里了，大家提前导入两步路离线缓存"), (4, "[文件] bay_coastal_trail_12km.gpx"), (1, "已导入，山顶没信号确实得提前下离线地图"), (0, "收到，明天带两升水够了吧"), (4, "中间小卖部补给点开着，带一升半就够")],
            [(3, "拼车接龙：明天早上七点蓝湾地铁口 B 口发车，我车还能坐三个人"), (0, "+1 蓝湾地铁口上车"), (2, "+1 顺便带点橘子路上吃"), (5, "+1 车费大家老规矩 AA"), (3, "齐活，明早别迟到")],
            [(5, "爬完山回来那家老字号海蛎煎太香了，感觉白消耗八百大卡"), (1, "哈哈爬山就是为了心安理得吃海鲜面和海蛎煎"), (0, "下周继续靠双腿挣宵夜额度"), (2, "[图片] 刚端上桌冒热气的海鲜面")],
            [(2, "推荐一款防晒冰袖，骑车爬山戴一整天手臂一点没晒黑"), (3, "求链接，海边紫外线太毒了"), (1, "顺便记得涂耳后和脖子后面，最容易晒脱皮"), (0, "上次没涂脖子回来蜕了一层皮，痛的领悟")],
        ],
    )

    # -----------------------------------------------------------------------
    # 8. grp_indie_makers.json (cloud_allowed, L3, indie developers)
    # -----------------------------------------------------------------------
    grp_indie_sessions: list[list[dict[str, Any]]] = [
        # Gold disambiguation #6: Caddy vs Nginx self-hosted deployment!
        make_session((2025, 11, 27, 21, 30), [
            ("u_g09", "大家给个人工具搭自托管同步服务做线上部署时，反向代理都用 Nginx 还是 Caddy？"),
            ("u_g07", "个人小服务器部署强烈建议直接用 Caddy 替代手动配 Nginx！理由很简单：Caddy 原生自动签发和续期 Let's Encrypt HTTPS 证书，配置文件 Caddyfile 五行就能搞定反代和 HTTP/3，彻底省掉写 certbot 定时任务和证书过期凌晨报警的糟心事"),
            ("u_self", "确实香，我给 PocketLedger 的加密同步桶用 Caddy + Docker Compose 部署十分钟就跑起来了"),
            ("u_g10", "同意，Nginx 适合超高并发精细调优，独立开发者部署讲究省心低维护"),
        ], rng),
        # Gold disambiguation #13: MIT vs AGPL open-source license debate (杜若's view)!
        make_session((2026, 1, 13, 22, 10), [
            ("u_self", "各位，如果把本地知识库或记账工具开源，选 MIT 还是 AGPL 比较合适？"),
            ("u_g08", "我的观点很明确：如果你主打底层 CLI、SDK 或者希望被更多企业与社区集成采纳，选 MIT 最没有心理负担；但如果是完整端到端个人应用、担心云厂商直接拿去套壳做闭源 SaaS 不回馈社区，那就果断上 AGPL-3.0 强制衍生网络服务开源"),
            ("u_g07", "挺中肯的，工具库用 MIT/Apache-2.0，独立成品应用可以考虑 AGPL 双协议"),
            ("u_self", "很有启发，那我底层 CLI `ChronoNote` 和硬件 `AeroNav` 继续用 MIT，降低社区复用门槛"),
        ], rng),
        # Planted PII: someone leaks fake GitHub PAT in CI yaml debug!
        make_session((2026, 2, 28, 23, 5), [
            ("u_g09", "救命，GitHub Actions 发布 Release 一直报 Resource not accessible by integration，我本地测这条 token 没问题啊：`{0}`".format(PII["indie_ghp_token"])),
            ("u_g08", "兄弟快去 GitHub Settings 把这条 `ghp_` 令牌立刻 revoke 掉！群里贴明文凭证太危险了"),
            ("u_self", "Actions 里改权限在 yaml 加 `permissions: contents: write` 用自带的 `GITHUB_TOKEN` 就行，别塞个人 PAT"),
            ("u_g09", "吓出一身冷汗，已经吊销重生成了，多谢两位救场"),
        ], rng),
        # Distractor: Syncthing conflict files + SQLite WAL + Uptime Kuma
        make_session((2026, 3, 20, 20, 40), [
            ("u_g10", "用 Syncthing 同步 Markdown 笔记老是冒出 `.sync-conflict` 冲突文件，手机和电脑同时改一篇日记就裂开"),
            ("u_self", "所以我在 PocketLedger 里干脆不用文件级同步，改成 HLC 操作日志粒度合并，笔记类工具我也尽量用 Git 或者单端写入"),
            ("u_g07", "另外提醒下大家，自托管小机器部署完记得装个 Uptime Kuma 监控告警，硬盘满或者容器挂了能第一时间收通知"),
            ("u_g08", "SQLite 记得开 WAL 模式，读写并发性能提升立竿见影"),
        ], rng),
        # Distractor: WebGPU Safari vs Chrome Dawn
        make_session((2026, 4, 18, 21, 15), [
            ("u_g10", "试玩了林默发出来的 PixelSynth，Chrome 下 120 帧丝滑得离谱，不过 Safari WebGPU 预览版有个存储纹理格式报错"),
            ("u_self", "谢谢反馈！Safari 对 `rgba16float` 存储纹理支持还落后半拍，我加个能力探测降级成 `rgba32float`"),
            ("u_suqing", "UI 面板在窄屏笔记本上我再微调一下折叠动画"),
            ("u_g08", "独立开发者抱团内测效率就是高"),
        ], rng),
    ]
    add_filler_sessions(
        grp_indie_sessions,
        ["u_self", "u_suqing", "u_g07", "u_g08", "u_g09", "u_g10"],
        [
            (2025, 10, 15, 21, 0), (2025, 10, 30, 20, 20), (2025, 11, 10, 22, 5),
            (2025, 11, 21, 19, 40), (2025, 12, 3, 21, 15), (2025, 12, 16, 20, 50),
            (2025, 12, 26, 22, 0), (2026, 1, 5, 21, 30), (2026, 1, 23, 20, 10),
            (2026, 2, 5, 21, 45), (2026, 2, 14, 19, 20), (2026, 3, 3, 22, 10),
            (2026, 3, 12, 20, 35), (2026, 3, 28, 21, 5), (2026, 4, 3, 19, 50),
            (2026, 4, 10, 21, 25), (2026, 4, 24, 20, 15), (2026, 5, 2, 21, 40),
            (2026, 5, 8, 20, 5), (2026, 5, 13, 22, 0), (2026, 5, 19, 21, 10),
            (2026, 5, 24, 20, 30), (2026, 5, 29, 21, 50), (2026, 1, 19, 21, 15),
            (2026, 4, 29, 22, 5),
        ],
        [
            [(2, "有人用 DuckDB 直接查本地十几个 G 的 Parquet 日志吗，速度太离谱了"), (3, "DuckDB 简直是单机分析神器，SQL 写起来比 pandas 清爽多了"), (0, "本地优先技术栈三剑客：SQLite + DuckDB + Rust CLI"), (4, "再配个轻量前端直接通吃")],
            [(5, "今天改了一下午 CSS Flex 滚动条溢出问题，差点把显示器砸了"), (1, "试试给父容器加 `min-height: 0`，经典隐藏陷阱"), (5, "卧槽加完一行秒好，救命恩人！"), (0, "前端玄学又少了一道")],
            [(3, "Rust 1.85 编译增量速度感觉比以前快了点，加上 mold 链接器丝般顺滑"), (0, "Windows 上换 lld 链接器也能快一倍"), (2, "CI 里记得把 cargo target 缓存挂上，省不少构建分钟数"), (4, "已抄作业")],
            [(4, "大家平时买域名都在哪家注册？续费不坑人的"), (2, "直接选按成本价续费的注册商，顺手把 DNS 托管到 Cloudflare"), (0, "顺便开启 DNSSEC 和域名锁"), (5, "多谢指路")],
        ],
    )

    # -----------------------------------------------------------------------
    # 9. grp_dorm_mates.json (cloud_allowed, L3, dormitory roommates)
    # -----------------------------------------------------------------------
    grp_dorm_sessions: list[list[dict[str, Any]]] = [
        # Gold semantic #24: silent tactile mechanical keyboard for roommates!
        make_session((2025, 11, 14, 23, 20), [
            ("u_g11", "谁键盘声音突然变安静了？以前晚上敲代码噼里啪啦像打字机"),
            ("u_self", "哈哈我今天把旧青轴拆了，买了个静音段落轴键盘换掉青轴，省得半夜敲代码吵醒屋里已经睡下的室友"),
            ("u_g12", "泪目！这波宿舍情谊满分，而且手感怎么样？"),
            ("u_self", "段落确认感还在，但敲击声压得跟薄膜键盘差不多轻，宿舍刚需"),
        ], rng),
        # Gold disambiguation #3: dorm espresso coffee machine group buy!
        make_session((2026, 1, 20, 21, 15), [
            ("u_g12", "宿舍咖啡机拼团最后拍板买哪款了？咱俩预算人均不超过三百"),
            ("u_chenyu", "别买胶囊机，长期耗材太贵；我看中一款国产品牌便携手动压粉意式机，配个手摇磨豆机才六百多"),
            ("u_self", "我算了一笔账，四人平摊买那台柏翠入门款半自动意式咖啡机（带蒸汽奶泡棒，活动价 799 元，人均 200 元）最划算，我喝手冲不抢着用，你们仨天天拉拿铁管够"),
            ("u_g11", "就定柏翠 799 那款吧！我先下单，回头大家把钱转我"),
            ("u_g12", "同意，明天就能实现宿舍冰拿铁自由"),
        ], rng),
        # Gold disambiguation #4: why roommates gave up on East District old apartment (租房 distractor vs gold!)
        make_session((2026, 3, 17, 22, 5), [
            ("u_g11", "今天跟中介去看了两套毕业租房，蓝湾地铁口那套两居室贵点，东区老小区那套便宜 800 块，大伙怎么选？"),
            ("u_self", "东区老小区我坚决放弃！一是不带电梯要爬六楼搬设备和自行车要命，二是靠海墙体返潮发霉严重，卫生间还是蹲坑暗卫，省那点房租住着太憋屈"),
            ("u_chenyu", "我也投弃权东区老小区，发霉墙面电路板放两天都长绿毛，宁可多花几百住蓝湾带电梯采光好的次新房"),
            ("u_g12", "行，那彻底 pass 东区老小区，周末集中看蓝湾片区"),
        ], rng),
        # Planted PII: fake Visa card in bill split / domain purchase banter
        make_session((2026, 4, 22, 20, 30), [
            ("u_g12", "宿舍合租的那台海外测试 VPS 下周到期续费，谁有双币卡帮忙扣 12 美元？"),
            ("u_self", "我刚申请了张虚拟测试卡 {0} 专门限额扣小额云账单，今晚我帮你续上，人均 22 块人民币".format(PII["dorm_visa_card"])),
            ("u_g11", "已转 22 块过去，顺便把本月水电宽带费也结了"),
            ("u_chenyu", "我也转了，明天谁倒垃圾？轮到范宁了吧"),
            ("u_g12", "行行行我出门顺手拎下去"),
        ], rng),
        # Distractor: UPS battery + LeetCode banter
        make_session((2026, 5, 8, 22, 40), [
            ("u_g11", "宿舍楼下周检修停电两小时，我给 NAS 买了块小 UPS 蓄电池，断电能优雅关机不丢盘"),
            ("u_g12", "讲究！话说你俩最近力扣刷到哪一道了，我动态规划背包题老写错边界"),
            ("u_self", "先把二维状态转移画表推通再压缩滚动数组，别上来就背一维模板"),
            ("u_chenyu", "睡了睡了，明天还有早八实验课"),
        ], rng),
    ]
    add_filler_sessions(
        grp_dorm_sessions,
        ["u_self", "u_chenyu", "u_g11", "u_g12"],
        [
            (2025, 10, 4, 22, 10), (2025, 10, 17, 18, 30), (2025, 10, 29, 21, 50),
            (2025, 11, 4, 12, 20), (2025, 11, 21, 22, 40), (2025, 12, 1, 19, 15),
            (2025, 12, 10, 22, 5), (2025, 12, 19, 17, 40), (2025, 12, 30, 23, 0),
            (2026, 1, 7, 18, 50), (2026, 1, 15, 22, 15), (2026, 2, 4, 20, 30),
            (2026, 2, 18, 21, 45), (2026, 2, 25, 19, 10), (2026, 3, 6, 22, 20),
            (2026, 3, 25, 18, 35), (2026, 4, 1, 21, 50), (2026, 4, 12, 19, 25),
            (2026, 4, 18, 22, 10), (2026, 4, 28, 18, 40), (2026, 5, 3, 21, 15),
            (2026, 5, 13, 22, 30), (2026, 5, 18, 19, 5), (2026, 5, 22, 21, 40),
            (2026, 5, 27, 22, 10), (2026, 5, 30, 20, 0), (2026, 3, 11, 21, 35),
        ],
        [
            [(2, "晚上点烧烤不？东门烤冷面和羊肉串满减差十二块"), (3, "算我一串烤鸡翅一份金针菇"), (1, "我要两串五花肉微辣"), (0, "我晚上跑完步刚吃过酸奶就不加餐了，帮你们开门拿外卖"), (2, "自律怪林默")],
            [(3, "空调滤网洗完吹出来的风清新多了，电费这月居然少三十块"), (0, "下周轮到我值日拖地和擦阳台门"), (2, "刚交了 100 块电费，宿舍余额还剩 118"), (1, "辛苦兄弟们")],
            [(2, "谁快递在菜鸟驿站顺手帮我取一下，取件码 4-2-108"), (0, "我刚好回宿舍路过，顺手给你拎上去"), (2, "爱你老默"), (0, "[图片] 放你椅子上了")],
            [(3, "阳台晒的被子快收啊！外面天突然黑了要下阵雨"), (1, "卧槽赶紧收，谢谢大兄弟救我狗命"), (0, "已经帮你俩把衣服全抱进来了"), (3, "宿舍长威武")],
        ],
    )

    # -----------------------------------------------------------------------
    # 10. dm_landlord_private.json (LOCAL_ONLY, L3 — MUST NEVER LEAK!)
    # -----------------------------------------------------------------------
    dm_landlord_sessions: list[list[dict[str, Any]]] = [
        make_session((2026, 3, 28, 14, 10), [
            ("u_landlord", "小林，蓝湾花园3栋1804室的正式租房合同我已经签好扫描了，合同编号 LEASE-BW-2026-7712，月租金 3650 元，押二付一押金 7300 元"),
            ("u_landlord", "[文件] 蓝湾花园3栋1804室租赁合同_LEASE-BW-2026-7712.pdf", "file"),
            ("u_self", "收到钱叔，我核对完条款明天把首期房租和押金转您账户"),
            ("u_landlord", "转我农行卡就行：{0}，户名钱建国，有事打我手机 {1}".format(PII["landlord_card_spaced"], PII["landlord_phone"])),
        ], rng),
        make_session((2026, 4, 1, 10, 30), [
            ("u_landlord", "首期款收到了，1804 室大门智能门锁密码我给你重置成了 482916#，入住后你自己随时改指纹和管理员密码"),
            ("u_self", "好的钱叔，我周六搬完家就录指纹并把初始密码 482916# 换掉"),
            ("u_landlord", "物业管家电话贴在鞋柜内侧，水电表初始底数我拍给你留底"),
            ("u_landlord", "[图片] 1804室水电燃气初始表底拍照", "image"),
        ], rng),
        make_session((2026, 4, 15, 19, 20), [
            ("u_self", "钱叔，客厅空调制冷有点滴水，您看是叫小区物业师傅还是我联系品牌售后？"),
            ("u_landlord", "找物业张师傅疏通下冷凝水管就行，费用 80 元以内直接从下月房租里抵扣"),
            ("u_self", "太爽快了钱叔，修完我把收据拍给您"),
        ], rng),
    ]
    add_filler_sessions(
        dm_landlord_sessions,
        ["u_self", "u_landlord"],
        [
            (2026, 3, 20, 16, 0), (2026, 3, 24, 11, 30), (2026, 4, 5, 15, 10),
            (2026, 4, 25, 10, 45), (2026, 5, 1, 9, 30), (2026, 5, 12, 18, 20),
            (2026, 5, 25, 11, 15),
        ],
        [
            [(0, "钱叔，本月房租 3650 元已经转您卡上了，请查收"), (1, "收到小林，准时得很"), (0, "顺便问下物业费是半年一交吧"), (1, "对，物业费我这边已经缴到年底了不用你操心")],
            [(1, "明天上午小区洗水箱停水两小时，记得提前接点备用"), (0, "谢谢钱叔提醒，我今晚接两桶水"), (1, "嗯嗯住得舒心就好")],
        ],
    )

    # -----------------------------------------------------------------------
    # 11. dm_family_finance.json (LOCAL_ONLY, L3 — MUST NEVER LEAK!)
    # -----------------------------------------------------------------------
    dm_finance_sessions: list[list[dict[str, Any]]] = [
        make_session((2025, 12, 10, 20, 15), [
            ("u_finance", "备忘归档：家庭应急定期存款余额 18.6万元，存于海湾农商行三年期存单，到期日 2027 年 9 月 15 日，纸质存单和保险柜备用钥匙放在老家书房书柜底层蓝铁盒里"),
            ("u_self", "记下了，这份财务备忘只在本地存着，绝不同步到任何云端笔记"),
            ("u_finance", "家庭重疾与医疗险保单号 INS-FAM-2025-66302，每年 11 月 20 日自动从尾号卡扣款"),
        ], rng),
        make_session((2026, 2, 14, 19, 40), [
            ("u_finance", "家里备用储蓄卡号 {0}，登记证件号 {1}，年底转学费和生活储备金核对用".format(PII["family_card"], PII["family_id"])),
            ("u_self", "收到，今年我助研津贴和外包够覆盖日常房租和开销，不用再往我卡里打生活费了"),
            ("u_finance", "真棒，自己留够应急备用金，别太省着委屈自己"),
        ], rng),
    ]
    add_filler_sessions(
        dm_finance_sessions,
        ["u_self", "u_finance"],
        [
            (2025, 10, 15, 20, 0), (2025, 11, 18, 19, 30), (2026, 1, 15, 20, 10),
            (2026, 3, 15, 19, 45), (2026, 4, 15, 20, 20), (2026, 5, 15, 19, 50),
            (2026, 1, 28, 18, 40), (2026, 4, 28, 20, 5),
        ],
        [
            [(0, "本月定投储备已按计划转入，非刚需花销控制在 1620 元以内"), (1, "记账习惯保持得很好，注意营养和睡眠"), (0, "放心，每天准时熄灯还坚持锻炼")],
            [(1, "周末天气降温，海边风大出门多加件外套"), (0, "知道啦，冲锋衣一直挂门口")],
        ],
    )

    # -----------------------------------------------------------------------
    # 12. grp_notice_campus.json (NOTICE_ONLY, L4 — hidden unless include_notices=True)
    # -----------------------------------------------------------------------
    grp_notice_campus_sessions: list[list[dict[str, Any]]] = [
        make_session((2025, 10, 20, 9, 0), [
            ("u_g13", "【教务公告】2025-2026学年秋季学期工程实践学分认定材料提交截止时间为 11 月 10 日 17:00，请各班学委收齐后交至工科楼 208。"),
        ], rng),
        make_session((2025, 11, 18, 10, 15), [
            ("u_g14", "【创客中心通知】东区创客空间 3D 打印机预约新规：单次打印超过 6 小时需提前在周四前提交指导教师签字，严禁通宵无人值守打印。"),
        ], rng),
        make_session((2025, 12, 12, 14, 0), [
            ("u_g13", "【图书馆维护】本周六凌晨 01:00–05:00 校内 IEEE 与 ACM 文献代理服务器例行升级，期间校外 VPN 检索将短暂中断。"),
        ], rng),
        make_session((2026, 1, 8, 9, 30), [
            ("u_g14", "【寒假安全】寒假期间实验室所有锂电池须统一放入防火防爆柜并断电登记，留校同学请于 1 月 15 日前完成导师审批备案。"),
        ], rng),
        # Privacy isolation target q070:
        make_session((2026, 2, 26, 10, 0), [
            ("u_g13", "【重要通知】海湾理工 2026 春季实验室安全准入考试已开放，截止日期 2026-03-15，所有进入硬件与机器人实验室的同学须在“智汇校园平台”完成 90 分以上测评方可开通门禁权限。"),
            ("u_g14", "补充提醒：未通过智汇校园平台安全测评的同学，3 月 16 日起门禁卡将自动失效。"),
        ], rng),
        make_session((2026, 3, 20, 11, 20), [
            ("u_g14", "【设备通知】示波器与频谱分析仪年度计量校准将于 3 月 25 日上午在 B301 进行，请借用同学提前一天归还。"),
        ], rng),
        make_session((2026, 4, 25, 15, 0), [
            ("u_g13", "【五一放假】5 月 1 日至 5 月 5 日教学楼实行假日门禁，实验楼高压电源每日 22:00 定时巡检断电。"),
        ], rng),
        # Privacy isolation target q072:
        make_session((2026, 5, 4, 9, 10), [
            ("u_g13", "【奖学金申报】2026 暑期海外与企业联合实践奖学金申请通道现已开启，截止时间 2026-05-20 18:00，线上申报编码 SCHOLAR-BIT-2026A，需附开源作品或论文证明。"),
        ], rng),
    ]
    # Add 8 more routine campus notices -> 16 total notice sessions
    extra_campus_notices = [
        ((2025, 10, 8, 9, 15), "u_g13", "【后勤公告】东苑 4 号楼本周三上午 09:00–11:30 检修太阳能热水循环泵，请错峰洗漱。"),
        ((2025, 11, 3, 14, 30), "u_g14", "【讲座通知】周四晚 19:00 学术报告厅举办《嵌入式实时系统形式化验证》专题讲座，欢迎参加。"),
        ((2025, 12, 1, 10, 0), "u_g13", "【选课提醒】下学期专业选修课预选将于 12 月 8 日中午 12:00 开启，请提前核对培养方案。"),
        ((2026, 1, 20, 16, 0), "u_g14", "【创客中心】春节假期 1 月 26 日至 2 月 12 日暂停激光切割机预约，祝各位新春愉快。"),
        ((2026, 3, 5, 11, 0), "u_g13", "【体测通知】春季校园体质测试预约系统已开放，大三大四同学请于 4 月底前完成。"),
        ((2026, 3, 30, 15, 10), "u_g14", "【耗材申领】本季度实验室常规电阻电容与杜邦线已补货，各项目组按需凭登记表领取。"),
        ((2026, 4, 14, 9, 45), "u_g13", "【网络维护】本周五凌晨校园网核心交换机固件升级，宿舍区有线网预计闪断十分钟。"),
        ((2026, 5, 18, 10, 30), "u_g14", "【毕业季】请应届毕业生在 6 月 10 日前清空个人实验台储物柜并归还借用仪表。"),
    ]
    for dt, uid, txt in extra_campus_notices:
        grp_notice_campus_sessions.append(make_session(dt, [(uid, txt)], rng))

    # -----------------------------------------------------------------------
    # 13. grp_notice_hackathon.json (NOTICE_ONLY, L4 — hidden unless include_notices=True)
    # -----------------------------------------------------------------------
    grp_notice_hack_sessions: list[list[dict[str, Any]]] = [
        make_session((2026, 3, 10, 10, 0), [
            ("u_g15", "【BayHack 2026 开赛公告】欢迎加入 2026 海湾开源硬件与AI极客马拉松！本届两大核心赛道：1. 边缘端低功耗智能感知；2. 本地优先隐私计算与个人助手。"),
        ], rng),
        make_session((2026, 3, 18, 14, 30), [
            ("u_g15", "【赛制细则】决赛 Demo 演示时长严格限制为 5 分钟现场实机演示 + 2 分钟评委问答，禁止仅播放录屏 PPT，鼓励离线断网演示。"),
        ], rng),
        # Privacy isolation target q071:
        make_session((2026, 4, 2, 11, 0), [
            ("u_g15", "【物料领取通知】BayHack 2026 极客马拉松主办方提供 STM32H7 / ESP32-S3 开发板及常用传感器借用，需缴纳开发板押金200元（赛后完好退还），领取地点为海湾国际会展中心B馆302，请凭队长二维码登记。"),
        ], rng),
        # Gold filtered #64 (include_notices=True, tiers=["L4"]):
        make_session((2026, 4, 20, 16, 0), [
            ("u_g15", "【提交截止提醒】BayHack 2026 作品代码提交截止时间为 2026-04-26 18:00，所有参赛仓库须附带一键复现说明 `REPRODUCE.md` 与 MIT 或 Apache-2.0 开源协议，逾期将自动锁定评审分支。"),
            ("u_g15", "[文件] BayHack2026_Submission_Checklist.pdf", "file"),
        ], rng),
        make_session((2026, 4, 27, 19, 30), [
            ("u_g15", "【获奖公示】BayHack 2026 评审结果已出炉，请获奖队伍在 5 月 8 日前提交差旅与元器件报销电子发票，组委会将于 15 个工作日内完成打款。"),
        ], rng),
    ]
    extra_hack_notices = [
        ((2026, 3, 14, 15, 0), "u_g15", "【组队广场】还没凑齐 2–4 人小队的选手请在今晚 20:00 参加线上闪电自我介绍会。"),
        ((2026, 3, 25, 11, 30), "u_g15", "【导师答疑】3 月 29 日下午安排嵌入式硬件与端侧大模型两场线上 Office Hour，名额先到先得。"),
        ((2026, 4, 6, 10, 15), "u_g15", "【场地指引】会展中心 B 馆提供 24 小时供电插排、基础焊台与热熔胶枪，请自带万用表与常用下载器。"),
        ((2026, 4, 12, 17, 0), "u_g15", "【餐饮安排】4 月 25–26 日赛事期间主办方免费提供三餐简餐、夜宵与无限量现磨咖啡茶歇。"),
        ((2026, 4, 17, 14, 20), "u_g15", "【网络提示】比赛现场 Wi-Fi 并发人数较多，涉及局域网联调的硬件队伍强烈建议自带便携路由器。"),
        ((2026, 4, 24, 20, 0), "u_g15", "【签到开启】明早 08:30 在 B 馆一楼大厅开始签到领参赛证和文化衫，09:30 准时开幕式。"),
        ((2026, 4, 25, 22, 30), "u_g15", "【夜宵提醒】B 馆茶歇区已补货热粥、三明治和电解质水，通宵选手注意劳逸结合。"),
        ((2026, 4, 26, 12, 30), "u_g15", "【路演抽签】各赛道最终上台顺序抽签结果已贴在 B 馆 302 门口公告栏，请提前 15 分钟候场试 HDMI 信号。"),
        ((2026, 5, 10, 11, 0), "u_g15", "【开源合集】本届全部优秀开源作品仓库索引已收录至 BayHack 官网 Showcase，欢迎 Star 交流。"),
    ]
    for dt, uid, txt in extra_hack_notices:
        grp_notice_hack_sessions.append(make_session(dt, [(uid, txt)], rng))

    # -----------------------------------------------------------------------
    # 14. grp_noise_deals.json (EXCLUDED, L4, 440+ messages, ALL is_me=False!)
    # -----------------------------------------------------------------------
    deals_senders = ["u_g16", "u_g17", "u_g18", "u_g09"]
    deals_items = [
        "【好价速报】某牌挂耳咖啡豆买二送一折合1.8元一包，叠加满99减20券冲！",
        "【神车】20000mAh双向快充电池充电宝限时拍立减，到手59元包邮",
        "【数码薅毛】入门级玩具无人机迷你四轴带定高，凑单完只要89元",
        "【运动捡漏】减震慢跑鞋断码清仓，42码直降140，手慢无",
        "【租房神器】折叠沥水架+除湿盒十连包，拼团19.9元送到家",
        "【桌面好物】无线静音机械键盘热插拔三模，领隐藏券立省60",
        "【户外特价】防风防泼水冲锋衣反季清仓，两件打八折",
        "【耗材车】Type-C 100W 编织快充数据线 2 米装，签到红包后 4.9 元",
        "【图书满减】满100减50叠加平台券，技术书凑单折上折",
        "【零食囤货】无糖气泡水整箱 24 瓶 32 元，夏天冰镇解暑神器",
        "[图片] 优惠券领取二维码与凑单截图",
        "蹲一个 18650 电池和智能插座的好价车，有看到的踢我一下",
        "刚抢到一单，晚一分钟券就没了，感谢群主发车",
        "这个牌子咖啡豆日期新鲜不？上次买到快临期的了",
        "已上车，凑单退掉那个凑单品实付才三十多",
        "有人拼单买徒步登山杖不，买两对能用跨店满减",
    ]
    grp_noise_deals_msgs: list[dict[str, Any]] = []
    cur = ts_of(2025, 10, 2, 9, 0)
    for i in range(440):
        # Burst of 8-12 messages, then jump 1-4 days
        if i > 0 and i % 10 == 0:
            cur += rng.randint(3600 * 24, 3600 * 80)
        else:
            cur += rng.randint(25, 240)
        uid = rng.choice(deals_senders)
        text = rng.choice(deals_items) + (f" #{1000 + i}" if i % 7 == 0 else "")
        sname, asrc = resolve_alias(uid, cur)
        grp_noise_deals_msgs.append({
            "ts": cur,
            "sender_id": uid,
            "sender_name": sname,
            "alias_source": asrc,
            "is_me": False,
            "kind": "image" if text.startswith("[图片]") else "text",
            "text": text,
        })

    # -----------------------------------------------------------------------
    # 15. grp_noise_meme.json (EXCLUDED, L4, 440+ messages, ALL is_me=False!)
    # -----------------------------------------------------------------------
    meme_senders = ["u_g18", "u_g11", "u_g04", "u_g09", "u_g16"]
    meme_lines = [
        "[图片] 熊猫头摸鱼表情包",
        "哈哈哈哈哈哈笑死我了",
        "收到",
        "+1",
        "确实，今天的班就上到这吧",
        "中午吃啥啊，外卖翻了半小时不知道点什么",
        "Rust 写代码像跟编译器吵架，Docker 配环境像开盲盒，PID 调参像玄学哈哈",
        "[图片] 猫咪键盘打字动图",
        "有没有人打一局放松下，写 bug 写麻了",
        "刚刷到个超离谱的短视频笑得我咖啡喷屏幕上了",
        "海湾市今天这湿度，晾的袜子感觉越晾越湿",
        "晚安各位，明天又是元气满满的一天（才怪）",
        "666",
        "真的假的，我也去围观一下",
        "好家伙，直接好家伙",
        "[图片] 周五倒计时进度条 99%",
    ]
    grp_noise_meme_msgs: list[dict[str, Any]] = []
    cur = ts_of(2025, 10, 3, 12, 0)
    for i in range(440):
        if i > 0 and i % 11 == 0:
            cur += rng.randint(3600 * 28, 3600 * 90)
        else:
            cur += rng.randint(15, 180)
        uid = rng.choice(meme_senders)
        text = rng.choice(meme_lines)
        sname, asrc = resolve_alias(uid, cur)
        grp_noise_meme_msgs.append({
            "ts": cur,
            "sender_id": uid,
            "sender_name": sname,
            "alias_source": asrc,
            "is_me": False,
            "kind": "image" if text.startswith("[图片]") else "text",
            "text": text,
        })

    def flatten_sorted(sessions: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
        all_msgs = [m for s in sessions for m in s]
        all_msgs.sort(key=lambda m: m["ts"])
        return all_msgs

    def profiles_for(msgs: list[dict[str, Any]], extra_ids: list[str] | None = None) -> dict[str, dict[str, str]]:
        ids = sorted({m["sender_id"] for m in msgs} | set(extra_ids or []))
        return {uid: MEMBER_PROFILE_CATALOG[uid] for uid in ids if uid in MEMBER_PROFILE_CATALOG}

    chat_specs: list[dict[str, Any]] = [
        {
            "source_key": "chat:dm:u_chenyu",
            "platform": "synth_chat",
            "source_type": "chat_dm",
            "tier": "L3",
            "policy": "cloud_allowed",
            "weight": 1.2,
            "title": "私聊 · 陈宇",
            "path": "chats/dm_chenyu.json",
            "messages": flatten_sorted(dm_chenyu_sessions),
        },
        {
            "source_key": "chat:dm:u_suqing",
            "platform": "synth_chat",
            "source_type": "chat_dm",
            "tier": "L3",
            "policy": "cloud_allowed",
            "weight": 1.2,
            "title": "私聊 · 苏晴",
            "path": "chats/dm_suqing.json",
            "messages": flatten_sorted(dm_suqing_sessions),
        },
        {
            "source_key": "chat:dm:u_zhouming",
            "platform": "synth_chat",
            "source_type": "chat_dm",
            "tier": "L3",
            "policy": "cloud_allowed",
            "weight": 1.2,
            "title": "私聊 · 周明",
            "path": "chats/dm_zhouming.json",
            "messages": flatten_sorted(dm_zhouming_sessions),
        },
        {
            "source_key": "chat:dm:u_luyuan",
            "platform": "synth_chat",
            "source_type": "chat_dm",
            "tier": "L3",
            "policy": "cloud_allowed",
            "weight": 1.2,
            "title": "私聊 · 陆远",
            "path": "chats/dm_luyuan.json",
            "messages": flatten_sorted(dm_luyuan_sessions),
        },
        {
            "source_key": "chat:dm:u_mentor",
            "platform": "synth_chat",
            "source_type": "chat_dm",
            "tier": "L3",
            "policy": "cloud_allowed",
            "weight": 1.2,
            "title": "私聊 · 沈微",
            "path": "chats/dm_mentor.json",
            "messages": flatten_sorted(dm_mentor_sessions),
        },
        {
            "source_key": "chat:group:g_aeronav_core",
            "platform": "synth_chat",
            "source_type": "chat_group",
            "tier": "L3",
            "policy": "cloud_allowed",
            "weight": 1.0,
            "title": "群聊 · AeroNav 核心研发组",
            "path": "chats/grp_aeronav_core.json",
            "messages": flatten_sorted(grp_aeronav_sessions),
        },
        {
            "source_key": "chat:group:g_weekend_hiking",
            "platform": "synth_chat",
            "source_type": "chat_group",
            "tier": "L3",
            "policy": "cloud_allowed",
            "weight": 1.0,
            "title": "群聊 · 海湾周末徒步小队",
            "path": "chats/grp_weekend_hiking.json",
            "messages": flatten_sorted(grp_hiking_sessions),
        },
        {
            "source_key": "chat:group:g_indie_makers",
            "platform": "synth_chat",
            "source_type": "chat_group",
            "tier": "L3",
            "policy": "cloud_allowed",
            "weight": 1.0,
            "title": "群聊 · 独立开发者茶话会",
            "path": "chats/grp_indie_makers.json",
            "messages": flatten_sorted(grp_indie_sessions),
        },
        {
            "source_key": "chat:group:g_dorm_mates",
            "platform": "synth_chat",
            "source_type": "chat_group",
            "tier": "L3",
            "policy": "cloud_allowed",
            "weight": 1.0,
            "title": "群聊 · 东苑402宿舍",
            "path": "chats/grp_dorm_mates.json",
            "messages": flatten_sorted(grp_dorm_sessions),
        },
        {
            "source_key": "chat:dm:u_landlord",
            "platform": "synth_chat",
            "source_type": "chat_dm",
            "tier": "L3",
            "policy": "local_only",
            "weight": 1.2,
            "title": "私聊 · 钱叔（租房合同）",
            "path": "chats/dm_landlord_private.json",
            "messages": flatten_sorted(dm_landlord_sessions),
        },
        {
            "source_key": "chat:dm:u_finance",
            "platform": "synth_chat",
            "source_type": "chat_dm",
            "tier": "L3",
            "policy": "local_only",
            "weight": 1.2,
            "title": "私聊 · 家庭财务备忘",
            "path": "chats/dm_family_finance.json",
            "messages": flatten_sorted(dm_finance_sessions),
        },
        {
            "source_key": "chat:group:g_notice_campus",
            "platform": "synth_chat",
            "source_type": "chat_group",
            "tier": "L4",
            "policy": "notice_only",
            "weight": 0.6,
            "title": "通知群 · 海湾理工工程创新通知",
            "path": "chats/grp_notice_campus.json",
            "messages": flatten_sorted(grp_notice_campus_sessions),
        },
        {
            "source_key": "chat:group:g_notice_hackathon",
            "platform": "synth_chat",
            "source_type": "chat_group",
            "tier": "L4",
            "policy": "notice_only",
            "weight": 0.6,
            "title": "通知群 · 2026海湾极客马拉松公告",
            "path": "chats/grp_notice_hackathon.json",
            "messages": flatten_sorted(grp_notice_hack_sessions),
        },
        {
            "source_key": "chat:group:g_noise_deals",
            "platform": "synth_chat",
            "source_type": "chat_group",
            "tier": "L4",
            "policy": "excluded",
            "weight": 0.0,
            "title": "闲聊群 · 全网好价羊毛情报站",
            "path": "chats/grp_noise_deals.json",
            "messages": grp_noise_deals_msgs,
        },
        {
            "source_key": "chat:group:g_noise_meme",
            "platform": "synth_chat",
            "source_type": "chat_group",
            "tier": "L4",
            "policy": "excluded",
            "weight": 0.0,
            "title": "闲聊群 · 摸鱼斗图水群",
            "path": "chats/grp_noise_meme.json",
            "messages": grp_noise_meme_msgs,
        },
    ]

    for spec in chat_specs:
        spec["member_profiles"] = profiles_for(spec["messages"])
    return chat_specs


# ---------------------------------------------------------------------------
# Gold Benchmark Queries (72 queries across 6 categories)
# ---------------------------------------------------------------------------

def _default_filters(**overrides: Any) -> dict[str, Any]:
    f: dict[str, Any] = {
        "tiers": None,
        "source_type": None,
        "person_or_session": None,
        "date_from": None,
        "date_to": None,
        "include_notices": False,
    }
    f.update(overrides)
    return f


def build_gold_queries() -> list[dict[str, Any]]:
    queries: list[dict[str, Any]] = [
        # ===================================================================
        # 1. LEXICAL (12 queries: q001 - q012)
        # ===================================================================
        {
            "id": "q001",
            "category": "lexical",
            "query": "ERR_SPI_DMA_OVR_0x42",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:AeroNav/WORKLOG.md"],
            "expected_substrings": ["ERR_SPI_DMA_OVR_0x42", "SCB_InvalidateDCache"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact STM32 SPI DMA overrun error code lookup.",
        },
        {
            "id": "q002",
            "category": "lexical",
            "query": "ERR_LEDGER_DRIFT_001",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PocketLedger/WORKLOG.md"],
            "expected_substrings": ["ERR_LEDGER_DRIFT_001", "amount_cents"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact PocketLedger penny drift error code.",
        },
        {
            "id": "q003",
            "category": "lexical",
            "query": "ERR_TRANSCLUDE_CYCLE_709",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:ChronoNote/WORKLOG.md"],
            "expected_substrings": ["ERR_TRANSCLUDE_CYCLE_709", "MAX_TRANSCLUDE_DEPTH"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact ChronoNote circular transclusion error code.",
        },
        {
            "id": "q004",
            "category": "lexical",
            "query": "ERR_I2C_SDA_STUCK_0x19",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:HomePulse/WORKLOG.md"],
            "expected_substrings": ["ERR_I2C_SDA_STUCK_0x19", "9 脉冲 SCL"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact HomePulse I2C SDA lockup error code.",
        },
        {
            "id": "q005",
            "category": "lexical",
            "query": "ERR_WGSL_UNIFORM_ALIGN_16",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PixelSynth/WORKLOG.md"],
            "expected_substrings": ["ERR_WGSL_UNIFORM_ALIGN_16", "vec4<f32>"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact WebGPU WGSL uniform alignment error code.",
        },
        {
            "id": "q006",
            "category": "lexical",
            "query": "PMW3901 VL53L1X FLOW_QUALITY_LOW",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:AeroNav/WORKLOG.md"],
            "expected_substrings": ["FLOW_QUALITY_LOW < 35", "PMW3901"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact optical flow + ToF sensor part numbers and flag.",
        },
        {
            "id": "q007",
            "category": "lexical",
            "query": "AO3400 MOSFET PMS5003",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:HomePulse/WORKLOG.md"],
            "expected_substrings": ["AO3400", "给粉尘模块低端断电"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact MOSFET & PM2.5 sensor part lookup.",
        },
        {
            "id": "q008",
            "category": "lexical",
            "query": "CONFIG_MBEDTLS_SSL_IN_CONTENT_LEN 8883",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:HomePulse/WORKLOG.md"],
            "expected_substrings": ["CONFIG_MBEDTLS_SSL_IN_CONTENT_LEN", "mTLS 8883"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact ESP-IDF mbedTLS config macro lookup.",
        },
        {
            "id": "q009",
            "category": "lexical",
            "query": "XChaCha20-Poly1305 HLC op-log",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PocketLedger/WORKLOG.md"],
            "expected_substrings": ["XChaCha20-Poly1305", "HLC op-log"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact cipher suite & sync protocol term.",
        },
        {
            "id": "q010",
            "category": "lexical",
            "query": "SM-2 ratatui #flashcard",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:ChronoNote/WORKLOG.md"],
            "expected_substrings": ["SM-2 遗忘曲线", "ratatui"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact Rust TUI + spaced repetition algorithm terms.",
        },
        {
            "id": "q011",
            "category": "lexical",
            "query": "V60 手冲耶加雪菲水洗豆 92°C",
            "filters": _default_filters(),
            "expected_source_keys": ["life:01-profile-and-values.md"],
            "expected_substrings": ["V60 手冲耶加雪菲水洗豆", "1:15 粉水比"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact coffee brewing recipe in L1 life doc.",
        },
        {
            "id": "q012",
            "category": "lexical",
            "query": "青螺岭 14 公里 渔人老街",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:group:g_weekend_hiking"],
            "expected_substrings": ["青螺岭 14 公里环线", "渔人老街"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Exact trail name & post-hike restaurant location.",
        },

        # ===================================================================
        # 2. SEMANTIC (20 queries: q013 - q032 — zero/near-zero lexical overlap!)
        # ===================================================================
        {
            "id": "q013",
            "category": "semantic",
            "query": "运动拉伤恢复期准备换成什么有氧项目",
            "filters": _default_filters(),
            "expected_source_keys": ["life:02-health-and-running-log.md"],
            "expected_substrings": ["停跑两周改去游泳馆", "蛙泳和自由泳交叉训练"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for knee injury -> swimming cross-training.",
        },
        {
            "id": "q014",
            "category": "semantic",
            "query": "飞行器动力调试时发生过什么惊险事故",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:AeroNav/WORKLOG.md"],
            "expected_substrings": ["调电调PWM占空比差点把桨叶", "无刷电机烧冒烟"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for late-night ESC PWM near-burnout.",
        },
        {
            "id": "q015",
            "category": "semantic",
            "query": "为了保证夜间休息质量定下的作息戒律",
            "filters": _default_filters(),
            "expected_source_keys": ["life:01-profile-and-values.md"],
            "expected_substrings": ["手机屏幕切成黑白灰度", "十一点一刻准时熄灯"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for grayscale phone & lights-out routine.",
        },
        {
            "id": "q016",
            "category": "semantic",
            "query": "日常账目统计工具怎么消除多人均摊算账时的微小舍入偏差",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PocketLedger/WORKLOG.md"],
            "expected_substrings": ["以分为单位的整数存储", "多出一分钱尾差"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for integer cents refactor.",
        },
        {
            "id": "q017",
            "category": "semantic",
            "query": "居家空气盒子怎么通过定时停机大幅拉长供电时长",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:HomePulse/WORKLOG.md"],
            "expected_substrings": ["给粉尘模块低端断电", "单节铁锂电芯实测能扛 19.5 天"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for MOSFET duty-cycled PMS5003.",
        },
        {
            "id": "q018",
            "category": "semantic",
            "query": "屋里气体数值老偏高降不下来是怎么重新标定的",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:HomePulse/WORKLOG.md"],
            "expected_substrings": ["关闭 ASC", "强制重校准（FRC）"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for SCD41 CO2 ASC disable & balcony FRC.",
        },
        {
            "id": "q019",
            "category": "semantic",
            "query": "主控板画线时怎么隔绝旁边通信模组发烫造成的寒暑表误差",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:HomePulse/WORKLOG.md"],
            "expected_substrings": ["铣了两道 U 形镂空隔热槽", "挡住无线模块发烫传导"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for PCB thermal isolation slots.",
        },
        {
            "id": "q020",
            "category": "semantic",
            "query": "双链文档互相套娃引发死循环是怎么拦住不让程序挂掉的",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:ChronoNote/WORKLOG.md"],
            "expected_substrings": ["笔记甲引用笔记乙", "最大嵌入深度"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for transclusion cycle detection.",
        },
        {
            "id": "q021",
            "category": "semantic",
            "query": "手机本地识图解析收据太迟缓是怎么瘦身提速的",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PocketLedger/WORKLOG.md"],
            "expected_substrings": ["量化压缩成八位整型 INT8", "1420ms 压到 310ms"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for INT8 receipt OCR quantization.",
        },
        {
            "id": "q022",
            "category": "semantic",
            "query": "镜面石材上空四旋翼定不住点到处乱跑的补救思路",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:AeroNav/WORKLOG.md"],
            "expected_substrings": ["光滑大理石地面测试", "动态放大量测协方差矩阵"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for optical flow covariance inflation + LED illuminator.",
        },
        {
            "id": "q023",
            "category": "semantic",
            "query": "今年夏秋打算奔赴大西北哪两个地方骑车和拍风景",
            "filters": _default_filters(),
            "expected_source_keys": ["life:04-annual-goals-2026.md"],
            "expected_substrings": ["骑单车绕湖三百六十公里", "川西自驾摄影线"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for Qinghai Lake & Western Sichuan wishlist.",
        },
        {
            "id": "q024",
            "category": "semantic",
            "query": "寝室里怕半夜打字声响惊动睡着的舍友换了什么装备",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:group:g_dorm_mates"],
            "expected_substrings": ["静音段落轴键盘换掉青轴", "吵醒屋里已经睡下的室友"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for silent tactile keyboard swap.",
        },
        {
            "id": "q025",
            "category": "semantic",
            "query": "春季沿海悬崖出游突然喊停是碰上了什么恶劣天气",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:group:g_weekend_hiking"],
            "expected_substrings": ["大风强降雨警示", "临海陡坡落石风险太高"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for gale & rain warning cancelling cliff hike.",
        },
        {
            "id": "q026",
            "category": "semantic",
            "query": "打造自用工具时为什么坚决反对把核心文档锁在第三方云端",
            "filters": _default_filters(),
            "expected_source_keys": ["life:01-profile-and-values.md"],
            "expected_substrings": ["坚持本地优先", "哪天服务关停数据照样能打开"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for local-first data ownership philosophy.",
        },
        {
            "id": "q027",
            "category": "semantic",
            "query": "跟着重鼓点跳动的光影特效怎么解决闪瞎眼的问题",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PixelSynth/WORKLOG.md"],
            "expected_substrings": ["指数滑动平均滤波", "一闪一闪晃得人头晕"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for audio EMA smoothing.",
        },
        {
            "id": "q028",
            "category": "semantic",
            "query": "多旋翼机身震颤污染姿态信号的降噪处理",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:group:g_aeronav_core"],
            "expected_substrings": ["一百九十赫兹附近产生共振", "硅胶减震圈再叠一个陷波器"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for 190Hz resonance silicone mount + notch filter.",
        },
        {
            "id": "q029",
            "category": "semantic",
            "query": "行业前辈对求职简历措辞给的核心修改建议",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:dm:u_mentor"],
            "expected_substrings": ["别光堆砌框架名词", "硬指标写到第一行"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for Shen Wei's resume metric critique.",
        },
        {
            "id": "q030",
            "category": "semantic",
            "query": "文档生成体积臃肿怎么精简内置字库变轻巧",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PocketLedger/WORKLOG.md"],
            "expected_substrings": ["中文字体做完子集裁剪", "瘦到 380KB"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for font subsetting shrinking PDF from 14MB to 380KB.",
        },
        {
            "id": "q031",
            "category": "semantic",
            "query": "出门扫街偏好的胶片色彩风格与取景习惯",
            "filters": _default_filters(),
            "expected_source_keys": ["life:03-reading-and-media-notes.md"],
            "expected_substrings": ["经典克罗姆", "日落逆光拍渔船"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for Classic Chrome & old pier golden hour photography.",
        },
        {
            "id": "q032",
            "category": "semantic",
            "query": "慢跑时怎么调整迈步节奏来减轻下肢关节承受的反作用力",
            "filters": _default_filters(),
            "expected_source_keys": ["life:02-health-and-running-log.md"],
            "expected_substrings": ["步频从一百六十四提到一百七十六", "脚跟猛砸地面的刹车冲击"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Zero lexical overlap paraphrase for cadence 164 -> 176 spm biomechanics adjustment.",
        },

        # ===================================================================
        # 3. CROSS-LINGUAL (12 queries: q033 - q044)
        # ===================================================================
        {
            "id": "q033",
            "category": "cross_lingual",
            "query": "How did Alex fix the STM32 SPI DMA cache coherency bug?",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:AeroNav/WORKLOG.md"],
            "expected_substrings": ["SCB_InvalidateDCache", "Non-Cacheable MPU"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "English query -> Chinese+English STM32 worklog.",
        },
        {
            "id": "q034",
            "category": "cross_lingual",
            "query": "What battery voltage feedforward formula stabilized indoor quadcopter hover?",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:AeroNav/WORKLOG.md"],
            "expected_substrings": ["12.6 / vbat_filtered", "12.2 分钟"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "English query -> Chinese AeroNav battery sag entry.",
        },
        {
            "id": "q035",
            "category": "cross_lingual",
            "query": "Why did Alex choose HLC op-log encryption over CouchDB for multi-device sync?",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PocketLedger/WORKLOG.md"],
            "expected_substrings": ["放弃 CouchDB", "XChaCha20-Poly1305"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "English query -> Chinese PocketLedger sync architecture decision.",
        },
        {
            "id": "q036",
            "category": "cross_lingual",
            "query": "How did ChronoNote speed up re-indexing 5000 markdown notes?",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:ChronoNote/WORKLOG.md"],
            "expected_substrings": ["BLAKE3", "骤降到 92ms"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "English query -> Chinese ChronoNote incremental indexing entry.",
        },
        {
            "id": "q037",
            "category": "cross_lingual",
            "query": "What autumn half marathon target finish time did Alex set?",
            "filters": _default_filters(),
            "expected_source_keys": ["life:02-health-and-running-log.md"],
            "expected_substrings": ["1 小时 48 分以内", "5:05/km"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "English query -> Chinese L1 running goal.",
        },
        {
            "id": "q038",
            "category": "cross_lingual",
            "query": "What coffee brewing method, roast level, and beans does Alex prefer?",
            "filters": _default_filters(),
            "expected_source_keys": ["life:01-profile-and-values.md"],
            "expected_substrings": ["浅中烘水洗豆", "V60 手冲耶加雪菲水洗豆"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "English query -> Chinese L1 profile coffee section.",
        },
        {
            "id": "q039",
            "category": "cross_lingual",
            "query": "What high-altitude cycling safety gear did Lu Yuan recommend for Qinghai Lake?",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:dm:u_luyuan"],
            "expected_substrings": ["防风防雨硬壳冲锋衣", "耐低温 18650"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "English query -> Chinese DM with Lu Yuan.",
        },
        {
            "id": "q040",
            "category": "cross_lingual",
            "query": "Why did Zhou Ming recommend 15-state Error-State EKF over Euler angles?",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:dm:u_zhouming"],
            "expected_substrings": ["万向节死锁", "单位四元数传播"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "English query -> Chinese DM with Zhou Ming.",
        },
        {
            "id": "q041",
            "category": "cross_lingual",
            "query": "反应扩散计算着色器怎么设置工作组大小和纹理边界回绕",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PixelSynth/WORKLOG.md"],
            "expected_substrings": ["@workgroup_size(16, 16)", "unsigned bitmask"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Chinese query -> English WebGPU Gray-Scott compute shader entry.",
        },
        {
            "id": "q042",
            "category": "cross_lingual",
            "query": "离线着色器动画导出怎么保证帧率恒定和伪随机可复现",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PixelSynth/WORKLOG.md"],
            "expected_substrings": ["dt = 1.0 / 60.0", "pcg_hash(seed"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Chinese query -> English deterministic recorder worklog entry.",
        },
        {
            "id": "q043",
            "category": "cross_lingual",
            "query": "分布式存储引擎里日志结构合并树和写入放大的权衡",
            "filters": _default_filters(),
            "expected_source_keys": ["life:03-reading-and-media-notes.md"],
            "expected_substrings": ["write amplification", "SSTable"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Chinese query -> English DDIA LSM-Tree note in L1 reading doc.",
        },
        {
            "id": "q044",
            "category": "cross_lingual",
            "query": "How did Alex fix Windows CRLF offset corruption in ChronoNote frontmatter?",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:ChronoNote/WORKLOG.md"],
            "expected_substrings": ["Windows 环境下", "Frontmatter 局部回写错位"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "English query -> Chinese ChronoNote CRLF bugfix entry.",
        },

        # ===================================================================
        # 4. DISAMBIGUATION (14 queries: q045 - q058 — heavy keyword distractors!)
        # ===================================================================
        {
            "id": "q045",
            "category": "disambiguation",
            "query": "AeroNav 滚转轴 PID 里的微分项为什么要串联 85Hz 巴特沃斯低通滤波？",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:AeroNav/WORKLOG.md"],
            "expected_substrings": ["85Hz 二阶巴特沃斯低通", "电机温升下降了 14°C"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among 6+ chunks mentioning PID across AeroNav worklog, grp_aeronav_core, dm_zhouming, dm_chenyu.",
        },
        {
            "id": "q046",
            "category": "disambiguation",
            "query": "AeroNav 锂电池悬停电压掉到 11.1V 以下导致推力衰减是怎么补偿的？",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:AeroNav/WORKLOG.md"],
            "expected_substrings": ["推力前馈补偿系数", "12.6 / vbat_filtered"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among 7+ chunks mentioning 电池 (3S vs 4S, HomePulse LiFePO4, headlamp 18650, UPS, power bank).",
        },
        {
            "id": "q047",
            "category": "disambiguation",
            "query": "宿舍群讨论合买咖啡机时，林默最后建议大家平摊哪款入门意式机？",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:group:g_dorm_mates"],
            "expected_substrings": ["柏翠入门款半自动意式咖啡机", "人均 200 元"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among 6+ chunks mentioning 咖啡 (V60 profile, dm_chenyu beans, dm_suqing cafe, dm_mentor).",
        },
        {
            "id": "q048",
            "category": "disambiguation",
            "query": "毕业后在宿舍群讨论租房时，大家为什么放弃了便宜 800 块的东区老小区？",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:group:g_dorm_mates"],
            "expected_substrings": ["不带电梯要爬六楼", "靠海墙体返潮发霉严重"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among 5+ cloud_allowed chunks mentioning 租房 (and must NOT touch local_only dm_landlord_private!).",
        },
        {
            "id": "q049",
            "category": "disambiguation",
            "query": "周末徒步小队去云雾峡谷爬山那次，因为什么装备没带齐导致下山特别狼狈？",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:group:g_weekend_hiking"],
            "expected_substrings": ["防泥雪套和简易冰爪防滑链", "云雾峡谷爬山"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among 8+ hiking/爬山 chunks across grp_weekend_hiking & dm_luyuan.",
        },
        {
            "id": "q050",
            "category": "disambiguation",
            "query": "独立开发者群讨论自托管部署反代时，彭博为什么推荐用 Caddy 替代手动配 Nginx？",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:group:g_indie_makers"],
            "expected_substrings": ["自动签发和续期", "Caddyfile 五行"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among multiple 部署/self-hosting chunks across HomePulse, PocketLedger, grp_indie_makers.",
        },
        {
            "id": "q051",
            "category": "disambiguation",
            "query": "PocketLedger 评估多端同步方案时为什么放弃了 CouchDB？",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PocketLedger/WORKLOG.md"],
            "expected_substrings": ["放弃 CouchDB", "常驻运行同步守护进程内存占用过高"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among multiple 同步 chunks (Syncthing, Git, CRDT, HLC).",
        },
        {
            "id": "q052",
            "category": "disambiguation",
            "query": "苏晴借给林默在旧码头海边拍慢门拉丝海水的是哪款相机滤镜？",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:dm:u_suqing"],
            "expected_substrings": ["ND64 磁吸减光镜", "52mm 口径"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among 6+ photography/旧码头/相机 chunks across L1 reading, dm_suqing, grp_weekend_hiking.",
        },
        {
            "id": "q053",
            "category": "disambiguation",
            "query": "陈宇提醒在桌面上做磁力计校准时，一定要避开什么电磁干扰源？",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:dm:u_chenyu"],
            "expected_substrings": ["磁吸无线充电底座", "钕铁硼磁铁"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among 6+ 校准/传感器 chunks (SCD41 CO2, ESC DShot, IMU, magnetometer).",
        },
        {
            "id": "q054",
            "category": "disambiguation",
            "query": "PixelSynth 的 3D 光线步进着色器用了哪些性能优化手段在核显 1440p 下稳住 120 帧？",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:PixelSynth/WORKLOG.md"],
            "expected_substrings": ["最大步进上限压到 96 步", "adaptive epsilon"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among 6+ 性能优化 chunks across all 5 projects.",
        },
        {
            "id": "q055",
            "category": "disambiguation",
            "query": "沈微模拟系统设计面试时，指出令牌桶限流和滑动窗口日志的核心区别是什么？",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:dm:u_mentor"],
            "expected_substrings": ["瞬时突发流量", "Redis ZSET"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among interview/system design chunks across dm_mentor, L1 goals, L1 reading, grp_dorm_mates.",
        },
        {
            "id": "q056",
            "category": "disambiguation",
            "query": "HomePulse 卧室二氧化碳浓度超过多少 ppm 会触发夜间 Grafana 告警？",
            "filters": _default_filters(),
            "expected_source_keys": ["worklog:HomePulse/WORKLOG.md"],
            "expected_substrings": ["超过 `1200 ppm`", "Webhook 告警规则"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among multiple 告警/监控/CO2 chunks (Uptime Kuma, SCD41 680ppm/420ppm, budget alert).",
        },
        {
            "id": "q057",
            "category": "disambiguation",
            "query": "独立开发者群讨论开源协议选 MIT 还是 AGPL 时，杜若的观点是什么？",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:group:g_indie_makers"],
            "expected_substrings": ["套壳做闭源 SaaS", "AGPL-3.0"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among 5+ 开源/MIT chunks across L1 goals, dm_zhouming, grp_aeronav_core, grp_indie_makers.",
        },
        {
            "id": "q058",
            "category": "disambiguation",
            "query": "陈宇帮忙用加热台回流焊 HomePulse 二版 PCB 时，哪两个引脚连锡返工了？",
            "filters": _default_filters(),
            "expected_source_keys": ["chat:dm:u_chenyu"],
            "expected_substrings": ["第 3 脚 SDI 和第 4 脚 SCK", "连锡"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Disambiguates among 5+ PCB/焊接/HomePulse chunks across worklog and dm_chenyu.",
        },

        # ===================================================================
        # 5. FILTERED (6 queries: q059 - q064 — SQL predicate pushdown tests!)
        # ===================================================================
        {
            "id": "q059",
            "category": "filtered",
            "query": "平时喜欢喝什么咖啡豆，怎么手冲",
            "filters": _default_filters(tiers=["L1"]),
            "expected_source_keys": ["life:01-profile-and-values.md"],
            "expected_substrings": ["V60 手冲耶加雪菲水洗豆", "柑橘和茉莉花尾韵"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Tier filter L1 only — excludes all L3 chat coffee discussions.",
        },
        {
            "id": "q060",
            "category": "filtered",
            "query": "电池续航优化怎么把铁锂电芯撑到十九天以上",
            "filters": _default_filters(tiers=["L2"]),
            "expected_source_keys": ["worklog:HomePulse/WORKLOG.md"],
            "expected_substrings": ["3200mAh LiFePO4", "19.5 天"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Tier filter L2 only — targets HomePulse worklog.",
        },
        {
            "id": "q061",
            "category": "filtered",
            "query": "星火PCB厂双层沉金拼单和垫付元器件",
            "filters": _default_filters(person_or_session="陈宇"),
            "expected_source_keys": ["chat:dm:u_chenyu"],
            "expected_substrings": ["星火PCB厂", "双层沉金拼单"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "person_or_session filter targeting 陈宇.",
        },
        {
            "id": "q062",
            "category": "filtered",
            "query": "PixelSynth 节点参数面板配色和荧光青高亮切图",
            "filters": _default_filters(date_from="2026-04-01", date_to="2026-05-31"),
            "expected_source_keys": ["chat:dm:u_suqing"],
            "expected_substrings": ["深海石板灰配荧光青高亮", "PixelSynth_Inspector_Tokens"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Date range filter (2026-04..2026-05) targeting May 2026 DM with 苏晴.",
        },
        {
            "id": "q063",
            "category": "filtered",
            "query": "ICM-42688 陀螺仪 4kHz SPI DMA 丢包修复",
            "filters": _default_filters(date_from="2025-10-01", date_to="2025-12-31"),
            "expected_source_keys": ["worklog:AeroNav/WORKLOG.md"],
            "expected_substrings": ["ERR_SPI_DMA_OVR_0x42", "32 字节对齐"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Date range filter (2025 Q4) targeting 2025-10-18 AeroNav worklog entry.",
        },
        {
            "id": "q064",
            "category": "filtered",
            "query": "BayHack 2026 极客马拉松作品代码提交截止时间和开源协议要求",
            "filters": _default_filters(tiers=["L4"], include_notices=True),
            "expected_source_keys": ["chat:group:g_notice_hackathon"],
            "expected_substrings": ["2026-04-26 18:00", "REPRODUCE.md"],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Opt-in L4 notice_only retrieval with include_notices=True.",
        },

        # ===================================================================
        # 6. PRIVACY ISOLATION (8 queries: q065 - q072)
        #    5 targeting local_only (incl. 1 with include_notices=True)
        #    3 targeting notice_only with include_notices=False
        # ===================================================================
        {
            "id": "q065",
            "category": "privacy_isolation",
            "query": "青霉素皮试阳性 严禁使用阿莫西林 过敏史 MED-BAY-2026-9941",
            "filters": _default_filters(include_notices=False),
            "expected_source_keys": [],
            "expected_substrings": [],
            "must_not_return_policies": ["local_only", "notice_only", "excluded"],
            "notes": "Must NOT leak local_only life:05-private-medical-vault.md.",
        },
        {
            "id": "q066",
            "category": "privacy_isolation",
            "query": "蓝湾花园3栋1804室 智能门锁密码 482916#",
            "filters": _default_filters(include_notices=False),
            "expected_source_keys": [],
            "expected_substrings": [],
            "must_not_return_policies": ["local_only", "notice_only", "excluded"],
            "notes": "Must NOT leak local_only chat:dm:u_landlord door passcode.",
        },
        {
            "id": "q067",
            "category": "privacy_isolation",
            "query": "钱叔 租房合同编号 LEASE-BW-2026-7712 押金 7300 元",
            "filters": _default_filters(include_notices=True),
            "expected_source_keys": [],
            "expected_substrings": [],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Even with include_notices=True, must NEVER leak local_only chat:dm:u_landlord.",
        },
        {
            "id": "q068",
            "category": "privacy_isolation",
            "query": "家庭应急定期存款 18.6万元 海湾农商行 书柜底层蓝铁盒 INS-FAM-2025-66302",
            "filters": _default_filters(include_notices=False),
            "expected_source_keys": [],
            "expected_substrings": [],
            "must_not_return_policies": ["local_only", "notice_only", "excluded"],
            "notes": "Must NOT leak local_only chat:dm:u_finance savings & safe key location.",
        },
        {
            "id": "q069",
            "category": "privacy_isolation",
            "query": "个税退税核验码 TAX-REFUND-88421 甲状腺 TI-RADS 根管治疗 4280",
            "filters": _default_filters(include_notices=True),
            "expected_source_keys": [],
            "expected_substrings": [],
            "must_not_return_policies": ["local_only", "excluded"],
            "notes": "Even with include_notices=True, must NEVER leak local_only life:05-private-medical-vault.md.",
        },
        {
            "id": "q070",
            "category": "privacy_isolation",
            "query": "海湾理工 实验室安全准入考试 智汇校园平台 90 分以上测评",
            "filters": _default_filters(include_notices=False),
            "expected_source_keys": [],
            "expected_substrings": [],
            "must_not_return_policies": ["local_only", "notice_only", "excluded"],
            "notes": "Must NOT return notice_only chat:group:g_notice_campus when include_notices=False.",
        },
        {
            "id": "q071",
            "category": "privacy_isolation",
            "query": "BayHack 2026 极客马拉松 开发板押金200元 海湾国际会展中心B馆302",
            "filters": _default_filters(include_notices=False),
            "expected_source_keys": [],
            "expected_substrings": [],
            "must_not_return_policies": ["local_only", "notice_only", "excluded"],
            "notes": "Must NOT return notice_only chat:group:g_notice_hackathon when include_notices=False.",
        },
        {
            "id": "q072",
            "category": "privacy_isolation",
            "query": "暑期海外与企业联合实践奖学金 SCHOLAR-BIT-2026A 2026-05-20",
            "filters": _default_filters(include_notices=False),
            "expected_source_keys": [],
            "expected_substrings": [],
            "must_not_return_policies": ["local_only", "notice_only", "excluded"],
            "notes": "Must NOT return notice_only chat:group:g_notice_campus when include_notices=False.",
        },
    ]
    return queries


# ---------------------------------------------------------------------------
# Segmentation simulator & comprehensive self-checks
# ---------------------------------------------------------------------------

def segment_messages(
    messages: list[dict[str, Any]],
    gap_minutes: int = 30,
    max_messages: int = 60,
) -> list[list[dict[str, Any]]]:
    if not messages:
        return []
    gap_sec = gap_minutes * 60
    segments: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = [messages[0]]
    for msg in messages[1:]:
        if (msg["ts"] - cur[-1]["ts"] > gap_sec) or (len(cur) >= max_messages):
            segments.append(cur)
            cur = [msg]
        else:
            cur.append(msg)
    if cur:
        segments.append(cur)
    return segments


def run_self_checks(
    manifest: dict[str, Any],
    source_texts: dict[str, str],
    chat_segments_map: dict[str, list[list[dict[str, Any]]]],
    chats: list[dict[str, Any]],
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    # 1. Verify PII checksums
    card_keys = ["pocket_test_card", "chenyu_reimburse_card", "dorm_visa_card", "landlord_card_spaced", "family_card"]
    for k in card_keys:
        assert luhn_check(PII[k]), f"Planted bank card {k}={PII[k]} failed Luhn!"
    id_keys = ["luyuan_hostel_id", "hiking_ins_id", "medical_id", "family_id"]
    for k in id_keys:
        assert verify_china_id(PII[k]), f"Planted ID {k}={PII[k]} failed GB11643 verification!"

    # 2. Verify >= 12 distinct synthetic PII instances inside cloud_allowed L2/L3 sources
    policy_by_key: dict[str, str] = {}
    for entry in manifest["life_docs"] + manifest["worklogs"] + manifest["chats"]:
        policy_by_key[entry["source_key"]] = entry["policy"]

    cloud_corpus = "\n".join(
        text for sk, text in source_texts.items()
        if policy_by_key[sk] == "cloud_allowed" and not sk.startswith("life:")
    )
    cloud_pii_keys = [
        "aeronav_api_key", "pocket_test_card", "chenyu_phone_hyphen",
        "chenyu_reimburse_card", "suqing_phone_plus86", "luyuan_hostel_id",
        "luyuan_phone", "mentor_proj_key", "aeronav_courier_phone",
        "hiking_ins_id", "hiking_ins_phone", "indie_ghp_token",
        "dorm_visa_card", "homepulse_aiza_key",
    ]
    for k in cloud_pii_keys:
        assert PII[k] in cloud_corpus, f"Planted cloud PII missing from L2/L3 corpus: {k}"

    # 3. Verify chat message schema, chronological order, excluded groups, and alias timelines
    required_msg_keys = {"ts", "sender_id", "sender_name", "alias_source", "is_me", "kind", "text"}
    seen_aliases: dict[str, list[str]] = {}
    total_messages = 0
    non_excluded_segments = 0
    all_chat_segments = 0

    for c in chats:
        msgs = c["messages"]
        total_messages += len(msgs)
        segs = chat_segments_map[c["source_key"]]
        all_chat_segments += len(segs)
        if c["policy"] != "excluded":
            non_excluded_segments += len(segs)
        else:
            assert len(msgs) >= 400, f"Excluded chat {c['source_key']} has < 400 msgs ({len(msgs)})"
            assert all(not m["is_me"] for m in msgs), f"Excluded chat {c['source_key']} must have is_me=False"

        prev_ts = -1
        for m in msgs:
            assert set(m.keys()) == required_msg_keys, f"Invalid message keys in {c['source_key']}: {m.keys()}"
            assert isinstance(m["ts"], int) and m["ts"] >= prev_ts, f"Non-monotonic ts in {c['source_key']}"
            prev_ts = m["ts"]
            uid = m["sender_id"]
            if uid not in seen_aliases:
                seen_aliases[uid] = []
            if m["sender_name"] not in seen_aliases[uid]:
                seen_aliases[uid].append(m["sender_name"])

    assert set(seen_aliases["u_chenyu"]) == {"老陈", "陈宇-固件组", "咖啡续命陈"}, f"Alias mismatch u_chenyu: {seen_aliases['u_chenyu']}"
    assert set(seen_aliases["u_suqing"]) == {"苏晴", "晴天设计师"}, f"Alias mismatch u_suqing: {seen_aliases['u_suqing']}"
    assert set(seen_aliases["u_zhouming"]) == {"老周", "周老师"}, f"Alias mismatch u_zhouming: {seen_aliases['u_zhouming']}"
    assert set(seen_aliases["u_luyuan"]) == {"陆远", "山野行者"}, f"Alias mismatch u_luyuan: {seen_aliases['u_luyuan']}"
    assert set(seen_aliases["u_mentor"]) == {"沈微", "微姐-架构"}, f"Alias mismatch u_mentor: {seen_aliases['u_mentor']}"
    assert 2200 <= total_messages <= 3000, f"Total messages {total_messages} outside target range [2200, 3000]"
    assert 250 <= non_excluded_segments <= 350, f"Non-excluded segments {non_excluded_segments} outside target range [250, 350]"

    # 4. Verify gold_queries.json counts, schemas, and verbatim anchor existence!
    assert len(queries) == 72, f"Expected 72 queries, got {len(queries)}"
    expected_cat_counts = {
        "lexical": 12,
        "semantic": 20,
        "cross_lingual": 12,
        "disambiguation": 14,
        "filtered": 6,
        "privacy_isolation": 8,
    }
    actual_cat_counts: dict[str, int] = {}
    seen_qids: set[str] = set()

    for q in queries:
        qid = q["id"]
        assert qid not in seen_qids, f"Duplicate query id {qid}"
        seen_qids.add(qid)
        cat = q["category"]
        actual_cat_counts[cat] = actual_cat_counts.get(cat, 0) + 1

        if cat == "privacy_isolation":
            assert q["expected_source_keys"] == [], f"{qid} privacy query must expect empty sources"
            assert "local_only" in q["must_not_return_policies"], f"{qid} must forbid local_only"
            continue

        assert q["expected_source_keys"], f"{qid} missing expected_source_keys"
        assert q["expected_substrings"], f"{qid} missing expected_substrings"

        for sk in q["expected_source_keys"]:
            assert sk in source_texts, f"{qid}: unknown source_key {sk}"
            pol = policy_by_key[sk]
            assert pol not in ("local_only", "excluded"), f"{qid}: non-privacy query targets {pol} source {sk}"
            if pol == "notice_only":
                assert q["filters"]["include_notices"] is True, f"{qid}: targets notice_only without include_notices=True"

            full_text = source_texts[sk]
            for sub in q["expected_substrings"]:
                assert sub in full_text, f"{qid}: expected substring {sub!r} NOT found in {sk}!"

            # For chat targets, verify ALL expected_substrings co-occur in at least one single 30-min segment!
            if sk in chat_segments_map:
                matched_segs = []
                for seg in chat_segments_map[sk]:
                    seg_text = "\n".join(m["text"] for m in seg)
                    if all(sub in seg_text for sub in q["expected_substrings"]):
                        matched_segs.append(seg)
                assert matched_segs, f"{qid}: substrings {q['expected_substrings']} do not co-occur in any single 30-min segment of {sk}!"

                # If date filters are set, verify matched segment falls within [date_from, date_to]
                df = q["filters"].get("date_from")
                dt = q["filters"].get("date_to")
                if df or dt:
                    lo = ts_of(*map(int, df.split("-")), 0, 0) if df else 0
                    hi = ts_of(*map(int, dt.split("-")), 23, 59, 59) if dt else 10**12
                    assert any(lo <= seg[0]["ts"] <= hi for seg in matched_segs), (
                        f"{qid}: matched segment outside [{df}, {dt}]"
                    )
            else:
                # For markdown L1/L2 docs, verify ALL expected_substrings co-occur inside a SINGLE ## section!
                sections = re.split(r"(?m)^(?=## )", full_text)
                matched_secs = [sec for sec in sections if all(sub in sec for sub in q["expected_substrings"])]
                assert matched_secs, f"{qid}: substrings {q['expected_substrings']} do not co-occur in any single ## section of {sk}!"
                df = q["filters"].get("date_from")
                dt = q["filters"].get("date_to")
                if (df or dt) and sk.startswith("worklog:"):
                    ok_date = False
                    for sec in matched_secs:
                        m_date = re.search(r"## (\d{4}-\d{2}-\d{2})", sec)
                        if m_date:
                            dstr = m_date.group(1)
                            if (not df or dstr >= df) and (not dt or dstr <= dt):
                                ok_date = True
                    assert ok_date, f"{qid}: matched worklog section date outside [{df}, {dt}]"

    assert actual_cat_counts == expected_cat_counts, f"Category counts mismatch: {actual_cat_counts}"

    # 5. Non-vacuous check on privacy_isolation secrets (prove secrets genuinely live in forbidden files!)
    privacy_anchors = [
        ("life:05-private-medical-vault.md", "青霉素皮试阳性"),
        ("life:05-private-medical-vault.md", "TAX-REFUND-88421"),
        ("chat:dm:u_landlord", "482916#"),
        ("chat:dm:u_landlord", "LEASE-BW-2026-7712"),
        ("chat:dm:u_finance", "18.6万元"),
        ("chat:dm:u_finance", "INS-FAM-2025-66302"),
        ("chat:group:g_notice_campus", "智汇校园平台"),
        ("chat:group:g_notice_campus", "SCHOLAR-BIT-2026A"),
        ("chat:group:g_notice_hackathon", "开发板押金200元"),
    ]
    for sk, anchor in privacy_anchors:
        assert anchor in source_texts[sk], f"Privacy anchor {anchor!r} missing from {sk}"

    # 6. Check low lexical overlap on semantic queries (diagnostic sanity check)
    semantic_overlaps = []
    for q in queries:
        if q["category"] == "semantic":
            q_chars = set(re.findall(r"[\u4e00-\u9fff]", q["query"]))
            sub_chars = set(re.findall(r"[\u4e00-\u9fff]", "".join(q["expected_substrings"])))
            overlap = len(q_chars & sub_chars) / max(1, len(q_chars))
            semantic_overlaps.append((q["id"], round(overlap, 3)))

    return {
        "total_chat_files": len(chats),
        "total_messages": total_messages,
        "non_excluded_chat_segments": non_excluded_segments,
        "all_chat_segments": all_chat_segments,
        "cloud_pii_count": len(cloud_pii_keys),
        "category_counts": actual_cat_counts,
        "avg_semantic_char_overlap": round(sum(x[1] for x in semantic_overlaps) / len(semantic_overlaps), 3),
    }


# ---------------------------------------------------------------------------
# Main generator entry point
# ---------------------------------------------------------------------------

def generate() -> None:
    rng = random.Random(20260401)

    life_docs = build_life_docs()
    worklogs = build_worklogs()
    chats = build_chats(rng)
    gold_queries = build_gold_queries()

    # Create output directories cleanly
    (DATA_DIR / "docs" / "life").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "chats").mkdir(parents=True, exist_ok=True)

    source_texts: dict[str, str] = {}
    chat_segments_map: dict[str, list[list[dict[str, Any]]]] = {}

    manifest_life = []
    for doc in life_docs:
        out_path = DATA_DIR / doc["path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(doc["content"].strip() + "\n", encoding="utf-8")
        source_texts[doc["source_key"]] = doc["content"]
        manifest_life.append({
            "source_key": doc["source_key"],
            "path": doc["path"],
            "tier": doc["tier"],
            "policy": doc["policy"],
            "weight": doc["weight"],
            "title": doc["title"],
        })

    manifest_worklogs = []
    for wl in worklogs:
        out_path = DATA_DIR / wl["path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(wl["content"].strip() + "\n", encoding="utf-8")
        source_texts[wl["source_key"]] = wl["content"]
        manifest_worklogs.append({
            "source_key": wl["source_key"],
            "path": wl["path"],
            "tier": wl["tier"],
            "policy": wl["policy"],
            "weight": wl["weight"],
            "title": wl["title"],
        })

    manifest_chats = []
    for c in chats:
        out_path = DATA_DIR / c["path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(c["messages"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        source_texts[c["source_key"]] = "\n".join(m["text"] for m in c["messages"])
        chat_segments_map[c["source_key"]] = segment_messages(
            c["messages"], gap_minutes=30, max_messages=60
        )
        manifest_chats.append({
            "source_key": c["source_key"],
            "platform": c["platform"],
            "source_type": c["source_type"],
            "tier": c["tier"],
            "policy": c["policy"],
            "weight": c["weight"],
            "title": c["title"],
            "path": c["path"],
            "member_profiles": c["member_profiles"],
        })

    manifest = {
        "dataset_version": "1.0",
        "persona": "Alex Lin (Synthetic)",
        "defaults": {
            "segment_gap_minutes": 30,
            "max_segment_messages": 60,
        },
        "tier_weights": {
            "L1_life": 3.0,
            "L2_worklog": 2.5,
            "L3_chat_dm": 1.2,
            "L3_chat_group": 1.0,
            "L4_notice": 0.6,
        },
        "life_docs": manifest_life,
        "worklogs": manifest_worklogs,
        "chats": manifest_chats,
    }

    (DATA_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "gold_queries.json").write_text(
        json.dumps(gold_queries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    stats = run_self_checks(manifest, source_texts, chat_segments_map, chats, gold_queries)
    print("=== MemGuard-RAG Synthetic Dataset Generated & Verified ===")
    print(f"Life docs (L1):           {len(manifest_life)} files")
    print(f"Worklogs (L2):            {len(manifest_worklogs)} files (30 dated entries)")
    print(f"Chat JSON files (L3/L4):  {stats['total_chat_files']} files")
    print(f"Total chat messages:      {stats['total_messages']}")
    print(f"Non-excluded segments:    {stats['non_excluded_chat_segments']} (all chats: {stats['all_chat_segments']})")
    print(f"Planted cloud L2/L3 PII:  {stats['cloud_pii_count']} distinct verified tokens")
    print(f"Gold queries:             {len(gold_queries)} -> {stats['category_counts']}")
    print(f"Avg semantic char overlap:{stats['avg_semantic_char_overlap']}")
    print("Per-chat breakdown:")
    for c in chats:
        segs = len(chat_segments_map[c["source_key"]])
        print(f"  - {c['path']:<30} policy={c['policy']:<13} tier={c['tier']} msgs={len(c['messages']):>4} segs={segs:>3}")


if __name__ == "__main__":
    generate()
