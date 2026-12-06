# GKMSUINet

学園アイドルマスター 考试出牌网络。H.I.F 用 Ver2.1-Kummertranen；N.I.A 和 初 用特供版 2.1hn（Ver2.1hn-Kummertranen）。

## 安装

```
pip install .
pip install ".[yaml]"      # master 是 YAML 时
```

## 使用

```python
import json
from gkms_uinet import Policy

policy = Policy("model/gkms_uinet.onnx", "path/to/master")
obs = json.load(open("examples/obs.v2.json", encoding="utf-8"))
out = policy.decide(obs)

out["action"]            # ["play", 2] / ["drink", 0] / ["end"]
out["probs"]             # 与 obs["legal"] 逐项对应
out["score_quantiles"]   # 最终分数预测 {"10%", "25%", "50%", "75%", "90%"}
```

`Policy` 创建时读一次 master，之后每次 `decide` 只做推理。

### 选模型

| 考试 | 模型 | `exam.produce` |
|---|---|---|
| H.I.F 選抜試験 / 本戦 | `model/gkms_uinet.onnx`（Ver2.1） | `produce-007` / `produce-008` |
| N.I.A 试镜 | `model/gkms_uinet_2.1hn.onnx`（2.1hn） | `produce-004` / `produce-005` |
| 初 中間 / 最終试镜 | 2.1hn 或 Ver2.1，两者差别在误差内（见性能） | 2.1hn：`produce-001` / `002` / `003` / `006`；Ver2.1：中間 `produce-007`、最終 `produce-008` |
| 初 课程 | 2.1hn | `produce-001` / `002` / `003` / `006` |

2.1hn 只在 N.I.A 和 初 的标签上微调过，H.I.F 继续用 Ver2.1。两个模型读同一种 obs（`uiobs.v2`），用同一个 `Policy`。

## 性能

留出的考试中，各版本打同一局（同卡组、同考试种子），比较平均分：

| 留出的考试 | 局数 | Ver1.1 | 2.0 beta | Ver2.1 | Ver2.1 / Ver1.1 |
|---|---|---|---|---|---|
| 旧卡池的留出对局（6 张偶像卡） | 276 | 925,466 | 861,451 | 908,268 | 98.1% |
| 旧卡池的生成卡组 | 2,400 | 728,402 | 692,776 | 735,085 | 100.9% |
| 113 张 SSR 偶像卡，每张 6–8 局 | 864 | 394,594 | 450,680 | 504,979 | 128.0% |
| 新增的玩家实录卡组 | 468 | 377,464 | 512,244 | 570,481 | 151.1% |

第一行中有 18 局是排行榜玩家的实录：玩家平均 1,908,212，Ver1.1 2,136,020（111.9%），Ver2.1 1,961,706（102.8%）。

CPU 2 线程每次 `decide` 约 17 ms。

Ver1.1 的模型（读 UIObs v1）在 tag `Ver1.1-Hingebungsvoll`；`Policy` 按模型文件自动选择输入版本。

### 2.1hn（N.I.A / 初）

玩家实录的 N.I.A 试镜、初 试镜和 初 课程按培育留出（同一把培育的考试和课程都不进训练），每场打多个考试种子，各模型打同一局，比较平均分：

| 留出的对局 | 局数（场 × 种子） | 搜索老师 | Ver2.1（原生 `produce`） | Ver2.1（`007` / `008`） | 2.1hn | 2.1hn / Ver2.1 |
|---|---|---|---|---|---|---|
| N.I.A 试镜 | 200（25 × 8） | 145,664 | 125,162 | 127,380 | 132,788 | 109.3% ± 4.2 |
| 初 试镜 | 192（24 × 8） | 120,633 | 103,810 | 113,324 | 110,351 | 99.1% ± 1.8 |
| 初 课程 | 220（55 × 4） | 288 | 271 | — | 276 | 103.3% ± 1.7 |

- 2.1hn / Ver2.1：试镜对 `007` / `008` 映射的 Ver2.1，课程对原生 `produce` 的 Ver2.1。比值是同一局分数比的几何平均，± 是按场计算的标准误。
- 搜索老师每步用 16 个世界 × 1 万步搜索，只用画面上的信息；2.1hn 的训练标签就是它打的。
- 课程有满分线，220 局里打到满分线的：老师 198 局，Ver2.1 172 局，2.1hn 172 局。
- 2.1hn 是 Ver2.1 的三个成员各自在约 6.5 万个老师决策（N.I.A 4.2 万、初 试镜 1.8 万、课程 0.6 万）上微调 6 轮后的集成。N.I.A 的训练对局只来自 9 张偶像卡，其中大半是ロジック。

## master

目录内放以下 9 张表，`.yaml`（如 gakumasu-diff）或 `.jsonl` 均可。模型训练和数据文件用的是 gakumasu-diff `928da0de728506cac1e90deeffd4e0f9aa56fa27`；更新的 master 里新增的卡和效果照常读取，但比它新的偶像卡在 `arch.json` 里没有，流派读成未知。

`ProduceCard` `ProduceCardCustomize` `ProduceCardGrowEffect` `ProduceCardSearch` `ProduceExamEffect` `ProduceExamTrigger` `ProduceExamStatusEnchant` `ProduceDrink` `ProduceDrinkEffect`

## obs

每次轮到选择时按当前画面填写。格式见 `gkms_uinet/data/uiobs.v2.schema.json`，示例见 `examples/obs.v2.json`（H.I.F）、`obs.v2.nia.json`、`obs.v2.hajime.json`、`obs.v2.lesson.json`。

| 字段 | 内容 |
|---|---|
| `v` | `"uiobs.v2"` |
| `exam` | `produce`（`produce-007` 選抜試験，`produce-008` 本戦；N.I.A / 初 见下一节）、`step`（`AUDITION_MID1` / `AUDITION_MID2` / `AUDITION_FINAL`；课程见下一节）、`plan`（2 センス，3 ロジック，4 アノマリー）、`idol`（P 偶像卡的 IdolCard id）、`turn`、`limit`（总回合数，含已获得的追加回合）、`types`（每回合的属性：1 Vo，2 Da，3 Vi）、`permil`（Vo / Da / Vi 倍率，千分比）、`crit`（Vo / Da / Vi 审查基准） |
| `num` | `score`、`stamina`、`max_stamina`、`block`（元気）、`playable`（本回合还能出几张）、`plays`（本回合已出几张） |
| `stance` | `[指针, 段数]`，指针为 `Preservation` / `OverPreservation` / `Leisurely` / `Concentration` / `FullPower`，没有时为 `[null, 0]` |
| `status` | 状态图标，每项 `[种类, 数值, 剩余回合]`，见下表 |
| `ench` | 持续效果图标（P 道具、回忆、卡的持续效果），每项 `[ProduceExamStatusEnchant id, 剩余次数, 剩余回合]` |
| `hand` | 手牌，按画面顺序 |
| `deck` `grave` `hold` `lost` | 山札、捨て札、保留、除外，顺序不限 |
| `played` | 本回合已打出的牌，按打出顺序 |
| `drinks` | 持有的 ProduceDrink id，按画面顺序 |
| `legal` | 现在可选的操作：`["play", 手牌序号]`、`["drink", 饮料序号]`、`["end"]` |
| `timers` | 予約効果图标，每项 `[几回合后发动（0 为本回合）, ProduceExamEffect id, 回合结束时发动 1/0]` |
| `costs` | 生效中的技能卡消耗变更，每项 `[适用卡的 ProduceCardSearch id（全部卡为 null）, 变更后的消耗, 剩余次数]` |
| `pcount` | 「効果をもう1回発動」类效果，每项 `[适用卡的 ProduceCardSearch id, 追加发动次数, 剩余次数, 剩余回合]` |

卡：`{"id": ProduceCard id, "u": 当前强化次数, "c": [[ProduceCardCustomize id, 次数]], "g": [考试中获得的 ProduceCardGrowEffect id], "p": 能否打出 1/0}`。`c`、`g` 没有时省略，`p` 只在手牌上写。

`timers`、`costs`、`pcount` 没有时写空数组。无期限、无次数限制写 `-1`。卡的 `c`、`g` 写空数组与省略相同；`p` 只读手牌上的。`u` 是当前生效的强化次数，含临时强化和支援强化。

| 种类 | 图标 | 数值 |
|---|---|---|
| `lesson_buff` | 集中 | 数值 |
| `review` | 好印象 | 数值 |
| `aggressive` | やる気 | 数值 |
| `full_power_point` | 全力値 | 点数 |
| `enthusiastic` | 熱意 | 数值 |
| `anti_debuff` | 低下状態無効 | 次数 |
| `parameter_buff` | 好調 | 回合数（剩余回合同） |
| `parameter_buff_multiple` | 絶好調 | 1 |
| `stance_lock` | 指針固定 | 1 |
| `lesson_debuff` | 集中減少 / 弱気 | 数值，每层一项 |
| `stamina_consumption_down` | 消費体力減少 | 1 |
| `stamina_consumption_add` | 消費体力増加 | 1 |
| `stamina_consumption_down_fix` | 消費体力削減 | 数值 |
| `stamina_consumption_add_fix` | 消費体力追加 | 数值，每层一项 |
| `block_restriction` | 元気増加無効 | 1 |
| `block_add_down` | 元気増加量減少（回合） | 1 |
| `block_add_down_fix` | 元気増加量減少（数值） | 数值 |
| `stamina_recover_restriction` | 体力回復無効 | 1 |
| `stamina_recover_add` | 体力回復量増加 | 数值 |
| `buff_consumption_add` | 強化状態コスト増加 | 1 |
| `slump` | スランプ | 1 |
| `gimmick_parameter_debuff` | 審査ギミック：パラメータ低下 | 1 |
| `panic` | パニック | 1 |
| `card_draw_down` | 手札減少 | 张数，剩余回合 1 |
| `play_card_limit` | スキルカード使用制限 | 1，每个限制一项 |
| `lesson_parameter_multiple` | パラメータ上昇量増加 | 比例（0.1 = +10%），每层一项 |
| `lesson_parameter_multiple_down` | パラメータ上昇量減少 | 比例，每层一项 |
| `lesson_buff_multiple` | 集中効果増加 | 比例，每层一项 |
| `review_multiple` | 好印象効果増加 | 比例，每层一项 |
| `review_count_add` | 好印象強化 | 数值，每层一项 |
| `full_power_lesson_multiple_add` | 全力の効果増加 | 比例，每层一项 |
| `concentration_lesson_multiple_add` | 強気の効果増加 | 比例，每层一项 |
| `full_power_point_add` | 全力値獲得量増加 | 数值，每层一项 |
| `enthusiastic_add` | 熱意獲得量増加 | 数值，每层一项 |
| `lesson_parameter_depend` | パラメータ上昇量が好印象 / やる気に依存 | 1 |
| `lesson_buff_gain_multiple` | 集中獲得量増加 | 比例，每层一项 |
| `parameter_buff_gain_multiple` | 好調獲得量増加 | 比例，每层一项 |
| `aggressive_gain_multiple` | やる気獲得量増加 | 比例，每层一项 |
| `review_gain_multiple` | 好印象獲得量増加 | 比例，每层一项 |
| `lesson_buff_gain_fix` | 集中獲得量 +n | n，每层一项 |
| `aggressive_gain_fix` | やる気獲得量 +n | n，每层一项 |
| `parameter_buff_gain_fix` | 好調獲得量 +n | n，每层一项 |
| `enthusiastic_gain_permil` | 熱意増加 | 千分比，每层一项 |
| `full_power_point_gain_permil` | 全力値獲得量増加 | 千分比，每层一项 |
| `extra_turn` | 追加ターン | 回合数 |

## N.I.A / 初 的 obs（2.1hn）

字段和上一节相同，以下几项按训练时的写法填：

| 字段 | 写法 |
|---|---|
| `exam.produce` | 原生 ID：初 `produce-001` / `002` / `003` / `006`（REGULAR / PRO / MASTER / LEGEND），N.I.A `produce-004` / `005`（PRO / MASTER）。改发 `007` / `008` 实测：N.I.A 99.3% ± 2.6，初 试镜 100.5% ± 1.3，都在误差内 |
| `exam.step` | N.I.A 1次 / 2次 / 最終 = `AUDITION_MID1` / `AUDITION_MID2` / `AUDITION_FINAL`；初 中間 = `AUDITION_MID1`，最終 = `AUDITION_FINAL`；课程写该课程的 ProduceStepType 数字（三个试镜名以外的值对模型都一样） |
| 课程的 `exam` | `types` 写 `[]`，`permil`、`crit` 写 `[0, 0, 0]`。满分线不在 obs 里，模型一直往高分打 |
| `exam.types` | 只写原定的审查日程，不要为追加回合补长。模型从 `limit − len(types)` 读出追加了几回合；追加回合的当前属性在训练时就是未知的（游戏里沿用最后一回合的属性） |
| `full_power_point_add` | 对这两个模型写 `["full_power_point_add", 0, -1]`。训练时这一项的数值恒为 0、剩余回合恒为 −1（训练侧的读法错误），模型没学到它的数值；照实写数值（500‰）时，2.1hn 在 N.I.A 上 99.9% ± 0.4、初 试镜上 99.3% ± 0.5（出现这一项的 16 局平均 91.7%）。下一次重训后改回照实填写 |

- schema 以外的字段一律不读，写了也不改变结果：`exam.audition_number`、道具、周期效果计数、指针预告、累计全力值和指针切换次数、卡的原强化等级或实体 ID、规则表、缺失掩码等可以先发，模型不用。
- 模型没有练过“未知”：缺必需信息时不要推理。

## 输出

- `action` 是 `obs["legal"]` 里的一项。
- `probs` 与 `obs["legal"]` 等长同序，每项 ≥ 0，和为 1（softmax）。
- `score_quantiles` 是模型对最终分数的估计，不是实测；Ver2.1 不懂课程，课程上它的估计没有意义。

## 容量

- 每张卡最多读 12 个效果，超出的不读。
- 手牌第 10 张起共用一个位置特征。
- 牌区、状态、持续效果的条数没有上限，全部编码。

## 验收

```
python examples/check_golden.py path/to/master
```

用 `examples/golden.json` 核对：四个示例 obs（H.I.F、N.I.A、初 试镜、初 课程）分别过两个模型，动作相同、概率相差不超过 0.001、分位数相差不超过 1% 即通过。各模型的训练范围、字段约定、容量和输出约定另见 `gkms_uinet/data/capabilities.json`。
