"""合成文档 / 评测题生成的“规则表”（gen_synthetic_docs.py 与 gen_eval_ext.py 共用）。

思路（中规模 300 份）：
- 6 份基础制度 × 50 个部门/城市实体 = 300 份文档；
- 每份文档用某实体名 + 改数字（不同实体数值不同），形成“很多长得像但数字不同”的文档；
- 每处改动的金标事实写进 _meta.jsonl，供评测题生成 ground truth（题→expected_doc / required_keywords）。
"""
import re

# 50 个实体（部门/分公司/中心）
ENTITIES = [
    "华东分公司", "华南分公司", "华北分公司", "华中分公司", "西南分公司",
    "西北分公司", "东北分公司", "北京分公司", "上海分公司", "广州分公司",
    "深圳分公司", "杭州分公司", "南京分公司", "苏州分公司", "成都分公司",
    "重庆分公司", "武汉分公司", "西安分公司", "天津分公司", "长沙分公司",
    "郑州分公司", "青岛分公司", "厦门分公司", "福州分公司", "合肥分公司",
    "济南分公司", "沈阳分公司", "大连分公司", "哈尔滨分公司", "长春分公司",
    "昆明分公司", "贵阳分公司", "南宁分公司", "海口分公司", "太原分公司",
    "石家庄分公司", "南昌分公司", "兰州分公司", "银川分公司", "西宁分公司",
    "乌鲁木齐分公司", "呼和浩特分公司", "拉萨分公司", "香港分公司", "澳门分公司",
    "华东研发中心", "华南交付中心", "华北销售中心", "西南运营中心", "西北服务中心",
]

# 每个基础文档要改的“事实”：pattern 必须恰好 3 个分组：前缀(\d+)后缀
# values 会按 (variant + spec_idx) % len(values) 取值；question 用于自动出题
FACT_SPECS = {
    "travel_policy.md": [
        {
            "key": "tier1",
            "pattern": r"(一线城市（[^）]+）：每人每晚不超过 )(\d+)( 元)",
            "values": [500, 550, 600, 650, 700],
            "question": "一线城市出差住宿标准是多少？",
        },
        {
            "key": "tier2",
            "pattern": r"(二线城市（[^）]+）：每人每晚不超过 )(\d+)( 元)",
            "values": [300, 320, 350, 380, 400],
            "question": "二线城市出差住宿标准是多少？",
        },
        {
            "key": "meal",
            "pattern": r"(出差期间每人每天餐费补贴 )(\d+)( 元)",
            "values": [80, 90, 100, 110, 120],
            "question": "出差期间每天的餐费补贴是多少？",
        },
        {
            "key": "report_days",
            "pattern": r"(出差结束后 )(\d+)( 个工作日内)",
            "values": [10, 12, 15, 20],
            "question": "出差结束后多少个工作日内要提交报销？",
        },
    ],
    "leave_policy.md": [
        {
            "key": "annual",
            "pattern": r"(每自然年享有年假 )(\d+)( 天)",
            "values": [4, 5, 6, 7],
            "question": "入职满1年不满10年的员工每年有几天年假？",
        },
        {
            "key": "sick_days",
            "pattern": r"(连续请病假 )(\d+)( 天及以上)",
            "values": [2, 3, 4, 5],
            "question": "连续请病假几天及以上需要提供二级及以上医院病假单？",
        },
        {
            "key": "personal_days",
            "pattern": r"(员工请事假须至少提前 )(\d+)( 个工作日申请)",
            "values": [1, 2, 3],
            "question": "请事假至少提前几个工作日申请？",
        },
        {
            "key": "approval_days",
            "pattern": r"(连续 )(\d+)( 天及以上须报部门负责人审批)",
            "values": [2, 3, 4],
            "question": "连续请假几天及以上须报部门负责人审批？",
        },
    ],
    "info_security_policy.md": [
        {
            "key": "password_len",
            "pattern": r"(密码长度不得少于 )(\d+)( 位)",
            "values": [8, 10, 12, 14, 16],
            "question": "密码长度不得少于多少位？",
        },
        {
            "key": "password_days",
            "pattern": r"(密码须每 )(\d+)( 天更换一次)",
            "values": [60, 75, 90, 120],
            "question": "密码须多久更换一次？",
        },
        {
            "key": "report_hours",
            "pattern": r"(应在 )(\d+)( 小时内报告信息安全部门)",
            "values": [1, 2, 3, 4],
            "question": "发现信息安全事件应在多少小时内报告？",
        },
        {
            "key": "password_history",
            "pattern": r"(最近 )(\d+)( 次使用过的密码相同)",
            "values": [3, 4, 5, 6],
            "question": "新密码不得与最近几次使用过的密码相同，这个次数是多少？",
        },
    ],
    "it_support_policy.md": [
        {
            "key": "urgent_min",
            "pattern": r"(紧急故障，IT 应在 )(\d+)( 分钟内响应)",
            "values": [15, 20, 30, 45, 60],
            "question": "紧急故障 IT 应在多少分钟内响应？",
        },
        {
            "key": "account_days",
            "pattern": r"(IT 在收到完整资料后 )(\d+)( 个工作日内开通)",
            "values": [1, 2, 3],
            "question": "新员工账号在收到完整资料后几个工作日内开通？",
        },
        {
            "key": "laptop_years",
            "pattern": r"(笔记本电脑每 )(\d+)( 年更换一次)",
            "values": [2, 3, 4, 5],
            "question": "笔记本电脑每几年更换一次？",
        },
        {
            "key": "lost_days",
            "pattern": r"(设备损坏或丢失须在 )(\d+)( 个工作日内报备)",
            "values": [1, 2, 3],
            "question": "设备损坏或丢失须在几个工作日内报备？",
        },
    ],
    "employee_handbook.md": [
        {
            "key": "makeup_times",
            "pattern": r"(忘记打卡每月最多补卡 )(\d+)( 次)",
            "values": [2, 3, 4, 5],
            "question": "忘记打卡每月最多补卡几次？",
        },
        {
            "key": "makeup_days",
            "pattern": r"(须在 )(\d+)( 个工作日内提交补卡申请)",
            "values": [1, 2, 3, 5],
            "question": "补卡申请须在几个工作日内提交？",
        },
        {
            "key": "probation_months",
            "pattern": r"(新员工试用期一般为 )(\d+)( 个月)",
            "values": [1, 2, 3, 4, 6],
            "question": "新员工试用期一般为几个月？",
        },
        {
            "key": "late_min",
            "pattern": r"(迟到或早退 )(\d+)( 分钟以上按旷工半天处理)",
            "values": [15, 20, 30, 45],
            "question": "迟到或早退多少分钟以上按旷工半天处理？",
        },
    ],
    "onboarding_guide.md": [
        {
            "key": "early_min",
            "pattern": r"(请提前 )(\d+)( 分钟到前台办理报到)",
            "values": [10, 15, 20, 30],
            "question": "入职当天请提前多少分钟到前台办理报到？",
        },
        {
            "key": "buddy_days",
            "pattern": r"(入职 )(\d+)( 个工作日内，由直属主管)",
            "values": [1, 2, 3, 5],
            "question": "入职后几个工作日内分配岗位并安排带教导师？",
        },
        {
            "key": "apply_days",
            "pattern": r"(试用期结束前 )(\d+)( 个工作日，员工须在 HR 系统发起转正申请)",
            "values": [5, 7, 10, 15],
            "question": "转正申请须在试用期结束前多少个工作日发起？",
        },
        {
            "key": "feedback_days",
            "pattern": r"(评估结果在 )(\d+)( 个工作日内反馈)",
            "values": [3, 5, 7, 10],
            "question": "转正评估结果在几个工作日内反馈？",
        },
    ],
}

# 无答案题用的“主题”（这些词在基础文档里都不存在，用来校验“文档里真的没有”）
NO_ANSWER_TOPICS = [
    ("员工持股计划", "员工持股"),
    ("公司年会抽奖", "年会抽奖"),
    ("健身房开放时间", "健身房"),
    ("公司班车路线", "班车"),
    ("股票期权行权", "股票期权"),
    ("员工购房补贴", "购房补贴"),
    ("补充医疗保险", "补充医疗保险"),
    ("年度旅游安排", "年度旅游"),
]


BOILERPLATE = """

## 附则与常见问题

本制度由公司行政与人力资源部门负责制定和解释，各分支机构可结合当地实际情况制定实施细则，但不得与本制度相冲突。员工应主动学习并遵守本制度，如有疑问可向所在部门行政联系人咨询。本制度自发布之日起施行，原有相关规定与本制度不一致的，以本制度为准。各部门负责人应做好宣导工作，确保员工知悉并执行。本制度未尽事宜，按公司其他相关管理制度执行。

问：对本制度条款理解不一致怎么办？答：由所在部门负责人汇总后向制度归口部门反馈，由归口部门统一解释。
问：制度修订后旧版本是否继续有效？答：新版本发布后旧版本同时废止，以最新发布版本为准。
问：异地办公员工是否同样适用？答：适用，具体执行标准以本人所属分支机构发布的最新版本为准。
问：制度与当地法律法规冲突时怎么办？答：按当地法律法规执行，并及时反馈归口部门修订。
问：实习生和试用期员工是否适用？答：除另有说明外均适用，具体以所在分支机构规定为准。
问：本制度多久复核一次？答：原则上每年复核一次，遇重大政策变化时及时修订并发布。
"""


def build_doc(base_name: str, base_text: str, entity: str, variant: int) -> tuple[str, list[dict]]:
    """把一份基础制度改造成“某实体版本”：改标题/适用范围 + 改数字。

    返回 (新文档正文, 事实列表)；事实里的 question/keywords 用于自动出题。
    """
    lines = base_text.splitlines()
    if not lines:
        return base_text, []
    title = lines[0]
    if title.startswith("#"):
        title_plain = title.lstrip("#").strip()
        new_title = f"# {entity}{title_plain}"
        body = base_text.replace(title, new_title + f"\n\n> 适用范围：{entity}全体员工。", 1)
    else:
        body = f"> 适用范围：{entity}全体员工。\n\n{base_text}"

    facts: list[dict] = []
    specs = FACT_SPECS.get(base_name, [])
    for idx, spec in enumerate(specs):
        value = spec["values"][(variant + idx) % len(spec["values"])]
        pattern = spec["pattern"]
        new_text, count = re.subn(
            pattern,
            lambda m, v=value: m.group(1) + str(v) + m.group(3),
            body,
            count=1,
        )
        if count == 0:
            # 基础文档改了措辞时这里不会命中；静默跳过，避免生成假 ground truth
            continue
        body = new_text
        facts.append(
            {
                "key": spec["key"],
                "value": value,
                "keywords": [str(value)],
                "question": spec["question"],
            }
        )
    # 末尾追加一段不含阿拉伯数字的通用附则/FAQ，把文档加长到约 1000+ 字（让 chunk 数接近中规模）
    body = body.rstrip() + BOILERPLATE
    return body, facts
