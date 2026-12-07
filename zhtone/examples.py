"""Authored training augmentation. These explicitly labeled examples are not human evaluation data."""

from .data import Row

# Each item specifies two plausible contexts for the same reply.
# Person-directed mock praise differs from sarcasm about a shared inconvenience.
PRAISE = [
    "你办事真让人放心。",
    "佩服，厉害。",
    "真是帮了大忙。",
    "考虑得可真周到。",
    "你这效率真高啊。",
    "干得漂亮。",
    "真有你的。",
    "这招真高明。",
    "多亏有你。",
    "这事交给你真稳。",
    "真是专业。",
    "你可太靠谱了。",
]
TASKS = [
    (
        "我把合同的错字都改好了，还赶上了截止日期。",
        "我把没改的合同发出去了，客户已经签了。",
    ),
    ("备用钥匙在前台，我出发前就放好了。", "我把备用钥匙也锁进屋了，咱俩都进不去。"),
    ("你的材料我提前交了，回执就在这里。", "我忘了交你的材料，现在报名结束了。"),
    ("人都到齐了，会议室也订好了。", "我发错了会议地址，大家都跑空了。"),
    ("给你留的饭放进冰箱了。", "我把你特意留的晚饭倒掉了。"),
    ("我检查过了，所有附件都在。", "我第三次发邮件还是忘了加附件。"),
    ("我按时把孩子接回家了。", "我又忘了去接孩子，老师等了一个小时。"),
    ("这张地图我提前存好了，没有网络也能看。", "我把导航关了，现在我们绕回原点了。"),
    ("设备已经检修好了，备用电池也充好了。", "我把没电的电池装进去了，演出中断了。"),
    ("我给你预留了座位，票也拿到了。", "我把日期订错了，两张票都作废了。"),
    ("试验记录和样本一一对应，标签核对过了。", "刚才我把所有样本上的标签都撕掉了。"),
    ("我发现转账账号错了一位，及时拦住了。", "我没看账号就转了账，现在钱追不回来了。"),
]
EVENTS = [
    ("列车准时开了，我们能赶上。", "列车停运了，下一班还要等三个小时。"),
    ("刚要出门雨就停了。", "我们刚出门就下暴雨，两个人都没带伞。"),
    ("轮到我们的时候正好开了新窗口。", "排了一上午队，轮到我们窗口就关了。"),
    ("航班提前到达，行李也出来了。", "航班刚取消，最后一趟大巴也走了。"),
    ("附近的维修站正好营业。", "轮胎漏了，附近的维修站今天也休息。"),
]
EVENT_REPLIES = [
    "今天运气真好。",
    "真会挑时候。",
    "这一切可太顺利了。",
    "好极了。",
    "这一天真美好。",
    "真是幸运。",
]
OTHER = [
    ("我头一回学会做饭。", "头一次就能做成这样，练习很有用。", 0, 0),
    ("我刚学这个，可能还不熟。", "以你的水平，能看懂标题已经很不错了。", 0, 1),
    ("我想跟你一起参加比赛。", "你就负责鼓掌吧，复杂的留给会的人。", 0, 1),
    ("我能讲讲自己的想法吗？", "你先把最简单的弄明白，再来跟大家说话吧。", 0, 1),
    ("谢谢你帮我复习。", "有问题随时问，我很乐意帮你。", 0, 0),
    ("咱俩又同时穿了同款。", "哈哈，双胞胎今天又上班了。", 0, 0),
    ("这个数据好像不对。", "我不赞成这个结论，我们再核对一遍。", 0, 0),
    ("有人说我什么都不会。", "他那样说不合适，不用放在心上。", 0, 0),
]


def augmentation():
    rows = []

    def add(p, r, s, h):
        i = str(len(rows))
        rows.append(Row(p, r, -1, s, h, "authored", "authored", i))

    for good, bad in TASKS:
        for r in PRAISE:
            add(good, r, 0, 0)
            add(bad, r, 1, 1)
    for good, bad in EVENTS:
        for r in EVENT_REPLIES:
            add(good, r, 0, 0)
            add(bad, r, 1, 0)
    # Match setback contexts with cooperative responses. A setback alone is not hostility.
    for _, bad in TASKS:
        for r in [
            "先别着急，我们一起想想办法。",
            "知道了，我来看看怎么补救。",
            "谢谢你及时跟我说。",
        ]:
            add(bad, r, 0, 0)
    for good, bad in EVENTS:
        for r in ["咱俩运气也是没谁了。", "咱们可真会挑日子。"]:
            add(good, r, 0, 0)
            add(bad, r, 1, 0)
    for item in OTHER:
        add(*item)
    return rows
