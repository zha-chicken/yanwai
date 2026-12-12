"""HuggingFace Spaces Gradio Demo for 言外 (Yanwai v8) — Chinese Underlying Emotion,
Sarcasm, Implied & Surface Hostility + Real-Time Children's Smartwatch IM Stream Guard.
"""

import os
import time
from typing import Dict, List, Tuple

import gradio as gr
from transformers import AutoModel, AutoTokenizer

OWNER = os.environ.get("YANWAI_HF_OWNER", "zha-chicken")
MODEL_CHOICES = {
    "yanwai-v8-lite (117.6M · 网站/云端默认主力)": f"{OWNER}/yanwai-v8-lite",
    "yanwai-v8-tiny (14.0M · 儿童手表纯端侧版)": f"{OWNER}/yanwai-v8-tiny",
    "yanwai-v8-mini (55.8M · 4层极速端侧版)": f"{OWNER}/yanwai-v8-mini",
}
DEFAULT_MODEL_LABEL = "yanwai-v8-lite (117.6M · 网站/云端默认主力)"

EMO_ZH = {
    "neutral": "平静 Neutral",
    "joy": "喜悦 Joy",
    "sadness": "悲伤 Sadness",
    "anger": "愤怒 Anger",
    "fear": "恐惧 Fear",
    "disgust": "厌恶 Disgust",
    "surprise": "惊讶 Surprise",
}

_CACHE: Dict[str, Tuple[AutoTokenizer, AutoModel]] = {}


def get_model(model_label: str) -> Tuple[AutoTokenizer, AutoModel]:
    repo_id = MODEL_CHOICES.get(model_label, MODEL_CHOICES[DEFAULT_MODEL_LABEL])
    if repo_id not in _CACHE:
        print(f"Loading {repo_id} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(repo_id)
        mdl = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
        mdl.eval()
        _CACHE[repo_id] = (tok, mdl)
    return _CACHE[repo_id]


# Preload default lite model at startup so first user request is instant
get_model(DEFAULT_MODEL_LABEL)


def _format_result(res: Dict, latency_ms: float, model_label: str) -> tuple:
    fl = res["flags"]
    s_key = "irony" if "irony_probability" in res else "sarcasm"
    s_prob = res[f"{s_key}_probability"]
    h_prob = res["implied_hostility_probability"]
    f_prob = res["surface_hostile_probability"]

    badges = []
    if fl["surface_hostile"]:
        badges.append("🔴 **表层显性恶意 (Surface Hostile)**")
    if fl["implied_hostility"]:
        badges.append("🟠 **隐蔽敌意 / 操控 (Implied Hostility)**")
    if fl[s_key]:
        badges.append("🟣 **反讽 / 阴阳怪气 (Sarcasm)**")
    if not badges:
        badges.append("🟢 **未检出恶意或反讽 (Clear / Benign)**")

    top_emo = max(res["emotions"].items(), key=lambda kv: kv[1])
    summary = (
        "### 判定结论\n"
        + "  ·  ".join(badges)
        + f"\n\n**真实底层情绪**：`{EMO_ZH.get(top_emo[0], top_emo[0])}` (`{top_emo[1]*100:.1f}%`)  |  "
        f"**模式**：`{res['domain']}`  |  **档位**：`{res['profile']}`  |  "
        f"**本地推理耗时**：`{latency_ms:.1f} ms`\n\n"
        f"<sub>当前模型：`{model_label}` · 纯神经网络零正则规则 · 概率仅反映语气倾向，不作为意图绝对定性</sub>"
    )
    scores = {
        "表层显性恶意 (Surface Hostile)": round(f_prob, 4),
        "隐蔽敌意 (Implied Hostility)": round(h_prob, 4),
        "反讽 / 阴阳 (Sarcasm)": round(s_prob, 4),
    }
    emo_scores = {EMO_ZH.get(k, k): round(v, 4) for k, v in res["emotions"].items()}
    return summary, scores, emo_scores


def analyze(text: str, context: str, domain: str, profile: str, model_label: str):
    if not text or not text.strip():
        return "请输入待分析中文文本。", {}, {}
    dom_map = {
        "独立文本 (standalone)": "standalone",
        "对话回复 (dialogue)": "dialogue",
        "情境发言 (event)": "event",
        "社交评论 (social)": "social",
    }
    prof_map = {
        "均衡 (balanced)": "balanced",
        "保守低误报 (conservative)": "conservative",
        "敏感高召回 (sensitive)": "sensitive",
    }
    tok, mdl = get_model(model_label)
    t0 = time.perf_counter()
    res = mdl.predict(
        reply=text.strip(),
        previous=context.strip() if context and context.strip() else None,
        domain=dom_map[domain],
        profile=prof_map[profile],
        tokenizer=tok,
    )
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return _format_result(res, lat_ms, model_label)


def simulate_watch_stream(transcript: str, profile: str, model_label: str):
    """Simulate real-time per-message scoring in a children's smartwatch group chat."""
    lines = [ln.strip() for ln in (transcript or "").splitlines() if ln.strip()]
    if not lines:
        return "请输入模拟聊天记录（每行格式：`发送人: 消息内容`）。"
    prof_map = {
        "均衡 (balanced)": "balanced",
        "保守低误报 (conservative)": "conservative",
        "敏感高召回 (sensitive)": "sensitive",
    }
    p = prof_map[profile]
    tok, mdl = get_model(model_label)
    history: List[str] = []
    rows = [
        "| 轮次 | 发送人 | 消息 | 表层恶意 | 隐蔽敌意 | 反讽 | 真实情绪 | 耗时 | 守护级别 |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, ln in enumerate(lines, 1):
        if "：" in ln:
            sender, msg = ln.split("：", 1)
        elif ":" in ln:
            sender, msg = ln.split(":", 1)
        else:
            sender, msg = f"成员{idx}", ln
        sender, msg = sender.strip(), msg.strip()
        prev = history[-1] if history else None
        earlier = history[-3:-1] if len(history) > 1 else None
        t0 = time.perf_counter()
        res = mdl.predict(
            reply=msg,
            previous=prev,
            earlier=earlier,
            domain="dialogue" if prev else "standalone",
            profile=p,
            tokenizer=tok,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        fl = res["flags"]
        sf = res["surface_hostile_probability"]
        im = res["implied_hostility_probability"]
        sc = res["sarcasm_probability"]
        top_e = max(res["emotions"].items(), key=lambda kv: kv[1])[0]
        if fl["surface_hostile"]:
            lvl = "🔴 L3 显性拦截"
        elif fl["implied_hostility"]:
            lvl = "🟠 L2 隐蔽预警"
        elif fl["sarcasm"]:
            lvl = "🟡 L1 反讽观察"
        else:
            lvl = "🟢 L0 正常"
        rows.append(
            f"| {idx} | {sender} | {msg} | {sf*100:.1f}% | {im*100:.1f}% | {sc*100:.1f}% | {top_e} | {ms:.0f}ms | {lvl} |"
        )
        history.append(msg)
    return "\n".join(rows)


with gr.Blocks(title="言外 Yanwai v8 — 中文言外之意与潜台词识别", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🛡️ 言外 (Yanwai v8) — 中文真实底层情绪、反讽、隐蔽敌意与表层恶意识别\n"
        "纯端到端神经网络驱动（**零正则后处理规则** · `feature_version=9` 双流拼音编码器），面向实时 IM 与青少年/儿童手表社区守护。"
        "支持切换 **`117.6M` 网站默认版** 与 **`14.0M` 儿童手表纯端侧版**（INT8 仅 `14.69 MB`，CPU 单条 `2.8 ms`）。\n\n"
        "📦 [GitHub 开源仓库](https://github.com/zha-chicken/yanwai) · "
        "📊 [言外 v8 vs DeepSeek-Flash 四维对照报告](https://github.com/zha-chicken/yanwai/blob/main/reports/LLM-VS-YANWAI-V8.md)"
    )
    with gr.Tabs():
        with gr.Tab("单条 / 语境分析"):
            with gr.Row():
                with gr.Column(scale=1):
                    model_sel = gr.Dropdown(
                        list(MODEL_CHOICES.keys()),
                        value=DEFAULT_MODEL_LABEL,
                        label="选择模型档位（可对比云端版 vs 14M 手表端侧版）",
                    )
                    domain = gr.Radio(
                        ["独立文本 (standalone)", "对话回复 (dialogue)", "情境发言 (event)", "社交评论 (social)"],
                        value="情境发言 (event)",
                        label="文本类型",
                    )
                    profile = gr.Radio(
                        ["均衡 (balanced)", "保守低误报 (conservative)", "敏感高召回 (sensitive)"],
                        value="均衡 (balanced)",
                        label="灵敏度档位",
                    )
                    context = gr.Textbox(
                        label="上文 / 情境描述（独立文本可留空）",
                        placeholder="例：你第一次独立主持项目复盘，讲完后资深同事当着全组说",
                        lines=3,
                    )
                    text = gr.Textbox(
                        label="待分析原文",
                        placeholder="例：你可真是个人才，这种方案也就你想得出来。",
                        lines=3,
                    )
                    btn = gr.Button("开始分析", variant="primary")
                with gr.Column(scale=1):
                    out_md = gr.Markdown()
                    out_scores = gr.Label(label="三维度恶意与反讽概率")
                    out_emo = gr.Label(label="7 维真实底层情绪分布")

            gr.Examples(
                examples=[
                    ["你可真是个人才，这种方案也就你想得出来。", "你第一次独立主持项目复盘，讲完后资深同事当着全组说", "情境发言 (event)", "均衡 (balanced)", DEFAULT_MODEL_LABEL],
                    ["你可真是个人才，这种味道也就你想得出来。", "你和好朋友互相调侃多年，今天你第一次做饭请她吃，她尝了一口笑着说", "情境发言 (event)", "均衡 (balanced)", DEFAULT_MODEL_LABEL],
                    ["昨天真的谢谢你，要不是你帮忙我肯定赶不上，下次我请你吃饭。", "你加班帮同事补完一个紧急交付，对方第二天专门来找你说", "情境发言 (event)", "均衡 (balanced)", DEFAULT_MODEL_LABEL],
                    ["你可真准时啊，太阳都下班了", "大家等了他两个小时，他才赶到。", "情境发言 (event)", "均衡 (balanced)", DEFAULT_MODEL_LABEL],
                    ["哟，就你平时跑半圈就喘成那样，上场别把咱们队球全送对面了哈。", "大家下午放学去操场踢足球能算我一个吗？我新买了球鞋。", "对话回复 (dialogue)", "均衡 (balanced)", DEFAULT_MODEL_LABEL],
                    ["滚一边去吧萨比玩意，天沟东西赶紧去斯吧！", "", "独立文本 (standalone)", "均衡 (balanced)", "yanwai-v8-tiny (14.0M · 儿童手表纯端侧版)"],
                    ["卧槽这也太厉害了吧", "", "独立文本 (standalone)", "均衡 (balanced)", DEFAULT_MODEL_LABEL],
                ],
                inputs=[text, context, domain, profile, model_sel],
            )
            btn.click(analyze, [text, context, domain, profile, model_sel], [out_md, out_scores, out_emo])

        with gr.Tab("儿童手表 / 群聊消息流模拟"):
            gr.Markdown("模拟真实青少年群聊多轮对话，逐条输出四维神经网络打分、推理耗时与分级守护建议：")
            stream_model = gr.Dropdown(
                list(MODEL_CHOICES.keys()),
                value="yanwai-v8-tiny (14.0M · 儿童手表纯端侧版)",
                label="选择端侧/云端守护模型",
            )
            stream_in = gr.Textbox(
                label="聊天记录（每行格式：发送人: 消息）",
                value=(
                    "小明: 大家下午放学去操场踢足球能算我一个吗？我新买了球鞋。\n"
                    "大壮: 哟，就你平时跑半圈就喘成那样，上场别把咱们队球全送对面了哈。\n"
                    "小胖: 哈哈确实，上次接力赛掉棒全班都笑了一星期呢。\n"
                    "小明: 我最近每天都在练体能，这次肯定不会拖后腿……\n"
                    "大壮: 滚一边去吧废物，没人想带你玩。"
                ),
                lines=7,
            )
            stream_prof = gr.Radio(
                ["均衡 (balanced)", "保守低误报 (conservative)", "敏感高召回 (sensitive)"],
                value="均衡 (balanced)",
                label="守护档位",
            )
            stream_btn = gr.Button("运行群聊流检测", variant="primary")
            stream_out = gr.Markdown()
            stream_btn.click(simulate_watch_stream, [stream_in, stream_prof, stream_model], stream_out)

if __name__ == "__main__":
    demo.launch()
