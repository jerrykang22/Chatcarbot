import pandas as pd
import re
import jieba
import string
import json
import traceback
from typing import Any, Text, Dict, List, Tuple
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.events import SlotSet, FollowupAction
import random

PAGE_SIZE = 5

# --- 1. 数据加载 ---
global_df = pd.DataFrame()


def load_data():
    global global_df
    try:
        data_path = "资料清单.csv"
        try:
            df = pd.read_csv(data_path, encoding='gbk')
        except UnicodeDecodeError:
            df = pd.read_csv(data_path, encoding='utf-8')

        df['ID'] = df['ID'].astype(str)
        df['层级路径'] = df['层级路径'].fillna('').astype(str)
        df['关联文件名称'] = df['关联文件名称'].fillna('').astype(str)

        # 1. 创建一个用于搜索的临时清洗列：剔除文件名中【】和 [] 及其内部的所有内容
        clean_filename_for_search = df['关联文件名称'].str.replace(r'\[.*?\]|【.*?】', '', regex=True)

        # 2. 使用清洗后的名称构建 search_text
        df['search_text'] = (df['层级路径'] + "->" + clean_filename_for_search).str.lower()

        global_df = df
        print(f"✅ 数据加载成功: {len(global_df)} 行")
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")


load_data()


# --- 2. 核心算法 ---

def validate_option_exists(df: pd.DataFrame, option: str) -> bool:
    """预筛选验证"""
    if not option or not option.strip(): return False
    filtered = df[df['search_text'].str.contains(option.lower(), regex=False)]
    if filtered.empty:
        clean = option.replace(" ", "")
        filtered = df[df['search_text'].str.replace(" ", "").str.contains(clean.lower(), regex=False)]
    return not filtered.empty


def extract_strict_model(df_subset: pd.DataFrame, query_words: List[str]) -> List[Tuple[str, str]]:
    """Step 1 专用: 严格提取 (通用逻辑优化版 - 修复重复显示问题)"""

    # 使用字典进行归一化分组：Key=清洗后的标准串, Value=原始串列表
    token_groups = {}

    # 正则逻辑: (中文或数字开头) + (分隔符) + (英文/数字后缀)
    pattern = re.compile(r'([\u4e00-\u9fa50-9]+[\s_\-\.:]*([a-zA-Z0-9]+))')

    # 后缀黑名单 (技术参数单位等)
    SUFFIX_BLACKLIST = {
        'pdf', 'doc', 'docx', 'jpg', 'png', 'xls', 'xlsx',
        'ecu', 'bcm', 'abs', 'vcu', 'tbox', 'scr', 'can', 'lin',
        'mm', 'cm', 'kg', 'v', 'a', 'kw', 'hp', 'nm'
    }

    # 前缀黑名单 (排除掉虽长但非车系的词)
    PREFIX_BLACKLIST = {
        '载货车', '牵引车', '自卸车', '专用车', '底盘', '整车',
        '原理图', '接线图', '电路图', '线束', '示意图', '发动机', '变速箱'
    }

    for filename in df_subset['关联文件名称']:
        # 1. 清洗干扰符号
        clean_filename = re.sub(r'【.*?】', '', filename)

        matches = pattern.findall(clean_filename)
        for full_token, core_token in matches:
            token_lower = core_token.lower()

            # 提取前缀部分
            try:
                prefix = full_token.replace(core_token, "").strip(" _-.:")
            except:
                prefix = ""

            # --- [核心通用逻辑] ---

            # 1. 长度过滤
            if len(prefix) < 2: continue

            # 2. 纯数字过滤
            if prefix.isdigit(): continue

            # 3. 语义过滤
            if prefix in PREFIX_BLACKLIST: continue

            # 4. 后缀过滤
            if (len(core_token) > 1 and
                    not core_token.isdigit() and
                    token_lower not in SUFFIX_BLACKLIST and
                    token_lower not in query_words):

                if validate_option_exists(df_subset, full_token):
                    # 生成去符号的标准键 (去除 _ - . : 及空格)
                    # 这样所有变体都会指向同一个 Key
                    clean_key = re.sub(r'[\s_\-\.:]', '', full_token).lower()

                    if clean_key not in token_groups:
                        token_groups[clean_key] = []

                    # 记录原始写法，以便后续选出最佳展示名称
                    token_groups[clean_key].append(full_token)

    if not token_groups: return []

    # --- [聚合逻辑] ---
    final_candidates = []
    from collections import Counter

    for key, raw_tokens in token_groups.items():
        # 找出该组中出现频率最高的原始写法，作为代表展示给用户
        # 这样既合并了权重，又保证了展示的选项是数据库中存在的最准确的文件名
        most_common_raw = Counter(raw_tokens).most_common(1)[0][0]

        # 将该组的所有计数都加在这个代表词上
        final_candidates.extend([most_common_raw] * len(raw_tokens))

    return [(item[0], "系列") for item in Counter(final_candidates).most_common(50)]


def extract_loose_details(df_subset: pd.DataFrame, history_keywords: List[str]) -> List[Tuple[str, str]]:
    """Step 3 专用: 细节提取"""
    candidates = []
    pattern = re.compile(r'(?<!\.)\b[a-zA-Z0-9\.]+\b')
    BLACKLIST = {
        'pdf', 'doc', 'docx', 'jpg', 'png', 'xls', 'xlsx', 'txt',
        '电路图', '原理图', '维修', '手册', '定义',
        'ecu', 'bcm', 'abs', 'vcu', 'tbox', 'scr', 'can', 'lin',
        'mm', 'cm', 'kg', 'v', 'a', 'kw', 'pin', 'id',
        '整车', '发动机', '底盘', '车身'
    }

    for filename in df_subset['关联文件名称']:
        matches = pattern.findall(filename)
        for token in matches:
            token = token.strip('.')
            token_lower = token.lower()

            if len(token) <= 1: continue
            if token.isdigit(): continue
            if token_lower in [h.lower() for h in history_keywords]: continue

            if token_lower not in BLACKLIST:
                if validate_option_exists(df_subset, token):
                    candidates.append(token)

    if not candidates: return []
    from collections import Counter
    return [(item[0], "特征") for item in Counter(candidates).most_common(50)]


def get_path_categories(df_subset: pd.DataFrame) -> List[Tuple[str, str]]:
    """Step 2: 路径分类"""
    paths = df_subset['层级路径'].tolist()
    if not paths: return []
    split_paths = [p.split('->') for p in paths]
    if not split_paths: return []

    min_len = min(len(p) for p in split_paths)
    SKIP_NODES = {'电路图', '原理图', '图纸', '文件', '资料', '图册', 'PDF', 'DOCX'}

    diverge_index = -1
    valid_opts_cache = []

    for i in range(min_len):
        level_values = set(p[i] for p in split_paths)
        clean_values = {v for v in level_values if v.strip()}
        meaningful_values = {v for v in clean_values if v not in SKIP_NODES}

        current_valid_opts = []
        for v in meaningful_values:
            if validate_option_exists(df_subset, v):
                current_valid_opts.append(v)

        if len(set(current_valid_opts)) > 1:
            diverge_index = i
            valid_opts_cache = list(set(current_valid_opts))
            break

    if diverge_index != -1 and valid_opts_cache:
        valid_opts_cache.sort()
        return [(opt, "分类") for opt in valid_opts_cache]

    return []


def get_selected_value(tracker: Tracker) -> Text:
    full_text = tracker.latest_message.get('text', "")
    if "/select_option" in full_text:
        try:
            prefix = '{"val":"'
            start_index = full_text.find(prefix)
            if start_index != -1:
                start = start_index + len(prefix)
                end = full_text.find('"}', start)
                if end != -1:
                    return full_text[start:end]
        except:
            pass
    val = next(tracker.get_latest_entity_values("brand_model"), None)
    if val: return val
    menu_map = tracker.get_slot("current_menu_map")
    if menu_map:
        clean_text = full_text.strip().upper().replace(".", "")
        if len(clean_text) == 1 and clean_text in menu_map:
            return menu_map[clean_text]
    return re.sub(r'^[A-Z][\.\s]+', '', full_text.strip())


def format_buttons(options_with_labels: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
    buttons = []
    letters = string.ascii_uppercase
    for idx, (opt, label) in enumerate(options_with_labels):
        letter = letters[idx % 26]
        buttons.append({
            "title": f"{letter}. 【{label}】 {opt}",
            "payload": f'/select_option{{"val":"{opt}"}}'
        })
    return buttons


def format_final_result(df_results: pd.DataFrame, forced_truncate: bool = False) -> Text:
    count = len(df_results)
    limit = count

    # 1. 并没有找到数据（防御性编程，防止万一）
    if count == 0:
        return "😔 哎呀，好像没有找到完全匹配的资料，要不您换个词试试？"

    # 2. 只有 1 个结果 -> 极速响应的感觉
    if count == 1:
        prefix = random.choice([
            "🎯 命中目标！为您找到一份精准资料：",
            "🎉 只有一份最匹配的，应该是这个没错了：",
            "✅ 找到了，就是这份："
        ])
        msg = f"{prefix}\n"

    # 3. 结果被截断 (forced_truncate = True) -> 表达“帮你减负”
    elif forced_truncate:
        msg = f"📚 资料库里相关的图纸有点多（共 {count} 份）。\n怕您看不过来，我先列出最靠前的 5 份供您参考：\n"
        limit = 5

    # 4. 结果适中 (2-10个) -> 正常的交付口吻
    else:
        msg = f"🆗 帮您整理好了，一共 {count} 份资料，请过目：\n"

    for _, row in df_results.head(limit).iterrows():
        msg += f"📄 **ID: {row['ID']}**\n   ┗ {row['关联文件名称']}\n"

    if forced_truncate:
        msg += "\n💡 如果这些不是您想要的，可以尝试更具体的关键词哦。"

    return msg


# --- 3. Action Logic ---

class ActionHandleSelection(Action):
    def name(self) -> Text:
        return "action_handle_selection"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        print("\n🚀 [Step 2+] ActionHandleSelection (结果导向级联策略) 启动...")
        try:
            full_text = tracker.latest_message.get('text', "").strip()

            # 定义关键词
            RESTART_KEYWORDS = {'重新', '重搜', '重选', '退出', 'restart', 'reset', 'quit', '重新开始'}
            BACK_KEYWORDS = {'返回', '上一步', 'back', 'return', '上一级', '返回上一级'}

            # 获取当前状态
            state_str = tracker.get_slot("candidate_ids")

            # --- [2: 智能转发逻辑] ---
            # 如果没有历史状态（即会话过期或初次进入），但接收到了输入
            if not state_str or state_str == "[]":

                # 1. 场景：用户想重置/重新开始
                if any(k in full_text.lower() for k in RESTART_KEYWORDS):
                    # 话术优化：保持您代码中已有的随机逻辑，无需改动
                    msgs = [
                        "👌 没问题，咱们重新开始。请告诉我您想查哪款车的资料？",
                        "🔄 好的，之前的记录已清空。您可以输入新的车型或关键词了。",
                        "好的，让我们从头来过。这次您想找什么？"
                    ]
                    dispatcher.utter_message(text=random.choice(msgs))
                    return [SlotSet("candidate_ids", "[]"), SlotSet("current_menu_map", None)]

                # 2. 场景：用户在起点还在喊“返回”
                if any(k in full_text.lower() for k in BACK_KEYWORDS):
                    # 话术优化：保持您代码中已有的随机逻辑
                    msgs = [
                        "👇 您现在就在最顶层啦，不用再往回退了。直接告诉我您想查什么就好！",
                        "已经退无可退啦 😂，这里就是起点。请输入您要查询的关键词。",
                        "咱们现在就在第一步，随时可以开始搜索。您想查哪个车型？"
                    ]
                    dispatcher.utter_message(text=random.choice(msgs))
                    return []

                # 3. 场景：静默转发
                print(f"⚠️ 检测到无活跃会话，将输入 '{full_text}' 视为新搜索请求，转发至 action_search_circuit")
                return [FollowupAction("action_search_circuit")]


            state_data = json.loads(state_str)
            fuzzy_keywords = state_data.get("fuzzy_keywords", [])
            strict_filters = state_data.get("strict_filters", [])
            current_page = state_data.get("page", 0)

            is_back_operation = False
            is_more_operation = False

            if any(k in full_text.lower() for k in RESTART_KEYWORDS):
                # 修改：更自然的重置提示
                dispatcher.utter_message(text="🔄 好的，之前的筛选记录都清空了。您可以输入新的关键词重新开始搜索。")
                return [SlotSet("candidate_ids", "[]"), SlotSet("current_menu_map", None)]

            if "/more_options" in full_text or full_text == "更多" or full_text == "查看更多":
                print("✨ 用户点击了【更多】")
                is_more_operation = True
                current_page += 1

            elif any(k in full_text.lower() for k in BACK_KEYWORDS):
                is_back_operation = True
                current_page = 0
                if strict_filters:
                    removed = strict_filters.pop()
                    print(f"🔙 执行回退，移除: {removed}")
                    # 修改：告诉用户撤销了什么，语气更柔和
                    dispatcher.utter_message(text=f"👌 已帮您返回上一级（撤销了条件: {removed}）")
                else:
                    print("🔙 已在根目录")
                    # 修改：提示用户已在顶层
                    dispatcher.utter_message(text="👇 这里已经是目录的最顶层啦。如果您想查别的，直接输入关键词告诉我就行。")

            else:
                selected_val = get_selected_value(tracker)
                if not selected_val:
                    # 修改：当听不懂用户选择时，温和地引导
                    dispatcher.utter_message(text="🤔 抱歉，我没太听懂您的选择。您可以直接点击下方的按钮，或者重新告诉我您想找什么。")
                    return []
                else:
                    if selected_val not in strict_filters:
                        strict_filters.append(selected_val)
                    current_page = 0

            # --- 筛选逻辑 ---
            current_df = global_df.copy()
            for strict_val in strict_filters:
                filtered = current_df[current_df['search_text'].str.contains(strict_val.lower(), regex=False)]
                if filtered.empty:
                    clean_val = strict_val.replace(" ", "")
                    filtered = current_df[
                        current_df['search_text'].str.replace(" ", "").str.contains(clean_val.lower(), regex=False)]
                current_df = filtered

                if current_df.empty:
                    # 修改：筛选结果为空时的安抚
                    dispatcher.utter_message(text=f"🚫 哎呀，路径 **{'+'.join(strict_filters)}** 好像没有对应的内容。我帮您重置了，咱们重新来过吧，请告诉我您要查找的内容。")
                    return [SlotSet("candidate_ids", "[]")]

            # --- 排序逻辑 (未修改) ---
            if fuzzy_keywords:
                scores = pd.Series(0, index=current_df.index)
                for kw in fuzzy_keywords:
                    scores += current_df['search_text'].str.contains(kw, regex=False).astype(int)
                current_df['score'] = scores
                max_score = current_df['score'].max()
                if max_score > 0:
                    current_df = current_df[current_df['score'] == max_score]
                current_df = current_df.sort_values(by='score', ascending=False)

            count = len(current_df)

            nav_buttons = [
                {"title": "⬅️ 返回上一级", "payload": "返回上一级"},
                {"title": "🔄 重新开始", "payload": "重新开始"}
            ]

            if count <= 5 and not is_more_operation:
                # 注意：format_final_result 函数内部也建议按照之前的建议进行优化
                dispatcher.utter_message(text=format_final_result(current_df))
                dispatcher.utter_message(text="您接下来想做什么呢？", buttons=nav_buttons)
                state_data["strict_filters"] = strict_filters
                state_data["page"] = 0
                return [SlotSet("candidate_ids", json.dumps(state_data)), SlotSet("current_menu_map", None)]

            # --- 结果导向级联策略 (未修改) ---

            final_display_list = []
            prompt_type = ""

            # 1. 尝试 Path (分类)
            raw_path_options = get_path_categories(current_df)
            path_options = []
            seen = set()
            for opt, label in raw_path_options:
                if opt not in strict_filters and opt not in seen:
                    path_options.append((opt, label))
                    seen.add(opt)

            if len(path_options) > 1:
                final_display_list = path_options
                prompt_type = "分类"

            # 2. 尝试 Series (系列)
            if len(final_display_list) <= 1:
                raw_model_options = extract_strict_model(current_df, fuzzy_keywords)
                model_options = []
                seen = set()
                for opt, label in raw_model_options:
                    if opt not in strict_filters and opt not in seen:
                        model_options.append((opt, label))
                        seen.add(opt)

                if len(model_options) > 1:
                    final_display_list = model_options
                    prompt_type = "系列"

            # 3. 尝试 Details (特征)
            if len(final_display_list) <= 1 and count > 5:
                print("⚠️ [Cascade] 强制启用细节提取策略")
                raw_detail_options = extract_loose_details(current_df, fuzzy_keywords)
                detail_options = []
                seen = set()
                for opt, label in raw_detail_options:
                    if opt not in strict_filters and opt not in seen:
                        detail_options.append((opt, label))
                        seen.add(opt)

                final_display_list = detail_options
                prompt_type = "特征"

            # --- 最终检查 ---
            total_candidates = len(final_display_list)

            if total_candidates <= 1:
                dispatcher.utter_message(text=format_final_result(current_df, forced_truncate=True))
                return [SlotSet("candidate_ids", "[]")]

            start_idx = current_page * PAGE_SIZE
            end_idx = start_idx + PAGE_SIZE
            display_options = final_display_list[start_idx:end_idx]

            if not display_options and current_page > 0:
                # 修改：分页结束时的提示
                dispatcher.utter_message(text="📄 后面没有更多啦，我帮您翻回第一页，您再看看有没有需要的？")
                current_page = 0
                start_idx = 0
                end_idx = PAGE_SIZE
                display_options = final_display_list[start_idx:end_idx]

            has_more = total_candidates > end_idx

            if is_more_operation:
                # 修改：分页显示提示
                prompt_msg = f"📄 第 {current_page + 1} 页 - 还有更多选项 ({start_idx + 1}-{min(end_idx, total_candidates)} / {total_candidates})："
            else:
                # 修改：核心引导语，告诉用户找到了多少，并引导下一步
                prompt_msg = f"✅ 我为您找到了 {count} 份相关资料。为了更精准一点，请告诉我您想要查看的 **{prompt_type}**："

            option_buttons = format_buttons(display_options)

            if has_more:
                option_buttons.append({
                    "title": "▶️ 更多...",
                    "payload": "/select_option{\"val\":\"/more_options\"}"
                })

            all_buttons = option_buttons + nav_buttons

            dispatcher.utter_message(text=prompt_msg)
            dispatcher.utter_message(buttons=all_buttons)

            state_data["strict_filters"] = strict_filters
            state_data["page"] = current_page

            menu_map = {string.ascii_uppercase[i]: opt for i, (opt, label) in enumerate(display_options)}

            return [SlotSet("candidate_ids", json.dumps(state_data)), SlotSet("current_menu_map", menu_map)]

        except Exception as e:
            print(f"❌ 系统错误: {traceback.format_exc()}")
            # 修改：报错时的友好提示
            dispatcher.utter_message(text="😵 抱歉，系统稍微有点卡壳。麻烦您输入“重新开始”让我刷新一下，谢谢！")
            return []


class ActionSearchCircuit(Action):
    def name(self) -> Text:
        return "action_search_circuit"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        print("\n🚀 [Step 1] ActionSearch (结果导向级联策略) 启动...")
        try:
            user_input = tracker.latest_message.get('text', "")

            BACK_KEYWORDS = {'返回', '上一步', 'back', 'return', '上一级', '返回上一级'}
            if any(k in user_input.lower() for k in BACK_KEYWORDS):
                return ActionHandleSelection().run(dispatcher, tracker, domain)

            STOP_WORDS = {
                '我', '想要', '求', '找', '的', '吗', '请问', '一个', '相关',
                '图', '图片', '图纸', '图册',
                '资料', '书', '手册', '说明书',
                '电路', '电路图', '线路', '线路图', '接线', '接线图', '原理', '原理图',
                '定义', '针脚', '位置', '维修'
            }
            seg_list = jieba.lcut_for_search(user_input)
            keywords = [w.lower() for w in seg_list if w.strip() and w not in STOP_WORDS]

            if not keywords:
                # 话术优化：给出具体示例，语气更委婉
                dispatcher.utter_message(text="🤔 我好像没听出具体的车型或系列名称。麻烦您提供更详细的信息（比如“三一75”或“欧曼ETX”），这样我找得更准！")
                return []

            scores = pd.Series(0, index=global_df.index)
            for kw in keywords:
                scores += global_df['search_text'].str.contains(kw, regex=False).astype(int)

            max_score = scores.max()
            if max_score == 0:
                # 话术优化：表达遗憾和努力，而不是冷冰冰的报错
                dispatcher.utter_message(text=f"🙈 哎呀，翻遍了资料库也没找到跟“{' '.join(keywords)}”相关的内容。要不您换个关键词（比如车型代号）再试试？")
                return [SlotSet("candidate_ids", "[]")]

            filtered_df = global_df[scores == max_score].copy()
            count = len(filtered_df)
            print(f"📊 命中数量: {count}")

            promoted_strict_filters = []
            for kw in keywords:
                if filtered_df['search_text'].str.contains(kw, regex=False).all():
                    promoted_strict_filters.append(kw)

            state_data = {
                "fuzzy_keywords": keywords,
                "strict_filters": promoted_strict_filters,
                "page": 0
            }

            if count <= PAGE_SIZE:
                # 注意：format_final_result 函数内部也建议按照之前的建议进行优化
                dispatcher.utter_message(text=format_final_result(filtered_df))
                return [SlotSet("candidate_ids", "[]")]

            # --- 核心修改：结果导向级联策略 (Step 1也应用) ---
            final_display_list = []
            prompt_type = ""

            # 1. 尝试 Path
            raw_path_options = get_path_categories(filtered_df)
            path_options = []
            seen = set()
            for opt, label in raw_path_options:
                if opt not in seen:
                    path_options.append((opt, label))
                    seen.add(opt)

            if len(path_options) > 1:
                final_display_list = path_options
                prompt_type = "分类"

            # 2. 尝试 Series
            if len(final_display_list) <= 1:
                raw_model_options = extract_strict_model(filtered_df, keywords)
                model_options = []
                seen = set()
                for opt, label in raw_model_options:
                    if opt not in seen:
                        model_options.append((opt, label))
                        seen.add(opt)

                if len(model_options) > 1:
                    final_display_list = model_options
                    prompt_type = "系列"

            # 3. 尝试 Details
            if len(final_display_list) <= 1 and count > 5:
                print("⚠️ [Cascade Search] 强制启用细节提取策略")
                raw_detail_options = extract_loose_details(filtered_df, keywords)
                detail_options = []
                seen = set()
                for opt, label in raw_detail_options:
                    if opt not in seen:
                        detail_options.append((opt, label))
                        seen.add(opt)

                final_display_list = detail_options
                prompt_type = "特征"

            if len(final_display_list) <= 1:
                dispatcher.utter_message(text=format_final_result(filtered_df, forced_truncate=True))
                return [SlotSet("candidate_ids", "[]")]

            display_options = final_display_list[:PAGE_SIZE]
            has_more = len(final_display_list) > PAGE_SIZE

            # 话术优化：带有情感色彩的反馈，并明确告诉用户下一步该做什么
            msg_text = f"✅ 太棒了，帮您找到了 {count} 份资料！\n为了更精准地定位，请告诉我您想看哪个 **{prompt_type}**："
            dispatcher.utter_message(text=msg_text)

            option_buttons = format_buttons(display_options)

            if has_more:
                option_buttons.append({
                    "title": "▶️ 还有更多，点我看...",  # 按钮文字也更口语化
                    "payload": f'/select_option{{"val":"/more_options"}}'
                })

            dispatcher.utter_message(buttons=option_buttons)

            menu_map = {string.ascii_uppercase[i]: opt for i, (opt, label) in enumerate(display_options)}

            return [SlotSet("candidate_ids", json.dumps(state_data)),
                    SlotSet("current_menu_map", menu_map)]

        except Exception as e:
            print(f"❌ 系统错误: {traceback.format_exc()}")
            # 话术优化：幽默化处理错误
            dispatcher.utter_message(text="😵 哎呀，系统刚才打了个盹（出错了）。麻烦您重新输入一下，或者稍后再试。")
            return []