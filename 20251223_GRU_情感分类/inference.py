"""
@file   : inference.py
@time   : 2025-03-01
"""
"""
@file   : inference.py
@time   : 2025-03-01
"""

import json
import torch
import jieba
from model import GRUModel  # ✅ 改成你的 GRU 模型类名


def process_data(text, vocab2id, max_len=256, pad_id=0, unk_id=1):
    tokens = jieba.lcut(str(text))
    input_ids = [vocab2id.get(t, unk_id) for t in tokens]

    # 截断
    input_ids = input_ids[:max_len]

    # padding 到固定长度（推理时建议固定，和训练对齐）
    if len(input_ids) < max_len:
        input_ids = input_ids + [pad_id] * (max_len - len(input_ids))

    # shape: [1, max_len]
    return torch.tensor([input_ids], dtype=torch.long)


if __name__ == '__main__':
    vocab2id = json.load(open('./data/vocab2id.json', 'r', encoding='utf8'))

    # 1) 实例化 GRU 模型 + 加载权重
    model = GRUModel(len(vocab2id))
    model.load_state_dict(torch.load('./output/best_model.bin', map_location='cpu'))
    model.eval()

    while True:
        text = input("输入要判断的评论:")
        input_ids = process_data(text, vocab2id)

        with torch.no_grad():
            logits = model(input_ids)  # shape: [1, 2]
            pred = torch.argmax(logits, dim=1).item()  # 0 or 1

        if pred == 0:
            print("负向评论")
        else:
            print("正向评论")
