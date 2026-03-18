"""
@file   : run_train.py
@time   : 2025-03-01
"""
import os
import torch
import json
import pandas as pd
from tqdm import tqdm
from torch import nn
from model import GRUModel
from torch.optim import Adam
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from data_helper import MyDataset, collate_fn


# 1. 加载数据
# 2. 实现dataset
# 3. 实现dataloader


def evaluate(model, test_dataloader):
    model.eval()   # 告诉模型 接下来要做验证
    all_predict = []
    all_target = []
    for batch in tqdm(test_dataloader):
        input_ids, label = batch
        # print(input_ids.size())   # (32, ?)
        # print(label.size())   # (32,)
        logits = model(input_ids)
        _, pred = torch.max(logits, dim=1)
        pred = pred.numpy().tolist()
        label = label.numpy().tolist()
        all_predict.extend(pred)
        all_target.extend(label)

    acc = accuracy_score(all_target, all_predict)
    return acc


if __name__ == '__main__':
    batch_size = 128
    num_epoch = 10
    os.makedirs('output', exist_ok=True)   # 创建output文件夹

    # step1: 加载数据
    train_df = pd.read_csv("./data/train.csv")
    test_df = pd.read_csv('./data/test.csv')
    print("训练集数量:", train_df.shape)   # 训练集数量: (6989, 2)
    print("测试集数量:", test_df.shape)   # 测试集数量: (777, 2)

    vocab2id = json.load(open('./data/vocab2id.json', 'r', encoding='utf8'))
    vocab_size = len(vocab2id)
    print('词表的大小:', vocab_size)  # 词表的大小: 10002   # {'xx': 13, 'xxx': 42}

    # step2: 实现Dataset
    train_dataset = MyDataset(train_df, vocab2id)
    test_dataset = MyDataset(test_df, vocab2id)

    # step3: 实现dataloader
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # step4: 实例化模型
    model = GRUModel(vocab_size)
    loss_func = nn.CrossEntropyLoss()  # 交叉熵损失函数

    # step5: 优化器
    optimizer = Adam(model.parameters(), lr=0.001)   # 优化器  更新梯度
    best_acc = 0
    for epoch in range(num_epoch):
        for step, batch in enumerate(train_dataloader):
            input_ids, label = batch
            # print(input_ids.size())   # (32, ?)
            # print(label.size())   # (32,)
            logits = model(input_ids)
            # 算损失
            loss = loss_func(logits, label)
            optimizer.zero_grad()  # 清空当前优化器中梯度
            loss.backward()  # 反向求导 得到每个参数的梯度

            # nn.utils.clip_grad_norm_(model.parameters(), max_norm=20)  # 梯度裁剪
            optimizer.step()  # 把上一步梯度 更新到参数上
            print("epoch:{}, step:{}, loss:{}".format(epoch, step, loss.item()))  # loss.item(): 和梯度断开

        eval_acc = evaluate(model, test_dataloader)
        print("epoch:{}, eval_acc:{}".format(epoch, round(eval_acc, 4)))

        if eval_acc > best_acc:
            best_acc = eval_acc
            torch.save(model.state_dict(), './output/best_model.bin')