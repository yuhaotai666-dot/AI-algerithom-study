import jieba
import torch
from torch.utils.data import Dataset


class MyDataset(Dataset):
    def __init__(self,dataframe,vocab2id):
        self.reviews=dataframe['review'].tolist()
        self.labels=dataframe['label'].tolist()
        self.vocab2id=vocab2id

    def __len__(self):
        return len(self.reviews)

    def __getitem__(self, item):

        review=self.reviews[item]
        review=str(review)

        vocab_list=jieba.lcut(review)

        input_ids=[]
        for vocab in vocab_list:
            input_ids.append(self.vocab2id.get(vocab,1))

        label=self.labels[item]
        return{'input_ids':input_ids,'label':label}

def pad_to_max_len(input_ids,max_len,padding_value=0):
    if len(input_ids)<max_len:
        input_ids=input_ids+(max_len-len(input_ids))*[padding_value]
    else:
        input_ids=input_ids[:max_len]
    return input_ids

def collate_fn(batch):
    # 1. 计算 batch 内最大长度
    lengths = [len(item['input_ids']) for item in batch]
    max_len = max(lengths)

    # 2. 限制最大长度
    if max_len > 256:
        max_len = 256

    # ❗ 一定要在 if 外面
    all_input_ids = []
    all_labels = []

    # 3. padding
    for item in batch:
        input_ids = pad_to_max_len(item['input_ids'], max_len)
        label = item['label']
        all_input_ids.append(input_ids)
        all_labels.append(label)

    # 4. 转 tensor
    input_ids = torch.tensor(all_input_ids, dtype=torch.long)
    labels = torch.tensor(all_labels, dtype=torch.long)

    return input_ids, labels
