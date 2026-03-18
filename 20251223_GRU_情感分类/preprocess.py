import jieba
import json
import pandas as pd
from tqdm import tqdm

def build_vocab(df):
    content_list=df['review'].tolist()

    vocab2count={}
    for content in tqdm(content_list):
        content=str(content)
        vocab_list=jieba.lcut(content)
        for v in vocab_list:
            if v in vocab2count:
                vocab2count[v]+=1
            else:
                vocab2count[v]=1

    vocab2count=sorted(vocab2count.items(),key=lambda x:x[1],reverse=True)
    vocab2count=vocab2count[:10000]

    vocab2id={}
    vocab2id['PAD']=0
    vocab2id['UNK']=1

    i=2
    for v in vocab2count:
        v=v[0]
        vocab2id[v]=i
        i+=1
    json.dump(vocab2id,open('./data/vocab2id.json', 'w', encoding='utf8'),ensure_ascii=False)

def split_data(df):
    train_df=df.sample(frac=0.9)
    test_df=df.drop(train_df.index)
    train_df=train_df.reset_index(drop=True)
    test_df=test_df.reset_index(drop=True)
    train_df.to_csv("./data/train.csv", index=False)
    test_df.to_csv("./data/test.csv", index=False)

if __name__=='__main__':
    df=pd.read_csv("./data/ChnSentiCorp_htl_all.csv")
    build_vocab(df)
    split_data(df)