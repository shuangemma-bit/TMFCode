"""
EDA编程
探索数据分析编程，是一种数据集以总结其主要特征，通常与图形表示法结合使用的编程方法
目的：检测异常，测试假设，从而对数据集有一个更直观的了解
"""

import pandas as pd
import jieba
from config import Config

conf = Config()

#1.定义变量，记录待处理的文件路径
#current_path = conf.train_datapath
current_path = conf.test_datapath
#current_path = conf.dev_datapath

#读取数据
df = pd.read_csv(current_path,sep='\t',names=['text','label'])
print(f'数据前5行:\n{df.head()}')

#进行分词处理，对输入文本进行分词
#s:传入的句子
def cut_sentence(s):
    return ' '.join(list(jieba.cut(s))[:30])

#对每行文本进分词并存到words列
df['word'] = df['text'].apply(cut_sentence)
print(f'分词处理后的数据集前5行数据：\n{df.head()}')

#保存处理后的数据
if 'train' in current_path:
    df.to_csv(conf.process_train_path,index=False)
    print(f'训练集保存成功，存储路径：{conf.process_train_path}')
elif 'test' in current_path:
    df.to_csv(conf.process_test_path, index=False)
    print(f'训练集保存成功，存储路径：{conf.process_test_path}')
elif 'dev' in current_path:
    df.to_csv(conf.process_dev_path, index=False)
    print(f'训练集保存成功，存储路径：{conf.process_dev_path}')




