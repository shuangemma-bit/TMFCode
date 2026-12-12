#脚本用于bert分类模型的定义和创建

import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer
from config import Config

#1.创建配置文件对象
conf = Config()

#2.定义Bert分类模型（继承nn.module）实现自定义神经网络
class BertClassifier(nn.Module):
    #2.1模型初始化，加载预训练bert并定义分类层
    def __init__(self):
        #1.初始化父类成员
        super().__init__()
        #2.加载预训练的模型
        self.bert = BertModel.from_pretrained(conf.bert_path)

        #3.定义全连接层，分类层，输入为bert隐藏层维度(768)，输出为类别数量(10)
        self.fc = nn.Linear(conf.bert_config.hidden_size,conf.num_classes)

    #2.2 前向传播
    def forward(self,input_ids,attention_mask):
        #将tokenID和注意力掩码给bert模型，获取输出
        outputs = self.bert(input_ids,attention_mask)
        #BERT 提取的特征给全连接获取特征获取分类模型输出的10个原始分数
        #输入768个特征，输出10个类别的分数。
        logits = self.fc(outputs.pooler_output)

        return logits

#3测试
if __name__ =='__main__':
    #1.加载分词器，将本文转为模型可识别token
    tokenizer = BertTokenizer.from_pretrained(conf.bert_path)

    #2.准备实力文本
    texts =['我是大美女','今天不开心']

    #3.将原始文本转位模型所需的tokenID和注意力掩码
    encoded_inputs = tokenizer(
        texts,
        padding='max_length',
        max_length=9,
        truncation=True,
        return_tensors='pt'
    )

    #4.提取模型输入张量，从编码结果中获取input_ids和attention_mask
    input_ids = encoded_inputs['input_ids']
    attention_mask = encoded_inputs['attention_mask']
    print(f'input_ids:{input_ids}')
    print(f'attention_mask:{attention_mask}')

    #5.创建自定义的bert分类模型实例
    model = BertClassifier()

    #6.前向传播
    loghts = model(input_ids,attention_mask)
    print(f'loghts分数:{loghts}')

    #7.计算类别概率
    probs = torch.softmax(loghts,dim=-1)  #dim=-1在类别维度做softmax归一化
    print(f'probs分类概率:{probs}')

    #8.获取预测类别索引-->概率最大的类别索引
    preds = torch.argmax(probs,dim=-1)
    print(f'preds分类概率:{preds}')
