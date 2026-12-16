#脚本用于字符级别默认参数训练

import fasttext
from config import Config
import datetime
import os

#加载配置文件
conf = Config()

#1.模型训练，用fasttext训练字符级，文本分类，有监督学习分类模型
model = fasttext.train_supervised(
    input= conf.process_train_datapath_char,  #输入的训练数据文件
    dim = 10,       #词向量维度，维度越小越快
    minn = 1,       #子句的最小长度
    maxn = 4        #子句的最大长度
)

#2，打印模型训练后的关键信息
print(model.get_word_vector('日'))

#模型训练到的类别标签
print(model.labels)

#获取模型训练到的所有单词及对应的词频
print(model.get_words(include_freq=True))

#使用zip（）配对字符键和词频，转为列表，查看每个字符对应的出现次数
print(list(zip(*model.get_words(include_freq=True))))
print('*'*10)

#保存模型路径
model_path = os.path.join(conf.ft_model_save_path,'model_char_1_default.bin')

#保存模型
model.save_model(model_path)
print("模型保存成功")

#模型预测
print(model.predict('我 是 大 美 女'))

#查看模型词表
print(model.words[:10])

#模型子词查看
print(model.get_subwords('我是大美女'))

#查看模型的向量维度
print(model.get_dimension())

#评估模型
print(model.test(conf.process_test_datapath_char))