#脚本用于字符级别自动参数训练

import fasttext
from config import Config
import datetime
import os

#加载配置文件
conf = Config()

#获取时间
current_time = datetime.datetime.now().strftime('%Y%m%d')

#1.模型训练，用fasttext训练字符级，文本分类，有监督学习分类模型
model = fasttext.train_supervised(
    input= conf.process_train_datapath_char,  #输入的训练数据文件
    autotuneValidationFile = conf.process_dev_datapath_char,  #自动调参的验证集
    autotuneDuration = 120,                   #120秒自动调参的时常，默认5分钟
    thread = 1,                               #线程数，避免多线程的随机波动
    verbose =3,                               #日志的详细程度
    seed =40                                  #随机种子，确保模型可以复现
)


#保存模型路径
model_path = conf.ft_model_save_path + f'/model_char_2_auto_{current_time}.bin'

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