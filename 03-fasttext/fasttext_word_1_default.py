#脚本用于字符级别默认参数训练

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
    input= conf.process_train_datapath_word,  #输入的训练数据文件
    seed =40                                  #随机种子，确保模型可以复现
)


#保存模型路径
model_path = conf.ft_model_save_path + f'/model_word_1_default.bin'

#保存模型
model.save_model(model_path)
print("模型保存成功")

#模型预测
print(model.predict('我是 大 美女'))

#评估模型
print(model.test(conf.process_test_datapath_word))