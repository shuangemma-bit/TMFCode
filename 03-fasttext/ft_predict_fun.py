#脚本用于fasttext版的模型预测，函数版
from unittest import result

import fasttext
import jieba
import pickle
from config import Config

conf = Config()

#加载模型
model = fasttext.load_model(conf.ft_model_save_path+ '/model_word_2_auto_20261216.bin')

#定义预测函数,data是待预测的文本数据
def predict_fun(data):
    #1.使用jieba对文本做分词处理
    text = " ".join(list(jieba.cut(data['text'])))

    #2.模型预测
    result = model.predict(text)

    3.#格式(('__label__game'))
    data['pre_class'] = result[0][0][9:]

    return data

#测试代码
if __name__ =='__main__':
    data = {'text': '两天价网站背后重重迷雾：做个网站究竟要多少钱'}
    #调用预测函数
    result = predict_fun(data)
    print(f'预测结果：{result}')