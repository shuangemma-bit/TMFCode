#模型预测函数,给flask封装api
from unittest import result

import pandas as pd
import pickle       #模型和向量化器，序列化存储
from config import Config
from sklearn.metrics import accuracy_score,precision_score,f1_score,recall_score
import jieba
#1.设置pandas显示选项和加载配置文件
pd.set_option('display.max_columns',None)

conf = Config()

#加载模型和词向量化器
with open(conf.rf_model_save_path,'rb') as f:
    rf =pickle.load(f)

with open(conf.tfidf_model_save_path,'rb') as f:
    tfidf = pickle.load(f)

#定义预测函数
def predict_fun(data):
    #1.jieba分词
    words = ' '.join(list(jieba.cut(data['text'])))
    #2.对数据进行向量化
    features = tfidf.transform([words])
    #3.预测
    y_pred_id = rf.predict(features)[0]
    print(f'y_pred_id: {y_pred_id}')

    #4.设置索引标签和名称对应关系,例如4是science
    id2class = {i:line.strip() for i,line in enumerate(open(conf.class_datapath,encoding='utf-8'))}

    #5.获取预测分类的名称.要内容和标签给前端显示
    y_pred = id2class[y_pred_id]
    data['pred_class'] = y_pred
    return data

#测试代码
if __name__ =='__main__':
    data = {'text': '两天价网站背后重重迷雾：做个网站究竟要多少钱'}
    result = predict_fun(data)
    print(result)
