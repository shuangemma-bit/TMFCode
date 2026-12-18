#基于基线模型完成最终的模型训练动作

import pandas as pd
import pickle

from sklearn.utils._repr_html import features

from config import Config
from sklearn.metrics import accuracy_score,precision_score,f1_score,recall_score

#1.设置pandas显示选项和加载配置文件
pd.set_option('display.max_columns',None)

conf = Config()

#加载模型和词向量化器
with open(conf.rf_model_save_path,'rb') as f:
    rf =pickle.load(f)

with open(conf.tfidf_model_save_path,'rb') as f:
    tfidf = pickle.load(f)

#读取验证集数据
df_data = pd.read_csv(conf.process_dev_path)
words = df_data['word']

#对上述验证集数据进行向量化
features = tfidf.transform(words)
print(f'features.shape:{features.shape}')

#5.具体的验证动作
y_pred = rf.predict(features)
y_true = df_data['label']

#6.评估模型
print(f'准确率: {accuracy_score(y_true, y_pred):.4f}')
print(f'精确率(micro): {precision_score(y_true, y_pred, average="micro"):.4f}')
print(f'召回率(micro): {recall_score(y_true, y_pred, average="micro"):.4f}')
print(f'F1-score(micro): {f1_score(y_true, y_pred, average="micro"):.4f}')

#7.保存结果
df_data['pred_label'] = y_pred
df_data.to_csv(conf.model_predict_result,sep='\t',index=False)
print('基线模型随机森林版预测结果保存成功！')