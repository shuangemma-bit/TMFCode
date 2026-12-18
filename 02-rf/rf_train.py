"""
该脚本：用于实现集成学习 → 随机森林模型的训练和保存模型的动作。
"""

# 导包
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from config import Config
from tqdm import tqdm  # 引入 tqdm 用于进度条

pd.set_option('display.expand_frame_repr', False)  # 避免宽表格换行
pd.set_option('display.max_columns', None)  # 确保所有列可见
conf = Config()

#1.读取训练数据
df = pd.read_csv(conf.process_train_path)[:20000]

#2.提取特征words，表示：预处理后的文本和标签
words = df['word']
labels = df['label']

#3.文本特征提取(tf-idf向量化)
stop_words = open(conf.stop_words_datapath,encoding='utf-8').read().split()
print(f'stop_words:\n{stop_words[:5]},{stop_words[-5:]}')

#4.初始化TF-IDF向量化，指定停用词表，目的：过滤停用词用的
tfidf = TfidfVectorizer(stop_words=stop_words)

#5.对文本进行拟合（学习词汇表）,转换为TF-IDF特征矩阵
features = tfidf.fit_transform(words)
print(f'features.shape:{features.shape}')

#查看词汇表中词和索引的映射关系
#print(f'{tfidf.vocabulary_}')   #格式为词1:列索引

#在词典中确认词大小
print(len(tfidf.vocabulary_))

#6.模型的评估和训练
#1.划分训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(features,labels,test_size=0.2,random_state=42)
#2.创建随机森林分类器模型
model = RandomForestClassifier()
#3.训练模型，tqdm显示进度条
for _ in tqdm(range(1)):
    model.fit(x_train,y_train)

#4.模型的预测和评估
y_pred = model.predict(x_test)
print(f'预测结果：\n{y_pred[:10]}')
print(f'准确率:{accuracy_score(y_test,y_pred):.4f}')

#打印精确率
print(f'精确率(micro): {precision_score(y_test, y_pred, average="micro"):.4f}')
print(f'召回率(micro): {recall_score(y_test, y_pred, average="micro"):.4f}')
print(f'F1-score(micro): {f1_score(y_test, y_pred, average="micro"):.4f}')

#保存模型和向量化器
with open(conf.rf_model_save_path,'wb') as f:
    pickle.dump(model,f)

with open(conf.tfidf_model_save_path,'wb') as f:
    pickle.dump(tfidf,f)

print('模型和向量化器保存成功')