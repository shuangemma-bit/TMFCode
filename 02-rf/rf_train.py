"""
该脚本：用于实现集成学习 → 随机森林模型的训练和保存模型的动作。
"""

# 导包
import pandas as pd
import pickle

from pygments.lexer import words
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


