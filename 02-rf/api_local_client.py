#创建flask应用，（文字版客户端）

import requests

#1.定义接口地址
url = 'http://127.0.0.1:6666/predict'

#2.测试接口调用
try:
    #接收用户录入：
    text = input('请输入新闻标题：')
    #发送请求（给url地址），并接收结果（随机森林模型的预测结果）
    r = requests.post(url,json={'text':text})
    print(f'预测结果为：{r.json()}')
except Exception as e:
    print(f'出问题了：{e}')

