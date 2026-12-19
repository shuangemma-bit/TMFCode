#该脚本：封装的是给用户使用的前端页面

import streamlit as st
import requests
import time

#1.通过streamlit创建画面
st.title('投满分分类项目')
st.write('这是一个投满分分类项目')

#2.获取用户输入的文本
text = st.text_input('请输入要查询的分类的文本')

#后台发送请求
url = 'http://127.0.0.1:6666/predict'
if st.button('基于随机森林模型获取分类'):
    #获取任务开始事件
    start_time = time.time()
    #发送请求获取数据
    try:
        r = requests.post(url,json={'text':text})
        print(f'r:{r.json()}')
        #计算耗时
        total_time = (time.time()-start_time)*1000
        #显示耗时
        st.write(f'耗时：{total_time:.2f} ms')
        st.write(f'预测结果：{r.json()["pred_class"]}')
    except:
        print(f'出问题了，请大喊芝麻开门！')
